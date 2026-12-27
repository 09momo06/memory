"""25k multi-depth updates, validation on the fixed MSC benchmark trees."""
import os,time,copy,math
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from common import RUN,PRIOR,read,write,select_gpu
from semantic_tree import path
from corpus import Corpus
from benchmark import kl,basis
from haar_basis import compress,expand,linear_index
from model_haar_tree import HaarTree,BATCH

SAVE=RUN/'checkpoints'

def checkpoint(name,obj):
    tmp=SAVE/(name+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(SAVE/name)

def restore(name):
    return torch.load(SAVE/name,weights_only=True,mmap=True,map_location='cpu')

class Train:
    def __init__(self):
        data=np.load(PRIOR/'train_dp.npz')['ids']
        self.order=np.load(path('train',8))['order'].ravel()
        self.idx=torch.from_numpy(data).long()
        self.w=torch.from_numpy(np.load(RUN/'w_train.npy',mmap_mode='c'))
        self.topic=torch.from_numpy(np.load(RUN/'train_topics.npy',mmap_mode='c'))

    def sample(self,rng,d,b):
        ids=self.order.reshape(-1,2**d)
        return ids[rng.integers(len(ids),size=b)].ravel()

    def batch(self,rng,dev):
        ids=np.concatenate([self.sample(rng,d,b) for d,b in enumerate(BATCH,1)])
        idx=self.idx[ids]
        return self.w[idx].to(dev),(idx>=0).to(dev),self.topic[ids].to(dev)

def validation_set(dev):
    valid=Corpus('valid')
    u=basis(dev)
    out={}
    for d in range(1,5):
        ids=np.load(path('valid',d))['order']
        out[d]=(valid.vectors(ids).to(dev)@u,valid.valid[ids].to(dev))
    return out

@torch.no_grad()
def validate(model,data,initial=False):
    results={}
    for d,(x,m) in data.items():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            root=model.compress(x,d)
            y=model.expand(root,d)
        if initial:
            reference=expand(compress(x,d,model.indices),d,model.indices)
            assert torch.equal(y,reference)
        # Fixed encoder traversal positions for training diagnostics only.
        results[str(d)]=float(F.cosine_similarity(x,y,dim=-1)[m].mean())
    return dict(cos=results,score=sum(results[str(d)] for d in (2,3,4))/3)

def rate(step,total):
    return 2e-4*min(step/1000,1.)*(.5+.5*math.cos(math.pi*max(0,step-1000)/(total-1000)))

def optimize(net,ema,opt,loss):
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
    return grad

def stage1_gate(status=None,ck=None):
    """Evaluate all criteria on the very same winning EMA, never per-depth maxima."""
    if status is None: status=read('stage1.json')
    history=status['history']
    assert status['step']==25000 and [v['step'] for v in history]==list(range(0,25001,2500))
    for v in history:
        assert abs(v['score']-sum(v['cos'][str(d)] for d in (2,3,4))/3)<1e-10
    start=history[0]
    best=max(history,key=lambda v:v['score'])
    if ck is None: ck=restore('best_haar_tree.pt')
    assert start['exact'] and start['thresholds']
    assert ck['step']==best['step'] and ck['score']==status['best']==best['score']
    gains=dict(mean=best['score']-start['score'],D3=best['cos']['3']-start['cos']['3'],
               D4=best['cos']['4']-start['cos']['4'])
    required=dict(mean=.03,D3=.02,D4=.07)
    assert abs(status['gain']-gains['mean'])<1e-10
    assert best['score']>start['score']+required['mean'],gains
    assert best['cos']['3']>start['cos']['3']+required['D3'],gains
    assert best['cos']['4']>start['cos']['4']+required['D4'],gains
    return dict(passed=True,selected_step=best['step'],gains=gains,strict_lower_bounds=required,updates=status['step'])

def main():
    assert len(read('linear.json'))==16
    dev=select_gpu('stage1')
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    net=HaarTree(kl('cpu')).to(dev)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    valid=validation_set(dev)
    initial=validate(ema,valid,True)
    c=initial['cos']
    fixed=linear_index().to(dev)
    ref={}
    for d,(x,m) in valid.items():
        y=expand(compress(x,d,fixed),d,fixed)
        ref[str(d)]=float(F.cosine_similarity(x,y,dim=-1)[m].mean())
    assert all(abs(ref[str(r['depth'])]-r['centered_slot_cos'])<1e-5
               for r in read('linear.json') if r['split']=='valid' and r['depth']<=4)
    assert read('basis.json')['blank_pad_for_energy'] and read('basis_crosscheck.json')['all_8192_indices_exact']
    initial.update(exact=True,linear=ref,margin={d:c[d]-ref[d] for d in ref},
                   thresholds=all(c[d]>=ref[d]-1e-4 for d in ref))
    print('step 0',initial,flush=True)
    write('step0_haar.json',initial)
    assert initial['thresholds'],initial
    if os.environ.get('CHECK_ONLY')=='1': return
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    train=Train()
    start=0
    history=[dict(step=0,**initial)]
    best=initial['score']
    resume='progress_haar.pt'
    if (SAVE/resume).exists():
        state=restore(resume)
        net.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        rng.bit_generator.state=state['rng']
        start,best,history=state['step'],state['best'],state['history']
        del state
    else:
        checkpoint('best_haar_tree.pt',dict(step=0,ema=ema.state_dict(),score=best))
    avg=0
    for i in range(start+1,25001):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=rate(i,25000)
        inputs=train.batch(rng,dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=net.loss(*inputs)
        grad=optimize(net,ema,opt,loss)
        avg=avg+loss.detach()
        if i%100==0 or i==1:
            print(time.ctime(),i,'mean loss',float(avg)/(1 if i==1 else 99 if i==100 else 100),
                  'grad',float(grad),'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
            avg=0
        if i%2500==0:
            result=validate(ema,valid)
            history.append(dict(step=i,**result))
            print('valid',i,result,flush=True)
            if result['score']>best:
                best=result['score']
                checkpoint('best_haar_tree.pt',dict(step=i,ema=ema.state_dict(),score=best))
            checkpoint(resume,dict(step=i,net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                                   rng=rng.bit_generator.state,best=best,history=history))
            write('stage1.json',dict(step=i,best=best,history=history,gain=best-initial['score'],
                parameters=sum(p.numel() for p in net.parameters()),peak_gib=torch.cuda.max_memory_allocated()/2**30))
    write('stage1_gate.json',stage1_gate())

if __name__=='__main__': main()
