"""Frozen-tree rectified flow and a parameter-matched deterministic control."""
import sys,time,copy
import numpy as np
import torch
from common import OLD,RUN,read,write,select_gpu
from train_stage1 import Train,restore,checkpoint,SAVE,rate,optimize,stage1_gate
from model_haar_tree import HaarTree
from model_flow_diff import Refiner
from benchmark import kl

KINDS=('flow12','flow6','det12')

def frozen(dev):
    status=read('stage1.json')
    ck=restore('best_haar_tree.pt')
    stage1_gate(status,ck)
    with torch.device('meta'):
        base=HaarTree(ck['ema']['indices'])
    base.load_state_dict(ck['ema'],assign=True)
    return base.eval().requires_grad_(False).to(dev)

@torch.no_grad()
def prepare(base,data,dev):
    if (RUN/'flow_residual_scales.json').exists():
        return read('flow_residual_scales.json')['sigma']
    rng=np.random.default_rng(123)
    scales={}
    counts={}
    for d in range(1,9):
        energy=elem_count=0
        # Sample 4096 leaves in complete trees, all from the training cache.
        for _ in range(16):
            ids=data.sample(rng,d,256//2**d)
            idx=data.idx[ids]
            x=data.w[idx].to(dev)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                root=base.compress(x,d)
                y=base.draft(root,d)[0]
            residual=(x-y)[idx.to(dev)>=0]
            energy+=float(residual.double().square().sum())
            elem_count+=residual.numel()
        scales[str(d)]=(energy/elem_count)**.5
        counts[str(d)]=elem_count
        print('train sigma',d,scales[str(d)],flush=True)
    write('flow_residual_scales.json',dict(split='train',sigma=scales,counts=counts,definition='sqrt(mean_active(mean_channel(residual**2)))'))
    return scales

@torch.no_grad()
def verify_det(base,dev):
    from benchmark import basis,samples,Corpus,path
    from model_flow_diff import BlindDecoder
    from metrics import vector_metrics
    from torch.nn.functional import normalize
    state=restore('det12.pt')
    assert state['kind']=='det12' and state['step']==20000
    with torch.device('meta'):
        model=Refiner('det12')
    model.load_state_dict(state['ema'],strict=True,assign=True)
    model.eval().requires_grad_(False).to(dev)
    c=Corpus('valid')
    u=basis(dev)
    order=np.load(path('valid',3))['order']
    roots=[]
    for rows in np.array_split(order,2):
        x=c.vectors(rows).to(dev)@u
        with torch.autocast('cuda',dtype=torch.bfloat16):
            roots.append(base.compress(x,3))
    y=BlindDecoder(base,model,steps=1).expand(torch.cat(roots),3)
    pool=normalize(c.vectors(np.arange(len(c.ids))).to(dev).flatten(1),dim=1)
    ids,_=samples('valid',3,'dp')
    stats,_aligned,_mask=vector_metrics(c,ids,y@u.T,dev,pool,base.predict_slots(y))
    old=read(OLD/'samples/valid_D3_det.json')['metrics']
    assert abs(stats['centered_slot_cos']-.8509)<5e-5
    assert abs(stats['centered_slot_cos']-old['centered_slot_cos'])<1e-5
    assert stats['pool_top1_acc']==old['pool_top1_acc']
    write('det_check.json',dict(passed=True,split='valid',depth=3,trees=len(order),reference=old['centered_slot_cos'],**stats))
    print('det12 check',stats,flush=True)

def check_scales(scales):
    assert .30<scales['1']<.45 and .55<scales['3']<.72 and .62<scales['4']<.80
    old=read(OLD/'flow_residual_scales.json')
    report=read('flow_residual_scales.json')
    assert report['definition']=='sqrt(mean_active(mean_channel(residual**2)))'
    for d,v in old['sigma'].items():
        assert report['counts'][d]==1024*old['counts'][d]
        assert np.isclose(scales[d],v/32,rtol=1e-4), (d,v,scales[d])

def main(kind):
    assert kind in KINDS[:2]
    stage1_gate()
    data=Train()
    dev=select_gpu(kind)
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    base=frozen(dev)
    sigma=prepare(base,data,dev)
    check_scales(sigma)
    if not (RUN/'det_check.json').exists():
        verify_det(base,dev)
    assert read('det_check.json')['passed']
    net=Refiner(kind)
    net.low_memory=torch.cuda.mem_get_info()[0]/2**30<23
    ema=copy.deepcopy(net).eval().requires_grad_(False).to(dev)
    net.to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    start=0
    steps=[0]*6
    resume=f'progress_{kind}.pt'
    if (SAVE/resume).exists():
        state=restore(resume)
        net.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        rng.bit_generator.state=state['rng']
        torch.cuda.set_rng_state(state['cuda'])
        start,steps=state['step'],state['depths']
        del state
    params=sum(p.numel() for p in net.parameters())
    print(kind,'resume',start,'parameters',params,flush=True)
    avg=0
    for i in range(start+1,20001):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=rate(i,20000)
        d=int(rng.integers(1,7))
        steps[d-1]+=1
        ids=data.sample(rng,d,256//2**d)
        x=data.w[data.idx[ids]].to(dev)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            root=base.compress(x,d)
            paths=base.draft(root,d)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=net.loss(paths,d,x,sigma[str(d)])
        grad=optimize(net,ema,opt,loss)
        avg=avg+loss.detach()
        if i%100==0 or i==1:
            print(time.ctime(),kind,i,'loss',float(avg)/(1 if i==1 else 99 if i==100 else 100),
                  'grad',float(grad),'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
            avg=0
        if i%2500==0:
            checkpoint(resume,dict(step=i,net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                                   rng=rng.bit_generator.state,cuda=torch.cuda.get_rng_state(),depths=steps))
            if i==20000:
                checkpoint(kind+'.pt',dict(ema=ema.state_dict(),step=i,kind=kind))
            write(kind+'.json',dict(kind=kind,step=i,depths=steps,parameters=params,batch=256,
                                    peak_gib=torch.cuda.max_memory_allocated()/2**30))
if __name__=='__main__': main(sys.argv[1])
