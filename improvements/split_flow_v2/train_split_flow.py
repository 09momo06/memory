from common import *
from model_split_flow import *
from wavelet_ortho import basis
from corpus import Corpus
from copy import deepcopy
import fcntl,sys
from metrics import text_metrics,decode_blocks
from sonar_loss import FrozenSonarTokenLoss
BATCH=(32,24,16,12)
WEIGHT=(.10,.20,.35,.35)
WIDTH=[b<<d for d,b in enumerate(BATCH,1)]
STEPS=24000

def save(ck,name):
    dest=RUN/'checkpoints'/name
    tmp=dest.with_suffix('.tmp')
    torch.save(ck,tmp)
    tmp.replace(dest)

class Stream:
    def __init__(self,aug):
        name='aug' if aug else 'train'
        self.w=torch.from_numpy(np.load(RUN/'aug_w_train.npy' if aug else OLD/'w_train.npy',mmap_mode='c'))
        if aug:
            ids=np.load(RUN/'aug_dp.npy')
            order=np.load(RUN/'aug_order.npy')
        else:
            ids=np.load(PRIOR/'train_dp.npz')['ids']
            order=np.load(OLD/'trees/train_dp_D8_semantic.npz')['order']
        self.ids=torch.tensor(ids[order].reshape(-1,16,4),dtype=torch.long)
        self.tokens=torch.tensor(np.load(RUN/f'{name}_tokens.npy'))
        self.sal=torch.tensor(np.load(RUN/f'{name}_sal.npy'))
        assert len(self.w)==len(self.tokens)+1==len(self.sal)+1
    def batch(self,dev):
        t=[]
        for d,b in enumerate(BATCH,1):
            sub=self.ids.view(-1,1<<d,4)
            t.append(sub[torch.randint(len(sub),(b,))].flatten(0,1))
        idx=torch.cat(t)
        ok=idx>=0
        sal=self.sal[idx]*ok
        # Weighted sample without replacement. Empty slots have zero probability.
        pos=torch.multinomial(sal[WIDTH[0]:].flatten(),128)+4*WIDTH[0]
        labels=self.tokens[idx.flatten()[pos]].long()
        return tuple(a.to(dev) for a in (self.w[idx],ok,sal,pos,labels))

def fusion(net,x,valid,sal,scales,noisy):
    # Shrink the frontier as each depth reaches its root, then reverse the schedule.
    roots=[]; states=[]; std=[]; reg=[]
    for l,b in enumerate(BATCH):
        a,h=x.view(-1,2,4,1024).unbind(1)
        y,z=net.compress_pair(a,h,l)
        std.append(z.detach().std(unbiased=False))
        reg.append((z.mean().square()+ (z.std(unbiased=False)-1).square()))
        roots.append(y[:b])
        x=y[b:]
        states.append(x)
    inter=[0.]*4
    x=roots[-1]
    for l in reversed(range(4)):
        if l!=3:
            loss=(x-states[l]).square().mean((1,2))
            widths=[n>>(l+1) for n in WIDTH[l+1:]]
            for j,p in enumerate(loss.split(widths),l+1):
                inter[j]=inter[j]+p.mean()/j
            x=torch.cat((roots[l],x))
        tau=0.
        if noisy:
            n=len(x)
            tau=torch.rand(n,1,1,device=x.device)*.35
            tau=tau*(torch.randperm(n,device=x.device)[:,None,None]<n//2)
        x=net.down(x,l,tau,scales[l])
    return x,inter,torch.stack(std),torch.stack(reg).mean()

def reconstruction(net,pred,x,valid,sal,inter,reg):
    sq=(pred-x).square().mean(-1)
    cos=1-F.cosine_similarity(pred,x,dim=-1)
    v=(sq+.5*cos)*sal*valid
    gate=F.binary_cross_entropy_with_logits(net.slot_gate(pred).squeeze(-1).float(),valid.float(),reduction='none')
    vec=aux=0.
    for w,a,b,g,m in zip(WEIGHT,v.split(WIDTH),sal.split(WIDTH),gate.split(WIDTH),inter):
        vec=vec+w*a.sum()/b.sum().clamp_min(1)
        aux=aux+w*(.05*g.mean()+.10*m)
    return vec,aux+.01*reg

class Validation:
    def __init__(self,dev):
        c=self.c=Corpus('valid')
        self.u=basis().to(dev)
        self.data={}
        w=c.z.to(dev)@self.u
        for d in (2,3,4):
            order=np.load(OLD/f'trees/valid_dp_D{d}_semantic.npz')['order']
            self.data[d]=w[c.ids[order]],c.valid[order].to(dev),order
    @torch.no_grad()
    def run(self,net,codec):
        rows=[]
        for d,(x,m,order) in self.data.items():
            out=[]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for a in x.split(512>>d):
                    out.append(net.restore_tree(net.compress_tree(a,d),d))
            y=torch.cat(out)
            cos=F.cosine_similarity(x,y,dim=-1)[m].mean().item()
            y=y.flatten(0,1)[:64]
            mask=net.predict_slots(y)
            decoded=decode_blocks(codec,self.c,y@self.u.T,mask)
            refs=[self.c.reference(i) for i in order.ravel()[:64]]
            s=text_metrics(refs,[' '.join(p) for p in decoded])
            rows.append(dict(d=d,cos=cos,**s))
        score=float(np.mean([.5*(r['cos']+r['sonar_rougeL']) for r in rows[1:]]))
        print(time.ctime(),'MSC valid',score,[(r['cos'],r['sonar_rougeL']) for r in rows])
        return dict(score=score,rows=rows)

def main():
    assert read('probe.json')['ce']<.45 and len(read('contracts.json')['levels'])==8
    torch.manual_seed(42)
    source=[Stream(False),Stream(True)]
    dev=select_gpu('train')
    # For this run only, apply a policy verified on a complete resume state.
    plan_path=RUN/'activation_plan.json'
    plan=read(plan_path) if plan_path.is_file() else None
    active=bool(plan and plan['approved'] and (RUN/'checkpoints/resume.pt').is_file()
                and read('train_gpu.json')['free_mib']>=35*1024)
    if active:
        from check_activations import limit_memory
        limit_memory(dev)
    net=SplitFlowNet().to(dev)
    ema=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0002,weight_decay=.01,fused=True)
    token=FrozenSonarTokenLoss(dev)
    from sonar_codec import Decoder
    codec=Decoder.__new__(Decoder)
    from transformers import NllbTokenizer
    codec.model=token.model
    codec.tok=NllbTokenizer.from_pretrained(token.path,local_files_only=True)
    codec.lang=codec.tok.convert_tokens_to_ids('eng_Latn')
    codec.scale=token.scale
    val=Validation(dev)
    u=val.u
    mu=val.c.mu.to(dev)
    scales=torch.ones(4,device=dev)
    alpha=.08
    start=0
    meta=dict(best=-1.,step=0,history=[],train=[],augmented=0)
    resume=RUN/'checkpoints/resume.pt'
    if resume.exists():
        ck=torch.load(resume,weights_only=True,mmap=True,map_location='cpu')
        meta=ck['meta'];start=meta['step']
        alpha=ck['alpha']
        net.load_state_dict(ck['net'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        scales.copy_(ck['scales'])
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda'])
        del ck
    if active:
        assert start>=plan['checkpoint'] and plan['speedup']>1
        assert len(plan['verified'])==2 and all(
            pair['max_abs_diff']==0 and pair['plan']==plan['keep']
            and pair['matching_gradients']==len(list(net.parameters()))
            for pair in plan['verified'])
        net.retain_steps=tuple(plan['keep'])
    if start:
        print(time.ctime(),'resumed after',start,'retained RK2 steps per level',net.retain_steps,
              'AdamW step',opt.state[next(net.parameters())]['step'].item(),flush=True)
        assert all(float(v['step'])==start for v in opt.state.values())
    then=time.time()
    for step in range(start+1,STEPS+1):
        lr=.0002*(step/1000 if step<=1000 else .5+.5*math.cos(math.pi*(step-1000)/(STEPS-1000)))
        opt.param_groups[0]['lr']=lr
        aug=int(torch.rand(())<.25)
        meta['augmented']+=aug
        x,valid,sal,pos,labels=source[aug].batch(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,inter,std,reg=fusion(net,x,valid,sal,scales.clone(),step>2000)
        vec,aux=reconstruction(net,pred,x,valid,sal,inter,reg)
        loss=vec+aux
        tok=vec.detach()*0
        coeff=0.
        if step>=2000:
            raw=(pred.flatten(0,1)[pos]@u.T)*val.c.sigma+mu
            tok,g=token.gradient(raw,labels)
            # Inject the exact frozen-decoder derivative. No gradient into token targets.
            proxy=((raw-raw.detach())*g).sum()+tok
            if step==2000:
                vnorm=torch.autograd.grad(vec,pred,retain_graph=True)[0].norm()
                tnorm=torch.autograd.grad(proxy,pred,retain_graph=True)[0].norm()
                if tok>vec: alpha=min(.08,float(.3*vnorm/tnorm.clamp_min(1.e-9)))
                meta['balance']=dict(vec=float(vec),tok=float(tok),vec_grad=float(vnorm),token_grad=float(tnorm),alpha=alpha)
                print('balance',meta['balance'])
            coeff=alpha*min(1.,(step-2000)/3000)
            loss=loss+coeff*proxy
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(list(ema.parameters()),[p.detach() for p in net.parameters()],.001)
        scales.lerp_(std,.01 if step>1 else 1.)
        if start and step-start in (1,5,20,50,100):
            torch.cuda.synchronize()
            sample=dict(start=start,step=step,loss=loss.item(),norm=float(norm),
                        keep=net.retain_steps,seconds=(time.time()-then)/(step-start),
                        allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                        reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            if active and step==start+1 and start==plan['checkpoint']:
                ref=plan['verified'][0]['baseline']
                assert sample['loss']==ref['loss'] and sample['norm']==ref['grad_norm']
                sample['first_step_matches']=True
            write(f'resume_{start}_{step}.json',sample)
            print(time.ctime(),'resume audit',sample,flush=True)
        if step<=5 or step in (20,2001) or step%100==0:
            record=dict(step=step,loss=loss.item(),vec=vec.item(),tok=tok.item(),lam=coeff,norm=float(norm),scales=scales.tolist(),lr=lr,peakGB=torch.cuda.max_memory_allocated()/1.e9,seconds=(time.time()-then)/(step-start))
            meta['train'].append(record)
            print(time.ctime(),record)
            write('progress.json',record)
        meta['step']=step
        if step%2000==0:
            result=val.run(ema,codec)
            result['step']=step
            meta['history'].append(result)
            if result['score']>meta['best']:
                meta.update(best=result['score'],best_step=step)
                save(dict(ema=ema.state_dict(),scales=scales.tolist(),step=step,score=result['score']),'best_split_flow.pt')
        if step%1000==0 or step==20:
            save(dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),alpha=alpha,meta=meta,scales=scales),'resume.pt')
            write('training.json',meta)
def train_locked():
    # If two supervisors attempt a resume, the second waits without initializing CUDA.
    with (RUN/'train_writer.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if (RUN/'training.json').exists() and read('training.json')['step']==STEPS:
            return
        if sys.argv[1:]==['--verify-activations']:
            print(time.ctime(),'checking gradients and throughput before resume',flush=True)
            with (RUN/'activation_gpu.log').open('a') as log:
                result=subprocess.run([sys.executable,'-Bu','check_activations.py','gpu'],
                                      stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                print(time.ctime(),'activation check failed, reverting to full checkpointing',flush=True)
                write('activation_plan.json',dict(approved=False,reason='replay failed'))
        main()

if __name__=='__main__':train_locked()
