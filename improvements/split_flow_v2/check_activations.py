"""Replay a real step from a read-only checkpoint. Never save optimizer or model updates."""
import gc
import statistics
from train_split_flow import *

BASE=(0,0,0,0)
DEEP=(0,0,4,4)
GIB=2**30

def limit_memory(dev):
    # Leave space for the CUDA context, cuBLAS workspaces and other non-allocator memory.
    cap=33*GIB
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(dev).total_memory,dev)

def checkpoint():
    return torch.load(RUN/'checkpoints/resume.pt',weights_only=True,mmap=True,map_location='cpu')

def snapshot(model):
    return [p.detach().to('cpu',copy=True) for p in model]

def verify(ref,seen,label):
    assert len(ref)==len(seen)
    for j,(a,b) in enumerate(zip(ref,seen)):
        if not torch.equal(a,b):
            raise ValueError((label,j,float((a-b).abs().max())))

class Replay:
    def __init__(self,ck,device):
        self.dev=device
        self.cuda=device!='cpu'
        self.ck=ck
        self.start=ck['meta']['step']
        assert self.start>=5000
        self.net=SplitFlowNet().to(device)
        self.ema=deepcopy(self.net).requires_grad_(False).eval()
        self.token=FrozenSonarTokenLoss(device)
        self.source=[Stream(False),Stream(True)]
        self.val=Validation(device)
        self.mu=self.val.c.mu.to(device)
        self.scales=ck['scales'].clone().to(device)

    def reset(self,plan):
        self.net.load_state_dict(self.ck['net'])
        self.net.retain_steps=plan
        self.ema.load_state_dict(self.ck['ema'])
        self.scales.copy_(self.ck['scales'])
        self.net.zero_grad(set_to_none=True)
        self.opt=None
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0002,weight_decay=.01,fused=True)
        # CPU optimizer would otherwise mutate the memory-mapped state in place.
        state=self.ck['opt'] if self.cuda else deepcopy(self.ck['opt'])
        self.opt.load_state_dict(state)
        torch.set_rng_state(self.ck['rng'])
        if self.cuda:
            torch.cuda.set_rng_state(self.ck['cuda'])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.n=self.start

    def one(self,compare=None,record=False,force_aug=None):
        self.n+=1
        step=self.n
        opt=self.opt
        net=self.net
        before=time.monotonic()
        opt.param_groups[0]['lr']=.0002*(.5+.5*math.cos(math.pi*(step-1000)/(STEPS-1000)))
        aug=int(torch.rand(())<.25)
        if force_aug is not None:aug=force_aug
        x,valid,sal,pos,labels=self.source[aug].batch(self.dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda' if self.cuda else 'cpu',dtype=torch.bfloat16):
            pred,inter,std,reg=fusion(net,x,valid,sal,self.scales.clone(),True)
        vec,aux=reconstruction(net,pred,x,valid,sal,inter,reg)
        raw=(pred.flatten(0,1)[pos]@self.val.u.T)*self.val.c.sigma+self.mu
        tok,g=self.token.gradient(raw,labels)
        loss=vec+aux+self.ck['alpha']*(((raw-raw.detach())*g).sum()+tok)
        loss.backward()
        out={}
        def inspect(key,tensors):
            if record or compare is not None:
                values=snapshot(tensors)
                if record:out[key]=values
                else:verify(compare[key],values,key)
        inspect('forward',[loss,vec,tok,pred,std])
        inspect('grad',[p.grad for p in net.parameters()])
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(list(self.ema.parameters()),[p.detach() for p in net.parameters()],.001)
        self.scales.lerp_(std,.01)
        if self.cuda:torch.cuda.synchronize()
        seconds=time.monotonic()-before
        inspect('weights',net.parameters())
        inspect('ema',self.ema.parameters())
        inspect('adam',[v for state in opt.state.values() for v in state.values()])
        inspect('state',[norm,self.scales,torch.get_rng_state()]+([torch.cuda.get_rng_state()] if self.cuda else []))
        stats=dict(step=step,aug=aug,loss=loss.item(),grad_norm=norm.item(),seconds=seconds)
        if self.cuda:
            stats.update(allocated_GiB=torch.cuda.max_memory_allocated()/GIB,reserved_GiB=torch.cuda.max_memory_reserved()/GIB)
        print(time.ctime(),net.retain_steps,stats,flush=True)
        return stats,out

def compare_step(replay,plan,force_aug=None):
    replay.reset(BASE)
    ref,raw=replay.one(record=True,force_aug=force_aug)
    replay.reset(plan)
    seen,_=replay.one(compare=raw,force_aug=force_aug)
    return dict(baseline=ref,candidate=seen,plan=plan,matching_gradients=len(raw['grad']),
                exact=list(raw),max_abs_diff=0.)

def measure(replay,plan,n):
    replay.reset(plan)
    # First step warms the allocator and the forward/backward kernels.
    replay.one()
    return [replay.one()[0] for _ in range(n)]

def gpu_check():
    device=select_gpu('activation_test')
    limit_memory(device)
    ck=checkpoint()
    replay=Replay(ck,device)
    # Deep levels have many small launches and relatively small activations.
    # Expand toward the wider levels if there is enough headroom.
    pairs=[]
    for plan in (DEEP,(0,1,4,4),(0,2,4,4),(0,3,4,4),(0,4,4,4)):
        if pairs:
            res=pairs[-1]['candidate']
            prev=pairs[-2]['candidate'] if len(pairs)>1 else pairs[-1]['baseline']
            change=res['allocated_GiB']-prev['allocated_GiB']
            if len(pairs)==1:change/=2
            if res['reserved_GiB']+1.1*change>32:break
        try:
            pair=compare_step(replay,plan)
        except torch.cuda.OutOfMemoryError:
            print('candidate exceeds allocator limit',plan,flush=True)
            break
        if pair['candidate']['reserved_GiB']>32:break
        pairs.append(pair)
        write('activation_candidates.json',pairs)
    if not pairs:raise RuntimeError('No verified plan fits with headroom')
    gc.collect()
    torch.cuda.empty_cache()
    chosen=pairs[-1]['plan']
    # Compare both original and augmented MSC. Force the other domain on the second replay.
    other=compare_step(replay,chosen,1-pairs[-1]['baseline']['aug'])
    control=[];trial=[]
    for config,dest in ((BASE,control),(chosen,trial),(chosen,trial),(BASE,control)):
        dest.extend(measure(replay,config,4))
    assert [(x['loss'],x['grad_norm'],x['aug']) for x in trial]==[(x['loss'],x['grad_norm'],x['aug']) for x in control]
    summary=dict(checkpoint=ck['meta']['step'],keep=chosen,verified=[pairs[-1],other],
                 baseline=control,optimized=trial,
                 base_seconds=statistics.median(x['seconds'] for x in control),
                 new_seconds=statistics.median(x['seconds'] for x in trial),
                 reserved_GiB=max(x['reserved_GiB'] for x in trial),
                 allocator_limit_GiB=33,process_budget_GiB=35,
                 gpu=read('activation_test_gpu.json')['selected'])
    summary['speedup']=summary['base_seconds']/summary['new_seconds']
    summary['approved']=summary['speedup']>1 and summary['reserved_GiB']<=33
    write('activation_plan.json',summary)
    print('plan',chosen,summary['speedup'],summary['approved'],flush=True)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['gpu']:
        gpu_check()
        sys.exit(0)
    ck=checkpoint()
    replay=Replay(ck,'cpu')
    result=compare_step(replay,DEEP)
    write('activation_cpu.json',result)
    print(result)

