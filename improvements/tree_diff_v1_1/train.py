"""Run one full 20k + 20k curriculum per process. No test-set reads."""
import math
import os
import sys
import time
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import RUN,write,read,select_gpu
from semantic_tree import pair,directed,weights,merge,roots

STEPS=40000
REFRESH=4000
KINDS=['diff_12L','diff_6L','det_12L']
SAVE=RUN/'checkpoints'


def sample_check(w):
    scores=[]
    for mode in ['greedy','semantic']:
        i,j=pair((w,mode,42)).T
        scores.append(float(w[i,j].astype('d').sum()))
    return scores+[1-scores[0]/scores[1]]


def make_bank(ema,corpus,pool,device,seed,keep_gpu,topology_only=False):
    import torch
    from torch.nn.functional import cosine_similarity
    rng=np.random.default_rng(seed)
    n=int(corpus.offset[-1])
    # Keep memories in chronological order, use the remainder via an overlapping tail.
    windows=np.arange(n//256*256).reshape(-1,256)
    if n%256:
        windows=np.vstack([windows,np.arange(n-256,n)])
    count=len(windows)
    pad=corpus.pad.to(device)
    storage=device if keep_gpu else 'cpu'
    bank=[]
    gaps={}
    order=windows[...,None]
    tau=windows.copy()
    valid=corpus.valid[windows]
    x=None
    for l in range(8):
        width=256>>l
        level=[]
        masks=[]
        parents=[]
        reordered=[]
        newtimes=[]
        fast=False
        if width>=128:
            probe=rng.choice(count,4,replace=False)
            v=corpus.vectors(windows[probe]) if l==0 else x[probe]
            matrices=weights(v.float(),corpus.pad,l,valid[probe] if l==0 else None)
            checks=list(pool.map(sample_check,matrices))
            fast=max(r[2] for r in checks)<.02
            gaps[str(width)]=dict(examples=checks,greedy=fast)
            print('greedy checks',width,checks,fast,flush=True)
        for start in range(0,count,64):
            sl=slice(start,start+64)
            v=(corpus.vectors(windows[sl]) if l==0 else x[sl]).to(device).float()
            mask=valid[sl].to(device) if l==0 else cosine_similarity(v,pad,dim=-1)<.8
            mats=weights(v,pad,l,mask)
            idx,ts=directed(mats,tau[sl],'greedy' if fast else 'semantic',seed,pool)
            newtimes.append(ts)
            b=np.arange(len(idx))[:,None]
            reordered.append(order[sl][b,idx].reshape(len(idx),width//2,-1))
            j=torch.as_tensor(idx,device=device)
            i=torch.arange(len(idx),device=device)[:,None]
            children=v[i,j]
            if not topology_only:
                level.append(children.reshape(-1,8,1024).bfloat16().to(storage))
                masks.append(mask[i,j].reshape(-1,8).to(storage))
            if width>2:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    parents.append(merge(ema,children,l).cpu())
        if not topology_only:
            bank.append((torch.cat(level),torch.cat(masks)))
        order=np.concatenate(reordered)
        tau=np.concatenate(newtimes)
        x=torch.cat(parents) if parents else None
        print(time.ctime(),'refresh',seed,l,width,flush=True)
    assert np.array_equal(np.sort(order[:,0],axis=1),windows)
    return bank,order.reshape(-1),gaps


def phase_a(net,bank,rng,device):
    import torch
    xs=[]
    ms=[]
    for x,m in bank:
        idx=torch.as_tensor(rng.integers(len(x),size=32),device=x.device)
        xs.append(x[idx])
        ms.append(m[idx])
    x=torch.cat(xs).to(device).float()
    mask=torch.cat(ms).to(device)
    level=torch.arange(8,device=device).repeat_interleave(32)
    g=net.compress(x,level)
    return net.loss(x,g,g,level,mask)


def phase_b(net,order,corpus,rng,device):
    import torch
    from torch.nn.functional import cosine_similarity
    d=int(rng.integers(1,6))
    net.depths[d]+=1
    ids=order.reshape(-1,2**d)
    selected=ids[rng.integers(len(ids),size=max(4,64//(2**d)))]
    x=corpus.vectors(selected).to(device).reshape(-1,4,1024)
    pad=corpus.pad.to(device)
    levels=[]
    for l in range(d):
        kids=x.reshape(-1,8,1024)
        lv=torch.full((len(kids),),l,device=device,dtype=torch.long)
        mask=corpus.valid[selected].to(device).reshape(-1,8) if not l else cosine_similarity(kids,pad,dim=-1)<.8
        x=net.compress(kids,lv)
        levels.append((kids,x,lv,mask))
    pairs=[]
    cond=x
    for l in reversed(range(d)):
        kids,g,lv,mask=levels[l]
        pairs.append((kids,g,cond,lv,mask))
        if l:
            if rng.random()<.5:
                # Avoid AMP caching detached decoder weights before the supervised forward.
                with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                    cond=net.decode.split(cond.detach(),lv,4).reshape(-1,4,1024)
            else:
                cond=levels[l-1][1]
    return net.loss(*(torch.cat(part) for part in zip(*pairs)))


def validate_depth(ema,valid,pool,dev,d,rule="bansal",eta=0.):
    import torch
    from scipy.optimize import linear_sum_assignment
    # Fixed held-out native MSC windows. Match only after root-only generation.
    idx=np.stack([np.arange(a,a+2**d) for a,b in zip(valid.offset,valid.offset[1:]) if b-a>=2**d][:12])
    x=valid.vectors(idx).to(dev)
    mask=valid.valid[idx].to(dev)
    root=roots(ema.compress,x,valid.pad.to(dev),mask,'semantic',pool,987)
    y=ema.decode.expand(root,d,steps=20,compressor=ema.compress,rule=rule,eta=eta)
    from torch.nn.functional import normalize
    cos=torch.einsum('bisd,bjsd->bijs',normalize(x,dim=-1),normalize(y,dim=-1))
    sim=((cos*mask[:,:,None]).sum(-1)/mask.sum(-1)[:,:,None]).float().cpu().numpy()
    return float(np.mean([a[linear_sum_assignment(-a)].mean() for a in sim]))


def train(kind,pool):
    import torch
    from corpus import Corpus
    from model_tree_diff import Tree
    from topic_chunker import gate
    gate(read("chunk_stats.json"))
    assert kind in KINDS
    assert read('step0_sonar_check.json')['aligned']
    corpus=Corpus('train')
    valid=Corpus('valid')
    dev=select_gpu('training_'+kind)
    free=torch.cuda.mem_get_info()[0]/2**30
    print('free',free,flush=True)
    offload=free<16 and kind=='det_12L'
    if free<16 and not offload:
        raise RuntimeError('WAIT_FOR_MEMORY')
    torch.manual_seed(42)
    data_rng=np.random.default_rng(42)
    net=Tree(kind)
    net.compress.low_memory=net.decode.low_memory=free<30
    net.depths=[0]*6
    net.unrolled=0
    schedule=np.random.default_rng(101).random(STEPS)<.30
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    net.to(dev)
    if not offload:
        ema.to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01,fused=True)
    params=list(net.parameters())
    shadow=list(ema.parameters())
    print(kind,'parameters',sum(p.numel() for p in params),flush=True)
    SAVE.mkdir(exist_ok=True)
    best=-float('inf')
    start=0
    progress=SAVE/f'progress_{kind}.pt'
    if progress.exists():
        saved=torch.load(progress,map_location='cpu',mmap=True,weights_only=True)
        net.load_state_dict(saved['net'])
        ema.load_state_dict(saved['ema'])
        opt.load_state_dict(saved['opt'])
        start=saved['step']
        net.depths=saved['depths']
        net.unrolled=saved['unrolled']
        best=saved['best']
        torch.cuda.set_rng_state(saved['rng'])
        data_rng.bit_generator.state=saved['data_rng']
        del saved
    print('resume',start,'CPU EMA',offload,flush=True)
    if offload:
        buffers=[torch.empty_like(p,device='cpu',pin_memory=True) for p in params]
    keep=free>39
    loss_sum=torch.zeros((),device=dev)
    for step in range(start+1,STEPS+1):
        if step==20001 and start==20000 and (SAVE/f'order_{kind}.npy').exists():
            order=np.load(SAVE/f'order_{kind}.npy')
        elif step<=20001 and (step-1)%REFRESH==0:
            bank=None
            torch.cuda.empty_cache()
            with torch.no_grad():
                bank,order,gaps=make_bank(ema.compress.to(dev),corpus,pool,dev,42+step-1,keep,step==20001)
                if offload:
                    ema.cpu()
            write(f'{kind}_matching_{step-1}.json',gaps)
        elif step==start+1 and step>20001:
            order=np.load(SAVE/f'order_{kind}.npy')
        if step==20001:
            np.save(SAVE/f'order_{kind}.npy',order)
        net.refine=bool(net.decode.diff and schedule[step-1])
        net.unrolled+=int(net.refine)
        rate=2e-4*min(step/1000,1.)*(.5+.5*math.cos(math.pi*max(0,step-1000)/(STEPS-1000)))
        opt.param_groups[0]['lr']=rate
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=(phase_a(net,bank,data_rng,dev) if step<=20000 else phase_b(net,order,corpus,data_rng,dev))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            if offload:
                for buf,p in zip(buffers,params):
                    buf.copy_(p,non_blocking=True)
                torch.cuda.synchronize()
                torch._foreach_lerp_(list(ema.parameters()),buffers,.001)
            else:
                torch._foreach_lerp_(shadow,params,.001)
            loss_sum+=loss.detach()
        if step%100==0 or step==1:
            print(time.ctime(),kind,step,'loss',loss_sum.item()/(1 if step==1 else 99 if step==100 else 100),
                  'grad',grad.item(),'lr',rate,'peak GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
            loss_sum.zero_()
        if step%REFRESH==0:
            opt.zero_grad(set_to_none=True)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                scores=[validate_depth(ema.to(dev),valid,pool,dev,d) for d in (2,4)]
                score=sum(scores)/2
            if offload:
                ema.cpu()
                torch.cuda.empty_cache()
            print('valid',step,score,scores,'depths',net.depths,'unrolled',net.unrolled,flush=True)
            if step>20000 and score>best:
                best=score
                tmp=SAVE/f'{kind}.tmp'
                torch.save(dict(kind=kind,step=step,valid_cos=score,valid_d2_d4=scores,ema=ema.state_dict()),tmp)
                tmp.replace(SAVE/f'best_tree_{kind}.pt')
            tmp=progress.with_suffix('.tmp')
            torch.save(dict(step=step,net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                            depths=net.depths,unrolled=net.unrolled,rng=torch.cuda.get_rng_state(),data_rng=data_rng.bit_generator.state,best=best),tmp)
            tmp.replace(progress)
            write(f'{kind}_status.json',dict(step=step,phase_a=min(step,20000),phase_b=max(0,step-20000),
                 depths=net.depths,unrolled=net.unrolled,valid_d2_d4=scores,validation=score,best=best if step>20000 else None,parameters=sum(p.numel() for p in params)))


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as workers:
        train(sys.argv[1],workers)
