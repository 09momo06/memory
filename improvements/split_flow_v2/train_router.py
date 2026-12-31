"""Train entirely from MSC. Only the validation set contributes to model selection."""
from common import *
from assets import *
from forest_builder import validation,encode
from model_router import *
from copy import deepcopy
import math,sys

def teacher(split):
    assert split in ('train','valid')
    return F.normalize(torch.from_numpy(np.load(PREV/f'bge_{split}.npy')).float())

@torch.no_grad()
def domains(base,x):
    sets=[[x]]
    for l in range(4):
        x=base.up(x,l)
        sets.append([x])
    # At each level fuse the downward passes starting at all higher roots.
    for l in reversed(range(4)):
        if l==0:
            parents=sets[1][1:]
        else:
            parents=sets[l+1]
        children=base.down(torch.cat(parents),l)
        sets[l].extend(children.split(len(sets[l][0])))
    assert list(map(len,sets))==[4,4,3,2,1]
    return sets

@torch.no_grad()
def targets(t,valid,l):
    x=t.reshape(-1,4<<l,1024)
    ok=valid.reshape(x.shape[:2])
    center=F.normalize(x.sum(1))
    facets=x.reshape(len(x),4,1<<l,1024).sum(2)
    mask=ok.reshape(len(x),4,-1).any(-1)
    if l==1:
        fallback=x.reshape(-1,2,4,1024).sum(2).repeat_interleave(2,1)
        facets=torch.where(mask[:,:,None],facets,fallback)
        mask=torch.ones_like(mask)
    return center,F.normalize(facets,dim=-1),mask

def objective(net,sets,t,valid):
    n=sum(len(group)*len(group[0]) for group in sets)
    nf=(n-4*len(t))*4+valid.sum()*4
    total=0
    for l,group in enumerate(sets):
        c,f,m=targets(t,valid,l)
        # Independent pseudoqueries for each domain copy. All nodes in one
        # level share the contrastive denominator, including downward drafts.
        x=t.reshape(-1,4<<l,1024)
        mask=valid.reshape(x.shape[:2])
        pick=torch.rand(len(group),*mask.shape,device=x.device).masked_fill_(~mask,-1).argmax(-1)
        q=x[torch.arange(len(x),device=x.device),pick].flatten(0,1)
        pred=net(torch.cat(group),l)
        r=pred.view(len(group),len(x),5,1024)
        align=(1-(r[:,:,0]*c).sum(-1)).sum()/n+((1-(r[:,:,1:]*f).sum(-1))*m).sum()/nf
        logits=maxsim(q,pred,.7)/.05
        truth=torch.arange(len(pred),device=x.device)
        ce=(F.cross_entropy(logits,truth)+F.cross_entropy(logits.T,truth))*.5
        loss=align+.05*ce
        total=total+loss.detach()
        loss.backward()
        del logits,ce,pred,r,loss
    return total

@torch.no_grad()
def validate(roots,q,y,net):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        r=net(roots,3)
    hits=[]
    for x,target in zip(q.split(512),y.split(512)):
        score=maxsim(x,r)
        hits.append((score.topk(5).indices==target[:,None]).any(-1))
    return torch.cat(hits).float().mean().item()

@torch.no_grad()
def training_features(base,w,training):
    # Train-only fixed deterministic trajectories, kept in volatile host RAM.
    # No persistent feature arrays and no evaluation corpus in this function.
    n=len(training)
    cache=[[torch.empty(n,16>>l,4,1024) for _ in range(b)] for l,b in enumerate([4,4,3,2,1])]
    for i in range(0,n,96):
        ix=training[i:i+96]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            features=domains(base,w[ix.flatten(0,1)])
        for storage,sources in zip(cache,features):
            for dest,src in zip(storage,sources):
                dest[i:i+len(ix)].copy_(src.view(len(ix),-1,4,1024))
        if i%960==0:print(time.ctime(),'train trajectories',i,n)
    return cache

def save(name,ck):
    dest=RUN/'checkpoints'/name
    tmp=dest.with_suffix('.tmp')
    torch.save(ck,tmp)
    tmp.replace(dest)

def train(kind):
    assert kind=='router'
    torch.manual_seed(42)
    valid,layout=validation()
    ids=np.load(PRIOR/'train_dp.npz')['ids']
    order=np.load(OLD/'trees/train_dp_D8_semantic.npz')['order'].reshape(-1,16)
    assert (ids[:,0]>=0).all()
    query_ids=layout.reshape(-1)
    keep=query_ids>=0
    w=torch.from_numpy(np.load(OLD/'w_train.npy',mmap_mode='c'))
    teacher_train=teacher('train')
    teacher_valid=teacher('valid')
    device=select_gpu(kind)
    base,_=frozen(device)
    w=w.to(device)
    training=torch.from_numpy(ids[order]).long().to(device)
    target=F.pad(teacher_train,(0,0,0,1)).to(device)
    assert len(layout)==624
    with torch.autocast('cuda',dtype=torch.bfloat16),torch.no_grad():
        valroots=encode(base,(valid.z@basis()).to(device),layout,3).float()
    q=teacher_valid[query_ids[keep]].to(device)
    qs=F.normalize(valid.z[query_ids[keep]]).to(device)
    y=torch.as_tensor(np.arange(len(query_ids))[keep]//32,device=device)
    net=CrossSpaceMultiFacetRouter().to(device)
    ema=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,fused=True)
    random=validate(valroots,q,y,net)
    metrics=dict(split='MSC valid',query_count=len(y),roots=len(valroots),parameters=sum(x.numel() for x in net.parameters()),random=random,history=[],best=-1.)
    print(metrics)
    cache=training_features(base,w,training)
    del w,base
    torch.cuda.empty_cache()
    start=0
    resume=RUN/'checkpoints'/f'{kind}_resume.pt'
    if resume.exists():
        ck=torch.load(resume,map_location=device,weights_only=True)
        metrics,start=ck['metrics'],ck['step']
        net.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        torch.cuda.set_rng_state(ck['rng'].cpu())
        del ck
    then=time.time()
    for step in range(start+1,12001):
        lr=3e-4*(step/800 if step<=800 else .5+.5*math.cos(math.pi*(step-800)/11200))
        opt.param_groups[0]['lr']=lr
        choice=torch.randperm(len(training),device=device)[:128]
        ix=training[choice].flatten(0,1)
        selected=choice.cpu()
        t=target[ix]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            sets=[[v[selected].flatten(0,1).to(device) for v in level] for level in cache]
            loss=objective(net,sets,t,ix>=0)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        torch._foreach_lerp_(list(ema.parameters()),[p.detach() for p in net.parameters()],.001)
        if step in (1,5,20) or step%100==0:
            assert torch.isfinite(loss)
            print(time.ctime(),kind,step,loss.item(),lr,'peakGB',torch.cuda.max_memory_allocated()/1e9,'s/step',(time.time()-then)/(step-start))
        if step%2000==0:
            score=validate(valroots,q,y,ema)
            row=dict(step=step,pooled_recall5=score)
            metrics['history'].append(row)
            if score>metrics['best']:
                metrics.update(best=score,best_row=row)
                save('best_router_v2.pt',dict(ema=ema.state_dict(),step=step,score=score))
            print(row)
            write(kind+'.json',metrics)
            save(resume.name,dict(ema=ema.state_dict(),model=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),metrics=metrics,step=step))
    metrics['pass']=bool(metrics['best']>max(.75,metrics['random']) and len(metrics['history'])==6)
    write('router.json',metrics)
    assert metrics['pass'],metrics

if __name__=='__main__':train('router')
