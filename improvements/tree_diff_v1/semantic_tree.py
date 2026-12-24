"""Bottom-up pairing. No tree index is needed by the decoder."""
import networkx as nx
import numpy as np


def pair(job):
    w,mode,seed=job
    n=len(w)
    assert n>=2 and n%2==0
    if mode=='chrono':
        return np.arange(n).reshape(-1,2)
    if mode=='random':
        return np.random.default_rng(seed).permutation(n).reshape(-1,2)
    if mode=='greedy':
        assert n>=128
        i,j=np.triu_indices(n,1)
        used=np.zeros(n,dtype=bool)
        chosen=[]
        for k in np.argsort(-w[i,j],kind='stable'):
            a,b=i[k],j[k]
            if not (used[a] or used[b]):
                chosen.append((a,b))
                used[a]=used[b]=True
                if len(chosen)==n//2:
                    break
        return np.asarray(chosen)
    assert mode=='semantic'
    graph=nx.Graph()
    graph.add_weighted_edges_from((i,j,float(w[i,j])) for i in range(n) for j in range(i))
    chosen=nx.max_weight_matching(graph,maxcardinality=True)
    assert len(chosen)*2==n
    return np.asarray(sorted(chosen))


def directed(weights,times,mode,seed,pool=None):
    jobs=[(w,mode,seed+i) for i,w in enumerate(weights)]
    pairs=np.stack(list(map(pair,jobs) if pool is None else pool.map(pair,jobs,chunksize=1)))
    b=np.arange(len(times))[:,None,None]
    chosen=times[b,pairs]
    pairs=np.take_along_axis(pairs,chosen.argsort(-1),axis=2)
    times=times[b,pairs]
    assert (times[:,:,0]<times[:,:,1]).all()
    order=times[:,:,0].argsort(1)
    p=np.take_along_axis(pairs,order[...,None],axis=1)
    assert (np.sort(p.reshape(len(p),-1))==np.arange(weights.shape[1])).all()
    return p.reshape(len(p),-1),np.sort(times[:,:,0],axis=1)


def topics(x,pad,level,valid=None):
    import torch
    from torch.nn.functional import normalize,cosine_similarity
    if level==0:
        assert valid is not None
        return normalize((normalize(x,dim=-1)*valid[...,None]).sum(-2),dim=-1)
    active=cosine_similarity(x,pad,dim=-1)<.8
    active=active | ~active.any(-1,keepdim=True)
    return normalize((x*active[...,None]).sum(-2),dim=-1)


def weights(x,pad,level,valid=None):
    u=topics(x.float(),pad,level,valid)
    import torch
    with torch.autocast(x.device.type,enabled=False):
        return (2+u.float()@u.float().transpose(-1,-2)).cpu().numpy()


def merge(model,x,lev):
    import torch
    outputs=[]
    for batch in x.reshape(-1,8,1024).split(512):
        level=torch.full((len(batch),),lev,device=batch.device,dtype=torch.long)
        outputs.append(model(batch,level))
    return torch.cat(outputs).view(len(x),-1,4,1024)


def roots(model,x,pad,valid,mode,pool,seed):
    import torch
    b,n=x.shape[:2]
    tau=np.broadcast_to(np.arange(n),(b,n))
    for l in range(n.bit_length()-1):
        w=weights(x,pad,l,valid) if mode=='semantic' else np.empty((b,x.size(1),0))
        idx,tau=directed(w,tau,mode,seed+l*10000,pool if mode=='semantic' else None)
        x=x[torch.arange(b)[:,None],torch.from_numpy(idx)]
        x=merge(model,x,l)
    assert x.shape==(b,1,4,1024)
    return x[:,0].clone()
