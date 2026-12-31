"""Only the evaluator sees the matching. The database is an array of bfloat16 roots."""
import numpy as np
import networkx as nx
import torch
from torch.nn import functional as F
from wavelet_ortho import basis
from corpus import Corpus

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def topics(z,ids):
    return unit((unit(z)[ids]*(ids>=0)[...,None]).sum(1))

def arrange(u,c,d,mode):
    n=len(u)
    size=(-(-n//(1<<d)))<<d
    u=np.pad(u,((0,size-n),(0,0)))
    order=np.arange(size)[:,None]
    for level in range(d):
        real=order[:,0]<n
        count=len(order)
        if mode=='semantic':
            graph=nx.Graph()
            w=(2.+np.clip(u@u.T,-1,1).astype('d'))
            w[~real[:,None]&~real[None,:]]=4.
            w[real[:,None]^real[None,:]]=.05
            w=(w*2**50).astype('int64').tolist()
            graph.add_weighted_edges_from((i,j,w[i][j]) for i in range(count) for j in range(i))
            pairs=np.asarray(list(nx.max_weight_matching(graph,maxcardinality=True)),dtype='int64').reshape(-1,2)
        elif mode=='random':
            rng=np.random.default_rng(42+c*10+level)
            pairs=np.r_[rng.permutation(np.flatnonzero(real)),np.flatnonzero(~real)].reshape(-1,2)
        else:
            assert mode=='chrono'
            pairs=np.arange(count).reshape(-1,2)
        pairs.sort(axis=1)
        a,b=pairs[pairs[:,0].argsort()].T
        assert len(a)*2==count and (real[a]^real[b]).sum()==real.sum()%2
        order=np.c_[order[a],order[b]]
        assert np.all(order[:,0]==order.min(1)) and np.all(np.diff(order[:,0])>0)
        u=unit(u[a]+u[b])
    assert np.array_equal(np.sort(order.ravel()),np.arange(size))
    return np.where(order<n,order,-1)

def pack(ids,order):
    return np.where((order>=0)[...,None],ids[order],-1)

@torch.no_grad()
def encode(base,w,layout,d):
    blocks=w[torch.as_tensor(layout,dtype=torch.long,device=w.device)]
    return base.compress_tree(blocks,d).bfloat16().contiguous()

def validation(d=3):
    valid=Corpus('valid')
    u=topics(valid.z.numpy(),valid.ids)
    layout=np.concatenate([pack(valid.ids[a:b],arrange(u[a:b],i,d,'semantic'))
                           for i,(a,b) in enumerate(zip(valid.offset,valid.offset[1:])) if a<b])
    return valid,layout
