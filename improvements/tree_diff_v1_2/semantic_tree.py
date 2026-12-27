"""Static exact matching on CPU. Cache only the encoder's leaf traversal."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import networkx as nx
import time
from common import PRIOR,RUN,read,write,load,COUNTS

def unit(x):
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))

def match(job):
    u,mode,seed=job
    order=np.arange(len(u))[:,None]
    rng=np.random.default_rng(seed)
    while len(u)>1:
        n=len(u)
        if mode=='semantic':
            # Integer weights preserve every bit of float32 dot products shifted by 2.
            w=((2.+(u@u.T).astype('d'))*2**52).astype(np.int64).tolist()
            graph=nx.Graph()
            graph.add_weighted_edges_from((i,j,w[i][j]) for i in range(n) for j in range(i))
            edges=nx.max_weight_matching(graph,maxcardinality=True)
            pairs=np.array(sorted((min(a,b),max(a,b)) for a,b in edges))
        elif mode=='random':
            pairs=np.sort(rng.permutation(n).reshape(-1,2),axis=1)
            pairs=pairs[pairs[:,0].argsort()]
        else:
            assert mode=='chrono'
            pairs=np.arange(n).reshape(-1,2)
        i,j=pairs.T
        assert len(i)==n//2 and (order[i,0]<order[j,0]).all()
        order=np.concatenate((order[i],order[j]),1)
        assert (order.min(1)==order[:,0]).all() and (np.diff(order[:,0])>0).all()
        u=unit(u[i]+u[j])
    return order[0]

def path(split,d,method='dp',mode='semantic'):
    return RUN/'trees'/f'{split}_{method}_D{d}_{mode}.npz'

def plan(split,d,method='dp'):
    return read(PRIOR/'samples'/f"{split}_D{d}_{'main' if method=='dp' else 'fixed'}.json")

def windows(split,d,method):
    width=2**d
    if split=='train':
        n=int(np.load(PRIOR/'train_dp.npz')['offset'][-1])
        starts=list(range(0,n-width+1,width))
        if n%width: starts.append(n-width)
    else:
        starts=plan(split,d,method)['window_starts']
    return np.asarray(starts)[:,None]+np.arange(width)

def build(pool,split,method):
    data=np.load(PRIOR/f'{split}_{method}.npz')
    ids=data['ids']
    emb,_,_=load(split)
    mu=np.load(PRIOR/'sonar_norm_stats.npz')['mu']
    x=unit(emb-mu)
    topics=unit(sum(x[a]*(a>=0)[:,None] for a in ids.T))
    if split=='train': np.save(RUN/'train_topics.npy',topics)
    info={}
    for d in ([8] if split=='train' else range(8,0,-1) if method=='dp' else [4,3,2]):
        win=windows(split,d,method)
        if split=='test':
            conv=np.searchsorted(data['offset'],win,side='right')
            assert (conv==conv[:,:1]).all()
        if split!='train':
            target=plan(split,d,method)
            assert (np.sum(ids[win]>=0,axis=(1,2))==target['sentences_per_root']).all()
            assert np.isin(target['ids'],win).all()
        modes=['semantic'] if split=='train' or method=='fixed' else ['semantic','chrono','random']
        for mode in modes:
            p=path(split,d,method,mode)
            if not p.exists():
                order=np.stack(list(pool.map(match,((topics[row],mode,42+i) for i,row in enumerate(win)),chunksize=1)))
                np.savez(p,order=np.take_along_axis(win,order,axis=1))
            result=np.load(p)['order']
            assert np.array_equal(np.sort(result,axis=1),win)
            info[p.stem]=list(result.shape)
            print(time.ctime(),p.stem,result.shape,flush=True)
    return info

if __name__=='__main__':
    import hashlib
    stats=read(PRIOR/'chunk_stats.json')
    assert read(PRIOR/'step0_sonar_check.json')['aligned']
    for s,n in zip(COUNTS,(148670,4228,4294)):
        z=stats[s]
        assert z['dp']['n']==n and .012<=z['removed_rate']<=.09
        assert z['dp']['singleton']<.25 and .625<=z['dp']['utilization']<=.925
        assert z['dp']['contrast']>max(0,z['fixed']['contrast'])
    files=['sonar_norm_stats.npz','empty.npy','step0_sonar_check.json','chunk_stats.json']+[s+'_'+m+'.npz' for s in COUNTS for m in ('dp','fixed')]
    write('assets.json',{f:hashlib.sha256((PRIOR/f).read_bytes()).hexdigest() for f in files})
    info={}
    with ProcessPoolExecutor(20) as pool:
        for split in ('train','valid','test'):
            for method in (['dp'] if split=='train' else ['dp','fixed']):
                info.update(build(pool,split,method))
    write('static.json',info)
