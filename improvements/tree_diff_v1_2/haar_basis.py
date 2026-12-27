"""Train-only eigensystem and KL energy allocation. Orthogonal arithmetic stays outside AMP."""
import math,time
import torch
import numpy as np
from common import RUN,PRIOR,DATA,write,read
from semantic_tree import path
from torch.nn import functional as F
S=math.sqrt(.5)

def haar(kids):
    a,b=kids.reshape(-1,8,1024).chunk(2,dim=1)
    return torch.cat((a+b,a-b),dim=-1)*S

def fold(kids,index):
    return haar(kids).index_select(-1,index)

def unfold(parent,index):
    h=parent.new_zeros((*parent.shape[:-1],2048)).index_copy_(-1,index,parent)
    a,b=h.chunk(2,dim=-1)
    return torch.cat((a+b,a-b),dim=-2)*S

def linear_index():
    return torch.stack((torch.arange(512),torch.arange(512)+1024),dim=-1).flatten().repeat(8,1)

def compress(x,d,indices):
    for l in range(d):
        x=fold(x,indices[l])
    return x

def expand(root,d,indices):
    x=root
    for l in reversed(range(d)):
        x=unfold(x,indices[l]).reshape(-1,4,1024)
    return x.view(len(root),2**d,4,1024)

def tests(u,indices):
    eye=torch.eye(1024,dtype=torch.float64)
    assert torch.allclose(u.T@u,eye,atol=1e-5)
    x=torch.randn(2,256,4,1024,dtype=torch.float64)
    assert torch.allclose(x@u@u.T,x,atol=1e-10)
    err={}
    for kind,idx in [('kl',indices),('linear',linear_index())]:
        y=torch.randn(2,4,1024,dtype=torch.float64)
        errs=[]
        for l,index in enumerate(idx):
            assert index.unique().numel()==1024
            kids=unfold(y,index)
            assert torch.allclose(kids.norm(),y.norm(),atol=1e-10)
            rec=fold(kids,index)
            errs.append(float((rec-y).abs().max()))
            assert errs[-1]<1e-10
            d=l+1
            assert torch.allclose(compress(expand(y,d,idx),d,idx),y,atol=1e-10)
            if kind=='linear':
                z=x[:,:2**d]
                wh=expand(compress(z,d,idx),d,idx)
                ref=z.clone()
                ref[...,1024//2**d:]=0
                assert (wh-ref).abs().max()<1e-10
        err[kind]=errs
    return dict(orthogonality_max=float((u.T@u-eye).abs().max()),right_inverse_max=err,
                cascade_and_linear_pca=True)

def pca():
    torch.manual_seed(42)
    data=np.load(DATA/'train_emb.npy',mmap_mode='r')
    norm=np.load(PRIOR/'sonar_norm_stats.npz')
    assert data.shape==(454144,1024)
    mu=torch.tensor(norm['mu'],dtype=torch.float64)
    sigma=float(norm['sigma'])
    cov=torch.zeros(1024,1024,dtype=torch.float64)
    def blocks():
        for i in range(0,len(data),8192):
            yield (torch.tensor(data[i:i+8192],dtype=torch.float64)-mu)/sigma
    for block in blocks():
        cov.addmm_(block.T,block)
    eig,u=torch.linalg.eigh(cov/len(data))
    eig,u=eig.flip(0),u.flip(1).contiguous()
    assert torch.allclose(u.T@u,torch.eye(1024,dtype=torch.float64),atol=1e-5)
    variance={k:float(eig[:k].sum()/eig.sum()) for k in (512,256,128,64,32,16,8,4)}
    print('PCA',variance,flush=True)
    pad=torch.tensor(norm['pad'],dtype=torch.float64)@u
    w=torch.cat([z@u for z in blocks()]+[pad[None]])
    torch.save((u,eig,pad),RUN/'pca.pt')
    np.save(RUN/'w_train.npy',w.float().numpy())
    return u,eig,w

def compute():
    torch.manual_seed(42)
    if (RUN/'pca.pt').exists():
        u,eig,pad=torch.load(RUN/'pca.pt',map_location='cpu',weights_only=True)
        w=torch.from_numpy(np.load(RUN/'w_train.npy',mmap_mode='c'))
        assert w.shape==(454145,1024) and torch.equal(w[-1],pad.float())
    else:
        u,eig,w=pca()
    variance={k:float(eig[:k].sum()/eig.sum()) for k in (512,256,128,64,32,16,8,4)}
    for _ in range(1800):
        if path('train',8).exists():break
        time.sleep(1)
    order=np.load(path('train',8))['order']
    ids=np.load(PRIOR/'train_dp.npz')['ids'][order]
    # Blank the sentinel vector ONLY for estimating active-channel energies.
    x=w[torch.as_tensor(ids,dtype=torch.long)].double()
    x[torch.from_numpy(ids<0)]=0
    x=x.reshape(-1,4,1024)
    energies=[]
    indices=[]
    for l in range(8):
        h=haar(x)
        energy=h.square().mean((0,1))
        idx=energy.argsort(descending=True,stable=True)[:1024]
        x=h.index_select(-1,idx)
        indices.append(idx)
        energies.append(energy)
        print(l,'M channels',int((idx<1024).sum()),'retained',float(energy[idx].sum()/energy.sum()))
        del h
    indices=torch.stack(indices)
    active=indices
    # Predefined train-only sample of full 256-leaf trees. Include real pad values here.
    selected=ids[np.random.default_rng(42).choice(len(ids),64,replace=False)]
    mask=torch.from_numpy(selected>=0).reshape(-1,4)
    xx=w[torch.from_numpy(selected).long()].float().reshape(-1,4,1024)
    scores={}
    for name,idx in [('active',active),('fixed',linear_index())]:
        vals=[]
        for d in range(1,9):
            out=expand(compress(xx,d,idx),d,idx).reshape_as(xx)
            vals.append(float(F.cosine_similarity(out,xx,dim=-1)[mask].mean()))
        scores[name]=vals
    fallback=any(a<b for a,b in zip(scores['active'],scores['fixed']))
    indices=linear_index() if fallback else active
    decision=dict(selected='fixed' if fallback else 'active',train_cos=scores,train_windows=len(selected),
                  active_m_channels=(active<1024).sum(1).tolist(),blank_pad_for_energy=True)
    print('train-only choice',decision)
    results=tests(u,indices)
    tests(u,active)
    torch.save(dict(indices=indices,active_indices=active,energies=torch.stack(energies)),RUN/'kl.pt')
    write('basis.json',dict(train=454144,variance=variance,m_channels=(indices<1024).sum(1).tolist(),**results,**decision))
    print('PASS',results)

if __name__=='__main__': compute()
