"""Independent CPU energy check using an explicit pair axis and Haar matrix."""
import numpy as np
import torch
from common import RUN,PRIOR,write
from semantic_tree import path
from train_stage1 import validation_set
from benchmark import kl
from haar_basis import linear_index
from torch.nn import functional as F

def reference(x,indices):
    haar=torch.tensor([[1,1],[1,-1]],dtype=x.dtype)/np.sqrt(2.)
    raw=x.clone()
    for idx in indices:
        pair=x.reshape(-1,2,4,1024)
        h=torch.einsum('ij,bjsv->bsiv',haar,pair).flatten(2)
        x=h.index_select(2,idx)
    for idx in reversed(indices):
        z=x.new_zeros(len(x),4,2048)
        z[:,:,idx]=x
        x=torch.einsum('ij,bsiv->bjsv',haar,z.reshape(-1,4,2,1024)).reshape(-1,4,1024)
    return x.reshape_as(raw)

if __name__=='__main__':
    w=np.load(RUN/'w_train.npy',mmap_mode='r')
    order=np.load(path('train',8))['order']
    ids=np.load(PRIOR/'train_dp.npz')['ids'][order]
    energies=np.zeros((8,2048))
    idx=torch.load(RUN/'kl.pt',weights_only=True)['active_indices']
    for sub in np.array_split(ids,50):
        x=w[sub].astype('d')
        x[sub<0]=0
        for l in range(8):
            a,b=np.moveaxis(x.reshape(-1,2,4,1024),1,0)
            h=np.concatenate((a+b,a-b),axis=-1)/np.sqrt(2.)
            energies[l]+=(h**2).sum((0,1))
            x=h[...,idx[l].numpy()]
    assert (np.argsort(-energies,axis=1)[:,:1024]==idx.numpy()).all()
    diag={}
    for d,(x,m) in validation_set('cpu').items():
        diag[d]={}
        for mode,index in [('linear',linear_index()),('active',idx),('kl',kl('cpu'))]:
            y=reference(x,index[:d])
            a=F.cosine_similarity(y,x,dim=-1)
            diag[d][mode]=dict(active=float(a[m].mean()),pad=float(a[~m].mean()),all=float(a.mean()))
    write('basis_crosscheck.json',dict(all_8192_indices_exact=True,valid=diag))
    print(diag)
