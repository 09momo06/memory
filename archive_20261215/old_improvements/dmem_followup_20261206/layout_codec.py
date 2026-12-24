import struct
import numpy as np
import torch

def dump(indices):
    assert len(indices)==4 and sum(map(len,indices))==1024
    for ids in indices:assert len(ids)==len(set(ids)) and all(0<=i<1024 for i in ids)
    b=struct.pack('<4sBB4H',b'DMLY',1,4,*map(len,indices))+b''.join(np.asarray(ids,dtype='<u2').tobytes() for ids in indices);return b+bytes((-len(b))%8)
def load(blob):
    magic,v,n,*lengths=struct.unpack_from('<4sBB4H',blob);assert magic==b'DMLY' and v==1 and n==4;offset=14;out=[]
    for width in lengths:out.append(np.frombuffer(blob,dtype='<u2',count=width,offset=offset).astype(int).tolist());offset+=width*2
    assert sum(lengths)==1024 and not any(blob[offset:]) and len(blob)-offset<8;return out
def pack(u,indices):
    u=np.asarray(u);assert u.shape[-3:]==(4,16,1024)
    return np.concatenate([np.take(u[...,k,:,:],ids,axis=-1) for k,ids in enumerate(indices)],axis=-1).astype('<f2').tobytes()
def unpack(blob,n,indices):
    assert len(blob)==n*32768;x=np.frombuffer(blob,dtype='<f2').reshape(n,16,1024);out=np.zeros((n,4,16,1024),np.float32);start=0
    for k,ids in enumerate(indices):out[:,k][:,:,ids]=x[:,:,start:start+len(ids)];start+=len(ids)
    return out.reshape(n,64,1024)
def mask(indices,device='cpu'):
    m=torch.zeros((1,4,16,1024),device=device,dtype=torch.bool)
    for k,ids in enumerate(indices):m[:,k,:,ids]=True
    return m.reshape(1,64,1024)
