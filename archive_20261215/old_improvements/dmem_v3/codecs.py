"""Raw FP16 roots; fixed layout is shared deployment configuration, zero per-root metadata."""
import numpy as np
import torch
CHAIN=(128,128,256,512)
BALANCED=(256,)*4

def mask(widths=CHAIN, device='cpu',dim=1024,sentences=16):
    return torch.cat([torch.arange(dim,device=device)[None,:].expand(sentences,-1)<w for w in widths])[None]

def pack(u,widths=CHAIN):
    u=np.asarray(u)
    if u.shape[-3:]!=(4,16,1024): raise ValueError('Expected [...,4,16,1024]')
    return np.concatenate([u[...,k,:,:w] for k,w in enumerate(widths)],-1).astype('<f2').tobytes()

def unpack(blob,n,widths=CHAIN):
    if len(blob)!=n*16*sum(widths)*2: raise ValueError('Invalid root byte length')
    root=np.frombuffer(blob,dtype='<f2').reshape(n,16,sum(widths))
    u=np.zeros((n,4,16,1024),np.float32); start=0
    for k,w in enumerate(widths): u[:,k,:,:w]=root[...,start:start+w]; start+=w
    return u.reshape(n,64,1024)

def roundtrip(u,widths=CHAIN):
    a=u.detach().cpu().numpy() if torch.is_tensor(u) else np.asarray(u)
    return torch.from_numpy(unpack(pack(a,widths),len(a),widths))

def fp16_ste(x): return x+(x.half().float()-x).detach()
