import torch
from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.RMSNorm(1024,eps=1e-6)
        self.norm2=nn.RMSNorm(1024,eps=1e-6)
        self.qkv=nn.Linear(1024,3072,bias=False)
        self.out=nn.Linear(1024,1024,bias=False)
        self.ff=nn.Linear(1024,5632,bias=False)
        self.back=nn.Linear(2816,1024,bias=False)
    def forward(self,x):
        q,k,v=self.qkv(self.norm1(x)).view(len(x),9,3,8,128).permute(2,0,3,1,4).unbind()
        x=x+self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(x))
        a,b=self.ff(self.norm2(x)).chunk(2,-1)
        return x+self.back(F.silu(a)*b)

class CrossSpaceMultiFacetRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(1024,1024)
        self.pos=nn.Parameter(.02*torch.randn(1,4,1024))
        self.queries=nn.Parameter(.02*torch.randn(1,5,1024))
        self.level=nn.Parameter(.02*torch.randn(5,1,1024))
        self.layers=nn.Sequential(*[Layer() for _ in range(3)])
        self.head=nn.Sequential(nn.RMSNorm(1024,eps=1e-6),nn.Linear(1024,1024))
    def forward(self,w,l):
        z=self.project(w)
        x=torch.cat((z+self.pos.to(z.dtype),self.queries.to(z.dtype).expand(len(z),-1,-1)),1)
        h=self.layers(x+self.level[l].to(z.dtype))
        return F.normalize(self.head(h[:,4:]).float(),dim=-1)

def maxsim(q,r,lam=.7):
    dots=(q@r.flatten(0,1).T).reshape(len(q),len(r),5).float()
    return (1-lam)*dots[:,:,0]+lam*dots[:,:,1:].max(-1).values
