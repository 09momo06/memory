"""Continuous slot-space compression and conditional ODE expansion."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F

D=1536
H=12
F_DIM=4096
V=1024


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Block(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.out=nn.Linear(D,D,bias=False)
        self.up=nn.Linear(D,2*F_DIM,bias=False)
        self.down=nn.Linear(F_DIM,D,bias=False)
        if conditional:
            self.norm1=nn.LayerNorm(D,elementwise_affine=False,eps=1e-6)
            self.norm2=nn.LayerNorm(D,elementwise_affine=False,eps=1e-6)
            self.ada=zero(nn.Linear(D,6*D))
        else:
            self.norm1=nn.RMSNorm(D,eps=1e-6)
            self.norm2=nn.RMSNorm(D,eps=1e-6)
            self.ada=None

    def forward(self,h,c=None):
        x=self.norm1(h)
        if self.ada is not None:
            b1,s1,g1,b2,s2,g2=self.ada(c)[:,None].chunk(6,-1)
            x=x*(1+s1)+b1
        q,k,v=self.qkv(x).view(*h.shape[:2],3,H,D//H).permute(2,0,3,1,4).unbind()
        a=self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(h))
        h=h+(a if self.ada is None else g1*a)
        x=self.norm2(h)
        if self.ada is not None:
            x=x*(1+s2)+b2
        a,b=self.up(x).chunk(2,-1)
        y=self.down(F.silu(a)*b)
        return h+(y if self.ada is None else g2*y)


class Compressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(V,D)
        self.level=nn.Embedding(8,D)
        nn.init.normal_(self.level.weight,std=.02)
        self.position=nn.Parameter(torch.randn(1,8,D)*.02)
        self.query=nn.Parameter(torch.randn(1,4,D)*.02)
        self.layers=nn.Sequential(*[Block(False) for _ in range(4)])
        self.out=nn.Sequential(nn.RMSNorm(D,eps=1e-6),nn.Linear(D,V))
        self.gate=nn.Parameter(torch.full((1,4,V),.1))

    def forward(self,x,level):
        z=self.input(x)
        h=torch.cat((z+self.position.to(z.dtype),self.query.to(z.dtype).expand(len(x),-1,-1)),1)
        h=self.layers(h+self.level(level)[:,None].to(z.dtype))
        g=(x[:,:4].float()+x[:,4:].float())*.5+self.gate*self.out(h[:,8:]).float()
        return F.layer_norm(g,(V,),eps=1e-6)


class Splitter(nn.Module):
    def __init__(self,layers=12,diff=True):
        super().__init__()
        self.diff=diff
        self.low_memory=False
        self.child=nn.Linear(V,D)
        self.parent=nn.Linear(V,D)
        self.pos=nn.Parameter(torch.randn(1,12,D)*.02)
        self.level=nn.Embedding(8,D)
        nn.init.normal_(self.level.weight,std=.02)
        if diff:
            self.register_buffer('frequencies',1000*torch.exp(-math.log(10000)*torch.arange(D//2)/(D//2)))
            self.time=nn.Sequential(nn.Linear(D,D),nn.SiLU(),nn.Linear(D,D))
        self.layers=nn.ModuleList(Block(True) for _ in range(layers))
        self.final=zero(nn.Linear(D,2*D))
        self.out=zero(nn.Linear(D,V))

    def forward(self,x,t,g,level):
        c=self.level(level)
        if self.diff:
            a=t[:,None]*self.frequencies
            c=c+self.time(torch.cat([a.cos(),a.sin()],-1))
        c=F.silu(c)
        h=torch.cat([self.child(x),self.parent(g)],1)
        h=h+self.pos.to(h.dtype)
        for layer in self.layers:
            h=(checkpoint(layer,h,c,use_reentrant=False) if self.low_memory and torch.is_grad_enabled() else layer(h,c))
        b,s=self.final(c)[:,None].chunk(2,-1)
        return self.out(F.layer_norm(h[:,:8],(D,))*(1+s)+b).float()

    @torch.no_grad()
    def split(self,g,level,steps,rng=None,sigma=1.):
        x=g.repeat(1,2,1).float()
        if not self.diff:
            return self(x,None,g,level)
        x=x+sigma*torch.randn(x.shape,device=x.device,generator=rng)
        for i in range(steps):
            t=x.new_full((len(g),),1-i/steps)
            x=x-self(x,t,g,level)/steps
        return x

    @torch.no_grad()
    def expand(self,root,depth,steps=20,seed=42,sigma=1.):
        rng=torch.Generator(device=root.device).manual_seed(seed)
        x=root
        for lev in reversed(range(depth)):
            pieces=[]
            for g in x.split(512):
                level=torch.full((len(g),),lev,device=g.device,dtype=torch.long)
                pieces.append(self.split(g,level,steps,rng,sigma))
            x=torch.cat(pieces).reshape(-1,4,V)
        return x.view(len(root),2**depth,4,V)


class Tree(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.compress=Compressor()
        self.decode=Splitter(6 if kind=='diff_6L' else 12,kind!='det_12L')

    def loss(self,x,g,cond,level,active):
        prior=cond.repeat(1,2,1)
        if self.decode.diff:
            t=torch.rand(len(x),device=x.device)
            target=prior+torch.randn_like(prior)-x
            noisy=x+t[:,None,None]*target
            v=self.decode(noisy,t,cond,level)
            recon=noisy-t[:,None,None]*v
            fit=F.mse_loss(v,target)
        else:
            recon=self.decode(prior,None,cond,level)
            fit=F.mse_loss(recon,x)
        geom=((.3+.7*active.float())*(1-F.cosine_similarity(recon,x,dim=-1))).mean()
        iso=(g.square().mean(-1).sqrt()-1).square().mean()+.1*(
            1-F.cosine_similarity(g.mean(1),x.mean(1),dim=-1)).mean()
        return fit+.5*geom+.1*iso
