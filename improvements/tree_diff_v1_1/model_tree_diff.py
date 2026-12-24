"""Pinned cold bridge with residual x0 prediction and optional DPS."""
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
        self.low_memory=False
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
        h=h+self.level(level)[:,None].to(z.dtype)
        for layer in self.layers:
            h=checkpoint(layer,h,use_reentrant=False) if self.low_memory and torch.is_grad_enabled() else layer(h)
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
        return g.repeat(1,2,1).float()+self.out(F.layer_norm(h[:,:8],(D,))*(1+s)+b).float()

    @torch.no_grad()
    def split(self,g,level,steps,compressor=None,eta=0.,rule='bansal'):
        prior=g.repeat(1,2,1).float()
        if not self.diff:
            assert not eta
            return self(prior,None,g,level)
        assert steps>=1 and rule in ('bansal','replace')
        x=prior
        for k in range(steps,0,-1):
            t=x.new_full((len(g),),k/steps)
            pred=self(x,t,g,level)
            if eta:
                with torch.enable_grad(),torch.autocast(g.device.type,enabled=False):
                    clean=pred.detach().requires_grad_(True)
                    energy=(compressor(clean,level)-g.detach()).square().sum()
                    grad,=torch.autograd.grad(energy,clean)
                pred=pred-eta*grad/(grad.square().mean((1,2),keepdim=True).sqrt()+1e-6)
            if steps==1:
                return pred
            if rule=='bansal':
                x=x+(pred-prior)/steps
            else:
                s=(k-1)/steps
                x=(1-s)*pred+s*prior
        return x

    @torch.no_grad()
    def expand(self,root,depth,steps=20,*,compressor=None,eta=0.,rule='bansal'):
        assert root.shape[1:]==(4,V) and 1<=depth<=8
        x=root
        for lev in reversed(range(depth)):
            pieces=[]
            for g in x.split(256 if eta else 512):
                level=torch.full((len(g),),lev,device=g.device,dtype=torch.long)
                pieces.append(self.split(g,level,steps,compressor,eta,rule))
            x=torch.cat(pieces).reshape(-1,4,V)
        return x.view(len(root),2**depth,4,V)


def bridge(x,prior,t):
    s=t[:,None,None]
    return (1-s)*x+s*prior+.15*(s*(1-s)).sqrt()*torch.randn_like(x)


class Tree(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.compress=Compressor()
        self.decode=Splitter(6 if kind=='diff_6L' else 12,kind!='det_12L')
        self.refine=False

    def loss(self,x,g,cond,level,active):
        prior=cond.repeat(1,2,1)
        iso=(g.square().mean(-1).sqrt()-1).square().mean()+.1*(
            1-F.cosine_similarity(g.mean(1),x.mean(1),dim=-1)).mean()

        def objective(pred):
            geom=((.3+.7*active.float())*(1-F.cosine_similarity(pred,x,dim=-1))).mean()
            cycle=F.mse_loss(self.compress(pred,level),g)
            return F.mse_loss(pred,x)+.5*geom+.2*cycle+.1*iso

        if not self.decode.diff:
            return objective(self.decode(prior,None,cond,level))
        if self.refine:
            first=self.decode(prior,x.new_ones(len(x)),cond,level)
            t=x.new_empty(len(x)).uniform_(.10,.75)
            s=t[:,None,None]
            mid=(1-s)*first.detach()+s*prior
            second=self.decode(mid,t,cond,level)
            return .5*(objective(first)+objective(second))
        t=torch.rand(len(x),device=x.device)
        t=torch.where(torch.rand_like(t)<.25,1.,t)
        return objective(self.decode(bridge(x,prior,t),t,cond,level))
