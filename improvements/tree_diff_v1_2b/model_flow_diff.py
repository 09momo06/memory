"""16-token latent refinement. Frozen tree paths come exclusively from a root."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from model_haar_tree import Block,D,V

def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer

class Refiner(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ('flow12','flow6','det12')
        self.flow=kind!='det12'
        self.proj=nn.Linear(V,D)
        self.pos=nn.Parameter(torch.randn(1,16,D)*.02)
        self.depth=nn.Embedding(9,D)
        nn.init.normal_(self.depth.weight,std=.02)
        self.condition=nn.Sequential(nn.Linear(D,D),nn.SiLU(),nn.Linear(D,D))
        self.register_buffer('freq',1000*torch.exp(-math.log(10000)*torch.arange(D//2)/(D//2)))
        self.layers=nn.ModuleList(Block(True) for _ in range(6 if kind=='flow6' else 12))
        self.final=zero(nn.Linear(D,2*D))
        self.out=zero(nn.Linear(D,V))
        self.low_memory=False

    def forward(self,x,s,paths,d):
        draft,parent,root=paths
        h=self.proj(torch.cat((x,draft,parent,root),1))
        h=h+self.pos.to(h.dtype)
        dep=self.depth(torch.full((len(x),),d,device=x.device,dtype=torch.long))
        if self.flow:
            a=s[:,None]*self.freq
            c=torch.cat((a.cos(),a.sin()),-1)
        else:
            # The same number of active weights, with depth alone as condition.
            assert s is None
            c=dep
        c=F.silu(dep+self.condition(c))
        for layer in self.layers:
            h=checkpoint(layer,h,c,use_reentrant=False,preserve_rng_state=False) if self.low_memory and self.training else layer(h,c)
        b,g=self.final(c)[:,None].chunk(2,-1)
        val=self.out(F.layer_norm(h[:,:4],(D,))*(1+g)+b).float()
        return draft+val

    def loss(self,paths,d,truth,sigma):
        draft=paths[0]
        if self.flow:
            source=draft+sigma*torch.randn_like(draft)
            s=.96*torch.rand(len(source),device=source.device)
            s=torch.where(torch.rand_like(s)<.20,0.,s)
            x=torch.lerp(source,truth,s[:,None,None])
            y=self(x,s,paths,d)
        else:
            y=self(draft,None,paths,d)
        return F.mse_loss(y,truth)+.5*(1-F.cosine_similarity(y,truth,dim=-1)).mean()

def root_gradient(base,clean,root,d):
    # Each tree has one error and its own RMS normalizer. No topology data.
    with torch.enable_grad(),torch.autocast(clean.device.type,enabled=False):
        x=clean.detach().float().reshape(len(root),2**d,4,V).requires_grad_(True)
        error=(base.compress(x,d)-root.detach()).square().sum()
        grad,=torch.autograd.grad(error,x)
    norm=grad.square().mean((1,2,3),keepdim=True).sqrt()
    return (grad/(norm+1e-6)).reshape_as(clean)

class BlindDecoder:
    def __init__(self,base,refiner=None,scales=None,tau=0.,eta=0.,steps=20):
        self.base=base
        self.refiner=refiner
        self.scales=scales
        self.tau=tau
        self.eta=eta
        self.steps=steps

    @torch.no_grad()
    def expand(self,root,d):
        assert root.shape[1:]==(4,V) and 1<=d<=8
        rng=torch.Generator(device=root.device).manual_seed(42)
        out=[]
        for r in root.split(max(1,256//2**d)):
            with torch.autocast(r.device.type,dtype=torch.bfloat16,enabled=r.is_cuda):
                paths=self.base.draft(r,d)
                x=paths[0]
                if self.refiner is not None:
                    if not self.refiner.flow:
                        x=self.refiner(x,None,paths,d)
                    else:
                        x=x+self.tau*self.scales[str(d)]*torch.randn(x.shape,generator=rng,device=x.device)
                        assert self.steps>=1
                        h=1./self.steps
                        for i in range(self.steps):
                            s=i/self.steps
                            w1=self.refiner(x,x.new_full((len(x),),s),paths,d)
                            if i==self.steps-1:
                                # Includes the direct single-step case.
                                x=clean=w1
                            else:
                                end=(i+1)/self.steps
                                v1=(w1-x)/(1.-s)
                                mid=x+h*v1
                                clean=self.refiner(mid,x.new_full((len(x),),end),paths,d)
                                v2=(clean-mid)/max(1.-end,.05)
                                x=x+.5*h*(v1+v2)
                            if self.eta>0:
                                x=x-(self.eta/self.steps)*root_gradient(self.base,clean,r,d)
                out.append(x.view(len(r),2**d,4,V))
        return torch.cat(out)
