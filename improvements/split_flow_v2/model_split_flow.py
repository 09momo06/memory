"""A single shared velocity field. No separate analysis or synthesis network."""
import torch,math
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from wavelet_ortho import Wavelet
D=1280
H=16
FF=3584

def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer

class AdaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D,eps=1.e-6,elementwise_affine=False)
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.proj=nn.Linear(D,D,bias=False)
        self.ff=nn.Linear(D,2*FF,bias=False)
        self.out=nn.Linear(FF,D,bias=False)
        self.mod=zero(nn.Linear(D,6*D))
        self.dropout=nn.Dropout(.05)

    def forward(self,x,c):
        a,b,g,h,k,r=self.mod(c)[:,None].chunk(6,-1)
        z=self.norm(x)*(1+b)+a
        q,k1,v=self.qkv(z).reshape(len(x),8,3,H,D//H).permute(2,0,3,1,4).unbind()
        y=F.scaled_dot_product_attention(q,k1,v).transpose(1,2).reshape_as(z)
        x=x+g*self.dropout(self.proj(y))
        p,t=self.ff(self.norm(x)*(1+k)+h).chunk(2,-1)
        return x+r*self.dropout(self.out(F.silu(p)*t))

class SplitFlowNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Number of RK2 stages per direction whose activations we keep.
        # Plain runtime policy, never a parameter or part of the model state.
        self.retain_steps=(0,0,0,0)
        self.wave=Wavelet()
        self.input=nn.Linear(1024,D)
        self.pos=nn.Parameter(.02*torch.randn(1,8,D))
        self.level=nn.Parameter(.02*torch.randn(8,D))
        self.register_buffer('freq',1000*torch.exp(-math.log(10000)*torch.arange(D//2)/(D//2)))
        self.cond=nn.Sequential(nn.Linear(D,D),nn.SiLU(),nn.Linear(D,D))
        self.blocks=nn.ModuleList(AdaBlock() for _ in range(12))
        self.final=zero(nn.Linear(D,2*D))
        self.output=zero(nn.Linear(D,1024))
        self.slot_gate=nn.Sequential(nn.Linear(1024,256),nn.SiLU(),nn.Linear(256,1))

    def forward(self,x,t,l):
        h=self.input(x)
        h=h+self.pos.to(h.dtype)
        # All nodes in a fused RK stage have the same time and level.
        a=self.freq[None,:]*t
        c=self.cond(torch.cat((a.cos(),a.sin()),-1)+self.level[l])
        for block in self.blocks:h=block(h,c)
        shift,scale=self.final(c)[:,None].chunk(2,-1)
        return self.output(F.layer_norm(h,(D,),eps=1.e-6)*(1+scale)+shift).float()

    def midpoint(self,x,t,mid,l,h):
        z=x+.5*h*self(x,t,l)
        return x+h*self(z,mid,l)

    def integrate(self,x,l,K,reverse=False,memory=False):
        assert K>=1
        h=(-1. if reverse else 1.)/K
        for k in (reversed(range(K)) if reverse else range(K)):
            args=(x,(k+int(reverse))/K,(k+.5)/K,l,h)
            keep=self.training and l<len(self.retain_steps) and k<self.retain_steps[l]
            if (memory or (self.training and not keep)) and torch.is_grad_enabled():
                x=checkpoint(self.midpoint,*args,use_reentrant=False,preserve_rng_state=self.training)
            else:
                x=self.midpoint(*args)
        return x

    def compress_pair(self,a,b,l,K=4,memory=False):
        x=self.integrate(self.wave(a,b,l),l,K,memory=memory)
        return x[:,:4].contiguous(),x[:,4:]

    def restore_pair(self,g,l,tau=0.,noise_scale=1.,K=4,rng=None):
        if isinstance(tau,(float,int)) and tau==0:
            z=torch.zeros_like(g)
        else:
            z=(tau*noise_scale)*torch.randn(g.shape,device=g.device,dtype=g.dtype,generator=rng)
        x=self.integrate(torch.cat((g,z),1),l,K,True)
        return self.wave.inverse(x,l)

    def up(self,x,l,K=4,memory=False):
        a,b=x.reshape(-1,2,4,1024).unbind(1)
        return self.compress_pair(a,b,l,K,memory)[0]

    def down(self,g,l,tau=0.,noise_scale=1.,K=4,rng=None):
        return torch.stack(self.restore_pair(g,l,tau,noise_scale,K,rng),1).flatten(0,1)

    def compress_tree(self,leaves,d,K=4,memory=False):
        x=leaves
        for l in range(d):x=self.up(x,l,K,memory)
        return x

    def restore_tree(self,root,d,tau=0.,scales=None,K=4,rng=None):
        x=root
        for l in reversed(range(d)):
            x=self.down(x,l,tau,1. if scales is None else scales[l],K,rng)
        return x.reshape(len(root),2**d,4,1024)

    @torch.no_grad()
    def dps(self,leaves,root,d,eta,M=3,K=4):
        if not eta or not M:return leaves
        x=leaves.float()
        for i in range(M):
            with torch.enable_grad(),torch.autocast(x.device.type,enabled=False):
                x=x.detach().requires_grad_()
                err=(self.compress_tree(x,d,K,True)-root.detach()).square().sum()
                g,=torch.autograd.grad(err,x)
            x=x.detach()-(eta/M)*g/(g.square().mean((1,2,3),keepdim=True).sqrt()+1.e-6)
        return x

    def predict_slots(self,w):
        return self.slot_gate(w.reshape(-1,4,1024)).squeeze(-1)>0
