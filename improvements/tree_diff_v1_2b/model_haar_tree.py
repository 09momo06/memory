"""Haar residual U-tree. Decoding needs only the root and depth."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from haar_basis import fold,unfold
D=1280
H=16
FF=3584
V=1024
BATCH=(64,32,16,12,8)
WEIGHT=(.15,.20,.25,.25,.15)

class Block(nn.Module):
    def __init__(self,conditional=False):
        super().__init__()
        norm=lambda:nn.LayerNorm(D,elementwise_affine=False,eps=1e-6) if conditional else nn.RMSNorm(D,eps=1e-6)
        self.n1,self.n2=norm(),norm()
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.out=nn.Linear(D,D,bias=False)
        self.ff=nn.Linear(D,2*FF,bias=False)
        self.down=nn.Linear(FF,D,bias=False)
        if conditional:
            self.mod=nn.Linear(D,6*D)
            nn.init.zeros_(self.mod.weight)
            nn.init.zeros_(self.mod.bias)

    def forward(self,x,c=None):
        z=self.n1(x)
        if c is not None:
            a,b,g,e,f,h=self.mod(c)[:,None].chunk(6,-1)
            z=z*(1+b)+a
        q,k,v=self.qkv(z).view(*z.shape[:2],3,H,D//H).permute(2,0,3,1,4).unbind()
        att=self.out(F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(z))
        x=x+(att if c is None else g*att)
        z=self.n2(x)
        if c is not None: z=z*(1+f)+e
        left,right=self.ff(z).chunk(2,-1)
        val=self.down(F.silu(left)*right)
        return x+(val if c is None else h*val)

class Branch(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.project=nn.Linear(V,D)
        self.position=nn.Parameter(torch.randn(1,n,D)*.02)
        self.query=nn.Parameter(torch.randn(1,12-n,D)*.02)
        self.level=nn.Parameter(torch.randn(8,1,D)*.02)
        self.blocks=nn.Sequential(*[Block() for _ in range(6)])
        self.out=nn.Sequential(nn.RMSNorm(D,eps=1e-6),nn.Linear(D,V))
        self.gate=nn.Parameter(torch.zeros(8,1,12-n,V))

    def forward(self,x,l,ck=False):
        z=self.project(x)
        a=torch.cat((z+self.position.to(z.dtype),self.query.to(z.dtype).expand(len(z),-1,-1)),1)
        h=a+self.level[l].to(z.dtype)
        if ck:
            h=checkpoint(self.blocks,h,use_reentrant=False,preserve_rng_state=False)
        else:
            h=self.blocks(h)
        return self.gate[l]*self.out(h[:,x.size(1):]).float()

class HaarTree(nn.Module):
    def __init__(self,idx):
        super().__init__()
        self.register_buffer('indices',idx)
        self.encoder=Branch(8)
        self.decoder=Branch(4)
        self.slot_gate=nn.Sequential(nn.Linear(V,256),nn.SiLU(),nn.Linear(256,1))
        self.topic_head=nn.Linear(4096,V)

    def up(self,x,l,ck=False):
        kids=x.reshape(-1,8,V)
        return fold(kids,self.indices[l])+self.encoder(kids,l,ck)

    def down(self,x,l,ck=False):
        return (unfold(x,self.indices[l])+self.decoder(x,l,ck)).reshape(-1,4,V)

    def compress(self,x,d):
        for l in range(d):
            x=self.up(x,l)
        return x

    def draft(self,root,d):
        x=root
        for l in reversed(range(d)):
            if l==0: parent=x
            x=self.down(x,l)
        return x,parent.repeat_interleave(2,0),root.repeat_interleave(2**d,0)

    def expand(self,root,d):
        return self.draft(root,d)[0].view(len(root),2**d,4,V)

    def predict_slots(self,w):
        logits=self.slot_gate(w.reshape(-1,4,V)).squeeze(-1)
        pred=logits>0
        fallback=F.one_hot(logits.argmax(-1),4).bool()
        return pred|(~pred.any(-1,keepdim=True)&fallback)

    def topic(self,x):
        return F.normalize(self.topic_head(x.detach().reshape(-1,4096)).float(),dim=-1)

    def loss(self,leaves,mask,topics):
        # Fuse the active depths into one batch per level. Split off each
        # completed root, then rejoin it on the reverse pass, preserving gradients.
        widths=[b*2**d for d,b in enumerate(BATCH,1)]
        up,means,roots=[],[],[]
        x=leaves
        t=topics
        for l,b in enumerate(BATCH):
            u=self.up(x,l,True)
            t=F.normalize(t.reshape(-1,2,V).sum(1),dim=-1)
            up.append(u)
            means.append(t)
            roots.append(u[:b])
            x=u[b:]
            t=t[b:]
        x=roots[-1]
        inter=[[] for _ in BATCH]
        topic=[[] for _ in BATCH]
        for l in reversed(range(5)):
            size=[n//(2**(l+1)) for n in widths[l:]]
            err=1-(self.topic(up[l])*means[l]).sum(-1)
            for i,part in enumerate(err.split(size),l):
                topic[i].append(part)
            if l<4:
                mse=(x-up[l][BATCH[l]:]).square().mean((1,2))
                for i,part in enumerate(mse.split(size[1:]),l+1):
                    inter[i].append(part.mean())
                x=torch.cat((roots[l],x))
            x=self.down(x,l,True)
        mse=(x-leaves).square().mean((1,2))
        cos=((.5+.5*mask.float())*(1-F.cosine_similarity(x,leaves,dim=-1))).mean(1)
        gate=F.binary_cross_entropy_with_logits(self.slot_gate(x).squeeze(-1),mask.float(),reduction='none').mean(1)
        parts=(mse+.5*cos+.05*gate).split(widths)
        return sum(w*(parts[i].mean()+.15*sum(inter[i])/max(1,i)+.05*torch.cat(topic[i]).mean())
                   for i,w in enumerate(WEIGHT))
