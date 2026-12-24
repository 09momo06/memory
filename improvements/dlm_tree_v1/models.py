import torch
from torch import nn
import torch.nn.functional as F

from .config import K, WIDTH


class LeafCompressor(nn.Module):
    """Bidirectionally compress gated input embeddings with the shared ICAE encoder."""
    def __init__(self, dim, norm, embeddings, k=K):
        super().__init__()
        initial = embeddings.weight[1000:1000+k].detach().float().clone()
        if initial.shape != (k,dim):
            raise ValueError('Missing vocabulary rows for the memory queries')
        self.mem_queries = nn.Parameter(initial.unsqueeze(0))
        self.gate_scale = nn.Parameter(torch.tensor(1.5))
        self.gate_bias = nn.Parameter(torch.tensor(-.3))
        unit = float(norm)/dim**.5
        self.null_emb = nn.Parameter(torch.randn(1,1,dim)*unit*.1)
        self.proj = nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,dim))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)
        self.ln = nn.LayerNorm(dim)
        self.scale = nn.Parameter(torch.full((k,1),unit))

    def forward(self, dlm, ids, info, padding, return_gate=False, gate_enabled=True):
        if ids.size(1)>95:
            raise ValueError('Maximum ICAE text length is 95')
        keep = (~padding).float()
        count = keep.sum(1,keepdim=True).clamp_min(1)
        delta = info - (info*keep).sum(1,keepdim=True)/count
        std = ((delta.square()*keep).sum(1,keepdim=True)/count).sqrt()
        g = torch.sigmoid(self.gate_scale*delta/(std+1e-5)+self.gate_bias).masked_fill(padding,0.)
        if not gate_enabled:
            g = keep
        e = dlm.emb(ids)
        gated = g[...,None]*e + (1-g[...,None])*self.null_emb
        bos = dlm.emb(ids.new_full((len(ids),1),dlm.tok.bos_token_id))
        queries = self.mem_queries.expand(len(ids),-1,-1)
        x = torch.cat([bos,gated.to(e.dtype),queries.to(e.dtype)],dim=1)
        with dlm.encoding(True):
            h = dlm.hidden(x,F.pad(padding,(1,queries.size(1)),value=False))
        raw = h[:,-queries.size(1):].float()
        z = self.ln(raw+self.proj(raw))*self.scale
        return (z,g) if return_gate else z


def zero_output(n, m):
    layer = nn.Linear(n, m)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Subspace(nn.Module):
    """One shared, checkpointed MSC basis for all depths and both splitters."""
    def __init__(self, dim, k):
        super().__init__()
        if dim % 8:
            raise ValueError('Eight equally sized bands required')
        self.register_buffer('mu_z', torch.zeros(1,k,dim))
        self.register_buffer('V', torch.eye(dim))


class SubspaceTreeMerger(nn.Module):
    def __init__(self, space, dim, width):
        super().__init__()
        self.space = space
        self.fuse = nn.Sequential(nn.LayerNorm(2*dim), nn.Linear(2*dim,width),
                                  nn.GELU(), zero_output(width,dim))

    def forward(self,early,late):
        mu,V = self.space.mu_z,self.space.V
        a,b = early-mu,late-mu
        leading = V[:,:V.size(1)//2]
        # Multiplication by just the retained columns avoids the discarded half.
        packed = torch.stack((a @ leading,b @ leading),dim=-1).flatten(-2)
        base = packed @ V.T + mu
        return base + self.fuse(torch.cat((a,b),-1))


class Refinement(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.norm = nn.LayerNorm(2*dim)
        self.down = nn.Linear(2*dim,width)
        self.attn = nn.MultiheadAttention(width,8,batch_first=True)
        self.out = zero_output(width,2*dim)

    def forward(self,pair):
        h = F.gelu(self.down(self.norm(pair)))
        return self.out(h+self.attn(h,h,h,need_weights=False)[0])


class SubspaceTreeSplitter(nn.Module):
    def __init__(self,space,dim,width,max_steps=4):
        super().__init__()
        self.space = space
        self.steps = nn.ModuleList(Refinement(dim,width) for _ in range(max_steps))

    def forward(self,parent,steps=None):
        count = len(self.steps) if steps is None else steps
        if not 1<=count<=len(self.steps):
            raise ValueError(count)
        mu,V = self.space.mu_z,self.space.V
        cp = (parent-mu) @ V
        inverse = V[:,:V.size(1)//2].T
        pair = torch.cat((cp[...,::2] @ inverse,cp[...,1::2] @ inverse),-1).float()
        for i in range(count):
            pair = pair + self.steps[i](pair)
        a,b = pair.chunk(2,-1)
        return a+mu,b+mu


class SubspaceRouteHead(nn.Module):
    def __init__(self,space,dim):
        super().__init__()
        self.space = space
        self.leaf_proj = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim))
        self.proto_proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim//8),nn.Linear(dim//8,dim))
                                        for _ in range(8))

    def leaf(self,z):
        zm = (z-self.space.mu_z).mean(1)
        return F.normalize(self.leaf_proj(zm).float(),dim=-1)

    def forward(self,z):
        zm = (z-self.space.mu_z).mean(1)
        cm = zm @ self.space.V
        prototypes = [self.leaf_proj(zm)] + [proj(cm[:,r::8]) for r,proj in enumerate(self.proto_proj)]
        return F.normalize(torch.stack(prototypes,dim=1).float(),dim=-1)


class LengthHead(nn.Module):
    """Predict total target tokens, including the single terminal EOT."""
    def __init__(self,dim=4096):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU(),nn.Linear(256,1))
        # Start inside the clamp so both MLP layers receive gradients immediately.
        nn.init.constant_(self.mlp[-1].bias,54.)

    def forward(self,z):
        with torch.autocast(z.device.type,enabled=False):
            return self.mlp(z.float().mean(1)).squeeze(-1).clamp(12.,96.)


@torch.no_grad()
def macro_slots(split,z,*,depth=None,shapes=None,steps=4):
    """Average estimated leaves per slot. Follow actual children for ragged trees."""
    if (depth is None)==(shapes is None):
        raise ValueError('Specify depth or tree skeletons')
    with torch.autocast(z.device.type,enabled=False):
        nodes = z.detach().float()
        if depth is not None:
            for _ in range(depth):
                nodes = torch.stack(split(nodes,steps),1).flatten(0,1)
            return nodes.view(len(z),2**depth,*z.shape[1:]).mean(1)
        owners = list(range(len(z)))
        leaves = [[] for _ in owners]
        while shapes:
            internal,next_shapes,next_owners = [],[],[]
            for i,(shape,owner) in enumerate(zip(shapes,owners,strict=True)):
                if shape.kids:
                    internal.append(i)
                    next_shapes.extend(shape.kids)
                    next_owners.extend((owner,owner))
                else:
                    leaves[owner].append(nodes[i])
            if not internal:
                break
            nodes = torch.stack(split(nodes[internal],steps),1).flatten(0,1)
            shapes,owners = next_shapes,next_owners
        return torch.stack([torch.stack(group).mean(0) for group in leaves])


class MacroReadout(nn.Module):
    def __init__(self,dim,width):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,width),
                                 nn.GELU(),zero_output(width,dim))

    def forward(self,z):
        return z + self.mlp(z)


def modules(dim,norm,embeddings,k=K,width=WIDTH):
    space = Subspace(dim,k)
    net = nn.ModuleDict(dict(leaf=LeafCompressor(dim,norm,embeddings,k),
                             route_head=SubspaceRouteHead(space,dim),
                             merge=SubspaceTreeMerger(space,dim,width),
                             split=SubspaceTreeSplitter(space,dim,width),
                             once=SubspaceTreeSplitter(space,dim,width,max_steps=1),
                             macro_head=MacroReadout(dim,width),length_head=LengthHead(dim)))
    net.register_buffer('sem_mean',torch.zeros(1,dim))
    return net
