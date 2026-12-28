"""Blind retrieval. No file I/O and no global corpus or evaluation data."""
import torch
from model_flow_diff import BlindDecoder
from haar_basis import unfold,linear_index

def slots(base,w):
    # Stage 1 had no wholly virtual leaves and forced a fallback slot.
    return base.predict_slots(w)&(base.slot_gate(w).squeeze(-1)>0)

class Steiner:
    def __init__(self,base,coords,anchors,roots,d,local=False):
        self.base=base
        self.plans=[]
        x=coords.flatten()
        levels=1 if local else d
        for l in range(levels):
            idx,children=anchors[l]
            parent,inv=torch.unique(x//2,sorted=True,return_inverse=True)
            order,perm=idx.sort()
            pos=perm[torch.searchsorted(order,parent)]
            self.plans.append((children[pos].reshape(-1,4,1024).detach().float(),2*inv+x%2))
            x=parent
        if local:
            idx,children=anchors[1]
            order,perm=idx.sort()
            self.target=children[perm[torch.searchsorted(order,x//2)],x%2].float().detach()
        else:
            self.target=roots[x%len(roots)].float().detach()
        self.group=torch.searchsorted(x,coords.flatten()>>levels)
        self.count=torch.bincount(self.group,minlength=len(x)).float()
        self.nodes=sum(len(pair)//2 for pair,_ in self.plans)

    def steiner_root_gradient(self,clean):
        with torch.enable_grad(),torch.autocast(clean.device.type,enabled=False):
            x=clean.detach().float().requires_grad_(True)
            h=x
            for l,(pair,where) in enumerate(self.plans):
                h=self.base.up(pair.index_copy(0,where,h),l)
            grad,=torch.autograd.grad((h-self.target).square().sum(),x)
        if len(self.target)==1:
            return grad/(grad.square().mean().sqrt()+1e-6)
        ss=self.count.new_zeros(self.count.shape).index_add_(0,self.group,grad.square().sum((1,2)))
        return grad/((ss/(self.count*4096)).sqrt()[self.group,None,None]+1e-6)

@torch.no_grad()
def heun(paths,d,flow,guide,eta,steps=20):
    x=paths[0]
    h=1./steps
    for i in range(steps):
        s=i/steps
        w1=flow(x,x.new_full((len(x),),s),paths,d)
        if i==steps-1:
            x=clean=w1
        else:
            end=(i+1)/steps
            v1=(w1-x)/(1.-s)
            mid=x+h*v1
            clean=flow(mid,x.new_full((len(x),),end),paths,d)
            v2=(clean-mid)/max(1.-end,.05)
            x=x+.5*h*(v1+v2)
        if eta>0:
            x=x-(eta/steps)*guide.steiner_root_gradient(clean)
    return x

def score(base,router,w,l,q,lam,shared=False):
    mask=slots(base,w) if not l else None
    vals=[]
    for piece in w.split(2048):
        vals.append(router(piece,l) if router is not None else base.topic(piece)[:,None,:])
    r=torch.cat(vals)
    with torch.autocast(q.device.type,enabled=False):
        if shared:
            s=(q@r.flatten(0,1).T).reshape(len(q),len(w),-1)
        else:
            s=torch.bmm(r.view(len(q),-1,1024),q[...,None]).reshape(len(q),-1,r.size(1))
        if mask is not None:
            mask=mask.view(1 if shared else len(q),-1,4)
        z=s[:,:,0]
        if lam and router is not None:
            f=s[:,:,1:]
            if mask is not None: f=f.masked_fill(~mask,-torch.inf)
            z=(1-lam)*z+lam*f.max(-1).values
        if mask is not None: z=z.masked_fill(~mask.any(-1),-torch.inf)
        return z

def down(base,w,l,linear):
    if linear:
        return unfold(w,linear_index()[l].to(w.device)).reshape(-1,4,1024)
    return base.down(w,l)

class RetrieverDecoder:
    __slots__=('roots_W','D_c')
    def __init__(self,roots_W,D_c):
        assert roots_W.ndim==3 and roots_W.shape[1:]==(4,1024) and 2<=D_c<=4
        self.roots_W=roots_W
        self.D_c=D_c

    @torch.no_grad()
    def route(self,base,router,q,lam,B,K=10,linear=False):
        roots=self.roots_W.float()
        n,m,d=len(q),len(roots),self.D_c
        offsets=torch.arange(n,device=q.device)[:,None]
        s=score(base,router,roots,d,q,lam,True)
        splits=0
        anchors={}
        trace=[]
        if B=='Full':
            # Full traversal, batched across queries. No pruning or flow in this diagnostic.
            w=roots
            for l in reversed(range(d)):
                splits+=len(w)
                w=down(base,w,l,linear)
                s=score(base,router,w,l,q,lam,True)
            return dict(coords=s.topk(min(K,len(w))).indices,splits=splits)
        keep=s.topk(min(B,m)).indices
        w=roots[keep].flatten(0,1)
        for l in reversed(range(d)):
            trace.append(keep)
            splits+=keep.size(1)
            kids=down(base,w,l,linear)
            anchors[l]=((keep+offsets*(m<<(d-l-1))).flatten(),kids.detach().view(-1,2,4,1024))
            s=score(base,router,kids,l,q,lam)
            choice=s.topk(min(K if l==0 else B,s.size(1))).indices
            keep=keep.gather(1,choice//2)*2+choice%2
            i=choice+offsets*s.size(1)
            if not l:
                paths=(kids[i],w[i//2],roots[keep>>d])
            else:
                w=kids[i.flatten()]
        return dict(coords=keep,splits=splits,anchors=anchors,paths=paths,trace=trace)

    @torch.no_grad()
    def refine(self,base,refiner,state,method,k,eta,scales):
        coords=state['coords'][:,:k]
        d=self.D_c
        root=self.roots_W.float()
        paths=tuple(x[:,:k].flatten(0,1) for x in state['paths'])
        x=paths[0]
        nf=[0]*len(coords)
        if method=='oracle':
            hit,inv=torch.unique((coords>>d)+torch.arange(len(coords),device=x.device)[:,None]*len(root),return_inverse=True)
            full=BlindDecoder(base,refiner,scales,0.,eta).expand(root[hit%len(root)],d)
            x=full[inv,coords%2**d].flatten(0,1)
            nf=(torch.bincount(hit//len(root),minlength=len(coords))*2**d).tolist()
        elif method=='det':
            x=refiner(x,None,paths,d)
        elif method in ('flow','parent','steiner'):
            coords=coords+torch.arange(len(coords),device=x.device)[:,None]*(len(root)<<d)
            guide=Steiner(base,coords,state['anchors'],root,d,method=='parent') if eta else None
            x=heun(paths,d,refiner,guide,eta)
            nf=[coords.size(1)]*len(coords)
        else:
            assert method in ('base','linear')
        return x.reshape(len(coords),-1,4,1024),nf
