"""Retrieval on continuous roots, with transient inverse trajectories only."""
import torch

def rank(net,router,w,q,l,lam,shared=False):
    r=torch.cat([router(a,l) for a in w.split(1024)])
    with torch.autocast(w.device.type,enabled=False):
        if shared: s=(q@r.flatten(0,1).T).reshape(len(q),-1,5)
        else:s=torch.bmm(r.view(len(q),-1,1024),q[...,None]).view(len(q),-1,5)
        f=s[:,:,1:]
        if not l:
            mask=net.predict_slots(w).view(len(q),-1,4)
            f=f.masked_fill(~mask,-torch.inf)
        score=s[:,:,0] if not lam else lam*f.max(-1).values+(1-lam)*s[:,:,0]
        if not l:score=score.masked_fill(~mask.any(-1),-torch.inf)
        return score

class Retriever:
    __slots__=('roots','d')
    def __init__(self,roots,d):
        assert roots.shape[1:]==(4,1024)
        self.roots=roots
        self.d=d

    @torch.no_grad()
    def route(self,net,router,q,lam,tau,scales,rng):
        n,m,d=len(q),len(self.roots),self.d
        offsets=torch.arange(n,device=q.device)[:,None]
        root=self.roots.float()
        cur=rank(net,router,root,q,d,lam,True).topk(8).indices
        w=root[cur].flatten(0,1)
        anchors=[]; trace=[]
        for l in reversed(range(d)):
            trace.append(cur)
            kids=net.down(w,l,tau,scales[l],4,rng)
            anchors.append(((cur+offsets*(m<<(d-l-1))).flatten(),kids.view(-1,2,4,1024).detach()))
            s=rank(net,router,kids,q,l,lam)
            chosen=s.topk(8).indices
            cur=cur.gather(1,chosen//2)*2+chosen%2
            w=kids[(chosen+offsets*s.size(1)).flatten()]
        return dict(coords=cur,trace=trace,anchors=anchors[::-1],x=w.view(n,8,4,1024))

    @torch.no_grad()
    def selected(self,net,state,k,eta,M):
        x=state['x'][:,:k]
        if not eta or not M:return x
        n,m,d=len(x),len(self.roots),self.d
        coords=state['coords'][:,:k]+torch.arange(n,device=x.device)[:,None]*(m<<d)
        ix=coords.flatten()
        plans=[]
        for l,(idx,both) in enumerate(state['anchors']):
            parents,inv=torch.unique(ix//2,return_inverse=True,sorted=True)
            order,perm=idx.sort()
            pos=perm[torch.searchsorted(order,parents)]
            plans.append((both[pos].reshape(-1,4,1024).detach().float(),2*inv+ix%2))
            ix=parents
        root=self.roots[ix%m].float()
        group=torch.searchsorted(ix,coords.flatten()>>d)
        counts=torch.bincount(group,minlength=len(ix)).float()
        y=x.flatten(0,1)
        for _ in range(M):
            with torch.enable_grad(),torch.autocast(x.device.type,enabled=False):
                z=y.detach().float().requires_grad_(True)
                a=z
                for l,(pair,pos) in enumerate(plans):
                    a=net.up(pair.index_copy(0,pos,a),l,memory=True)
                grad,=torch.autograd.grad((a-root).square().sum(),z)
            ss=counts.new_zeros(counts.shape).index_add_(0,group,grad.square().sum((1,2)))
            y=y-(eta/M)*grad/((ss/(counts*4096)).sqrt()[group,None,None]+1.e-6)
        return y.reshape_as(x)
