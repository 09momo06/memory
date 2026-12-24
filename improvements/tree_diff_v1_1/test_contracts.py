"""CPU regression checks. No model training, no dataset writes."""
import numpy as np
from topic_chunker import greeting,partition,unit,features
def test_filter():
    names={'mel','caroline','audrey'}
    for s in ['Hey Mel! Good to see you!', 'Hey, Caroline! How are you?', 'Yeah I agree!', 'Thanks, Audrey.']:
        assert greeting('X: '+s,names)
    for s in ['Hey Audrey! So, I started a new job as a Financial Analyst last week...', 'Hello! I work at the bank.',
              'Hi Bob!', 'Hey Mel! I run', 'Thanks 3','Hello eleven','Thanks Sunday','Awesome, last week!']:
        assert not greeting('X: '+s,names)
def test_dp():
    # Independent direct pair summation at all six positions, with short-conversation smoothing.
    rng=np.random.default_rng(16)
    for n in range(1,100):
        x=rng.normal(size=(n,32))
        _,_,lags=next(features(x,['X: test']*n,[0,n],np.zeros(32)))
        u=unit(x)
        z=np.pad(u,((1,1),(0,0)),mode='edge')
        c=unit(z[:-2]+2*z[1:-1]+z[2:])
        matrix=c@c.T
        global_tau=[.7,.4,.15]
        for q in (.2,.25,.3,.35):
            tau={}
            for d in range(1,min(4,n)):
                v=np.quantile(matrix.diagonal(d),q)
                tau[d]=v if n-d>=12 else .5*(v+global_tau[d-1])
            def score(a,b):
                return sum(matrix[i,j]-tau[j-i] for i in range(a,b) for j in range(i+1,b))
            best=[0]
            for b in range(1,n+1):
                best.append(max(best[a]+score(a,b) for a in range(max(b-4,0),b)))
            lengths=partition(n,lags,q,global_tau)
            assert sum(lengths)==n and min(lengths)>0 and max(lengths)<=4
            assert np.isclose(sum(score(b-l,b) for b,l in zip(np.cumsum(lengths),lengths)),best[-1])
if __name__=='__main__':
    test_filter()
    test_dp()
    print('filter and direct-sum DP cross-check PASS')

def test_model():
    import torch
    import model_tree_diff as m
    torch.manual_seed(10)
    dims=m.D,m.H,m.F_DIM,m.V
    try:
        m.D,m.H,m.F_DIM,m.V=48,4,96,32
        for kind in ('diff_12L','diff_6L','det_12L'):
            model=m.Tree(kind)
            model.compress.low_memory=model.decode.low_memory=True
            torch.nn.init.normal_(model.decode.out.weight,std=.015)
            l=torch.tensor([0,1,2])
            x=torch.randn(3,8,m.V)
            # Scheduled rollout must leave the subsequent AMP forward differentiable.
            with torch.autocast("cpu",dtype=torch.bfloat16):
                with torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=False):
                    model.decode.split(x[:,:4],l,4)
                model.decode(x,torch.ones(3),x[:,:4],l).mean().backward()
            assert all(p.grad is not None for p in model.decode.parameters())
            for unroll in [False,True]:
                model.refine=unroll
                g=model.compress(x,l)
                model.zero_grad()
                loss=model.loss(x,g,g,l,torch.ones(3,8,dtype=torch.bool))
                loss.backward()
                assert torch.isfinite(loss)
                assert model.compress.input.weight.grad.norm()>0 and model.decode.out.weight.grad.norm()>0
            g=g.detach()
            p=g.repeat(1,2,1)
            assert torch.equal(m.bridge(x,p,torch.ones(3)),p)
            assert torch.equal(m.bridge(x,p,torch.zeros(3)),x)
            assert torch.equal(model.decode.split(g,l,1),model.decode(p,torch.ones(3),g,l))
            model.requires_grad_(False)
            opts=dict(compressor=model.compress,eta=.02 if model.decode.diff else 0)
            with torch.no_grad():
                y=model.decode.expand(g,3,3,**opts)
                assert y.shape==(3,8,4,m.V) and torch.isfinite(y).all()
                assert torch.equal(y,model.decode.expand(g,3,3,**opts))
    finally:
        m.D,m.H,m.F_DIM,m.V=dims
if __name__=='__main__':
    test_model()
    print('tiny CPU forward, backward, cold K=1, endpoints, DPS determinism PASS')
