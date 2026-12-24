import itertools
import numpy as np
import torch
import pytest
from semantic_tree import pair,directed,topics,roots
from topic_chunker import partition,unit,greeting
from metrics import align,split_count
from evaluate import windows
import model_tree_diff as modules


def test_dp():
    u=unit(np.random.default_rng(42).normal(size=(8,12)))
    lengths,q=partition(u)
    def score(parts):
        ends=np.cumsum(parts)
        return sum(np.linalg.norm(u[j-k:j].sum(0))-q for j,k in zip(ends,parts))
    splits=[np.diff([0]+list(s)+[8]) for n in range(8) for s in itertools.combinations(range(1,8),n)]
    assert sum(lengths)==8 and max(lengths)<=4
    assert np.isclose(score(lengths),max(score(s) for s in splits if max(s)<=4))
    assert greeting('Alex: How are you?')
    for t in ('Alex: Hi there John','A: Good morning','A: Thank You','B: hi 22','A: I work in Paris'):
        assert not greeting(t)


def test_blossom():
    w=np.array([[0,2.8,2.6,1.1],[2.8,0,1.1,2.6],[2.6,1.1,0,1.1],[1.1,2.6,1.1,0]])
    a,t=directed(w[None],np.array([[3,0,1,2]]),'semantic',42)
    assert a.tolist()==[[1,3,2,0]] and t.tolist()==[[0,1]]
    for mode in ['chrono','random']:
        idx,t=directed(w[None],np.arange(4)[None],mode,42)
        assert (idx[:,::2]<idx[:,1::2]).all()


def test_metrics():
    x=torch.randn(2,4,4,8)
    p=align(x,x[:,[2,1,3,0]],torch.ones(2,4,4,dtype=torch.bool))
    assert p.tolist()==[[3,1,0,2]]*2
    pad=torch.ones(8)
    assert (split_count(torch.ones(3,4,8),pad).sum(1)==1).all()
    assert torch.isfinite(topics(x,pad,1)).all()
    assert windows(np.arange(11)*260,'test',1).size==200


@pytest.mark.parametrize('kind',['diff_12L','diff_6L','det_12L'])
def test_small_synthetic(monkeypatch,kind):
    for k,v in [('D',24),('H',3),('F_DIM',48),('V',8)]:
        monkeypatch.setattr(modules,k,v)
    net=modules.Tree(kind)
    x=torch.randn(4,8,8)
    level=torch.arange(4)
    g=net.compress(x,level)
    loss=net.loss(x,g,g,level,torch.ones(4,8,dtype=torch.bool))
    loss.backward()
    assert net.compress.gate.grad.isfinite().all() and net.compress.gate.grad.norm()>0
    with torch.no_grad():
        y=net.decode.expand(g[:1],3,4)
        assert y.shape==(1,8,4,8)
        assert torch.equal(y,net.decode.expand(g[:1],3,4))
