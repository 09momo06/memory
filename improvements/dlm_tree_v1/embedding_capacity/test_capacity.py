import pytest
import torch

from .codec import Denoiser, layers, semantic_order
from .retrieve import Pages, rank
from .train import chain


@pytest.fixture(autouse=True)
def setup():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    yield
    torch.set_num_threads(threads)


def test_semantic_order():
    x = torch.tensor([[[1., 0.], [0., 1.], [0., 2.], [2., 0.]]])
    assert semantic_order(x).tolist() == [[0, 3, 1, 2]]
    with pytest.raises(ValueError):
        semantic_order(x[:, :3])
    order = semantic_order(torch.randn(16, 16, 32))
    assert (order.sort(1).values == torch.arange(16)).all()
    for size in (2, 4, 8, 16):
        halves = order.reshape(-1, 2, size // 2).amin(2)
        assert (halves[:, 0] < halves[:, 1]).all()


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_root_only(depth):
    net = Denoiser(32, 4)
    x = torch.randn(2, 16, 32)
    k = 32 // 2**depth
    roots = layers(x, depth)[-1].clone()
    y = x.clone()
    y[..., k:] = torch.randn_like(y[..., k:])
    assert torch.equal(layers(y, depth)[-1], roots)
    y = net.decode(roots, depth, "pca")
    assert torch.equal(y[..., :k], x[..., :k])
    assert not y[..., k:].count_nonzero()
    gen = lambda: torch.Generator().manual_seed(47)
    a = net.decode(roots, depth, "diffusion", gen())
    b = net.decode(roots, depth, "diffusion", gen())
    assert torch.equal(a, b)
    assert torch.equal(a[..., :k], x[..., :k])
    assert torch.isfinite(a).all()


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_stream_no_loss_of_keys_or_prefix(depth):
    x = torch.randn(73, 32)
    pages = Pages(32, depth)
    net = Denoiser(32, 4)
    k = 32 // 2**depth
    for i, vec in enumerate(x):
        pages.insert(i, vec)
        ids, out = pages.recover(net, "pca", None)
        assert torch.equal(ids.sort().values, torch.arange(i + 1))
        assert torch.equal(out[:, :k], x[ids, :k])
        assert (pages.ids[:pages.count] >= 0).sum(1).max() <= pages.capacity


def test_chain_lifo_and_global_ids():
    x = torch.randn(1, 4, 32)
    y = chain(x, 4)
    for i, k in enumerate([4, 4, 8, 16]):
        assert torch.equal(y[0, i, :k], x[0, i, :k])
        assert not y[0, i, k:].count_nonzero()
    assert rank(torch.eye(6)[2:3], torch.eye(6), torch.arange(20, 26))[0][0] == 22


def test_diffusion_gradients_reach_encoder():
    from .joint import Merger, objective

    encoder, net = Merger(32), Denoiser(32, 4)
    loss = objective(encoder, net, torch.randn(8, 8, 32), 3)
    loss.backward()
    for weight in [encoder.residual[-1].weight, net.net[-1].weight]:
        assert torch.isfinite(weight.grad).all()
        assert weight.grad.norm() > 0
