"""Small CPU checks, no optimizer, no dataset modifications."""
import inspect
import torch
from torch.nn import functional as F
import model_haar_tree as t
import model_flow_diff as f
from benchmark import kl
from haar_basis import compress,expand
from common import write

def check():
    assert list(inspect.signature(f.BlindDecoder.expand).parameters)==['self','root','d']
    torch.manual_seed(42)
    t.D=f.D=64
    t.FF=96
    t.H=4
    t.BATCH=(2,2,2,2,2)
    base=t.HaarTree(kl('cpu'))
    widths=[b*2**d for d,b in enumerate(t.BATCH,1)]
    x=torch.randn(sum(widths),4,1024)
    mask=torch.rand(*x.shape[:2])>.25
    topics=F.normalize(torch.randn(len(x),1024),dim=-1)
    base.topic(x[:4]).sum().backward()
    assert all(p.grad is None for p in base.encoder.parameters())
    base.zero_grad()
    for d,part in enumerate(x.split(widths),1):
        r=base.compress(part,d)
        y=base.expand(r,d)
        assert torch.equal(y,expand(compress(part,d,base.indices),d,base.indices))
    base.encoder.gate.data.fill_(.01)
    base.decoder.gate.data.fill_(.01)
    loss=base.loss(x,mask,topics)
    expected=0.
    for d,(a,m,top) in enumerate(zip(x.split(widths),mask.split(widths),topics.split(widths)),1):
        up=[a]
        terr=[]
        for l in range(d):
            up.append(base.up(up[-1],l))
            top=F.normalize(top.reshape(-1,2,1024).sum(1),dim=-1)
            terr.append(1-F.cosine_similarity(top,base.topic(up[-1])))
        y=up[-1]
        err=0
        for l in reversed(range(d)):
            y=base.down(y,l)
            if l:err=err+F.mse_loss(y,up[l])
        output=F.mse_loss(y,a)+.5*((.5+.5*m.float())*(1-F.cosine_similarity(y,a,dim=-1))).mean()
        gate=F.binary_cross_entropy_with_logits(base.slot_gate(y).squeeze(-1),m.float())
        expected=expected+t.WEIGHT[d-1]*(output+.15*err/max(1,d-1)+.05*gate+.05*torch.cat(terr).mean())
    assert torch.allclose(expected,loss,atol=1e-6)
    loss.backward()
    for b in [base.encoder,base.decoder]:
        assert (b.gate.grad[:5].flatten(1).norm(dim=1)>0).all()
    base.requires_grad_(False).eval()
    models=[f.Refiner(kind) for kind in ('flow12','det12','flow6')]
    assert sum(p.numel() for p in models[0].parameters())==sum(p.numel() for p in models[1].parameters())
    root=base.compress(x[-8:],3)
    paths=base.draft(root,3)
    for model in models:
        loss=model.loss(paths,3,x[-8:],.5)
        loss.backward()
        assert model.out.weight.grad.norm()>0
        model.eval().requires_grad_(False)
    with torch.no_grad():
        decoder=f.BlindDecoder(base,models[0],{'3':.5},.25,.03,2)
        y=decoder.expand(root,3)
        assert torch.equal(y,decoder.expand(root,3))
        bare=f.BlindDecoder(base,models[0],{'3':.5},0.,0.,1)
        assert torch.equal(bare.expand(root,3).reshape_as(paths[0]),models[0](paths[0],torch.zeros(8),paths,3))
        delta=f.root_gradient(base,y,root,3)
        def error(z): return (base.compress(z,3)-root).square().sum()
        assert error(y-.001*delta)<error(y)
    write('cpu_tests.json',dict(fused_five_depth_loss=True,gradient_all_levels=True,
          parameter_parity=True,blind_signature=True,determinism=True,root_descent=True))
    print('PASS')
if __name__=='__main__': check()
