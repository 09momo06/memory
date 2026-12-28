import inspect,ast
from common import *
from assets import *
from forest_builder import *
from selective_decode import *
from model_flow_diff import root_gradient
from train_router import targets,domains,objective,CrossSpaceMultiFacetRouter
import selective_decode

def contract():
    assert list(inspect.signature(RetrieverDecoder).parameters)==['roots_W','D_c']
    assert RetrieverDecoder.__slots__==('roots_W','D_c')
    tree=ast.parse(inspect.getsource(selective_decode))
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom): assert node.module in {'model_flow_diff','haar_basis'}
        if isinstance(node,ast.Import): assert all(a.name=='torch' for a in node.names)
        if isinstance(node,ast.Name):
            assert node.id not in ('open','eval_leaf_ids','dates','sent_ids','load','eval','exec','answer','question','gold','DATA')
    for n in range(1,34):
        u=unit(np.random.default_rng(n).standard_normal((n,32)))
        for d in (2,3,4):
            for mode in ('semantic','random','chrono'):
                idx=arrange(u,9,d,mode)
                assert idx.shape==((n+2**d-1)//2**d,2**d)
                assert np.array_equal(np.sort(idx[idx>=0]),np.arange(n))
    return True

def one_path(base,roots,pos):
    x=roots
    for l in reversed(range(4)):
        if l==0: parent=x
        x=base.down(x,l).view(-1,2,4,1024)[torch.arange(len(x)),(pos>>l)&1]
    return x,parent,roots

def anchors_for(base,r,d):
    anc={}
    x=r
    for l in reversed(range(d)):
        ix=torch.arange(len(x),device=x.device)
        x=base.down(x,l)
        anc[l]=ix,x.view(-1,2,4,1024)
    return anc

def cpu():
    torch.manual_seed(42)
    contract()
    v,layout=validation(4)
    base=frozen('best_haar_tree','cpu')
    w=v.z@basis()
    real=layout[(layout[:,:,0]>=0).all(1)][:5]
    roots=encode(base,w,real,4).float()
    assert len(roots)==5
    r=RetrieverDecoder(roots,4)
    assert not hasattr(r,'__dict__') and r.roots_W is roots
    for key in ('eval_leaf_ids','dates'):
        try: setattr(r,key,real)
        except AttributeError: pass
        else: raise AssertionError(key)
    # Single-branch arithmetic in fp64 isolates topology from GEMM batch rounding.
    base.double()
    pos=torch.tensor([0,3,7,10,15])
    paths=one_path(base,roots.double(),pos)
    full=base.draft(roots.double(),4)
    diff=[(p-f[torch.arange(5)*16+pos]).abs().max().item() for p,f in zip(paths,full)]
    assert max(diff)<1e-6,diff
    base.float()
    net=CrossSpaceMultiFacetRouter()
    q=F.normalize(torch.randn(2,1024))
    beam=r.route(base,net,q,.7,2)
    assert beam['splits']==8 and beam['coords'].shape==(2,4)
    assert r.route(base,None,q,0.,'Full')['splits']==75
    for loc in (True,False):
        coords=beam['coords'][:,:2]+torch.arange(2)[:,None]*80
        plan=Steiner(base,coords,beam['anchors'],roots,4,loc)
        x=beam['paths'][0][:,:2].flatten(0,1)
        grad=plan.steiner_root_gradient(x)
        assert grad.isfinite().all() and plan.nodes<=4*(1 if loc else 4)
    anc=anchors_for(base,roots[:1],4)
    p=Steiner(base,torch.tensor([11]),anc,roots[:1],4)
    calls=[]
    orig=base.up
    def counted(x,l):
        calls.append(x.numel()//8192)
        return orig(x,l)
    base.up=counted
    p.steiner_root_gradient(anc[0][1][5,1:2])
    assert calls==[1]*4
    base.up=orig
    t=torch.eye(16).repeat_interleave(4,0).view(16,4,16)
    t=F.pad(t,(0,1008))
    t[0,2:]=0
    ok=t.any(-1)
    assert not targets(t,ok,0)[2][0,2:].any()
    assert torch.equal(targets(t,ok,1)[1][0,1],t[0,0])
    assert torch.equal(targets(t,ok,2)[1][0],t[:4,0])
    loss=objective(net,domains(base,w[real[0]]),t,ok)
    assert loss.isfinite() and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    write('contracts_cpu.json',dict(paths=diff,splits=8,calls=calls,topologies=297,blind=True,training_loss=loss.item()))
    print(read('contracts_cpu.json'))

def equality(device):
    torch.manual_seed(42)
    v,layout=validation(4)
    real=layout[(layout[:,:,0]>=0).all(1)][:1]
    dev=select_gpu('tests') if device=='cuda' else 'cpu'
    base=frozen('best_haar_tree',dev)
    flow=frozen('flow12',dev)
    root=encode(base,(v.z@basis()).to(dev),real,4).float()
    with torch.autocast(dev.split(':')[0],dtype=torch.bfloat16,enabled=device=='cuda'):
        anc=anchors_for(base,root,4)
        plan=Steiner(base,torch.arange(16,device=dev),anc,root,4)
        paths=base.draft(root,4)
        clean=paths[0]
        err=(root_gradient(base,clean,root,4)-plan.steiner_root_gradient(clean)).abs().max().item()
        assert err<1e-5 and plan.nodes==15
        old=BlindDecoder(base,flow,scales(),0.,.3).expand(root,4)
        new=heun(paths,4,flow,plan,.3)
        err2=(old.reshape_as(new)-new).abs().max().item()
        assert err2<1e-5,err2
    write('contracts_'+device+'_full.json',dict(gradient=err,heun=err2,steps=20,nodes=15))
    print(err,err2)

if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        cpu()
        equality('cpu')
    else: equality('cuda')
