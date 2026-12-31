from common import *
from model_split_flow import *
from wavelet_ortho import basis
from haar_basis import unfold,fold
import ast,inspect
import augment_msc

def main():
    torch.manual_seed(507)
    net=SplitFlowNet().eval().requires_grad_(False)
    u=basis().double()
    err=(u.T@u-torch.eye(1024)).abs().max().item()
    assert err<1e-5
    a,b=torch.randn(2,16,4,1024)
    rows=[]
    # Check a complete zero-initialized forward/inverse RK2 pair and all channel permutations.
    for l in range(8):
        w=net.wave(a,b,l)
        assert torch.allclose(w.square().sum(),a.square().sum()+b.square().sum(),rtol=1.e-5)
        x,y=net.wave.inverse(w,l)
        e=max((x-a).abs().max().item(),(y-b).abs().max().item())
        assert e<1.e-5
        index=net.wave.order[l,:1024]
        parent,discard=net.compress_pair(a,b,l)
        assert torch.equal(discard,w[:,4:])
        pred=net.restore_pair(parent,l)
        gold=unfold(fold(torch.cat((a,b),1),index),index)
        zero_error=(torch.cat(pred,1)-gold).abs().max().item()
        assert zero_error<1.e-6
        rows.append(dict(level=l,inverse=e,zero=zero_error))
    # Known nonzero time-dependent field, then an autonomous linear field.
    def time_field(x,t,l):return x.new_full(x.shape,t+.2)
    net.forward=time_field
    trajectory={}
    for k in (1,2,4,8,12):
        x=net.integrate(w,1,k)
        y=net.integrate(x,1,k,True)
        assert (x-w-.7).abs().max()<1.e-5 and (y-w).abs().max()<1.e-5
        trajectory[k]=(y-w).abs().max().item()
    net.forward=lambda x,t,l:.45*x
    errors=[]
    for k in (1,2,4,8,12):
        r=net.integrate(net.integrate(w.double(),0,k),0,k,True)
        errors.append((r-w).abs().max().item())
    assert all(a>b for a,b in zip(errors,errors[1:]))
    assert not any(name in inspect.signature(net.restore_pair).parameters for name in ('ids','text','tokens','speaker','discard'))
    assert not list(net.wave.parameters())
    from selective import Retriever
    import selective
    assert list(inspect.signature(Retriever).parameters)==['roots','d']
    assert Retriever.__slots__==('roots','d')
    for node in ast.walk(ast.parse(inspect.getsource(selective))):
        if isinstance(node,ast.Name):
            assert node.id not in {'open','read','DATA','tokens','text','speaker','date','eval_leaf_ids','gold'}
    from train_split_flow import reconstruction
    act=torch.rand(a.shape[:2])>.25
    x=a.clone()
    x[~act]=1234.
    vec,_=reconstruction(net,torch.zeros(480,4,1024),a.repeat(30,1,1),act.repeat(30,1),act.repeat(30,1).float(),[0.]*4,0.)
    cmp,_=reconstruction(net,torch.zeros(480,4,1024),x.repeat(30,1,1),act.repeat(30,1),act.repeat(30,1).float(),[0.]*4,0.)
    assert torch.equal(vec,cmp)
    aug=read('augmentation.json')
    assert aug['used']>=2000 and not aug['train_overlap'] and aug['ast']
    assert not any(isinstance(n,ast.Name) and n.id in ['DATA','read','load'] for n in ast.walk(ast.parse(inspect.getsource(augment_msc.names))))
    results=dict(orthogonality=err,levels=rows,timed=trajectory,linear_roundtrip=errors,parameters=sum(p.numel() for p in net.parameters()),single_field=True,empty_slot_delta=float(vec-cmp),blind_interface=True)
    write('contracts.json',results)
    print(results)
if __name__=='__main__': main()
