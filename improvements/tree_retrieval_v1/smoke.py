from train_router import *
from selective_decode import *
from assets import *
torch.manual_seed(42)
v,layout=validation(3)
base=frozen('best_haar_tree','cpu')
w=v.z@basis()
roots=encode(base,w,layout,3).float()
net=CrossSpaceMultiFacetRouter()
a=layout.flatten()
q=F.normalize(v.z[a[a>=0]])
qb=teacher('valid','router')[a[a>=0]]
y=torch.tensor(np.where(a>=0)[0]//32)
counts=(np.diff(v.offset)+7)//8
conv=torch.as_tensor(np.repeat(np.arange(len(counts)),counts))
active=torch.as_tensor(counts)[conv[y]]>5
for model in [base,net]:
    h,p=validate(roots,qb,q,y,model,conv)
    print('valid',type(model),len(h),active.sum(),h.float().mean(),h[active].float().mean(),p)
ix=torch.from_numpy(v.ids[:16]).long()
t=F.normalize(v.z)
t[-1]=0
with torch.autocast('cpu',dtype=torch.bfloat16):
    sets=domains(base,w[ix])
    print('amp loss',objective(net,sets,t[ix],ix>=0))
r=RetrieverDecoder(roots[:16].bfloat16(),3)
with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
    state=r.route(base,net,qb[:2],.7,8)
    flow=frozen('flow12','cpu')
    for method in ('steiner','parent','oracle'):
        out,nf=r.refine(base,flow,state,method,5,.3,scales())
        print(method,out.shape,nf,out.square().mean().item())
        assert out.isfinite().all()
