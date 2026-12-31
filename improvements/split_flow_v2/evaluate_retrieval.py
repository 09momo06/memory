from memory_eval import *
from selective import Retriever
from assets import frozen,locked
import sys

@torch.no_grad()
def run(dev_only):
    data=Evaluator(dev_only)
    data.build()
    dev=select_gpu('dev' if dev_only else 'retrieval')
    net,scales=frozen(dev)
    params=locked()
    route=router(RUN/'checkpoints/best_router_v2.pt',dev)
    q=qcache(data,dev)
    w=data.z.to(dev)@basis().to(dev)
    if dev_only:
        results={lam:[] for lam in (0.,.5,.7,1.)}
    else:
        lam_star=read('locked.json')['lam']
        text=BlindText(data,dev)
        dest=RUN/'roots'
        dest.mkdir(exist_ok=True)
    for key,layout in data.eval_leaf_ids.items():
        c,d,topo=key
        if not dev_only and all(output(key,'v2',k).exists() for k in (5,8)):continue
        with torch.autocast('cuda',dtype=torch.bfloat16):
            root=encode(net,w,layout,d)
        if not dev_only:
            path=dest/f'c{c}_d{d}_{topo}.pt'
            torch.save(root.cpu().clone(),path)
            root=torch.load(path,map_location=dev,weights_only=True)
            assert isinstance(root,torch.Tensor) and root.dtype==torch.bfloat16 and root.shape==(len(layout),4,1024)
        tree=Retriever(root,d)
        ids=data.qids[c]
        for lam in results if dev_only else [lam_star]:
            rng=torch.Generator(device=dev).manual_seed(42+c)
            coords=[];trace=[]
            values={5:[],8:[]}
            for i in range(0,len(ids),32):
                batch=ids[i:i+32]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    state=tree.route(net,route,q[batch],lam,params['tau'],scales,rng)
                coords.extend(state['coords'].tolist())
                trace.extend(zip(*(a.tolist() for a in state['trace'])))
                if not dev_only:
                    for k in (5,8):
                        values[k].append(tree.selected(net,state,k,params['eta'],params['M']))
            if dev_only:
                results[lam].extend(data.retrieval(key,qi,row)[0]['r5'] for qi,row in zip(ids,coords))
            else:
                for k in (5,8):
                    x=torch.cat(values[k])
                    mask=net.predict_slots(x).view(len(x),k,4)
                    decoded=text(x,mask)
                    records(data,key,'v2',k,coords,decoded,trace)
    if dev_only:
        assert all(len(v)==995 for v in results.values()) and not (RUN/'locked.json').exists()
        scores={a:float(np.mean(x)) for a,x in results.items()}
        write('locked.json',dict(split='conv 0..4',eligible=995,grid=scores,lam=max(scores,key=scores.get),time=time.ctime()))
        print(read('locked.json'))
    else:
        assert len(list((RUN/'roots').glob('*.pt')))==90
        write('v2_done.json',dict(forests=90,configs=18,queries=1974))

if __name__=='__main__':run(sys.argv[1]=='dev')
