"""Separate process for reference-only inference, never imported by SplitFlowNet."""
from memory_eval import *
import sys
import importlib.util
from haar_basis import compress,linear_index
legacy=ROOT/'improvements/tree_retrieval_v1'
sys.path.insert(0,str(legacy))
from selective_decode import RetrieverDecoder,slots
from assets import frozen,scales,weights
from collections import defaultdict

def historical():
    results=defaultdict(list)
    with (PREV/'per_query_predictions.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['group'] in ('steiner','k8','chrono','random','linear'):
                key=r['conv'],r['d'],r['topology']
                results[key,'linear' if r['group']=='linear' else 'v1',r['K']].append(r)
    return results

@torch.no_grad()
def main():
    data=Evaluator(False)
    data.build()
    prior=historical()
    dev=select_gpu('legacy')
    net=frozen('best_haar_tree',dev)
    flow=frozen('flow12',dev)
    noise=scales()
    route=router(PREV/'checkpoints/best_router.pt',dev)
    param=read(PREV/'locked.json')
    q=qcache(data,dev)
    # The development comparison covered up to 700 unique sentence vectors.
    # Keep the original routing, Steiner gradients and 20-step flow batches.
    decode_batch=700 if torch.cuda.mem_get_info(dev)[0]>=40*1024**3 else 384
    print(time.ctime(),'legacy SONAR batch',decode_batch,'query batch',64,flush=True)
    text=BlindText(data,dev,decode_batch=decode_batch)
    w=data.z.to(dev)@basis().to(dev)
    sources={}
    for key,layout in data.eval_leaf_ids.items():
        c,d,topo=key
        ids=data.qids[c]
        for group in ('linear','v1'):
            pending=[]
            for k in (5,8):
                file=output(key,group,k)
                original=prior.get((key,group,k))
                sources[file.name]='20261227_190712' if original else 'reference inference'
                if file.exists():continue
                if original:
                    assert [r['qi'] for r in original]==ids
                    records(data,key,group,k,[r['coords'][:8] for r in original],[r['decoded'] for r in original],[r['trace'] for r in original])
                    loaded=[json.loads(s) for s in file.read_text().splitlines()]
                    assert all(a['memory']==b['memory'] and a['r5']==b['r5'] and a['r8']==b['r8'] for a,b in zip(original,loaded))
                else:pending.append(k)
            if not pending:continue
            linear=group=='linear'
            f=PREV/'roots'/(f'c{c}_d{d}_{topo}'+('_linear' if linear else '')+'.pt')
            if f.exists():root=weights(f)[0].to(dev)
            else:
                assert linear
                root=compress(w[layout],d,linear_index().to(dev)).bfloat16()
            tree=RetrieverDecoder(root,d)
            coords=[];trace=[];outputs={k:[] for k in pending}
            for i in range(0,len(ids),64):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    st=tree.route(net,route,q[ids[i:i+64]],param['lam'],8,linear=linear)
                    coords.extend(st['coords'][:,:8].tolist())
                    trace.extend(zip(*(a.tolist() for a in st['trace'])))
                    for k in pending:
                        x,_=tree.refine(net,flow,st,'linear' if linear else 'steiner',k,param['eta'],noise)
                        outputs[k].append(x)
            for k in pending:
                x=torch.cat(outputs[k])
                mask=slots(net,x.flatten(0,1)).reshape(len(x),k,4)
                records(data,key,group,k,coords,text(x,mask),trace)
    assert len(sources)==360 and len(list((RUN/'evaluation').glob('*.jsonl')))==540
    write('retrieval_done.json',dict(sources=sources,rows=1974*54))

if __name__=='__main__':main()
