"""Run after all three curricula. Resume at completed evaluation cells."""
import csv
import time
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import RUN,read,write,select_gpu
from semantic_tree import roots
from train import KINDS,SAVE


def windows(offset,split,d):
    width=2**d
    if split=='valid':
        size=min(int(offset[-1]//width),max(math.ceil(200/width),min(100,4096//width)))
        return np.arange(size*width).reshape(size,width)
    batch=[]
    for a,b in zip(offset,offset[1:]):
        k=min((b-a)//width,1 if split=='native' else max(2,math.ceil(20/width)))
        if k:
            batch.extend(np.arange(a,a+k*width).reshape(-1,width))
    if split=='native':
        batch=batch[:100]
    ids=np.stack(batch)
    assert len(ids)>=10 and ids.size>=200 and len(np.unique(ids))==ids.size
    return ids


def options(d,split):
    yield 'dp','semantic',20,1
    if split=='native':
        return
    yield 'dp','chrono',20,1
    yield 'dp','random',20,1
    if d in (8,6,4):
        for k in [1,5,10,50]:
            yield 'dp','semantic',k,1
    if d in (4,6):
        yield 'fixed','semantic',20,1
    yield 'dp','semantic',20,3


def record(rows,item,name,details):
    write('samples/'+name+'.json',details)
    rows.append(item)
    write('measurements.json',rows)
    print(time.ctime(),name,item['pool_top1_acc'],item['sonar_rougeL'],flush=True)


def evaluate(pool):
    import torch
    from torch.nn.functional import normalize
    from metrics import vector_metrics,sample,decode_blocks,text_metrics
    from corpus import Corpus
    from model_tree_diff import Tree
    from sonar_codec import Decoder
    from functools import lru_cache
    for k in KINDS:
        assert read(k+'_status.json')['step']==40000
    dev=select_gpu('evaluation')
    s0=read('step0_sonar_check.json')
    codec=Decoder(s0['decoder'],dev,s0['scale'])
    data={(s,k):Corpus(s,k) for s in ['valid','test'] for k in ['fixed','dp']}
    rows=read('measurements.json') if (RUN/'measurements.json').exists() else []
    (RUN/'samples').mkdir(exist_ok=True)
    done={r['id'] for r in rows}

    @lru_cache(None)
    def candidates(split,method):
        c=data[split,method]
        return normalize(c.vectors(np.arange(len(c.ids))).to(dev).flatten(1),dim=1)

    @lru_cache(1)
    def model(kind):
        obj=torch.load(SAVE/f'best_tree_{kind}.pt',weights_only=True,map_location='cpu',mmap=True)
        with torch.device('meta'):
            net=Tree(kind)
        net.load_state_dict(obj['ema'],assign=True)
        return net.eval().requires_grad_(False).to(device=dev)

    for d in range(8,0,-1):
        if d==3:
            gate=[r for r in rows if r['depth']==4 and r['split'] in ('valid','test') and r['variant']=='main']
            assert len(gate)==2
            extend=any(r['pool_top1_acc']<.95 or r['centered_slot_cos']<.82 or r['sonar_rougeL']<.65 for r in gate)
            write('depth_gate.json',dict(extend=extend,measurements=gate))
            if not extend:
                break
        for kind in KINDS:
            for split in ['test','valid']+(['native'] if d==4 else []):
                if split=='native' and kind!=KINDS[0]:
                    continue
                source='valid' if split=='native' else split
                root_cache={}
                for method,mode,steps,draws in options(d,split):
                    if kind!=KINDS[0] and (method,mode,steps,draws)!=('dp','semantic',20,1):
                        continue
                    det=kind=='det_12L'
                    k=1 if det else steps
                    variant=('det' if det else 'small' if kind==KINDS[1] else 'fixed' if method=='fixed'
                             else mode if mode!='semantic' else 'mean3' if draws==3 else f'k{k}' if k!=20 else 'main')
                    name=f'{split}_D{d}_{variant}'
                    if name in done:
                        continue
                    c=data[source,method]
                    ids=windows(c.offset,split,d)
                    idx=sample(c,ids)
                    if split=='test':
                        # Track the same leaves over D=1..8. Choose first 20 per conversation.
                        common=(c.offset[:-1,None]+np.arange(20)).ravel()
                        if np.isin(common,ids).all():
                            idx=np.searchsorted(ids.ravel(),common)
                    chosen=ids.flatten()[idx]
                    ref=[c.reference(i) for i in chosen]
                    zero=f'{split}_D{d}_{method}_zero'
                    if not (RUN/'samples'/(zero+'.json')).exists():
                        raw=c.vectors(chosen).to(dev)
                        direct=decode_blocks(codec,c,raw)
                        zero_row=text_metrics(ref,direct)
                        write('samples/'+zero+'.json',dict(ids=chosen.tolist(),original=ref,decoded=direct,metrics=zero_row))
                    else:
                        zero_row=read('samples/'+zero+'.json')['metrics']
                    # No retained matching table. All variants use the same scored targets.
                    if (method,mode) not in root_cache:
                        net=model(kind)
                        chunks=[]
                        for batch in np.array_split(ids,math.ceil(len(ids)/32)):
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                chunk=roots(net.compress,c.vectors(batch).to(dev),c.pad.to(dev),
                                            c.valid[batch].to(dev),mode,pool,42+len(chunks)*1000)
                            chunks.append(chunk)
                        root_cache[method,mode]=torch.cat(chunks)
                    root=root_cache[method,mode]
                    net=model(kind)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        y=torch.stack([net.decode.expand(root,d,k,42+j,1.) for j in range(draws)]).mean(0)
                    metrics,aligned=vector_metrics(c,ids,y,dev,candidates(source,method))
                    out=decode_blocks(codec,c,aligned[idx])
                    scores=text_metrics(ref,out)
                    row=dict(id=name,split=split,depth=d,variant=variant,kind=kind,steps=k,draws=draws,
                             tree=mode,chunk=method,trees=len(ids),leaves=ids.size,pool=len(c.ids),
                             zero_rougeL=zero_row['sonar_rougeL'],zero_bleu4=zero_row['sonar_bleu4'],
                             **metrics,**scores)
                    record(rows,row,name,dict(ids=chosen.tolist(),original=ref,decoded=out))
                    done.add(name)
    write('evaluation_done.json',dict(count=len(rows)))


if __name__=='__main__':
    import torch
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool,torch.inference_mode():
        evaluate(pool)
