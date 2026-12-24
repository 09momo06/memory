"""Freeze hyperparameters on MSC only, then evaluate from D8 down to D1."""
import math
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from common import RUN,read,write,select_gpu
from semantic_tree import roots
from train import KINDS,SAVE,validate_depth

DEPTHS=list(range(8,0,-1))
C_DEPTHS=(1,2,3,4,6)
K_LIST=(1,5,10,20,50)

def windows(offset,split,d):
    width=2**d
    if split=='valid':
        # MSC has many very short dialogues. Preserve the historical stream protocol.
        size=min(int(offset[-1]//width),max(math.ceil(200/width),min(100,4096//width)))
        return np.arange(size*width).reshape(size,width)
    batch=[]
    extra=[]
    for a,b in zip(offset,offset[1:]):
        k=min((b-a)//width,1 if split=='native' else max(2,math.ceil(20/width)))
        batch.extend(np.arange(a,a+k*width).reshape(-1,width))
        if split=='test' and d>=7 and b-a>=256:
            extra.extend(np.arange(j,j+width) for j in range(a+width//2,b-width+1,width))
    if split=='native':
        batch=batch[:100]
    elif d>=7 and len(batch)<12:
        batch.extend(extra[:20-len(batch)])
        assert 12<=len(batch)<=20
    ids=np.stack(batch)
    assert ids.size>=200 and len(np.unique(ids[:,0]))==len(ids)
    conv=np.searchsorted(offset[1:],ids,side='right')
    assert (conv==conv[:,0:1]).all() and ids.max()<offset[-1]
    return ids

def options(d,split,kind):
    if kind=='diff_12L':
        yield 'main','dp','semantic',20
        if split=='native': return
        yield 'dps','dp','semantic',20
        for mode in ('chrono','random'):
            yield mode,'dp',mode,20
        if d in C_DEPTHS:
            for k in K_LIST:
                if k!=20: yield f'k{k}','dp','semantic',k
        if d in (2,3,4): yield 'fixed','fixed','semantic',20
    elif kind=='det_12L' and split!='native':
        for mode in ('semantic','chrono','random'):
            yield 'det' if mode=='semantic' else 'det_'+mode,'dp',mode,1
    elif kind=='diff_6L' and split!='native':
        yield 'small','dp','semantic',20

def select_blocks(c,split,method):
    depths=DEPTHS if method=='dp' and split!='native' else [4] if split=='native' else [2,3,4]
    plans={d:windows(c.offset,split,d) for d in depths}
    shared=sorted(set.intersection(*(set(i.ravel()) for i in plans.values())))
    rng=np.random.default_rng(123)
    result={}
    for d,ids in plans.items():
        unique,first=np.unique(ids,return_index=True)
        common=np.array(shared)
        if len(shared)<200:
            others=np.setdiff1d(unique,shared)
            targets=np.r_[common,rng.choice(others,200-len(shared),replace=False)]
        else:
            targets=np.random.default_rng(123).choice(common,200,replace=False)
        idx=first[np.searchsorted(unique,targets)]
        assert len(np.unique(ids.ravel()[idx]))==200
        result[d]=ids,idx
    return result

def calibrate(net,valid,pool,dev):
    import torch
    with torch.autocast('cuda',dtype=torch.bfloat16):
        def score(rule,eta):
            return validate_depth(net,valid,pool,dev,3,rule,eta)
        rules={rule:score(rule,0.) for rule in ('bansal','replace')}
        rule=max(rules,key=rules.get)
        scores={str(eta):score(rule,eta) for eta in (.02,.05,.10)}
        eta=float(max(scores,key=scores.get))
    result=dict(split='valid',depth=3,trees=12,steps=20,rules=rules,rule=rule,scores=scores,eta=eta)
    write('calibration.json',result)
    print('frozen',result,flush=True)
    return result

def evaluate(pool):
    import torch
    from torch.nn.functional import normalize
    from metrics import vector_metrics,decode_blocks,text_metrics
    from corpus import Corpus
    from model_tree_diff import Tree
    from sonar_codec import Decoder
    for kind in KINDS:
        assert read(kind+'_status.json')['step']==40000
    dev=select_gpu('evaluation')

    @lru_cache(1)
    def model(kind):
        obj=torch.load(SAVE/f'best_tree_{kind}.pt',weights_only=True,map_location='cpu',mmap=True)
        assert obj['kind']==kind and obj['step']>20000
        with torch.device('meta'):
            net=Tree(kind)
        net.load_state_dict(obj['ema'],assign=True)
        return net.eval().requires_grad_(False).to(device=dev)

    valid=Corpus('valid')
    if not (RUN/'calibration.json').exists():
        calibrate(model(KINDS[0]),valid,pool,dev)
    cal=read('calibration.json')
    assert cal['split']=='valid' and cal['eta'] in (.02,.05,.10)
    s0=read('step0_sonar_check.json')
    codec=Decoder(s0['decoder'],dev,s0['scale'])
    data={(s,m):valid if (s,m)==('valid','dp') else Corpus(s,m)
          for s in ('valid','test') for m in ('dp','fixed')}
    rows=read('measurements.json') if (RUN/'measurements.json').exists() else []
    (RUN/'samples').mkdir(exist_ok=True)
    done={r['id'] for r in rows}

    @lru_cache(None)
    def candidates(split,method):
        c=data[split,method]
        return normalize(c.vectors(np.arange(len(c.ids))).to(dev).flatten(1),dim=1)

    @lru_cache(None)
    def plan(split,method):
        c=data['valid' if split=='native' else split,method]
        return select_blocks(c,split,method)

    def decode(c,chosen,z):
        slots=decode_blocks(codec,c,z)
        texts=[[c.text[j] for j in c.ids[i] if j>=0] for i in chosen]
        ref=[' '.join(a) for a in texts]
        out=[' '.join(a) for a in slots]
        return dict(ids=chosen.tolist(),original=ref,decoded=out,original_slots=texts,decoded_slots=slots,
                    metrics=text_metrics(ref,out))

    for d in DEPTHS:
        for kind in KINDS:
            for split in ['test','valid']+(['native'] if d==4 else []):
                source='valid' if split=='native' else split
                root_cache={}
                for variant,method,mode,k in options(d,split,kind):
                    name=f'{split}_D{d}_{variant}'
                    if name in done: continue
                    c=data[source,method]
                    ids,idx=plan(split,method)[d]
                    chosen=ids.ravel()[idx]
                    zero=f'samples/{split}_D{d}_{method}_zero.json'
                    if not (RUN/zero).exists():
                        write(zero,decode(c,chosen,c.vectors(chosen).to(dev)))
                    baseline=read(zero)
                    assert chosen.tolist()==baseline['ids']
                    zero_row=baseline['metrics']
                    net=model(kind)
                    if (method,mode) not in root_cache:
                        chunks=[]
                        for batch in np.array_split(ids,math.ceil(len(ids)/32)):
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                chunks.append(roots(net.compress,c.vectors(batch).to(dev),c.pad.to(dev),
                                              c.valid[batch].to(dev),mode,pool,42+len(chunks)*1000))
                        root_cache[method,mode]=torch.cat(chunks)
                    root=root_cache[method,mode]
                    eta=cal['eta'] if variant=='dps' else 0.
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        y=net.decode.expand(root,d,k,compressor=net.compress if eta else None,
                                            eta=eta,rule=cal['rule'])
                    metrics,aligned=vector_metrics(c,ids,y,dev,candidates(source,method))
                    outputs=decode(c,chosen,aligned[idx])
                    counts=c.valid[ids].sum((1,2)).tolist()
                    row=dict(id=name,split=split,depth=d,variant=variant,kind=kind,steps=k,eta=eta,
                             tree=mode,chunk=method,trees=len(ids),leaves=ids.size,pool=len(c.ids),
                             unique_leaves=len(np.unique(ids)),sentences_mean=float(np.mean(counts)),
                             sentences_min=min(counts),sentences_max=max(counts),
                             zero_rougeL=zero_row['sonar_rougeL'],zero_bleu4=zero_row['sonar_bleu4'],
                             **metrics,**outputs['metrics'])
                    outputs.update(window_starts=ids[:,0].tolist(),sentences_per_root=counts)
                    write('samples/'+name+'.json',outputs)
                    rows.append(row)
                    write('measurements.json',rows)
                    print(time.ctime(),name,row['pool_top1_acc'],row['sonar_rougeL'],flush=True)
                    done.add(name)
    write('evaluation_done.json',dict(count=len(rows)))


if __name__=='__main__':
    import torch
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool,torch.no_grad():
        evaluate(pool)
