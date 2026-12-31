from protocol import *
from model_router import CrossSpaceMultiFacetRouter
from sonar_codec import Decoder
from wavelet_ortho import basis
from reader_protocol import _rouge_tokens
from pathlib import Path

def router(path,dev):
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    model=CrossSpaceMultiFacetRouter()
    model.load_state_dict(ck['ema'])
    print(path,ck['step'],ck['score'])
    return model.eval().requires_grad_(False).to(dev)

def qcache(data,dev):
    cached=np.load(PREV/'bge_locomo_queries.npy',mmap_mode='c')
    assert cached.shape==(1986,1024)
    # Before the dev lock, only the dev prefix is indexed and transferred.
    return F.normalize(torch.from_numpy(cached[:len(data.questions)]).float().to(dev))

def writer(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w') as f:
        for r in rows: print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f)
    tmp.replace(file)

def output(key,model,k):
    path=RUN/'evaluation'
    path.mkdir(exist_ok=True)
    c,d,t=key
    return path/f'{model}_{c}_{d}_{t}_{k}.jsonl'

def gold_metrics(data,key,qi,coords,decoded):
    k=len(decoded)
    values,hits=data.retrieval(key,qi,coords)
    rows=data.eval_leaf_ids[key].reshape(-1,4)
    correct=total=0
    for j,block in zip(coords[:k],decoded):
        targets=[data.text[s].partition(':')[0] for s in rows[j] if s>=0]
        guess=re.findall(r"(?:^|\s)([A-Za-z][A-Za-z'-]*):",block)
        correct+=sum(u==v for u,v in zip(targets,guess))
        total+=len(targets)
    answer=data.questions[qi].get('answer')
    words=set(_rouge_tokens(' '.join(map(str,answer)) if isinstance(answer,list) else str(answer or '')))-ENGLISH_STOP_WORDS
    tokens=set(_rouge_tokens(' '.join(decoded)))
    token_hit=len(words&tokens)/len(words) if words and data.questions[qi]['category']!=5 else None
    return dict(r5=values['r5'],r8=values['r8'],speaker_hits=correct,speaker_total=total,answer_token=token_hit)

def records(data,key,model,k,coords,decoded,trace):
    c,d,topo=key
    if key not in data.headers:data.header(key,data.eval_leaf_ids[key])
    rows=[]
    for qi,ids,blocks,path in zip(data.qids[c],coords,decoded,trace,strict=True):
        assert len(blocks)==k and len(ids)==8
        memory=data.memory(key,ids[:k],blocks)
        rows.append(dict(qi=qi,conv=c,d=d,topology=topo,group=model,K=k,coords=ids,decoded=blocks,
                         trace=path,memory=memory,down=8*d,**gold_metrics(data,key,qi,ids,blocks)))
    writer(output(key,model,k),rows)
    print(time.ctime(),key,model,k,len(rows))

class BlindText:
    def __init__(self,data,dev,*,decode_batch=384):
        self.decode_batch=decode_batch
        config=read(PRIOR/'step0_sonar_check.json')
        self.model=Decoder(config['decoder'],dev,config['scale'])
        self.model.model.half()
        self.u=basis().to(dev)
        self.sigma=data.sigma
        self.mu=data.mu.to(dev)
    @torch.no_grad()
    def __call__(self,x,mask):
        e=((x[mask]@self.u.T)*self.sigma+self.mu).cpu().numpy()
        # Group only exactly identical output vectors during text generation.
        keys={}
        order=[keys.setdefault(x.tobytes(),j) for j,x in enumerate(e)]
        unique=list(keys.values())
        pred={}
        i=0
        while i<len(unique):
            ids=unique[i:i+self.decode_batch]
            try:
                sentences=self.model(e[ids])
            except torch.cuda.OutOfMemoryError:
                if self.decode_batch<=384 or len(ids)<=384:
                    raise
                self.decode_batch=384
                print(time.ctime(),'SONAR OOM, retrying at batch 384',flush=True)
            else:
                pred.update(zip(ids,sentences,strict=True))
                i+=len(ids)
                continue
            # Drop the failed generation's traceback before releasing CUDA blocks.
            torch.cuda.empty_cache()
        out=np.full(mask.shape,'',dtype=object)
        out[mask.cpu().numpy()]=[pred[i] for i in order]
        return [[' '.join(s for s in leaf if s) for leaf in row] for row in out]
