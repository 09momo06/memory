"""The evaluator owns the truth mapping. It is never a field of the tree decoder."""
from common import *
from forest_builder import *
from itertools import islice
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from reader_protocol import _rouge_tokens,_rouge_l
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def questions(dev):
    out=[]
    with (DATA/'locomo_qa_blocks.jsonl').open() as inp:
        for line in inp:
            if dev and int(re.search(r'"conv"\s*:\s*(\d+)',line)[1])>=5:
                break
            out.append(json.loads(line))
    assert sum(bool(q['sent_ids']) for q in out)==(995 if dev else 1974)
    if not dev:
        assert len(out)==1986 and sum(bool(q['sent_ids']) and q['conv']>=5 for q in out)==979
        assert sum(q['category']==5 for q in out)==446
        assert sum(q['category']==5 and bool(q['sent_ids']) for q in out)==445
        assert all(q['split']==('dev' if q['conv']<5 else 'test') for q in out)
    return out

class Evaluator:
    def __init__(self,dev):
        assert read('router.json')['pass'] and (RUN/'calibration.json').exists()
        if not dev: assert (RUN/'locked.json').is_file()
        self.dev=dev
        self.questions=questions(dev)
        self.convs=range(5 if dev else 10)
        self.qids={c:[i for i,q in enumerate(self.questions) if q['conv']==c and q['sent_ids']] for c in self.convs}
        with (DATA/'test_convs.jsonl').open() as f:
            self.text=[s for line in islice(f,len(self.convs)) for s in json.loads(line)]
        a=np.load(PRIOR/'test_dp.npz')
        self.offset=a['offset'][:len(self.convs)+1]
        self.ids=a['ids'][:self.offset[-1]]
        assert self.ids.max()<len(self.text)
        stats=np.load(PRIOR/'sonar_norm_stats.npz')
        self.mu=torch.from_numpy(stats['mu'])
        self.sigma=float(stats['sigma'])
        e=torch.from_numpy(np.load(DATA/'test_emb.npy',mmap_mode='c')[:len(self.text)])
        self.z=torch.cat(((e-self.mu)/self.sigma,torch.from_numpy(stats['pad'])[None]))
        self.date={}
        if not dev:
            for b in read(DATA/'locomo_block_time.json')['blocks']:
                for j,s in enumerate(b['sentence_sessions']):
                    self.date[16*b['block']+j]=(int(s),b['sessions'][str(s)].split(' on ')[-1].replace(',',''))
        self.eval_leaf_ids={}
        self.headers={}
        self.date_dict={}
        self.logical={}

    def build(self):
        u=topics(self.z.numpy(),self.ids)
        jobs={}
        # CPU-only Blossom finishes before allocating the GPU.
        with ProcessPoolExecutor(max_workers=10) as pool:
            for c in self.convs:
                a,b=self.offset[c:c+2]
                for d in ([3] if self.dev else [2,3,4]):
                    for topo in (['semantic'] if self.dev else ['semantic','chrono','random']):
                        jobs[c,d,topo]=pool.submit(arrange,u[a:b],c,d,topo)
            for key,job in jobs.items():
                c,d,topo=key
                a,b=self.offset[c:c+2]
                order=job.result()
                ids=pack(self.ids[a:b],order)
                self.eval_leaf_ids[key]=ids
                # Date indices are constructed only by the reader input stage.
                print(time.ctime(),key,len(ids))

    def header(self,key,ids):
        hdr=np.zeros(ids.shape[:2],np.uint16)
        dictionary={}
        for i,s in enumerate(ids[:,:,0].ravel()):
            if s<0: continue
            session,date=self.date[int(s)]
            idx=session+1
            assert 0<idx<65536
            hdr.flat[i]=idx
            dictionary[idx]=date
        self.headers[key]=hdr
        self.date_dict[key]=dictionary

    def refs(self,c):
        a,b=self.offset[c:c+2]
        return [' '.join(self.text[s] for s in row if s>=0) for row in self.ids[a:b]]

    def memory(self,key,coord,text):
        # Order using only the packed date header, then causal path order.
        head=self.headers[key].reshape(-1)
        pairs=sorted(zip(coord,text),key=lambda p:(int(head[p[0]]),p[0]))
        return '\n'.join('[Session Date: '+self.date_dict[key].get(int(head[i]),'Unknown')+']\n'+s for i,s in pairs if s)

    def retrieval(self,key,qid,coord):
        rows=self.eval_leaf_ids[key].reshape(-1,4)
        gold=set(self.questions[qid]['sent_ids'])
        sets=[set(row.tolist())-{ -1 } for row in rows[coord]]
        hits=[i for i,s in enumerate(sets) if s&gold]
        n=len(set(np.nonzero(np.isin(rows,list(gold)))[0]))
        values={f'r{k}':len(gold.intersection(set().union(*sets[:k])))/len(gold) for k in (1,3,5,8,10)}
        values.update(leaf1=float(0 in hits),leaf5=sum(h<5 for h in hits)/max(n,1))
        return values,hits

    def fidelity(self,key,qid,coord,decoded,hits,cos):
        gold=self.questions[qid].get('answer')
        answer=' '.join(map(str,gold)) if isinstance(gold,list) else str(gold if gold is not None else '')
        words=set(_rouge_tokens(answer))-ENGLISH_STOP_WORDS
        token_hit=len(words&set(_rouge_tokens(' '.join(decoded))))/len(words) if words and self.questions[qid]['category']!=5 else None
        rouge=[]; numbers=[]; centered=[]
        for h in hits:
            if h>=len(decoded): continue
            ids=self.eval_leaf_ids[key].reshape(-1,4)[coord[h]]
            a=_rouge_tokens(' '.join(self.text[i] for i in ids if i>=0))
            b=_rouge_tokens(decoded[h])
            rouge.append(_rouge_l(b,a))
            z=Counter(t for t in a if t.isdigit())
            if z: numbers.append(sum((z&Counter(b)).values())/sum(z.values()))
            centered.append(cos[h])
        return dict(answer_token=token_hit,rouge=rouge,number=numbers,cos=centered)
