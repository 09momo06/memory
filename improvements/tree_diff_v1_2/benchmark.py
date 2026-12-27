"""Use saved Step 1.1 windows and text targets. Pairing is confined to encoding."""
import time
import numpy as np
import torch
from functools import lru_cache
from torch.nn.functional import normalize
from common import RUN,PRIOR,write,read,select_gpu
from corpus import Corpus
from semantic_tree import path,plan,windows
from haar_basis import compress,expand,linear_index
from metrics import vector_metrics,decode_blocks,text_metrics

def basis(device):
    return torch.load(RUN/'pca.pt',weights_only=True,map_location='cpu')[0].float().to(device)

def kl(device):
    return torch.load(RUN/'kl.pt',weights_only=True,map_location='cpu')['indices'].to(device)

def samples(split,d,method,limit=None):
    ids=windows(split,d,method)[:limit]
    chosen=plan(split,d,method)['ids'] if limit is None else ids.flatten().tolist()
    unique,first=np.unique(ids,return_index=True)
    idx=first[np.searchsorted(unique,chosen)]
    assert ids.ravel()[idx].tolist()==chosen
    return ids,idx

class Benchmark:
    def __init__(self,dev):
        from sonar_codec import Decoder
        self.dev=dev
        self.u=basis(dev)
        s0=read(PRIOR/'step0_sonar_check.json')
        self.codec=Decoder(s0['decoder'],dev,s0['scale'])

    @lru_cache(None)
    def data(self,split,method):
        c=Corpus(split,method)
        pool=normalize(c.vectors(np.arange(len(c.ids))).to(self.dev).flatten(1),dim=1)
        return c,pool

    @torch.no_grad()
    def roots(self,split,d,encoder,method='dp',mode='semantic',limit=None):
        c,_=self.data(split,method)
        order=np.load(path(split,d,method,mode))['order'][:limit]
        roots=[]
        for batch in np.array_split(order,max(1,(order.size+511)//512)):
            # Preserve the same FP32 PCA transform as the Stage 1 validation set.
            with torch.autocast(self.u.device.type,enabled=False):
                x=c.vectors(batch).to(self.dev)@self.u
            roots.append(encoder(x,d))
        root=torch.cat(roots)
        assert root.shape==(len(order),4,1024)
        return root

    @torch.no_grad()
    def score(self,split,d,variant,y,pred=None,method='dp',mode='semantic',limit=None,**params):
        ids,idx=samples(split,d,method,limit)
        c,pool=self.data(split,method)
        chosen=ids.ravel()[idx]
        stats,aligned,m=vector_metrics(c,ids,y.float()@self.u.T,self.dev,pool,pred)
        decoded=decode_blocks(self.codec,c,aligned[idx],m[idx])
        ref=[[c.text[j] for j in c.ids[i] if j>=0] for i in chosen]
        scores=text_metrics([' '.join(t) for t in ref],[' '.join(t) for t in decoded])
        name=f'{split}_D{d}_{variant}'
        counts=c.valid[ids].sum((1,2))
        item=dict(id=name,split=split,depth=d,variant=variant,chunk=method,tree=mode,trees=len(ids),
                  leaves=ids.size,pool=len(c.ids),sentences_mean=float(counts.float().mean()),texts=len(ref),
                  **stats,**scores,**params)
        if limit is None:
            old=plan(split,d,method)
            assert old['original_slots']==ref and old['sentences_per_root']==counts.tolist()
            write(f'samples/{name}.json',dict(ids=chosen.tolist(),window_starts=ids[:,0].tolist(),
                  original_slots=ref,decoded_slots=decoded,metrics=item))
        print(time.ctime(),name,*(round(item[k],5) for k in ['pool_top1_acc','centered_slot_cos','sonar_rougeL']),flush=True)
        return item

@torch.no_grad()
def linear():
    assert len(read('static.json'))==55 and read('basis.json')['cascade_and_linear_pca']
    dev=select_gpu('linear')
    b=Benchmark(dev)
    idx=linear_index().to(dev)
    rows=[]
    for d in range(8,0,-1):
        for split in ('test','valid'):
            file=RUN/f'samples/{split}_D{d}_linear.json'
            if not file.exists():
                root=b.roots(split,d,lambda x,n:compress(x,n,idx))
                y=expand(root,d,idx)
                b.score(split,d,'linear',y)
            rows.append(read(file)['metrics'])
    assert len(rows)==16
    write('linear.json',rows)

if __name__=='__main__': linear()
