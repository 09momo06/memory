from common import *
from transformers import NllbTokenizer
import re
from concurrent.futures import ProcessPoolExecutor

def setup():
    global tok
    tok=NllbTokenizer.from_pretrained(CACHE/read(PRIOR/'step0_sonar_check.json')['decoder'],src_lang='eng_Latn',local_files_only=True)

def chunk(texts):
    rows=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
    counts=np.bincount(np.fromiter((x for row in rows for x in row),dtype='i'),minlength=256206)
    ids=np.full((len(rows),48),1,dtype='i')
    for j,row in enumerate(rows):
        r=[256047]+row[:46]+[2]
        ids[j,:len(r)]=r
    return ids,counts

def main():
    setup()
    assert tok.encode('')==[256047,2] and tok.pad_token_id==1
    table=[tok.convert_ids_to_tokens(i).lstrip('▁') for i in range(len(tok))]
    numeric=np.zeros(256206,bool)
    cap=numeric.copy()
    numeric[:len(tok)]=[bool(re.search('[0-9]',s)) for s in table]
    cap[:len(tok)]=[bool(re.match('[A-Z][a-zA-Z]',s)) for s in table]
    train=read(DATA/'train_sents.json')
    aug=read('aug_sents.json')
    with ProcessPoolExecutor(10) as pool:
        for name,source in [('train',train),('aug',aug)]:
            counts=np.zeros(256206,dtype='int64')
            ids=np.empty((len(source),48),dtype='i')
            for i,(a,c) in enumerate(pool.map(chunk,(source[i:i+1024] for i in range(0,len(source),1024)))):
                ids[1024*i:1024*i+len(a)]=a
                counts+=c
            if name=='train':
                info=np.clip(-np.log(np.maximum(counts,1)/counts.sum()),1.5,12.)
                focal=info*(1+(numeric|cap).astype(float))
                focal[[1,256047]]=0
                np.save(RUN/'token_weight.npy',focal.astype('f'))
                np.save(RUN/'token_count.npy',counts)
            np.save(RUN/(name+'_tokens.npy'),ids)
            content=[s.partition(':')[2] for s in source]
            entity=np.array([bool(re.search(r'\d|\S\s+\b[A-Z][a-z]+',s)) for s in content])
            short=np.array([len(s.split())<6 for s in content])&~entity
            den=focal[ids].sum(1)/np.sqrt((ids!=1).sum(1))
            if name=='train':
                lo,hi=0.,1.
                for _ in range(60):
                    scale=(lo+hi)/2
                    mean=np.where(short,.4,np.clip(den*scale,np.where(entity,2.,.4),3.)).mean()
                    if mean>1: hi=scale
                    else: lo=scale
            sal=np.where(short,.4,np.clip(den*scale,np.where(entity,2.,.4),3.)).astype('f')
            if name=='train': assert abs(sal.mean()-1)<1.e-5,sal.mean()
            np.save(RUN/(name+'_sal.npy'),sal)
            stats=dict(n=len(sal),scale=scale,mean=float(sal.mean()),min=float(sal.min()),max=float(sal.max()),entities=int(entity.sum()),short=int(short.sum()))
            print(name,stats)
            write(name+'_sal.json',stats)
if __name__=='__main__': main()
