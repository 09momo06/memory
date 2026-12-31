"""Scoring only. Count identities within a conversation to avoid merging namesakes."""
from common import *
from collections import defaultdict
from evaluate_depth import prefix

def audit(depth):
    offset=np.load(PRIOR/'test_dp.npz')['offset']
    detail=[]
    for d in range(1,9):
        for model,dir in [('linear',OLD),('base',FLOW),('full',FLOW),('inverse',RUN),('dps',RUN)]:
            item=read(dir/f'samples/test_D{d}_{model}.json')
            counts=defaultdict(list)
            for i,ref,out in zip(item['ids'],item['original_slots'],item['decoded_slots'],strict=True):
                c=int(np.searchsorted(offset,i,'right')-1)
                for slot,s in enumerate(ref):
                    name=prefix(s)
                    if name:counts[c,name].append(int(slot<len(out) and prefix(out[slot])==name))
            assert len(counts)==20
            hits=sum(map(sum,counts.values()))
            total=sum(map(len,counts.values()))
            row=depth['test',d,model]
            assert (hits,total)==(row['speaker_hit'],row['speaker_total'])
            row.update(speaker_macro=float(np.mean([np.mean(v) for v in counts.values()])),speakers=len(counts))
            for (c,name),values in sorted(counts.items()):
                detail.append(dict(d=d,model=model,conv=c,speaker=name,n=len(values),hits=sum(values),em=sum(values)/len(values)))
    return detail
