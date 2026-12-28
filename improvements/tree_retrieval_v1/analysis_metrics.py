"""Post-hoc paired tests respect the conversation sampling unit."""
import numpy as np
import itertools
import json
from collections import defaultdict
from common import RUN

def compare(groups,split):
    result=[]
    for d in (3,4):
        for alt in ('chrono','random'):
            a={i['qi']:i for i in groups[d,'steiner']}
            b={i['qi']:i for i in groups[d,alt]}
            for metric,cat in [('r5',0),('r5',1),('f1',0)]:
                by=defaultdict(list)
                for j,r in a.items():
                    if (split=='Test' and r['conv']<5) or (cat and r['category']!=cat) or r[metric] is None:
                        continue
                    by[r['conv']].append(r[metric]-b[j][metric])
                n=sum(map(len,by.values()))
                diff=np.array([sum(v) for v in by.values()])/n
                signs=np.array(list(itertools.product([-1,1],repeat=len(diff))))
                p=np.mean(np.abs(signs@diff)>=abs(diff.sum())-1.e-10)
                result.append(dict(d=d,other=alt,metric='multi_r5' if cat else metric,delta=float(diff.sum()),n=n,
                                   wins=int(sum(diff>0)),convs=len(diff),p=float(p)))
    return result

def account():
    """Oracle re-splits every hit root before running the complete 20-step solver."""
    file=RUN/'per_query_predictions.jsonl'
    tmp=file.with_suffix('.tmp')
    with file.open() as f, tmp.open('w') as out:
        for line in f:
            r=json.loads(line)
            r.setdefault('routing_splits',r['num_down_splits'])
            r['extra_splits']=r['num_flow_leaves']//(1<<r['d'])*((1<<r['d'])-1) if r['method']=='oracle' else 0
            r['num_down_splits']=r['routing_splits']+r['extra_splits']
            r['split_pct']=100*r['num_down_splits']/r['full_splits'] if r['d'] else None
            r['flow_pct']=100*r['num_flow_leaves']/r['full_leaves']
            print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=out)
    tmp.replace(file)
