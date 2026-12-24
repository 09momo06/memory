import json,hashlib,time,contextlib,traceback,sys
from pathlib import Path
from .frozen_previous.util import read,write,rows,jsonl,sha,latest,Tee
PRIOR='20261130_110733'
GROUPS=['seen_template_seen_entity','seen_template_unseen_entity','unseen_template_seen_entity','unseen_template_unseen_entity']
VARIANTS=['SONAR_full','PCA_chain_zero','A2_CE250','A2_CE500','PCA128','PCA256','PCA512','PCA1024']
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def csvwrite(p,rs):
    import csv
    with open(p,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def table(rs):
    keys=list(rs[0]);out=['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']
    for r in rs:out.append('| '+' | '.join('NA' if r[k] is None else f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]).replace('|','\\|').replace('\n',' ') for k in keys)+' |')
    return '\n'.join(out)
def prior(ctx):return ctx.root/'runs/a2_generalization'/PRIOR
