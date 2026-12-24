import hashlib,json,time,sys,contextlib
from pathlib import Path
import numpy as np
import torch

def read(p):
    with open(p) as f:return json.load(f)

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def jsonl(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,'x') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')

def rows(p):
    with open(p) as f:return [json.loads(x) for x in f]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def tensor_sha(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def norm(grads):return float(sum(float(g.detach().square().sum()) for g in grads if g is not None)**.5)

def finite_grad(model):
    return all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)

def latest(run,stage):
    dirs=sorted((Path(run)/stage).glob('*/status.json'))
    if not dirs or read(dirs[-1])['status']!='PASS':raise RuntimeError(f'Prerequisite {stage} missing/failed')
    return dirs[-1].parent

class Tee:
    def __init__(self,base,log):self.base,self.log=base,log
    def write(self,s):self.base.write(s);self.log.write(s);self.log.flush()
    def flush(self):
        self.base.flush()
        if not self.log.closed:self.log.flush()
    def close(self):self.flush()
    def isatty(self):return False
