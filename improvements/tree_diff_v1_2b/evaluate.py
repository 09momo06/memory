"""All hyperparameters fixed on MSC before evaluating the frozen systems."""
import torch
from functools import lru_cache
import numpy as np
from common import RUN,PRIOR,read,write,select_gpu
from benchmark import Benchmark
from train_stage2 import restore,frozen,KINDS
from model_flow_diff import Refiner,BlindDecoder
from semantic_tree import windows,plan

DEPTHS=list(range(8,0,-1))
SPLITS=('test','valid')
STEPS=(1,5,10,20,50)
TEMPS=(0.,.15,.35,.60)
GUIDES=(0.,.05,.15,.30,.50)

def objective(r):
    return .25*(r['pool_top1_acc']+r['centered_slot_cos'])+.5*r['sonar_rougeL']


def grid(d):
    # variant, refiner, guidance, steps, chunk, topology
    for mode in ('semantic','chrono','random'):
        suffix='' if mode=='semantic' else '_'+mode
        yield 'base'+suffix,None,False,0,'dp',mode
        yield 'full'+suffix,'flow12',True,20,'dp',mode
    yield 'det','det12',False,1,'dp','semantic'
    yield 'flow','flow12',False,20,'dp','semantic'
    if d<=5:
        yield 'small','flow6',False,20,'dp','semantic'
        for k in STEPS:
            if k!=20: yield f'k{k}','flow12',False,k,'dp','semantic'
    if d in (2,3,4):
        yield 'fixed','flow12',True,20,'fixed','semantic'

class Systems:
    def __init__(self,dev):
        self.dev=dev
        self.base=frozen(dev)
        self.sigma=read('flow_residual_scales.json')['sigma']
        self.b=Benchmark(dev)

    @lru_cache(3)
    def refiner(self,kind):
        state=restore(kind+'.pt')
        assert state['step']==20000 and state['kind']==kind
        with torch.device('meta'): net=Refiner(kind)
        net.load_state_dict(state['ema'],assign=True)
        return net.eval().requires_grad_(False).to(self.dev)

    def encode(self,split,d,method='dp',mode='semantic',limit=None):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.b.roots(split,d,self.base.compress,method,mode,limit)

    def cell(self,root,split,d,variant,kind,tau,eta,k,method='dp',mode='semantic',limit=None):
        refiner=self.refiner(kind) if kind else None
        dec=BlindDecoder(self.base,refiner,self.sigma,tau,eta,k)
        y=dec.expand(root,d)
        pred=self.base.predict_slots(y)
        return self.b.score(split,d,variant,y,pred,method,mode,limit,tau=tau,eta=eta,steps=k)

    def calibrate(self):
        scores=read('grid.json') if (RUN/'grid.json').exists() else []
        roots={d:self.encode('valid',d,limit=12) for d in (3,4)}
        for tau in TEMPS:
            for eta in GUIDES:
                for d in (3,4):
                    if any((v['tau'],v['eta'],v['depth'])==(tau,eta,d) for v in scores):continue
                    r=self.cell(roots[d],'valid',d,f'cal_{tau}_{eta}','flow12',tau,eta,20,limit=12)
                    scores.append(r)
                    write('grid.json',scores)
        assert len(scores)==40 and all(r['split']=='valid' and r['trees']==12 and r['depth'] in (3,4) for r in scores)
        result=[]
        for tau in TEMPS:
            for eta in GUIDES:
                pair=[v for v in scores if v['tau']==tau and v['eta']==eta]
                assert len(pair)==2
                result.append(dict(tau=tau,eta=eta,score=sum(objective(v) for v in pair)/2))
        best=max(result,key=lambda r:r['score'])
        write('calibration.json',dict(best=best,grid=result))
        print('locked valid grid',best,flush=True)

    def evaluate(self):
        if not (RUN/'calibration.json').exists(): self.calibrate()
        p=read('calibration.json')['best']
        rows=[]
        for d in DEPTHS:
            for split in SPLITS:
                roots={}
                for variant,kind,guide,k,method,mode in grid(d):
                    target=RUN/f'samples/{split}_D{d}_{variant}.json'
                    if not target.exists():
                        if (method,mode) not in roots:
                            roots[method,mode]=self.encode(split,d,method,mode)
                        self.cell(roots[method,mode],split,d,variant,kind,p['tau'] if kind in KINDS[:2] else 0.,
                                  p['eta'] if guide else 0.,k,method,mode)
                    rows.append(read(target)['metrics'])
        write('evaluation.json',rows)

if __name__=='__main__':
    for kind in KINDS:
        assert read(kind+'.json')['step']==20000
    assert read('flow12.json')['parameters']==read('det12.json')['parameters']
    with torch.no_grad():
        Systems(select_gpu('evaluate')).evaluate()
