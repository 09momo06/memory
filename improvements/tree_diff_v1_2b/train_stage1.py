"""Read-only data access, training helpers, and checkpoint validation."""
import math
import torch
import numpy as np
from torch.nn import functional as F
from common import RUN,PRIOR,read,write,select_gpu
from semantic_tree import path
SAVE=RUN/'checkpoints'

def checkpoint(name,obj):
    tmp=SAVE/(name+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(SAVE/name)

def restore(name):
    return torch.load(SAVE/name,weights_only=True,mmap=True,map_location='cpu')

class Train:
    def __init__(self):
        data=np.load(PRIOR/'train_dp.npz')['ids']
        self.order=np.load(path('train',8))['order'].ravel()
        self.idx=torch.from_numpy(data).long()
        self.w=torch.from_numpy(np.load(RUN/'w_train.npy',mmap_mode='c'))
    def sample(self,rng,d,b):
        ids=self.order.reshape(-1,2**d)
        return ids[rng.integers(len(ids),size=b)].ravel()

def rate(step,total):
    return 2e-4*min(step/1000,1.)*(.5+.5*math.cos(math.pi*max(0,step-1000)/(total-1000)))

def optimize(net,ema,opt,loss):
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=True,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.001)
    return grad

def stage1_gate(status=None,ck=None):
    """Evaluate all criteria on the very same winning EMA, never per-depth maxima."""
    if status is None: status=read('stage1.json')
    history=status['history']
    assert status['step']==25000 and [v['step'] for v in history]==list(range(0,25001,2500))
    for v in history:
        assert abs(v['score']-sum(v['cos'][str(d)] for d in (2,3,4))/3)<1e-10
    start=history[0]
    best=max(history,key=lambda v:v['score'])
    if ck is None: ck=restore('best_haar_tree.pt')
    assert start['exact'] and start['thresholds']
    assert ck['step']==best['step'] and ck['score']==status['best']==best['score']
    gains=dict(mean=best['score']-start['score'],D3=best['cos']['3']-start['cos']['3'],
               D4=best['cos']['4']-start['cos']['4'])
    required=dict(mean=.03,D3=.02,D4=.07)
    assert abs(status['gain']-gains['mean'])<1e-10
    assert best['score']>start['score']+required['mean'],gains
    assert best['cos']['3']>start['cos']['3']+required['D3'],gains
    assert best['cos']['4']>start['cos']['4']+required['D4'],gains
    return dict(passed=True,selected_step=best['step'],gains=gains,strict_lower_bounds=required,updates=status['step'])

