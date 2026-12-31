from common import *
import torch
from wavelet_ortho import basis
from model_split_flow import SplitFlowNet

def weights(file):
    return torch.load(file,map_location='cpu',weights_only=True,mmap=True)

def frozen(dev):
    meta=read('training.json')
    assert meta['step']==24000 and len(meta['history'])==12
    state=weights(RUN/'checkpoints/best_split_flow.pt')
    net=SplitFlowNet()
    net.load_state_dict(state['ema'],strict=True)
    assert meta['best_step']==state['step']
    return net.to(dev).requires_grad_(False).eval(),state['scales']+[1.]*4

def locked():
    return read('calibration.json')['best']
