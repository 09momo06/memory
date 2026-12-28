import torch
from common import OLD,FLOW,PRIOR,read,RUN
from model_haar_tree import HaarTree
from model_flow_diff import Refiner

def weights(file):
    return torch.load(file,map_location='cpu',weights_only=True,mmap=True)

def basis():
    return weights(OLD/'pca.pt')[0].float()

def frozen(kind,device):
    path=(FLOW if kind=='flow12' else OLD)/'checkpoints'/(kind+'.pt')
    ck=weights(path)
    state=ck['ema']
    with torch.device('meta'):
        model=HaarTree(state['indices']) if kind=='best_haar_tree' else Refiner(kind)
    model.load_state_dict(state,strict=True,assign=True)
    if isinstance(model,HaarTree):
        kl=weights(OLD/'kl.pt')
        assert torch.equal(state['indices'],kl['indices'])
    print(path,ck['step'])
    return model.eval().requires_grad_(False).to(device)

def scales():
    return read(FLOW/'flow_residual_scales.json')['sigma']
