import torch
import torch.nn.functional as F

def vector_loss(pred,target,observed,transform,missing=True,gamma=1.):
    if missing:
        weights=(~observed).expand_as(pred)
        miss=(F.smooth_l1_loss(pred,target,reduction='none')*weights).sum()/weights.sum().clamp_min(1)
    else:miss=pred.sum()*0
    raw,gold=transform.from_u(pred),transform.from_u(target)
    mse=F.mse_loss(raw,gold);cos=(1-F.cosine_similarity(raw,gold,dim=-1)).mean()
    return miss+mse+gamma*cos,dict(missing=miss,raw_mse=mse,raw_cosine=cos)
