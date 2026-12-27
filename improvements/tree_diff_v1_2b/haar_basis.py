"""Train-only eigensystem and KL energy allocation. Orthogonal arithmetic stays outside AMP."""
import math,time
import torch
import numpy as np
from common import RUN,PRIOR,DATA,write,read
from semantic_tree import path
from torch.nn import functional as F
S=math.sqrt(.5)

def haar(kids):
    a,b=kids.reshape(-1,8,1024).chunk(2,dim=1)
    return torch.cat((a+b,a-b),dim=-1)*S

def fold(kids,index):
    return haar(kids).index_select(-1,index)

def unfold(parent,index):
    h=parent.new_zeros((*parent.shape[:-1],2048)).index_copy_(-1,index,parent)
    a,b=h.chunk(2,dim=-1)
    return torch.cat((a+b,a-b),dim=-2)*S

def linear_index():
    return torch.stack((torch.arange(512),torch.arange(512)+1024),dim=-1).flatten().repeat(8,1)

def compress(x,d,indices):
    for l in range(d):
        x=fold(x,indices[l])
    return x

def expand(root,d,indices):
    x=root
    for l in reversed(range(d)):
        x=unfold(x,indices[l]).reshape(-1,4,1024)
    return x.view(len(root),2**d,4,1024)

