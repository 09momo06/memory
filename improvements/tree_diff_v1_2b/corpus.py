import numpy as np
import torch
from common import PRIOR,load


class Corpus:
    def __init__(self,split,method='dp'):
        norm=np.load(PRIOR/'sonar_norm_stats.npz')
        self.mu=torch.from_numpy(norm['mu'])
        self.sigma=float(norm['sigma'])
        self.pad=torch.from_numpy(norm['pad'])
        x,self.text,_=load(split)
        data=np.load(PRIOR/f'{split}_{method}.npz')
        self.ids=data['ids']
        self.offset=data['offset']
        self.valid=torch.from_numpy(self.ids>=0)
        self.z=torch.empty(len(x)+1,1024)
        np.subtract(x,norm['mu'],out=self.z[:-1].numpy())
        self.z[:-1].div_(self.sigma)
        self.z[-1]=self.pad

    def vectors(self,idx):
        return self.z[torch.as_tensor(self.ids[idx],dtype=torch.long)]

    def reference(self,i):
        return ' '.join(self.text[j] for j in self.ids[i] if j>=0)
