import numpy as np
import torch
from torch import nn

class Transform(nn.Module):
    def __init__(self, mu, sigma, pca_mu, U, lam):
        super().__init__()
        for key,value in dict(mu=mu,sigma=sigma,pca_mu=pca_mu,U=U,scale=np.sqrt(lam)).items():
            self.register_buffer(key,torch.as_tensor(np.array(value,copy=True),dtype=torch.float32))
    @classmethod
    def load(cls,data,device='cpu'):
        p=np.load(data/'ops/pca.npz')
        return cls(np.load(data/'mu.npy'),np.load(data/'sigma.npy'),p['mu'],p['U'],p['lam']).to(device)
    def raw(self,y): return y*self.sigma+self.mu
    def to_z(self,m): return (m-self.pca_mu)@self.U
    def to_u(self,m): return self.to_z(m)/self.scale
    def from_z(self,z): return z@self.U.T+self.pca_mu
    def from_u(self,u): return self.from_z(u*self.scale)
