import torch,math
from torch import nn
from common import OLD

def basis():
    return torch.load(OLD/'pca.pt',weights_only=True,map_location='cpu')[0].float()

class Wavelet(nn.Module):
    def __init__(self):
        super().__init__()
        data=torch.load(OLD/'kl.pt',weights_only=True,map_location='cpu')
        keep=data['active_indices']
        assert torch.equal(data['energies'].argsort(dim=1,descending=True,stable=True)[:,:1024],keep)
        all_idx=torch.arange(2048).expand(8,-1)
        drop=all_idx[torch.ones_like(all_idx,dtype=torch.bool).scatter_(1,keep,False)].view(8,1024)
        order=torch.cat((keep,drop),1)
        assert torch.equal(order.sort(1).values,all_idx)
        self.register_buffer('order',order)
        self.register_buffer('inverse_order',order.argsort(1))

    def forward(self,a,b,l):
        h=torch.cat((a+b,a-b),dim=-1)*math.sqrt(.5)
        return torch.cat(h.index_select(-1,self.order[l]).chunk(2,-1),dim=1)

    def inverse(self,x,l):
        m,d=torch.cat(x.chunk(2,1),-1).index_select(-1,self.inverse_order[l]).chunk(2,-1)
        return (m+d)*math.sqrt(.5),(m-d)*math.sqrt(.5)
