import unittest
import torch
import torch.nn.functional as F
class Gradient(unittest.TestCase):
    def test_microbatch_input_VJP_equals_direct_model_backprop(self):
        torch.manual_seed(13);m=torch.nn.Linear(3,4);d=torch.nn.Linear(4,7);d.requires_grad_(False)
        x=torch.randn(6,3);labels=torch.tensor([0,1,2,3,4,5]);weights=torch.tensor([5.,1,5,1,1,5])
        y=m(x);loss=(F.cross_entropy(d(y),labels,reduction='none')*weights).sum()/weights.sum()+y.square().mean()
        direct=torch.autograd.grad(loss,list(m.parameters()))
        y=m(x);g=torch.zeros_like(y)
        for i in range(0,6,2):
            ce=(F.cross_entropy(d(y[i:i+2]),labels[i:i+2],reduction='none')*weights[i:i+2]).sum()/weights.sum()
            g+=torch.autograd.grad(ce,y)[0]
        torch.autograd.backward([y.square().mean(),y],[torch.ones(()),g])
        for actual,expected in zip(m.parameters(),direct):torch.testing.assert_close(actual.grad,expected)
