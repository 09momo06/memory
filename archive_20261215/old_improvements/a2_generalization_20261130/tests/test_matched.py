import unittest
import torch
import torch.nn.functional as F
from improvements.a2_generalization_20261130.prepare import digest

class Matched(unittest.TestCase):
    def test_global_denominator_and_input_gradient(self):
        torch.manual_seed(9);model=torch.nn.Linear(3,4);decoder=torch.nn.Linear(4,7);decoder.requires_grad_(False)
        x=torch.randn(5,3);labels=torch.tensor([0,1,2,3,4]);weights=torch.tensor([5.,5.,1.,1.,1.])
        raw=model(x);nll=F.cross_entropy(decoder(raw),labels,reduction='none');correct=(nll*weights).sum()/weights.sum();gd=torch.autograd.grad(correct,list(model.parameters()))
        raw=model(x);g=torch.zeros_like(raw);v=0.;naive=0.
        for a,b in [(0,2),(2,5)]:
            nll=F.cross_entropy(decoder(raw[a:b]),labels[a:b],reduction='none');ce=(nll*weights[a:b]).sum()/weights[a:b].sum()
            coefficient=float(weights[a:b].sum()/weights.sum());g+=torch.autograd.grad(ce*coefficient,raw,retain_graph=True)[0];v+=float(ce)*coefficient;naive+=float(ce)/2
        gm=torch.autograd.grad(raw,list(model.parameters()),grad_outputs=g)
        for a,b in zip(gd,gm):torch.testing.assert_close(a,b)
        self.assertAlmostEqual(v,float(correct),places=6);self.assertGreater(abs(naive-v),.001)
    def test_independent_rng_does_not_change_base_plan(self):
        import numpy as np
        def generate(use_text):
            base=np.random.default_rng(8173);text=np.random.default_rng(4501);out=[]
            for i in range(20):
                src=base.random()<.25;idx=base.integers(8 if src else 4609,size=4).tolist();out.append([src,idx])
                if use_text:text.permutation(256)
            return digest(out)
        self.assertEqual(generate(False),generate(True))
