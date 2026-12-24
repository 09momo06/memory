import unittest
import torch
from improvements.dmem_followup_20261206.section4_objectives import ce_gradient,ranking_gradient
from improvements.dmem_followup_20261206.frozen.frozen_diagnosis.frozen_previous.frozen_diag.spans import CATEGORIES

class DummyBridge:
    def inspect(self,r):return {'actual_weights':[0.]+[1.]*r['tokens']}
    def token_loss(self,raw,rs):
        n=max(r['tokens'] for r in rs);w=torch.tensor([[1. if i<r['tokens'] else 0. for i in range(n)] for r in rs],dtype=raw.dtype)
        target=torch.tensor([r['target'] for r in rs],dtype=raw.dtype)
        nll=(raw[:,0]-target).square()[:,None].expand(-1,n)
        return nll,w,{c:w.bool() for c in CATEGORIES}
    def weighted_ce(self,raw,rs,policy='ordinary',return_details=False):
        nll,w,m=self.token_loss(raw,rs);ce=(nll*w).sum()/w.sum();return (ce,nll,w,m) if return_details else ce

class ObjectivesTests(unittest.TestCase):
    def test_unequal_token_counts_global_normalization_and_subset(self):
        b=DummyBridge();raw=torch.linspace(-1,1,256,dtype=torch.float64)[:,None].requires_grad_(True);rs=[dict(tokens=2+i%9,target=(i%5)/4) for i in range(256)];order=list(reversed(range(256)))
        for count in [8,256]:
            ce,g,_=ce_gradient(raw,rs,b,order,count);ids=order[:count];direct=b.weighted_ce(raw[ids],[rs[i] for i in ids]);gd=torch.autograd.grad(direct,raw)[0]
            self.assertAlmostEqual(ce,float(direct),places=10);torch.testing.assert_close(g,gd,rtol=1e-12,atol=1e-12)
        micro_means=sum(float(b.weighted_ce(raw[order[s:s+8]],[rs[i] for i in order[s:s+8]])) for s in range(0,256,8))/32
        self.assertGreater(abs(micro_means-ce),1e-5)
    def test_rank_gradient_matches_direct_mean(self):
        b=DummyBridge();raw=torch.linspace(-.3,.7,256,dtype=torch.float64)[:,None].requires_grad_(True);rs=[dict(sentence_index=i,tokens=3+i%4,target=1.) for i in range(256)];pairs=[dict(position=i,negative_id=i,category='name') for i in range(48)];catalog=[dict(positive_index=i,category='name',negative=dict(tokens=2+i%4,target=-1.)) for i in range(48)]
        value,g,stats=ranking_gradient(raw,rs,b,pairs,catalog,tau=1.);sp=-(raw[:48,0]-1).square();sn=-(raw[:48,0]+1).square();direct=torch.nn.functional.softplus(sn-sp).mean();gd=torch.autograd.grad(direct,raw)[0]
        self.assertAlmostEqual(value,float(direct),places=10);torch.testing.assert_close(g,gd,rtol=1e-12,atol=1e-12);self.assertEqual(stats['name']['n'],48)
if __name__=='__main__':unittest.main()
