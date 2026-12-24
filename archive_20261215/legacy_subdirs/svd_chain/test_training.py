"""CPU tests: forward parity, ancestor gradients, checkpoint replay, isolation."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ops_model import RestorerP, restore_p
from tree_ops import run_trees, unpack
from .core import encode_chain, leaf_losses, local_consistency, restore_chain
from .data import ChainDataset, group_indices, prepare_cache
from .train import better, validate


class ChainTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(2, 4, 16, 32)
        self.e = encode_chain(self.x)
        self.model = RestorerP(K=8, levels=3, d_in=32, d=32, layers=1)
        with torch.no_grad():
            self.model.out.weight.normal_(0, 0.025)
        self.model.eval()

    def call(self, model, **kwargs):
        return restore_chain(model, **self.e, **kwargs)

    def test_original_forward_and_projection_parity(self):
        for model in (None, self.model):
            def rest(z, b, p, lv):
                x = unpack(z, b)
                return x if model is None else restore_p(model, x, p, lv=lv)
            original = torch.stack(run_trees('svd', self.x, rest)['chain'], dim=1)
            with torch.no_grad():
                actual, trace = self.call(model, return_trace=True)
            torch.testing.assert_close(actual, original, atol=2e-5, rtol=2e-5)
            self.assertLess(local_consistency(self.e['root'], self.e['basis'], actual, trace), 1e-3)

    def test_oldest_leaf_loss_reaches_both_ancestors(self):
        out, trace = self.call(self.model, return_trace=True)
        trace['c2'].retain_grad(); trace['c1'].retain_grad()
        # Only m1 is supervised here: gradients must cross both upper nodes.
        leaf_losses(out, self.x)[0].backward()
        for key in ('c2', 'c1'):
            self.assertTrue(torch.isfinite(trace[key].grad).all())
            self.assertGreater(float(trace[key].grad.norm()), 0)
        for lv in (0, 1, 2):
            self.assertGreater(float(self.model.lv_emb.weight.grad[lv].norm()), 0)
        # Verify lower inputs are actual parent predictions, not clean encoder z.
        torch.testing.assert_close(trace['leaf_inputs'][:, 0], trace['c1'][:, :8])
        torch.testing.assert_close(trace['leaf_inputs'][:, 2], trace['c2'][:, 8:])
        clean_z1 = torch.bmm(self.e['basis'][:, 0].transpose(1, 2), self.x[:, 0])
        self.assertGreater(float((trace['leaf_inputs'][:, 0]-clean_z1).abs().max()), 1e-4)

    def test_checkpoint_matches_values_and_gradients_with_dropout(self):
        other = copy.deepcopy(self.model)
        self.model.train(); other.train()
        torch.manual_seed(42)
        plain = self.call(self.model)
        leaf_losses(plain, self.x).mean().backward()
        torch.manual_seed(42)
        checked = self.call(other, checkpointing=True)
        leaf_losses(checked, self.x).mean().backward()
        torch.testing.assert_close(plain, checked)
        for p, q in zip(self.model.parameters(), other.parameters()):
            self.assertIsNotNone(p.grad)
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)

    def test_group_boundaries_and_selection(self):
        meta = np.array([(0, i) for i in range(6)]+[(1, i) for i in range(4)])
        got = group_indices(meta)
        self.assertEqual({tuple(g) for g in got}, {(0,1,2,3), (6,7,8,9)})
        meta[2, 1] = 9
        self.assertEqual(group_indices(meta).tolist(), [[6,7,8,9]])
        best = {'mean_cos': .6, 'mean_top1': .9, 'leaf_loss': .2}
        self.assertTrue(better({'mean_cos': .61, 'mean_top1': .1, 'leaf_loss': .3}, best))
        self.assertTrue(better({'mean_cos': .6, 'leaf_loss': .1}, best))
        self.assertFalse(better({'mean_cos': .59, 'mean_top1': 1.0, 'leaf_loss': .01}, best))

    def test_semantic_validation_denormalizes_and_weights_short_batches(self):
        target = torch.randn(3, 4, 16, 32)
        predicted = target.clone()
        predicted[1] += 2*torch.randn_like(predicted[1])
        predicted[2] = -target[2]
        mu = torch.linspace(-1, 2, 32)
        sigma = torch.linspace(.1, 3, 32)
        batches = [{'root': predicted[sl], 'target': target[sl],
                    'basis': torch.zeros(len(target[sl]), 1),
                    'projections': torch.zeros(len(target[sl]), 1)}
                   for sl in (slice(0, 2), slice(2, 3))]
        # Isolate metric aggregation from the separately tested tree implementation.
        with patch('svd_chain.train.restore_chain', side_effect=lambda model, root, *args, **kw: (root, {})), \
             patch('svd_chain.train.local_consistency', return_value=0.0):
            result = validate(None, batches, mu, sigma, torch.device('cpu'))
        expected = torch.nn.functional.cosine_similarity(predicted*sigma+mu,
                                                        target*sigma+mu, dim=-1).mean(dim=(0, 2))
        self.assertEqual(result['n_groups'], 3)
        self.assertNotIn('mean_top1', result)
        self.assertAlmostEqual(result['mean_cos'], float(expected.mean()), places=6)
        self.assertAlmostEqual(result['oldest_pair_cos'], float(expected[:2].mean()), places=6)
        for k in range(4):
            self.assertAlmostEqual(result['leaves'][f'm{k+1}']['cos'], float(expected[k]), places=6)
        standardized = torch.nn.functional.cosine_similarity(predicted, target, dim=-1).mean()
        self.assertGreater(abs(result['mean_cos']-float(standardized)), .01)

    def test_separate_cache_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)/'data'; data.mkdir()
            np.save(data/'train_x.npy', self.x.reshape(8,16,32).numpy())
            np.save(data/'train_meta.npy', np.array([(0,i) for i in range(8)]))
            cache = prepare_cache(data, Path(tmp)/'cache', 'train', chunk=1)
            ds = ChainDataset(data, cache)
            self.assertEqual(len(ds), 2)
            for i in range(2):
                b = ds[i]
                expected = encode_chain(b['target'][None])
                for name in expected:
                    torch.testing.assert_close(b[name], expected[name][0])
            self.assertEqual(cache, prepare_cache(data, Path(tmp)/'cache', 'train'))
            np.save(data/'train_x.npy', (self.x.reshape(8,16,32)+.1).numpy())
            changed = prepare_cache(data, Path(tmp)/'cache', 'train')
            self.assertNotEqual(cache, changed)
            with self.assertRaises(ValueError):
                prepare_cache(data, Path(tmp)/'cache', 'test')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
