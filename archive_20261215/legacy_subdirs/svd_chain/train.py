"""Train only the original SVD unbalanced tree; see README.md for commands."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ops_model import RestorerP
from .core import leaf_losses, local_consistency, restore_chain
from .data import ChainDataset, prepare_cache, sha256


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def validate(model, loader, mu, sigma, device):
    """Aligned sentence-vector cosine after denormalization; no retrieval pool.

    This is a SONAR embedding similarity proxy, not decoded-text similarity.
    """
    if model is not None:
        model.eval()
    cosine = torch.zeros(4, device=device)
    losses = torch.zeros_like(cosine)
    groups, maxerr = 0, 0.0
    for batch in loader:
        b = move(batch, device)
        pred, trace = restore_chain(model, b['root'], b['basis'], b['projections'], return_trace=True)
        if not torch.isfinite(pred).all():
            raise FloatingPointError('nonfinite validation prediction')
        n = len(pred)
        losses += leaf_losses(pred, b['target'])*n
        # Compare each reconstructed sentence only to its aligned original.
        similarities = F.cosine_similarity(pred.float()*sigma+mu,
                                           b['target'].float()*sigma+mu, dim=-1)
        if not torch.isfinite(similarities).all():
            raise FloatingPointError('nonfinite validation cosine')
        cosine += similarities.sum(dim=(0, 2))
        maxerr = max(maxerr, local_consistency(b['root'], b['basis'], pred, trace))
        groups += n
    if not groups or not math.isfinite(maxerr) or maxerr >= 1e-3:
        raise RuntimeError(f'validation failed: groups={groups}, consistency={maxerr}')
    c, l = (cosine/(groups*16)).tolist(), (losses/groups).tolist()
    return {'n_groups': groups, 'mean_cos': sum(c)/4, 'oldest_pair_cos': sum(c[:2])/2,
            'similarity_space': 'denormalized_sonar_sentence_embeddings',
            'leaf_loss': sum(l)/4, 'consistency_err': maxerr,
            'leaves': {f'm{k+1}': {'cos': c[k], 'loss': l[k]} for k in range(4)}}


def better(candidate, best):
    return best is None or (candidate['mean_cos'], -candidate['leaf_loss']) > (best['mean_cos'], -best['leaf_loss'])


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    os.replace(tmp, path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data')
    p.add_argument('--cache', default='data/svd_chain_v1')
    p.add_argument('--run-dir', default='results/svd_chain_v1')
    p.add_argument('--init', help='optional warm-start checkpoint, e.g. ckpt/ops_tree/svd.pt')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--steps', type=int, default=30000, help='optimizer updates')
    p.add_argument('--bs', type=int, default=4, help='four-leaf trees per microbatch')
    p.add_argument('--accum', type=int, default=4, help='gradient accumulation microbatches')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--eval-bs', type=int, default=4)
    p.add_argument('--max-train-groups', type=int, default=0, help='0 means all; nonzero for smoke only')
    p.add_argument('--max-valid-groups', type=int, default=0, help='0 means all; nonzero for smoke only')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--amp', action='store_true', help='bf16 network forwards; projection arithmetic fp32')
    p.add_argument('--no-checkpointing', action='store_true')
    p.add_argument('--width', type=int, default=512, help='default matches original; smaller only for smoke')
    p.add_argument('--layers', type=int, default=6, help='default matches original; smaller only for smoke')
    return p


def main():
    a = parser().parse_args()
    if min(a.steps, a.bs, a.accum, a.eval_every, a.eval_bs, a.width, a.layers) <= 0 or not math.isfinite(a.lr) or a.lr <= 0:
        raise ValueError('steps/batch/accumulation/evaluation/model sizes/lr must be positive')
    if a.width % 8 or min(a.max_train_groups, a.max_valid_groups) < 0:
        raise ValueError('width must be divisible by 8; group limits nonnegative')
    if a.device == 'cuda' and not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('explicitly select one GPU using CUDA_VISIBLE_DEVICES before running')
    if a.device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('exactly one visible CUDA device is required')
    run = Path(a.run_dir)
    # Never overwrite any previous run, checkpoint or report.
    if run.exists():
        raise FileExistsError(f'use a new --run-dir: {run}')
    run.mkdir(parents=True)
    device = torch.device(a.device)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(a.seed)
    config = vars(a).copy()
    source_root = Path(__file__).resolve().parents[1]
    config['source_sha256'] = {str(p.relative_to(source_root)): sha256(p)
        for p in [*Path(__file__).parent.glob('*.py'), *(source_root/n for n in ('ops.py', 'ops_model.py', 'tree_ops.py', 'common.py'))]}
    config['init_sha256'] = sha256(a.init) if a.init else None
    config['selection'] = 'valid full-chain mean_cos in denormalized SONAR space; tie: lower four-leaf loss'
    config['leaf_weights'] = [1, 1, 1, 1]
    config['effective_trees_per_update'] = a.bs*a.accum
    config['test_split_used'] = False
    atomic_json(run/'config.json', config)
    datasets = {}
    for split, limit in [('train', a.max_train_groups), ('valid', a.max_valid_groups)]:
        cache = prepare_cache(a.data, a.cache, split, limit, a.seed)
        datasets[split] = ChainDataset(a.data, cache)
    train, valid = datasets['train'], datasets['valid']
    dim = train.x.shape[-1]
    if valid.x.shape[-1] != dim:
        raise ValueError('train/valid embedding dimensions differ')
    mu = torch.tensor(np.load(Path(a.data)/'mu.npy'), device=device).float()
    sigma = torch.tensor(np.load(Path(a.data)/'sigma.npy'), device=device).float()
    if mu.shape != (dim,) or sigma.shape != (dim,) or not torch.isfinite(mu).all() or not torch.isfinite(sigma).all() or not (sigma > 0).all():
        raise ValueError('invalid normalization statistics')
    config['normalization_sha256'] = {n: sha256(Path(a.data)/n) for n in ('mu.npy', 'sigma.npy')}
    config['groups'] = {s: len(d) for s, d in datasets.items()}
    config['cache_manifests'] = {s: d.manifest for s, d in datasets.items()}
    atomic_json(run/'config.json', config)
    generator = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(train, batch_size=a.bs, shuffle=True, generator=generator)
    val_loader = DataLoader(valid, batch_size=a.eval_bs, shuffle=False)
    model = RestorerP(K=8, levels=3, d_in=dim, d=a.width, layers=a.layers).to(device)
    if a.init:
        ck = torch.load(a.init, map_location='cpu', weights_only=True)
        if ck.get('op') != 'svd' or ck.get('K') != 8 or ck.get('levels') != 3:
            raise ValueError('warm start requires a K=8, levels=3 SVD checkpoint')
        model.load_state_dict(ck['model'], strict=True)
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise FloatingPointError('nonfinite initial weights')
    baseline = validate(None, val_loader, mu, sigma, device)
    best = validate(model, val_loader, mu, sigma, device)
    atomic_json(run/'baseline.json', baseline)
    atomic_json(run/'initial_validation.json', best)
    log = [{'step': 0, 'validation': best, 'selected': True}]
    best_step = 0

    def save_best(step, result):
        # Default architecture is loadable by existing load_model_p/eval_tree_ops.
        ck = {'model': model.state_dict(), 'K': 8, 'levels': 3, 'op': 'svd',
              'args': vars(a), 'step': step, 'val': result['leaf_loss'],
              'validation': result, 'selection_metric': 'valid_chain_mean_cos',
              'architecture': {'d_in': dim, 'd': a.width, 'layers': a.layers},
              'training_structure': 'chain', 'step_indexing': 'completed_optimizer_updates'}
        tmp = run/'best.pt.tmp'; torch.save(ck, tmp); os.replace(tmp, run/'best.pt')
        atomic_json(run/'best_validation.json', result)

    save_best(0, best)
    atomic_json(run/'training_log.json', log)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    iterator = iter(train_loader)
    t0 = time.time()
    for step in range(1, a.steps+1):
        model.train(); opt.zero_grad(set_to_none=True)
        train_losses = torch.zeros(4, device=device)
        # Collect the microbatches first to weight a short final batch correctly.
        microbatches = []
        for _ in range(a.accum):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader); batch = next(iterator)
            microbatches.append(batch)
        total = sum(len(b['root']) for b in microbatches)
        for batch in microbatches:
            b = move(batch, device)
            pred = restore_chain(model, b['root'], b['basis'], b['projections'],
                                 amp=a.amp, checkpointing=not a.no_checkpointing)
            loss4 = leaf_losses(pred, b['target'])
            if not torch.isfinite(loss4).all():
                raise FloatingPointError(f'nonfinite loss at step {step}')
            weight = len(b['root'])/total
            (loss4.mean()*weight).backward()
            train_losses += loss4.detach()*weight
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(); schedule.step()
        if step % a.eval_every == 0 or step == 1 or step == a.steps:
            result = validate(model, val_loader, mu, sigma, device)
            selected = better(result, best)
            if selected:
                best, best_step = result, step; save_best(step, result)
            row = {'step': step, 'train_leaf_losses': train_losses.tolist(),
                   'gradient_norm_before_clip': float(norm), 'validation': result,
                   'selected': selected, 'lr': schedule.get_last_lr()[0],
                   'elapsed_seconds': time.time()-t0}
            log.append(row); atomic_json(run/'training_log.json', log)
            print(json.dumps(row), flush=True)
    atomic_json(run/'completed.json', {'completed_steps': a.steps, 'best_step': best_step,
        'best_validation': best, 'baseline': baseline, 'test_split_used': False})
    print(f'saved best chain model: {run / "best.pt"}, step={best_step}, valid mean cosine={best["mean_cos"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
