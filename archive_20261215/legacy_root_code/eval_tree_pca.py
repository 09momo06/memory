"""PCA 多层树评测。测试组的选取和 tree_eval.py / eval_tree_ops.py 完全相同（同一批 208 组）。
例：python eval_tree_pca.py --mode none
    python eval_tree_pca.py --mode cold --ckpt ckpt/pca/multi.pt
输出 results/pca/e3_pca_{mode}.json 和 restored_pca_{mode}_{结构}_m{k}.pt（可直接给 decode_eval.py）。
"""
import argparse, json, os
import numpy as np
import torch
from common import DEV, Evaluator
from pca_mem import DEPTH, HALF, K, LEAF, compress_node, load, to_u, to_y, unpack_node
from pca_model import load_model_pca, restore_pca

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--mode', default='cold', choices=['none', 'cold'])
    p.add_argument('--ckpt')
    p.add_argument('--n', type=int, default=300)
    p.add_argument('--results', default='results/pca')
    a = p.parse_args()
    os.makedirs(a.results, exist_ok=True)

    from pca_mem import run_trees
    pca = load(f'{a.data}/ops/pca.npz')
    sigma = np.load(f'{a.data}/sigma.npy')
    ev = Evaluator('test', a.data)
    meta = np.load(f'{a.data}/test_meta.npy')
    rng = np.random.RandomState(0)
    st = [i for i in range(len(meta) - 3) if meta[i + 3][0] == meta[i][0] and meta[i][1] % 4 == 0]
    st = np.array(st)[rng.permutation(len(st))[:a.n]]
    G = torch.tensor(np.stack([st, st + 1, st + 2, st + 3], 1))
    y4 = ev.X[G.to(DEV)].float().cpu().numpy()
    u4 = to_u(y4, pca, sigma)

    cons = [0.0]
    model = load_model_pca(a.ckpt) if a.mode == 'cold' else None
    if model is not None:
        assert model.levels >= 3, '树实验需要多层模型（train_pca.py --multilevel）'

    def rest(z, lay, lv):
        xk = unpack_node(z, lay)
        if model is None:
            return xk
        xh = restore_pca(model, torch.tensor(xk).to(DEV), lay, lv).cpu().numpy()
        cons[0] = max(cons[0], float(np.abs(compress_node(xh, lay) - z).max()))
        return xh

    out = run_trees(u4, rest)
    res = {'op': 'pca', 'mode': a.mode, 'ckpt': a.ckpt, 'n_groups': len(G), 'depth': DEPTH,
           'x_K_note': 'none = 直接展开；cold = 逐层 cold 还原'}
    idx = torch.arange(len(G), device=DEV)
    for s, leaves in out.items():
        xh = torch.tensor(to_y(np.stack(leaves), pca, sigma)).to(DEV)      # [4,n,16,1024]
        res[s] = {f'm{k + 1}': ev.score(xh[k], G[:, k].to(DEV)) for k in range(4)}
        res[f'{s}_mean_top1'] = round(float(np.mean([res[s][f'm{k + 1}'][1] for k in range(4)])), 4)
        for k in range(4):
            torch.save({'x': xh[k].half().cpu(), 'blocks': G[:, k].tolist()},
                       f'{a.results}/restored_pca_{a.mode}_{s}_m{k + 1}.pt')
    by = {}
    for s, ds in DEPTH.items():
        for k, dpt in enumerate(ds):
            by.setdefault(dpt, []).append(res[s][f'm{k + 1}'][1])
    res['top1_by_times_compressed'] = {str(k): round(float(np.mean(v)), 4) for k, v in sorted(by.items())}
    res['leaf_min_pairwise_diff'] = {s: round(min(float(np.abs(lv[i] - lv[j]).max())
                                                  for i in range(4) for j in range(i + 1, 4)), 6)
                                     for s, lv in out.items()}
    if model is not None:
        res['consistency_err'] = cons[0]
    print(json.dumps(res))
    json.dump(res, open(f'{a.results}/e3_pca_{a.mode}.json', 'w'))
