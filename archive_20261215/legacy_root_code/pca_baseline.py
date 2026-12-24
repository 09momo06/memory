"""PCA 的不还原基线（**不需要训练**）：决定 PCA 值不值得继续往下做。
输出：
  单层（全部 846 个测试块）—— 和 summary_ops.md 里其他算子的单层数字直接可比
  平衡树 / 链（208 组）       —— 和 summary_tree_ops.md 直接可比
同时保存叶子 results/pca/restored_pca_none_{结构}_m{k}.pt，可直接给 decode_eval.py 解码。
例：python pca_baseline.py
"""
import argparse, json, os
import numpy as np
import torch
from common import DEV, Evaluator
from pca_mem import DEPTH, K, LEAF, compress_node, load, report, run_trees_none, to_u, to_y, unpack_node

p = argparse.ArgumentParser()
p.add_argument('--data', default='data')
p.add_argument('--results', default='results/pca')
p.add_argument('--n_groups', type=int, default=300)
a = p.parse_args()
os.makedirs(a.results, exist_ok=True)

pca = load(f'{a.data}/ops/pca.npz')
sigma = np.load(f'{a.data}/sigma.npy')
ev = Evaluator('test', a.data)
meta = np.load(f'{a.data}/test_meta.npy')
res = {'variance_ratio': report(pca), 'n_blocks': len(ev.X)}

# ---- 单层：全部测试块 ----
y_all = ev.X.float().cpu().numpy()                                   # [N,16,1024]
u_all = np.concatenate([to_u(y_all[i:i + 2048], pca, sigma) for i in range(0, len(y_all), 2048)])
u_hat = unpack_node(compress_node(u_all, LEAF), LEAF)
xh = torch.tensor(to_y(u_hat, pca, sigma)).to(DEV)
res['single_all'] = ev.score(xh, torch.arange(len(xh), device=DEV))
print('单层（全部块）cos/top1 =', res['single_all'], flush=True)

# ---- 树：与 tree_eval.py 相同的选组方式 ----
rng = np.random.RandomState(0)
st = [i for i in range(len(meta) - 3) if meta[i + 3][0] == meta[i][0] and meta[i][1] % 4 == 0]
st = np.array(st)[rng.permutation(len(st))[:a.n_groups]]
G = torch.tensor(np.stack([st, st + 1, st + 2, st + 3], 1))
y4 = ev.X[G.to(DEV)].float().cpu().numpy()                           # [n,4,16,1024]
u4 = to_u(y4, pca, sigma)
out = run_trees_none(u4)
res['n_groups'] = len(G)
res['depth'] = DEPTH
for s, leaves in out.items():
    xh = torch.tensor(to_y(np.stack(leaves), pca, sigma)).to(DEV)     # [4,n,16,1024]
    res[s] = {f'm{k + 1}': ev.score(xh[k], G[:, k].to(DEV)) for k in range(4)}
    res[f'{s}_mean_top1'] = round(float(np.mean([res[s][f'm{k + 1}'][1] for k in range(4)])), 4)
    for k in range(4):
        torch.save({'x': xh[k].half().cpu(), 'blocks': G[:, k].tolist()},
                   f'{a.results}/restored_pca_none_{s}_m{k + 1}.pt')

by = {}
for s, ds in DEPTH.items():
    for k, dpt in enumerate(ds):
        by.setdefault(dpt, []).append(res[s][f'm{k + 1}'][1])
res['top1_by_times_compressed'] = {str(k): round(float(np.mean(v)), 4) for k, v in sorted(by.items())}
print(json.dumps(res, ensure_ascii=False))
json.dump(res, open(f'{a.results}/pca_none.json', 'w'), ensure_ascii=False)
