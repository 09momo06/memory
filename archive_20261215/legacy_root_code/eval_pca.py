"""PCA 单层还原评测（向量空间，全部测试块）。
例：python eval_pca.py --mode none
    python eval_pca.py --mode cold --ckpt ckpt/pca/single.pt
输出 results/pca/e1_pca_{mode}.json，以及 restored_pca_{mode}.pt（可直接给 decode_eval.py）。
json 里的 x_K 是**真正的不还原指标**（t=K 的展开态），与 mode 无关，单独计算。"""
import argparse, json, os
import numpy as np
import torch
from common import DEV, Evaluator
from pca_mem import K, LEAF, compress_node, load, mask_vec, to_u, to_y, unpack_node
from pca_model import load_model_pca, restore_pca

p = argparse.ArgumentParser()
p.add_argument('--data', default='data')
p.add_argument('--mode', default='cold', choices=['none', 'cold'])
p.add_argument('--ckpt')
p.add_argument('--results', default='results/pca')
p.add_argument('--bs', type=int, default=256)
a = p.parse_args()
os.makedirs(a.results, exist_ok=True)
pca = load(f'{a.data}/ops/pca.npz')
sigma = np.load(f'{a.data}/sigma.npy')
ev = Evaluator('test', a.data)
idx = torch.arange(len(ev.X), device=DEV)

y = ev.X.float().cpu().numpy()
u = np.concatenate([to_u(y[i:i + 2048], pca, sigma) for i in range(0, len(y), 2048)])
uK = unpack_node(compress_node(u, LEAF), LEAF)


def score(uu):
    return ev.score(torch.tensor(to_y(uu, pca, sigma)).to(DEV), idx)


res = {'op': 'pca', 'mode': a.mode, 'n_blocks': len(u), 'x_K': score(uK)}   # 真正的不还原
if a.mode == 'none':
    ux = uK
else:
    model = load_model_pca(a.ckpt)
    outs, trajs = [], []
    for i in range(0, len(uK), a.bs):
        xo, tr = restore_pca(model, torch.tensor(uK[i:i + a.bs]).to(DEV), LEAF, 0, return_traj=True)
        outs.append(xo.cpu().numpy())
        trajs.append([t.cpu().numpy() for t in tr])
    ux = np.concatenate(outs)
    traj = [np.concatenate([t[j] for t in trajs]) for j in range(len(trajs[0]))]
    mk = mask_vec(LEAF, K)
    res['consistency_err'] = float(np.abs(ux * mk - uK * mk).max())
    res['traj'] = [score(t) for t in traj]
res['cos'], res['top1'] = score(ux)
print(json.dumps(res))
json.dump(res, open(f'{a.results}/e1_pca_{a.mode}.json', 'w'))
torch.save({'x': torch.tensor(to_y(ux, pca, sigma)).half(), 'blocks': list(range(len(ux)))},
           f'{a.results}/restored_pca_{a.mode}.pt')
