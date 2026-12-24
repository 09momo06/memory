"""PCA 多层训练数据（u 空间）。第 1、2 层节点由同一段对话里连续的块构成。
lv1：c1 = [z(m_i) | z(m_{i+1})]，布局 (512,512)
lv2：c2 = [z(c1) | z(m_{i+2})]，布局 (256,256,512)
输出 {data}/ops/train_u_lv{1,2}.npy  [n,16,1024] fp16
例：python make_tree_pca.py
"""
import argparse, time
import numpy as np
import torch
from pca_mem import K, LAY, LEAF, compress_node, load, to_u

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--max_n', type=int, default=15000)
    a = p.parse_args()
    t0 = time.time()
    pca = load(f'{a.data}/ops/pca.npz')
    sigma = np.load(f'{a.data}/sigma.npy')
    X = np.load(f'{a.data}/train_x.npy').astype(np.float32)
    meta = np.load(f'{a.data}/train_meta.npy')
    u = np.concatenate([to_u(X[i:i + 2048], pca, sigma) for i in range(0, len(X), 2048)])
    z = np.concatenate([compress_node(u[i:i + 2048], LEAF) for i in range(0, len(u), 2048)])
    rng = np.random.RandomState(0)
    starts = np.array([i for i in range(len(u) - 2) if meta[i + 2][0] == meta[i][0]])
    starts = starts[rng.permutation(len(starts))[:a.max_n]]
    c1 = np.concatenate([z[starts], z[starts + 1]], axis=-1)
    zc1 = compress_node(c1, LAY['c1'])
    c2 = np.concatenate([zc1, z[starts + 2]], axis=-1)
    for lv, D in [(1, c1), (2, c2)]:
        np.save(f'{a.data}/ops/train_u_lv{lv}.npy', D.astype(np.float16))
        print('lv', lv, tuple(D.shape), f'{time.time() - t0:.0f}s', flush=True)
