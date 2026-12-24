"""全局 PCA（特征维压缩）。核心数学是纯 numpy，方便独立验证。

三个坐标空间，务必分清：
  y : 标准化空间，data/*_x.npy 里存的就是它（逐维 z-score：减 SONAR 全局 mu、除 sigma）
  X : 原始 SONAR 向量，X = y * sigma + mu
  u : 白化 PCA 坐标，u = (X - mu) @ U / sqrt(lam) = (y * sigma) @ U / sqrt(lam)

压缩 = 在 u 空间按**布局 layout** 截断：
  layout 是"该节点的特征维由哪些块组成"的宽度列表，长度之和恒为 1024。
    叶子节点        layout = (1024,)          —— 一个块
    叶子压一次之后  layout = (512,)           —— 只剩 512 宽
    两个压缩块拼接  layout = (512, 512)       —— 两个块
    再压一次之后    layout = (256, 256)
    链的第 2 层     layout = (256, 256, 512)  —— 前两个孩子各 256，第三个孩子 512
  退化步 t 对**每个块**分别保留前 keep 个坐标：t=K 时每块保留 w/2，所以总宽恒为 512。
  这样每个叶子按自己的预算保留"最高方差前缀"：
    链结构下 m1/m2 保留 0:128，m3 保留 0:256，m4 保留 0:512（合计 1024）。
  用统一的 2^lv 分块会算错：会对 m3 保留 0:128 ∪ 256:384（保留能量更少）。

在 u 空间里 P_t 就是对角的 0/1 掩码 → 对称、幂等、嵌套 P_K P_t = P_K 全部平凡成立，
cold 采样 x ← x − P_t x̂0 + P_{t−1} x̂0 严格保持 M_K x = z。
"""
import os
import numpy as np

SPACE, K = 1024, 8
HALF = SPACE // 2
LEAF = (SPACE,)


# ---------------- 拟合 ----------------
def fit(emb_path, out_path='data/ops/pca.npz', chunk=50000):
    """在**原始 SONAR 空间**（只减均值，不除 sigma）拟合。"""
    E = np.load(emb_path, mmap_mode='r')
    N = len(E)
    mu = np.zeros(SPACE, np.float64)
    for i in range(0, N, chunk):
        mu += E[i:i + chunk].astype(np.float64).sum(0)
    mu /= max(N, 1)
    C = np.zeros((SPACE, SPACE), np.float64)
    for i in range(0, N, chunk):
        Z = E[i:i + chunk].astype(np.float64) - mu
        C += Z.T @ Z
    C /= max(N, 1)
    lam, U = np.linalg.eigh(C)
    lam, U = lam[::-1].copy(), U[:, ::-1].copy()
    lam = np.maximum(lam, 1e-12)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savez(out_path, U=U.astype(np.float32), lam=lam.astype(np.float32), mu=mu.astype(np.float32))
    return {'U': U, 'lam': lam, 'mu': mu, 'N': N}


def load(path='data/ops/pca.npz'):
    z = np.load(path)
    return {'U': z['U'], 'lam': z['lam'], 'mu': z['mu']}


def report(p):
    lam = np.asarray(p['lam'], np.float64)
    r = np.cumsum(lam) / lam.sum()
    return {int(k): round(float(r[k - 1]), 4) for k in (64, 128, 256, 512, 1024)}


# ---------------- 坐标变换 ----------------
def to_u(y, p, sigma):
    return ((np.asarray(y, np.float32) * np.asarray(sigma, np.float32)) @ p['U']) / np.sqrt(p['lam'])


def to_y(u, p, sigma):
    return ((np.asarray(u, np.float32) * np.sqrt(p['lam'])) @ p['U'].T) / np.asarray(sigma, np.float32)


# ---------------- 布局与掩码 ----------------
def blocks_of(layout):
    """layout → [(起始位置, 宽度), ...]"""
    s, out = 0, []
    for w in layout:
        out.append((s, w))
        s += w
    assert s == SPACE, f'layout 宽度之和应为 {SPACE}，实际 {s}'
    return out


def half_layout(layout):
    """压缩一次之后的布局：每块宽度减半。"""
    return tuple(w // 2 for w in layout)


def keep_idx(layout, t, K=K):
    """该布局在退化步 t 时保留的坐标（升序）。t=K 时每块保留一半，总数恒为 512。"""
    out = []
    for s, w in blocks_of(layout):
        half = w // 2
        keep = half + int(round((w - half) * (K - t) / K))
        out.append(np.arange(s, s + keep))
    return np.concatenate(out)


def mask_vec(layout, t, K=K):
    m = np.zeros(SPACE, np.float32)
    m[keep_idx(layout, t, K)] = 1.0
    return m


def compress_node(x, layout, K=K):
    """x: [..., 16, 1024] → z: [..., 16, 512]（沿特征维截断，句子维不动）"""
    return np.take(x, keep_idx(layout, K, K), axis=-1)


def unpack_node(z, layout, K=K):
    """z: [..., 16, 512] → x_hat: [..., 16, 1024]（未保留的特征维为 0）"""
    idx = keep_idx(layout, K, K)
    assert z.shape[-1] == len(idx), f'z 宽度 {z.shape[-1]} 与布局保留数 {len(idx)} 不符'
    out = np.zeros(z.shape[:-1] + (SPACE,), dtype=np.float32)
    out[..., idx] = z
    return out


# ---------------- 树：布局 ----------------
# 各节点的特征维布局。叶子压一次后是 (512,)；两个压缩块拼成 (512,512)。
# 只有"可压缩的节点"才有布局（宽度之和 = 1024）；压缩后的节点宽度是 512，不参与 keep_idx。
# 压缩后节点的布局 = half_layout(原布局)，例如 half_layout(LAY['c1']) == (256, 256)。
LAY = {
    'leaf': LEAF,
    'c1': (HALF, HALF),                                  # [z1 | z2]
    'c2': (SPACE // 4, SPACE // 4, HALF),                # [zc1 | z3]
    'c3': (SPACE // 8, SPACE // 8, SPACE // 4, HALF),    # [zc2 | z4]
}
# 链结构下每个叶子最终保留的坐标数（= 1024 / 2^压缩次数）
CHAIN_BUDGET = [SPACE // 8, SPACE // 8, SPACE // 4, HALF]     # 128,128,256,512
BALANCED_BUDGET = [SPACE // 4] * 4                             # 256 ×4


def run_trees(u, rest=None, K=K):
    """u: [n,4,16,1024]。返回 {'single'|'balanced'|'chain': [4 个叶子的结果]}（u 空间）。
    rest(z, layout, lv) → 还原出的节点（16×1024，u 空间）；默认直接展开（不还原）。
    rest=None 就是"不还原"基线。结构和 tree_ops.run_trees 完全一致：
    链 = 原始设计的不平衡树（压 3/3/2/1 次）。"""
    if rest is None:
        rest = lambda z, lay, lv: unpack_node(z, lay, K)
    z = [compress_node(u[:, k], LEAF, K) for k in range(4)]
    c1 = np.concatenate([z[0], z[1]], axis=-1)
    c1b = np.concatenate([z[2], z[3]], axis=-1)
    zc1 = compress_node(c1, LAY['c1'], K)
    zc1b = compress_node(c1b, LAY['c1'], K)
    zc2 = compress_node(np.concatenate([zc1, z[2]], axis=-1), LAY['c2'], K)
    c3 = np.concatenate([zc2, z[3]], axis=-1)            # 只存这个（+ 各节点附加信息）

    out = {'single': [rest(z[k], LEAF, 0) for k in range(4)]}

    c1h = rest(zc1, LAY['c1'], 1)
    c1bh = rest(zc1b, LAY['c1'], 1)
    out['balanced'] = [rest(c1h[..., :HALF], LEAF, 0), rest(c1h[..., HALF:], LEAF, 0),
                       rest(c1bh[..., :HALF], LEAF, 0), rest(c1bh[..., HALF:], LEAF, 0)]

    c2h = rest(zc2, LAY['c2'], 2)
    c1h = rest(c2h[..., :HALF], LAY['c1'], 1)
    out['chain'] = [rest(c1h[..., :HALF], LEAF, 0), rest(c1h[..., HALF:], LEAF, 0),
                    rest(c2h[..., HALF:], LEAF, 0), rest(c3[..., HALF:], LEAF, 0)]
    return out


def run_trees_none(u, K=K):
    return run_trees(u, None, K)


DEPTH = {'single': [1, 1, 1, 1], 'balanced': [2, 2, 2, 2], 'chain': [3, 3, 2, 1]}


if __name__ == '__main__':
    import sys
    p = fit(sys.argv[1] if len(sys.argv) > 1 else 'data/train_emb.npy',
            sys.argv[2] if len(sys.argv) > 2 else 'data/ops/pca.npz')
    print('拟合样本数', p['N'])
    print('累计方差占比 (前 k 个主成分):', report(p))
