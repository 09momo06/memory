"""PCA 算子的单元测试：python test_pca.py → all pca ok
核心部分是纯 numpy（不需要 torch）；torch 可用时额外验证还原网络与 cold 采样。"""
import tempfile
import numpy as np
from pca_mem import (BALANCED_BUDGET, CHAIN_BUDGET, HALF, K, LAY, LEAF, SPACE, blocks_of,
                     compress_node, fit, half_layout, keep_idx, load, mask_vec, report,
                     run_trees_none, to_u, to_y, unpack_node)

rng = np.random.RandomState(0)
tmp = tempfile.mkdtemp()
E = (rng.randn(2000, SPACE) * np.linspace(3, 0.2, SPACE)).astype(np.float32)   # 各向异性，模拟 SONAR
np.save(f'{tmp}/emb.npy', E)
fit(f'{tmp}/emb.npy', f'{tmp}/pca.npz')
p = load(f'{tmp}/pca.npz')
sigma = np.abs(rng.randn(SPACE)).astype(np.float32) + 0.5
y = rng.randn(20, 16, SPACE).astype(np.float32)

# 1. 基的性质与方差报告
assert np.allclose(p['U'].T @ p['U'], np.eye(SPACE), atol=1e-3), 'U 应正交'
assert np.all(np.diff(p['lam']) <= 1e-6), '特征值应降序'
rep = report(p)
assert rep[512] >= rep[256] >= rep[128] >= rep[64], rep
assert 0.0 < rep[1024] <= 1.0 + 1e-6

# 2. 坐标往返
u = to_u(y, p, sigma)
assert np.allclose(to_y(u, p, sigma), y, atol=1e-3), 'y ↔ u 往返应精确'

# 3. 布局与掩码：宽度、单调、嵌套
for name, lay in LAY.items():
    blocks_of(lay)                                   # 断言各块宽度之和 = 1024
assert half_layout(LAY['leaf']) == (HALF,)
assert half_layout(LAY['c1']) == (SPACE // 4, SPACE // 4)
assert half_layout(LAY['c2']) == (SPACE // 8, SPACE // 8, SPACE // 4)
for lay in [LEAF] + list(LAY.values()):
    sizes = [len(keep_idx(lay, t)) for t in range(K + 1)]
    assert sizes == sorted(sizes, reverse=True), (lay, sizes)
    assert sizes[0] == SPACE, 'P_0 必须是全集'
    assert sizes[K] == HALF, f'{lay} 压缩后总宽应为 512，实际 {sizes[K]}'
    for t in range(K + 1):                           # 嵌套：cold 采样一致性的充要条件
        assert set(keep_idx(lay, K)) <= set(keep_idx(lay, t)), (lay, t)
    m = mask_vec(lay, K)
    assert abs(m.sum() - HALF) < 1e-6

# 4. 压缩 / 展开：幂等；被丢弃的置零、保留的原样
for lay in [LEAF] + list(LAY.values()):
    z = compress_node(u, lay)
    assert z.shape[-1] == HALF
    xh = unpack_node(z, lay)
    keep = sorted(set(keep_idx(lay, K)))
    drop = sorted(set(range(SPACE)) - set(keep))
    assert np.allclose(xh[..., drop], 0, atol=1e-6), '被丢弃的坐标必须为 0'
    assert np.allclose(xh[..., keep], u[..., keep], atol=1e-5), '保留的坐标必须原样'
    assert np.allclose(unpack_node(compress_node(xh, lay), lay), xh, atol=1e-6), '再压一次不应变化'

# 5. 树：每个叶子最终保留的坐标数必须等于它自己的预算
u4 = to_u(rng.randn(6, 4, 16, SPACE).astype(np.float32), p, sigma)
out = run_trees_none(u4)
assert set(out) == {'single', 'balanced', 'chain'}
for st, leaves in out.items():
    assert len(leaves) == 4 and leaves[0].shape == (6, 16, SPACE)
nz = lambda a: int((np.abs(a).sum(axis=(0, 1)) > 1e-6).sum())
for k in range(4):
    assert nz(out['single'][k]) == HALF, f'single m{k + 1} 应保留 512 个坐标'
for k in range(4):
    assert nz(out['balanced'][k]) == BALANCED_BUDGET[k], \
        f'balanced m{k + 1} 保留 {nz(out["balanced"][k])}，应为 {BALANCED_BUDGET[k]}'
for k in range(4):
    assert nz(out['chain'][k]) == CHAIN_BUDGET[k], \
        f'chain m{k + 1} 保留 {nz(out["chain"][k])}，应为 {CHAIN_BUDGET[k]}'

# 5b. 不平衡树的 m3 必须是连续前缀 0:256（不是 0:128 ∪ 256:384）
prof = np.abs(out['chain'][2]).sum(axis=(0, 1)) > 1e-6
assert prof[:256].all() and not prof[256:].any(), '链的 m3 应保留连续的 0:256'

# 5c. 只压一次的叶子在各种结构里完全相同
assert np.allclose(out['single'][3], out['chain'][3], atol=1e-6)

# 5d. 稀疏信号（只落在叶子保留坐标上）单层应精确还原；压缩越深误差不应更小
u_sparse = u4.copy()
u_sparse[..., sorted(set(range(SPACE)) - set(keep_idx(LEAF, K)))] = 0
assert np.allclose(run_trees_none(u_sparse)['single'][3], u_sparse[:, 3], atol=1e-5)
err = {st: [float(np.linalg.norm(v[k] - u4[:, k])) for k in range(4)] for st, v in out.items()}
assert all(err['chain'][k] >= err['single'][k] - 1e-3 for k in range(4)), err

# 6. torch 部分（可选）
try:
    import torch
    from pca_model import RestorerPCA, get_mask, restore_pca

    u_src = torch.tensor(u4[:, 3])                                  # [6,16,1024]

    class Oracle(torch.nn.Module):
        K, levels = 8, 0
        def __init__(self, ref): super().__init__(); self.ref = ref
        def forward(self, u, t, mask, lvv=None): return self.ref

    class Rand(torch.nn.Module):
        K, levels = 8, 0
        def forward(self, u, t, mask, lvv=None): return torch.randn_like(u)

    for lay in [LEAF, LAY['c2']]:
        xk = torch.tensor(unpack_node(compress_node(u4[:, 3], lay), lay))
        assert torch.allclose(restore_pca(Oracle(u_src), xk, lay), u_src, atol=1e-4), f'{lay}: 完美模型应精确还原'
        o = restore_pca(Rand(), xk, lay)
        mk = get_mask(lay, K)
        assert torch.allclose(o * mk, xk * mk, atol=1e-4), f'{lay}: cold 采样应严格保持保留坐标'

    m = RestorerPCA(K=K, d_in=SPACE, d=32, layers=1)
    for B in (1, 6):                                                # batch>1 也必须过（曾因 mask 少一维而炸）
        x = torch.tensor(u4[:B, 3])          # 取第 4 个叶子，形状 [B,16,1024]
        o = m(x, torch.zeros(B, dtype=torch.long), get_mask(LEAF, K).expand(B, -1))
        assert o.shape == x.shape and torch.allclose(o, x, atol=1e-5), f'初始化时输出应等于输入 (B={B})'
    print('torch part ok')
except ImportError:
    print('torch 不可用，跳过还原网络部分')

print('variance ratio', rep)
print('all pca ok')
