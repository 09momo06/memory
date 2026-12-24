"""PCA 算子的还原网络和 cold 采样（在 u 空间工作）。

结构和其余算子保持一致（6 层 Transformer，宽度 512），条件换成：
位置编码 + 时间步 + 层级 + 0/1 掩码（1024 维）。因为 PCA 的投影在 u 空间就是对角掩码，
网络只需要知道"哪些主成分被保留了"——掩码本身已经编码了布局信息。
"""
import numpy as np
import torch
import torch.nn as nn
from common import DEV, L
from pca_mem import K, LEAF, SPACE, mask_vec


class RestorerPCA(nn.Module):
    def __init__(self, K=K, d_in=SPACE, d=512, layers=6, n=L, dropout=0.1, levels=0):
        super().__init__()
        self.K = K
        self.levels = levels
        self.inp = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, n, d))
        self.t_emb = nn.Embedding(K + 1, d)
        self.m_proj = nn.Linear(d_in, d)
        if levels:
            self.lv_emb = nn.Embedding(levels, d)
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d, d_in)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)          # 初始输出 = 输入，即"不还原"

    def forward(self, u, t, mask, lv=None):
        # mask 的投影是 [B, d]，必须补出位置维 [B, 1, d]；否则 batch=1 能靠广播侥幸通过，batch>1 会炸
        h = self.inp(u) + self.pos + self.t_emb(t)[:, None] + self.m_proj(mask)[:, None]
        if self.levels:
            if lv is None:
                lv = torch.zeros_like(t)
            h = h + self.lv_emb(lv)[:, None]
        return u + self.out(self.enc(h))       # 预测 u0


_MASKS = {}


def get_mask(layout, t):
    """layout: tuple（见 pca_mem.LAY）；返回 [1024] 的 0/1 掩码。"""
    key = (tuple(layout), int(t))
    if key not in _MASKS:
        _MASKS[key] = torch.tensor(mask_vec(*key), device=DEV)
    return _MASKS[key]


def mask_table(layout):
    """[K+1, 1024] 的掩码表，便于按 t 批量取用。"""
    return torch.stack([get_mask(layout, t) for t in range(K + 1)]).to(DEV)


def load_model_pca(path):
    ck = torch.load(path, map_location=DEV)
    m = RestorerPCA(K=ck['K'], levels=ck.get('levels', 0)).to(DEV)
    m.load_state_dict(ck['model'])
    m.eval()
    return m


@torch.no_grad()
def restore_pca(model, u_K, layout, lv=0, return_traj=False):
    """cold 采样：u ← u − M_t û0 + M_{t−1} û0。M_K u 严格不变。
    layout 决定掩码（节点内部的块结构），lv 只作为网络条件。"""
    K_ = model.K
    u, traj = u_K, []
    lvv = torch.full((len(u),), int(lv), device=u.device, dtype=torch.long)
    for t in range(K_, 0, -1):
        tt = torch.full((len(u),), t, device=u.device, dtype=torch.long)
        mt, mt1 = get_mask(layout, t), get_mask(layout, t - 1)
        u0 = model(u, tt, mt.expand(len(u), -1), lvv if model.levels else None).float()
        u = u - u0 * mt + u0 * mt1
        traj.append(u)
    return (u, traj) if return_traj else u
