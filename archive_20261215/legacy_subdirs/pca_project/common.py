"""PCA 专用公共常量与评测器；Evaluator 与原项目实现完全一致。"""
import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
L, DIM = 16, 1024

class Evaluator:
    """cos：还原句向量与原句向量的平均余弦（反标准化后的 SONAR 空间）。
    top1：在整个 test 集句子池里，离还原向量最近的是否正是原句。"""

    def __init__(self, split='test', data='data'):
        self.mu = torch.tensor(np.load(f'{data}/mu.npy'), device=DEV).float()
        self.sg = torch.tensor(np.load(f'{data}/sigma.npy'), device=DEV).float()
        self.X = torch.tensor(np.load(f'{data}/{split}_x.npy').astype(np.float32), device=DEV)
        self.pool = F.normalize(self.denorm(self.X.reshape(-1, DIM)), dim=-1)

    def denorm(self, x):
        return x.float() * self.sg + self.mu

    @torch.no_grad()
    def score(self, xh, block_idx):
        """xh: [B,L,DIM]（标准化空间），block_idx: [B] 对应的 test 块号"""
        block_idx = torch.as_tensor(block_idx, device=DEV).long()
        n = xh.shape[1]
        gold = (block_idx[:, None] * n + torch.arange(n, device=DEV)).reshape(-1)
        q = F.normalize(self.denorm(xh.reshape(-1, DIM)), dim=-1)
        cos = (q * self.pool[gold]).sum(-1)
        hit = torch.cat([(q[i:i + 4096] @ self.pool.T).argmax(-1) == gold[i:i + 4096]
                         for i in range(0, len(q), 4096)])
        return round(cos.mean().item(), 4), round(hit.float().mean().item(), 4)
