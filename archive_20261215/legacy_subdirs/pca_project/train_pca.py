"""训练 PCA 算子的还原网络。
单层：python train_pca.py --out ckpt/pca/single.pt
多层：python train_pca.py --multilevel --out ckpt/pca/multi.pt   （第 0/1/2 层混合，带层级条件）
验证 loss 在 valid 集第 0 层上计算，创新低时保存。
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from common import DEV
from pca_mem import K, LAY, LEAF, load, to_u
from pca_model import RestorerPCA, mask_table

p = argparse.ArgumentParser()
p.add_argument('--data', default='data')
p.add_argument('--multilevel', action='store_true')
p.add_argument('--steps', type=int, default=30000)
p.add_argument('--bs', type=int, default=256)
p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--eval_every', type=int, default=500)
p.add_argument('--out', required=True)
a = p.parse_args()
torch.manual_seed(0)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
pca = load(f'{a.data}/ops/pca.npz')
sigma = np.load(f'{a.data}/sigma.npy')


def to_u_tensor(path, limit=None, saved_u=None):
    if saved_u is not None:
        return torch.tensor(np.load(saved_u)[:limit].astype(np.float32)).to(DEV)
    y = np.load(path)[:limit].astype(np.float32)
    u = np.concatenate([to_u(y[i:i + 2048], pca, sigma) for i in range(0, len(y), 2048)])
    return torch.tensor(u).to(DEV)


# 各级的 (数据, 布局, 层级)
Us, LAYS, LVS = [to_u_tensor(f'{a.data}/train_x.npy')], [LEAF], [0]
if a.multilevel:
    for lv in (1, 2):
        Us.append(to_u_tensor(None, saved_u=f'{a.data}/ops/train_u_lv{lv}.npy'))
        LAYS.append(LAY['c1'] if lv == 1 else LAY['c2'])
        LVS.append(lv)
U = torch.cat([x.half() for x in Us])
LEV = torch.tensor(np.concatenate([np.full(len(x), lv) for x, lv in zip(Us, LVS)])).long().to(DEV)
MT = torch.stack([mask_table(lay) for lay in LAYS]).to(DEV)          # [n_lv, K+1, 1024]
Uv = to_u_tensor(f'{a.data}/valid_x.npy', 1024)
print('samples per level', [len(x) for x in Us], 'valid', tuple(Uv.shape), flush=True)
del Us

LEVELS = len(LAYS) if a.multilevel else 0


def lossf(pred, x0):
    return F.mse_loss(pred, x0) + (1 - F.cosine_similarity(pred, x0, dim=-1)).mean()


model = RestorerPCA(K=K, levels=LEVELS).to(DEV)
MT0 = mask_table(LEAF)
gv = torch.Generator(device=DEV).manual_seed(1)
tv = torch.randint(1, K + 1, (len(Uv),), device=DEV, generator=gv)
mv = MT0[tv]
uv_in = Uv * mv[:, None]


@torch.no_grad()
def val_loss():
    model.eval()
    l = lossf(model(uv_in, tv, mv, torch.zeros_like(tv) if LEVELS else None).float(), Uv).item()
    model.train()
    return l


val_base = lossf(uv_in, Uv).item()
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=max(0.05, 2 / a.steps))
best, log, t0 = float('inf'), [], time.time()
for step in range(a.steps):
    ii = torch.randint(0, len(U), (a.bs,), device=DEV)
    u0 = U[ii].float()
    lv = LEV[ii]
    t = torch.randint(1, K + 1, (a.bs,), device=DEV)
    m = MT[lv, t]                                   # [bs,1024]
    ui = u0 * m[:, None]                            # 逐元素相乘需要位置维
    with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == 'cuda'):
        pred = model(ui, t, m, lv if LEVELS else None)
    loss = lossf(pred.float(), u0)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % a.eval_every == 0 or step == a.steps - 1:
        vl = val_loss()
        print(f'step {step} train {loss.item():.4f} | val {vl:.4f} (no-restore {val_base:.4f}) {time.time() - t0:.0f}s', flush=True)
        log.append({'step': step, 'train': loss.item(), 'val': vl, 'val_base': val_base})
        if vl < best:
            best = vl
            torch.save({'model': model.state_dict(), 'K': K, 'levels': LEVELS}, a.out)
json.dump(log, open(a.out.replace('.pt', '_log.json'), 'w'))
print(f'saved best ckpt to {a.out} (val {best:.4f}, no-restore {val_base:.4f}, reduction {(val_base - best) / val_base * 100:.2f}%)')
