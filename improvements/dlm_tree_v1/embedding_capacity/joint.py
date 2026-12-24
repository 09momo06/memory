"""MSC-only ablation. Let the conditional diffusion loss train the encoder too."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .codec import Denoiser, merge, unpack
from .train import metrics, save_csv, windows


class Merger(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.residual = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, 256),
                                      nn.SiLU(), nn.Linear(256, dim))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, children):
        pairs = children.unflatten(1, (-1, 2))
        return merge(pairs) + self.residual(pairs.flatten(2)) / children.size(-1)**.5


def objective(encoder, net, leaves, depth):
    # Backpropagate through every merge. Keep the denoising target fixed during
    # each update to prevent loss reduction by rescaling intermediate targets.
    levels = [leaves]
    for _ in range(depth):
        levels.append(encoder(levels[-1]))
    d = leaves.size(-1)
    parent = levels[-1]
    losses = []
    for i in range(depth - 1, -1, -1):
        gold = levels[i].detach()
        tail = gold[..., d // 2:].reshape(-1, d)
        level = torch.full((len(tail),), i, dtype=torch.long)
        t = torch.randint(1, net.steps + 1, level.shape)
        xt = net.signal[t, None] * (tail / net.scale[i]) + net.noise[t, None] * torch.randn_like(tail)
        pred = net(parent.reshape(-1, d), xt, t, level) * net.scale[i]
        head = unpack(parent)
        parent = torch.cat((head, pred.reshape_as(head)), -1).flatten(1, 2)
        losses.append(F.mse_loss(parent, gold) / net.scale[i].square())
    return torch.stack(losses).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    state = torch.load(run / "nets.pt", weights_only=True, map_location="cpu")
    mu, basis = state["mu"], state["basis"]
    train, valid = [(torch.from_numpy(np.load(run / f"{split}.npy")) - mu) @ basis
                    for split in ("train", "valid")]
    ordered, _ = windows(train, "semantic")
    net = Denoiser(len(mu), 4)
    net.scale.copy_(state["diffusion"]["scale"])
    encoder = Merger(len(mu))
    opt = torch.optim.AdamW([*net.parameters(), *encoder.parameters()], lr=.001)
    steps = state["steps"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history = []
    for step in range(1, steps + 1):
        maximum = min(4, 1 + (step - 1) * 4 // steps)
        level = int(torch.randint(maximum, (), generator=rng))
        n = 2**(level+1)
        trees = ordered.view(-1, n, len(mu))
        idx = torch.randint(len(trees), (512 // n,), generator=rng)
        loss = objective(encoder, net, trees[idx], level + 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            history.append(dict(step=step, depth=level+1, loss=loss.item()))
            if step % 600 == 0:
                print(history[-1], flush=True)
    save_csv(run / "joint_loss.csv", history)
    torch.save(dict(encoder=encoder.state_dict(), diffusion=net.state_dict()), run / "joint.pt")
    conv = np.load("data/valid_meta.npy")[:, 0]
    sizes = (np.unique(conv, return_counts=True)[1] * 16).tolist()
    results = []
    with torch.inference_mode():
        parent, ids = windows(valid, "semantic")
        for depth in range(1, 5):
            parent = encoder(parent)
            y = net.decode(parent, depth, "diffusion", torch.Generator().manual_seed(42))
            pred = y[torch.arange(len(y))[:, None], ids.argsort(1)]
            results.append(dict(depth=depth, **metrics(valid, pred, sizes)))
            print(results[-1], flush=True)
    save_csv(run / "joint_depth.csv", results)


if __name__ == "__main__":
    main()
