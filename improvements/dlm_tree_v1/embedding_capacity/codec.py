"""A fixed-rate binary encoder and conditional x0 diffusion over the missing coordinates."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def semantic_order(x):
    """Batched greedy maximum-cosine matching, earlier minimum timestamp on the left."""
    b, n, _ = x.shape
    if n < 1 or n & (n - 1):
        raise ValueError("semantic_order expects complete binary windows")
    ids = torch.arange(n).expand(b, n).unsqueeze(-1)
    rows = torch.arange(b)[:, None]
    while n > 1:
        unit = F.normalize(x, dim=-1)
        scores = (unit @ unit.mT).triu(1)
        scores.masked_fill_(torch.ones(n, n, dtype=torch.bool).tril(), -torch.inf)
        pairs = []
        for _ in range(n // 2):
            flat = scores.flatten(1).argmax(1)
            pair = torch.stack([flat // n, flat % n], 1)
            pairs.append(pair)
            scores[rows, pair] = -torch.inf
            scores.transpose(1, 2)[rows, pair] = -torch.inf
        # Current nodes are sorted by their earliest timestamp.
        order = torch.stack(pairs, 1)
        order = order[rows, order[..., 0].argsort(1)].flatten(1)
        n //= 2
        ids = ids[rows, order].reshape(b, n, -1)
        x = x[rows, order].reshape(b, n, 2, -1).mean(2)
    return ids[:, 0]


def merge(pair):
    """Interleave the leading half of two PCA spectra, discarding both tails."""
    d = pair.shape[-1]
    return pair[..., :d // 2].transpose(-2, -1).flatten(-2)


def unpack(root):
    return root.unflatten(-1, (-1, 2)).transpose(-2, -1)


def layers(leaves, depth):
    levels = [leaves]
    for _ in range(depth):
        levels.append(merge(levels[-1].unflatten(1, (-1, 2))))
    return levels


class Denoiser(nn.Module):
    def __init__(self, dim, levels, steps=8):
        super().__init__()
        self.steps = steps
        self.levels = levels
        self.net = nn.Sequential(nn.Linear(2 * dim + levels + 2, 512), nn.SiLU(),
                                 nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, dim))
        self.register_buffer("scale", torch.ones(levels, 1))
        angle = torch.linspace(0, math.pi / 2, steps + 1)
        self.register_buffer("signal", angle.cos().clamp_min(0))
        self.register_buffer("noise", angle.sin())

    def forward(self, parent, xt, t, level):
        features = torch.cat([F.layer_norm(parent, (parent.shape[-1],)), xt,
                              self.signal[t, None], self.noise[t, None],
                              F.one_hot(level, self.levels).float()], 1)
        return self.net(features)

    def loss(self, parent, tail, level, direct=False):
        t = (torch.full_like(level, self.steps) if direct else
             torch.randint(1, self.steps + 1, level.shape))
        scale = self.scale[level]
        xt = (torch.zeros_like(tail) if direct else
              self.signal[t, None] * tail / scale + self.noise[t, None] * torch.randn_like(tail))
        pred = self(parent, xt, t, level)
        return F.mse_loss(pred, tail / scale)

    def split(self, parent, depth, method, generator=None):
        head = unpack(parent)
        if method == "pca":
            return torch.cat([head, torch.zeros_like(head)], -1)
        flat = parent.reshape(-1, parent.shape[-1])
        level = torch.full((len(flat),), depth - 1, dtype=torch.long)
        if method == "direct":
            tail = self(flat, torch.zeros_like(flat), torch.full_like(level, self.steps), level)
        elif method in ("diffusion", "one_step"):
            xt = torch.randn(flat.shape, generator=generator)
            for step in range(self.steps, 0, -1):
                tail = self(flat, xt, torch.full_like(level, step), level)
                if step == 1 or method == "one_step":
                    break
                eps = (xt - self.signal[step] * tail) / self.noise[step]
                xt = self.signal[step - 1] * tail + self.noise[step - 1] * eps
        else:
            raise ValueError(method)
        return torch.cat([head, (tail * self.scale[depth - 1]).reshape_as(head)], -1)

    def decode(self, roots, depth, method, generator=None):
        current = roots
        for level in range(depth, 0, -1):
            current = self.split(current, level, method, generator).flatten(1, 2)
        return current
