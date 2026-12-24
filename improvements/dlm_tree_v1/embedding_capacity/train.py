"""MSC only. Train on sibling pairs, validate free-running reconstruction from roots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .codec import Denoiser, layers, merge, semantic_order


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def windows(x, mode):
    if mode == "time":
        return x, torch.arange(x.shape[1]).expand(len(x), -1)
    order = semantic_order(x)
    return x[torch.arange(len(x))[:, None], order], order


def examples(x):
    levels = layers(windows(x, "semantic")[0], 4)
    d = x.shape[-1]
    return [(p.reshape(-1, d), y[..., d // 2:].reshape(-1, d))
            for y, p in zip(levels, levels[1:])]


def train(run, train_x, valid_x, steps, seed):
    samples, dev = examples(train_x), examples(valid_x)
    models, rows = {}, []
    for method in ["diffusion", "direct"]:
        torch.manual_seed(seed)
        net = Denoiser(train_x.shape[-1], len(samples))
        for i, (_, tail) in enumerate(samples):
            net.scale[i] = tail.square().mean().sqrt()
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng = torch.Generator().manual_seed(seed)
        for step in range(1, steps + 1):
            # Add one tree level per quarter, replaying shallower levels.
            max_depth = min(4, 1 + (step - 1) * 4 // steps)
            level = int(torch.randint(max_depth, (), generator=rng))
            parent, tail = samples[level]
            idx = torch.randint(len(parent), (256,), generator=rng)
            loss = net.loss(parent[idx], tail[idx], torch.full_like(idx, level), method == "direct")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if step == 1 or step % 100 == 0 or step == steps:
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    torch.manual_seed(100)
                    scores = [float(net.loss(p[:512], y[:512], torch.full((min(len(p),512),), j),
                                             method == "direct")) for j, (p, y) in enumerate(dev)]
                rows.append(dict(method=method, step=step, max_depth=max_depth,
                                 batch_depth=level + 1, train_loss=loss.item(),
                                 **{f"valid_d{i+1}": v for i, v in enumerate(scores)}))
                if step == 1 or step % 500 == 0:
                    print(method, step, scores, flush=True)
        models[method] = net.eval().requires_grad_(False)
    save_csv(run / "loss.csv", rows)
    return models


def metrics(truth, pred, conv_sizes):
    original, restored = truth.flatten(0, 1), pred.flatten(0, 1)
    cos = F.cosine_similarity(original, restored)
    hits = []
    for gold, guess in zip(original.split(conv_sizes), restored.split(conv_sizes)):
        scores = F.normalize(guess) @ F.normalize(gold).T
        hits.append(scores.argmax(1) == torch.arange(len(gold)))
    return dict(cos=float(cos.mean()), p10=float(cos.quantile(.1)),
                mse=float((original - restored).square().mean()),
                top1=float(torch.cat(hits).float().mean()))


def chain(x, n):
    """Left fold followed by last-in-first-out expansion. Same feature budget."""
    seq = x.reshape(-1, n, x.shape[-1])
    root = seq[:, 0]
    for new in seq.unbind(1)[1:]:
        root = merge(torch.stack((root, new), 1))
    recovered = []
    for _ in range(n - 1):
        pair = root.unflatten(1, (-1, 2)).transpose(1, 2)
        root, last = F.pad(pair, (0, x.shape[-1] // 2)).unbind(1)
        recovered.append(last)
    return torch.stack([root, *reversed(recovered)], 1).reshape_as(x)


@torch.inference_mode()
def evaluate(run, x, nets, seed):
    conv = np.load("data/valid_meta.npy")[:, 0]
    conv_sizes = (np.unique(conv, return_counts=True)[1] * 16).tolist()
    assert np.all(np.diff(conv) >= 0)
    results = []
    for mode in ["semantic", "time"]:
        ordered, ids = windows(x, mode)
        siblings = F.cosine_similarity(ordered[:, ::2], ordered[:, 1::2], dim=-1).mean().item()
        levels = layers(ordered, 4)
        for depth, roots in enumerate(levels[1:], 1):
            for method in ["pca", "direct", "one_step", "diffusion"]:
                net = nets["direct" if method == "direct" else "diffusion"]
                rng = torch.Generator().manual_seed(seed)
                y = net.decode(roots, depth, method, rng)
                pred = y[torch.arange(len(y))[:, None], ids.argsort(1)]
                results.append(dict(order=mode, depth=depth, leaves=2**depth,
                                    method=method, sibling_cos=siblings,
                                    **metrics(x, pred, conv_sizes)))
            if mode == "time":
                results.append(dict(order="chain", depth=2**depth - 1, leaves=2**depth,
                                    method="pca", sibling_cos=siblings,
                                    **metrics(x, chain(x, 2**depth), conv_sizes)))
    save_csv(run / "depth.csv", results)
    selected = 0
    for row in results:
        if row["order"] == "semantic" and row["method"] == "diffusion":
            print(row, flush=True)
            if row["cos"] >= .75 and row["top1"] >= .90 and row["depth"] == selected + 1:
                selected += 1
    (run / "validation.json").write_text(json.dumps(dict(
        selected_depth=selected, min_cos=.75, min_top1=.90, seed=seed,
        train_blocks=len(np.load(run / "train_ids.npy")), valid_blocks=len(x)), indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run = args.run
    x = torch.from_numpy(np.load(run / "train.npy"))
    mu = x.mean((0, 1))
    centered = (x - mu).flatten(0, 1)
    eig, basis = torch.linalg.eigh(centered.T @ centered)
    basis = basis.flip(1)
    train_x = (x - mu) @ basis
    valid_x = (torch.from_numpy(np.load(run / "valid.npy")) - mu) @ basis
    nets = train(run, train_x, valid_x, args.steps, args.seed)
    torch.save(dict(mu=mu, basis=basis, eigenvalues=eig.flip(0), steps=args.steps,
                    **{name: model.state_dict() for name, model in nets.items()}), run / "nets.pt")
    evaluate(run, valid_x, nets, args.seed)


if __name__ == "__main__":
    main()
