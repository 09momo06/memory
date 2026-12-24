"""LoCoMo evidence retrieval. No gradient or fit on the test conversations."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .codec import Denoiser, layers, semantic_order
from .train import save_csv, windows


class Pages:
    """A flat directory of compressed pages. The directory stores only roots and IDs.

    The bit-reversed slot order exposes each leaf's retained PCs as a strided
    view of its page. Insertions never need a copy of the original vectors.
    """
    def __init__(self, dim, depth):
        self.capacity = 2**depth
        self.depth = depth
        self.dim = dim
        self.count = 0
        self.roots = torch.zeros(4, dim)
        self.ids = torch.full((4, self.capacity), -1, dtype=torch.long)
        self.rev = torch.tensor([int(f"{i:0{depth}b}"[::-1], 2) for i in range(self.capacity)])

    def _write(self, i, ids, spectra):
        if i == len(self.roots):
            self.roots = torch.cat([self.roots, torch.zeros_like(self.roots)])
            self.ids = torch.cat([self.ids, torch.full_like(self.ids, -1)])
        self.count = max(self.count, i + 1)
        padded = torch.zeros(self.capacity, self.dim // self.capacity)
        keys = torch.full((self.capacity,), -1, dtype=torch.long)
        order = ids.argsort()
        padded[:len(ids)], keys[:len(ids)] = spectra[order], ids[order]
        # Pair real leaves before assigning empty slots.
        if len(ids) == self.capacity:
            order = semantic_order(padded[None])[0]
        else:
            order = torch.arange(self.capacity)
        self.ids[i] = keys[order]
        self.roots[i] = padded[order][self.rev].T.flatten()

    def insert(self, key, z):
        short = z[:self.dim // self.capacity]
        new_id = torch.tensor([key])
        if self.count == 0:
            self._write(0, new_id, short[None])
            return False
        view = self.roots[:self.count].view(self.count, -1, self.capacity).transpose(1, 2)
        # Maximum cosine over valid leaf prefixes retrieves the destination page.
        scores = (view @ short) / view.norm(dim=-1).clamp_min(1e-12)
        scores.masked_fill_(self.ids[:self.count, self.rev] < 0, -torch.inf)
        i = int(scores.flatten().argmax()) // self.capacity
        valid = self.ids[i] >= 0
        old_ids = self.ids[i, valid]
        old = view[i, self.rev][valid]
        if len(old) < self.capacity:
            self._write(i, torch.cat([old_ids, new_id]), torch.cat([old, short[None]]))
            return False
        # Overflow: move the half closest to the incoming memory to a new page.
        keep, move = (F.normalize(old) @ short).argsort().chunk(2)
        self._write(i, old_ids[keep], old[keep])
        self._write(self.count, torch.cat([old_ids[move], new_id]), torch.cat([old[move], short[None]]))
        return True

    def recover(self, net, method, rng):
        pred = net.decode(self.roots[:self.count, None], self.depth, method, rng)
        ids = self.ids[:self.count].flatten()
        good = ids >= 0
        return ids[good], pred.flatten(0, 1)[good]


def rank(q, candidates, ids):
    scores = F.normalize(q) @ F.normalize(candidates).T
    return ids[scores.topk(5).indices].tolist()


@torch.inference_mode()
def evaluate(run):
    config = json.loads((run / "validation.json").read_text())
    depth = config["selected_depth"]
    if not depth:
        raise ValueError("No validated compression depth")
    state = torch.load(run / "nets.pt", map_location="cpu", weights_only=True)
    basis, mu = state["basis"], state["mu"]
    nets = {}
    for method in ("diffusion", "direct"):
        net = Denoiser(len(mu), 4)
        net.load_state_dict(state[method])
        nets[method] = net.requires_grad_(False).eval()
    x = (torch.from_numpy(np.load(run / "test.npy")) - mu) @ basis
    q = (torch.from_numpy(np.load(run / "queries.npy")) - mu) @ basis
    conv = np.load("data/test_meta.npy")[:, 0]
    qa = [json.loads(s) for s in Path("data/locomo_qa_blocks.jsonl").read_text().splitlines()]
    assert len(q) == len(qa) and len(conv) == len(x)
    rows, costs, stats = [], [], []
    for c in np.unique(conv):
        blocks = np.flatnonzero(conv == c)
        idx = [i for i, a in enumerate(qa) if a["conv"] == c and a["sent_ids"]]
        queries = q[idx]
        src = x[blocks]
        ids = (torch.from_numpy(blocks)[:, None] * 16 + torch.arange(16)).flatten()
        ordered, order = windows(src, "semantic")
        roots = layers(ordered, depth)[-1].clone()
        ordered_ids = (torch.from_numpy(blocks)[:, None] * 16 + order).flatten()
        rankings = {"flat": rank(queries, src.flatten(0, 1), ids)}
        for method in ["pca", "direct", "diffusion"]:
            rng = torch.Generator().manual_seed(config["seed"] + int(c))
            net = nets.get(method, nets["diffusion"])
            pred = net.decode(roots, depth, method, rng)
            rankings[method] = rank(queries, pred.flatten(0, 1), ordered_ids)
        pages = Pages(len(mu), depth)
        for key, vec in zip(ids.tolist(), src.flatten(0, 1)):
            start = time.perf_counter()
            split = pages.insert(key, vec)
            costs.append(dict(conv=int(c), key=key, split=int(split), pages=pages.count,
                              ms=(time.perf_counter() - start) * 1000))
        keys, pred = pages.recover(nets["diffusion"], "diffusion",
                                   torch.Generator().manual_seed(config["seed"] + int(c)))
        assert torch.equal(keys.sort().values, ids)
        rankings["stream"] = rank(queries, pred, keys)
        stats.append(dict(conv=int(c), sentences=len(ids), static_roots=roots.numel() // len(mu),
                          stream_roots=pages.count, allocated_stream_roots=len(pages.roots)))
        for j, i in enumerate(idx):
            a = qa[i]
            gold = set(a["sent_ids"])
            assert gold.issubset(set(ids.tolist()))
            for method, ranking in rankings.items():
                top = ranking[j]
                rows.append(dict(qa_id=a["qa_id"], conv=int(c), category=a["category"],
                                 method=method, hits=top, hit1=int(top[0] in gold),
                                 hit5=int(bool(gold.intersection(top))),
                                 recall5=len(gold.intersection(top)) / len(gold)))
        print("conversation", c, stats[-1], flush=True)
    save_csv(run / "writes.csv", costs)
    save_csv(run / "storage.csv", stats)
    with (run / "rankings.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = []
    for method in rankings:
        for subset in ["all", "1-4"]:
            group = [r for r in rows if r["method"] == method and (subset == "all" or r["category"] != 5)]
            summary.append(dict(method=method, subset=subset, n=len(group),
                                **{k: np.mean([r[k] for r in group]) for k in ["hit1", "hit5", "recall5"]}))
    save_csv(run / "retrieval.csv", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    torch.set_num_threads(1)
    evaluate(parser.parse_args().run)
