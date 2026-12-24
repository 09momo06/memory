"""Linear reconstruction limit on the training sample and sampling variance on validation."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .codec import Denoiser, layers
from .train import windows, save_csv


@torch.inference_mode()
def main(run):
    state = torch.load(run / "nets.pt", weights_only=True, map_location="cpu")
    mu, basis = state["mu"], state["basis"]
    d = len(mu)
    net = Denoiser(d, 4)
    net.load_state_dict(state["diffusion"])
    net.eval()
    train, valid = [windows((torch.from_numpy(np.load(run / f"{s}.npy")) - mu) @ basis,
                            "semantic")[0] for s in ("train", "valid")]
    results = []
    for depth, root in enumerate(layers(valid, 4)[1:], 1):
        # Eckart–Young on the centered concatenation of ordered leaves. The
        # smaller Gram matrix has the same nonzero spectrum as the covariance.
        x = train.reshape(-1, d * 2**depth).double()
        x -= x.mean(0)
        gram = x @ x.T if len(x) < x.shape[1] else x.T @ x
        eig = torch.linalg.eigvalsh(gram).clamp_min(0)
        kept = float(eig[-d:].sum() / eig.sum())
        floor = float(eig[:-d].sum() / x.numel())
        samples = [net.decode(root, depth, "diffusion", torch.Generator().manual_seed(seed))
                   for seed in range(42, 47)]
        scores = [float(F.cosine_similarity(p, valid, dim=-1).mean()) for p in samples]
        ensemble = torch.stack(samples).mean(0)
        row = dict(depth=depth, joint_rank=d, train_n=len(x), train_linear_energy=kept,
                   train_linear_min_mse=floor, valid_cos_mean=np.mean(scores),
                   valid_cos_sd=np.std(scores, ddof=1),
                   valid_ensemble_cos=float(F.cosine_similarity(ensemble, valid, dim=-1).mean()))
        results.append(row)
        print(row, flush=True)
    save_csv(run / "diagnostics.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    torch.set_num_threads(6)
    main(parser.parse_args().run)
