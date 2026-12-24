"""Differentiable inference for the original 3/3/2/1 SVD tree."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tree_ops import comp


@torch.no_grad()
def encode_chain(leaves):
    """CPU encoding only. Reuse original SVD, basis order, and fp32 coordinates.

    nodes 0..3 are leaves, 4 is c1, 5 is c2. No extra root compression.
    Stored projections are encoder side information, never recomputed from predictions.
    """
    if leaves.ndim != 4 or leaves.shape[1:3] != (4, 16):
        raise ValueError('expected [batch,4,16,dim]')
    nodes = [comp('svd', leaves[:, k].float()) for k in range(4)]
    z1, z2, z3, z4 = [n[0] for n in nodes]
    nodes.append(comp('svd', torch.cat((z1, z2), dim=1)))
    nodes.append(comp('svd', torch.cat((nodes[4][0], z3), dim=1)))
    return {
        'root': torch.cat((nodes[5][0], z4), dim=1),
        'basis': torch.stack([n[1] for n in nodes], dim=1),
        'projections': torch.stack([n[2] for n in nodes], dim=1),
    }


def cold_restore(model, z, basis, projections, level, *, amp=False,
                 checkpointing=False):
    """Original cold recurrence with autograd; no detach/no_grad on predictions.

    Only the neural forward uses optional bf16. Projection arithmetic stays fp32.
    Non-reentrant activation checkpointing preserves RNG state for dropout replay.
    """
    x = torch.bmm(basis.float(), z.float())
    lv = torch.full((len(x),), level, dtype=torch.long, device=x.device)
    for t in range(8, 0, -1):
        tt = torch.full_like(lv, t)
        pt = projections[:, t].float()
        with torch.autocast(x.device.type, dtype=torch.bfloat16,
                            enabled=amp and x.device.type == 'cuda'):
            if checkpointing and torch.is_grad_enabled():
                pred = checkpoint(model, x, tt, pt, lv, use_reentrant=False,
                                  preserve_rng_state=True)
            else:
                pred = model(x, tt, pt, lv)
        pred = pred.float()
        x = x - torch.bmm(pt, pred) + torch.bmm(projections[:, t-1].float(), pred)
    return x


def restore_chain(model, root, basis, projections, *, amp=False,
                  checkpointing=False, return_trace=False):
    """Restore c2 -> c1 -> four leaves. All ancestor gradients remain connected.

    model=None provides the original direct-expansion baseline.
    """
    def restore(z, b, p, lv):
        if model is None:
            return torch.bmm(b, z)
        return cold_restore(model, z, b, p, lv, amp=amp,
                            checkpointing=checkpointing)

    c2 = restore(root[:, :8], basis[:, 5], projections[:, 5], 2)
    c1 = restore(c2[:, :8], basis[:, 4], projections[:, 4], 1)
    inputs = torch.stack((c1[:, :8], c1[:, 8:], c2[:, 8:], root[:, 8:]), dim=1)
    n, _, _, dim = inputs.shape
    leaves = restore(inputs.reshape(n*4, 8, dim),
                     basis[:, :4].reshape(n*4, 16, 8),
                     projections[:, :4].reshape(n*4, 9, 16, 16), 0)
    leaves = leaves.reshape(n, 4, 16, dim)
    if return_trace:
        return leaves, {'c2': c2, 'c1': c1, 'leaf_inputs': inputs}
    return leaves


def leaf_losses(pred, target):
    """Four equally weighted leaf losses: original standardized MSE + cosine."""
    mse = (pred.float() - target.float()).square().mean(dim=(0, 2, 3))
    cosine = (1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean(dim=(0, 2))
    return mse + cosine


def local_consistency(root, basis, leaves, trace):
    """Consistency with received coordinates, not accuracy against the original."""
    pairs = [(trace['c2'], basis[:, 5], root[:, :8]),
             (trace['c1'], basis[:, 4], trace['c2'][:, :8])]
    pairs += [(leaves[:, k], basis[:, k], trace['leaf_inputs'][:, k]) for k in range(4)]
    return max(float((torch.bmm(b.transpose(1, 2), x) - z).abs().max())
               for x, b, z in pairs)
