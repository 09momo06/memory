"""Only the root tensors survive compression. Skeletons contain no features."""
from dataclasses import dataclass
import torch
from .config import BEAM, DEPTH


@dataclass(frozen=True)
class Shape:
    lo: int
    hi: int
    key: int | None = None
    kids: tuple = ()

    def room(self, remaining):
        return remaining > 0 and (not self.kids or any(c.room(remaining-1) for c in self.kids))


@dataclass
class Root:
    meta: Shape
    z: torch.Tensor


def join(a, b, merge):
    if a.meta.lo > b.meta.lo:
        a, b = b, a
    return Root(Shape(a.meta.lo, max(a.meta.hi, b.meta.hi), kids=(a.meta, b.meta)),
                merge(a.z, b.z))


def pairs(routes):
    n = len(routes)
    s = torch.einsum("iad,jbd->ijab",routes,routes).amax((-2,-1))
    positions = torch.arange(n,device=s.device)
    s = s - .03*(positions[:,None]-positions[None,:]).abs()/n
    i, j = torch.triu_indices(n, n, 1, device=s.device)
    order = torch.argsort(s[i, j], descending=True, stable=True)
    used = set()
    for a, b in torch.stack((i[order], j[order]), -1).tolist():
        if a not in used and b not in used:
            used.update((a, b))
            yield a, b


@torch.no_grad()
def build(nodes, net, depth=DEPTH, chain=False):
    """Consume caller's list. Each tensor owns storage separate from other levels."""
    layer = sorted(nodes, key=lambda n: n.meta.lo)
    nodes.clear()
    for _ in range(depth):
        if len(layer) < 2:
            break
        linked = ([(i,i+1) for i in range(0,len(layer)-1,2)] if chain
                  else list(pairs(net.route_head(torch.cat([a.z for a in layer])))))
        matched = {i for pair in linked for i in pair}
        upper = [node for i, node in enumerate(layer) if i not in matched]
        for start in range(0, len(linked), 32):
            batch = linked[start:start+32]
            left, right = ([layer[p[k]] for p in batch] for k in (0, 1))
            z = net.merge(torch.cat([n.z for n in left]), torch.cat([n.z for n in right]))
            for a, b, c in zip(left, right, z.split(1)):
                upper.append(Root(Shape(a.meta.lo, max(a.meta.hi, b.meta.hi),
                                        kids=(a.meta, b.meta)), c.clone()))
        layer = sorted(upper, key=lambda n: n.meta.lo)
    return layer


def children(node, net, steps=4):
    split = net.once if steps == 1 else net.split
    return [Root(m, z) for m, z in zip(node.meta.kids, split(node.z, steps))]


@torch.no_grad()
def navigate(roots, q, net, steps=4, beam=BEAM, b0=4, internal_beam=4):
    # State holds node, source root, sibling and immediate parent, all reconstructed.
    def best(states, count):
        r = net.route_head(torch.cat([s[0].z for s in states]))
        idx = (r @ q.reshape(-1)).amax(-1).topk(min(len(states), count)).indices.tolist()
        return [states[i] for i in idx]
    active = best([(n, n, None, None) for n in roots], b0)
    while any(n.meta.kids for n, *_ in active):
        candidates = []
        for state in active:
            n, root = state[:2]
            if not n.meta.kids:
                candidates.append(state)
                continue
            a, b = children(n, net, steps)
            candidates += [(a, root, b, n), (b, root, a, n)]
        active = best(candidates, internal_beam)
    return active[:beam]


@torch.no_grad()
def incremental_insert(roots, new, net, depth=DEPTH):
    """Choose the closest root, expand only along the chosen path."""
    q = net.route_head(new.z)[0]

    def closest(options):
        r = net.route_head(torch.cat([x.z for x in options]))
        return int((r @ q.T).amax((-2,-1)).argmax())

    def insert(node, remaining):
        if not node.meta.kids:
            return join(node, new, net.merge), 1
        kids = children(node, net)
        available = [i for i, c in enumerate(kids) if c.meta.room(remaining-1)]
        ix = available[closest([kids[i] for i in available])]
        kids[ix], count = insert(kids[ix], remaining-1)
        return join(*kids, net.merge), count+1

    if roots:
        ix = closest(roots)
        if roots[ix].meta.room(depth):
            roots[ix], count = insert(roots[ix], depth)
            return count
    roots.append(new)
    return 0
