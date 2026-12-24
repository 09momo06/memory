"""Separate immutable caches; only train/valid splits are accepted."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch.utils.data import Dataset
from .core import encode_chain


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def group_indices(meta, max_groups=0, seed=0):
    if meta.ndim != 2 or meta.shape[1] != 2:
        raise ValueError('metadata must have shape [blocks,2]')
    starts = [i for i in range(len(meta)-3)
              if meta[i, 1] % 4 == 0
              and np.all(meta[i:i+4, 0] == meta[i, 0])
              and np.array_equal(meta[i:i+4, 1], np.arange(meta[i, 1], meta[i, 1]+4))]
    if not starts:
        raise ValueError('no same-conversation consecutive four-block groups')
    starts = np.asarray(starts, dtype=np.int64)
    starts = starts[np.random.RandomState(seed).permutation(len(starts))]
    if max_groups:
        starts = starts[:max_groups]
    return starts[:, None] + np.arange(4)


def prepare_cache(data, cache_root, split, max_groups=0, seed=0, chunk=64):
    if split not in ('train', 'valid'):
        raise ValueError('training/selection must not read the test split')
    data, cache_root = Path(data).resolve(), Path(cache_root).resolve()
    xfile, mfile = data/f'{split}_x.npy', data/f'{split}_meta.npy'
    sources = [Path(__file__), Path(__file__).with_name('core.py')]
    root = Path(__file__).resolve().parents[1]
    sources += [root/n for n in ('ops.py', 'tree_ops.py', 'common.py')]
    identity = {'version': 1, 'split': split, 'data': str(data), 'max_groups': max_groups,
                'seed': seed, 'x_sha256': sha256(xfile), 'meta_sha256': sha256(mfile),
                'code': {p.name: sha256(p) for p in sources}}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    dest = cache_root/f'{split}_{key}'
    if (dest/'manifest.json').exists():
        manifest = json.loads((dest/'manifest.json').read_text())
        if manifest['identity'] != identity:
            raise ValueError('cache identity mismatch')
        return dest
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f'.{split}_building_', dir=cache_root))
    try:
        x = np.load(xfile, mmap_mode='r')
        meta = np.load(mfile)
        if x.ndim != 3 or x.shape[1] != 16 or len(x) != len(meta):
            raise ValueError('invalid source data/metadata shape')
        groups = group_indices(meta, max_groups, seed)
        n, dim = len(groups), x.shape[-1]
        np.save(tmp/'groups.npy', groups)
        shapes = {'root': (n, 16, dim), 'basis': (n, 6, 16, 8),
                  'projections': (n, 6, 9, 16, 16)}
        arrays = {name: np.lib.format.open_memmap(tmp/f'{name}.npy', mode='w+',
                  dtype=np.float32, shape=shape) for name, shape in shapes.items()}
        for start in range(0, n, chunk):
            leaves = torch.from_numpy(np.array(x[groups[start:start+chunk]], dtype=np.float32))
            if not torch.isfinite(leaves).all():
                raise ValueError('nonfinite source data')
            encoded = encode_chain(leaves)
            for name, tensor in encoded.items():
                if not torch.isfinite(tensor).all():
                    raise ValueError('nonfinite encoding')
                arrays[name][start:start+len(leaves)] = tensor.numpy()
            print(f'prepare {split}: {min(start+chunk,n)}/{n}', flush=True)
        for a in arrays.values():
            a.flush()
        del arrays
        manifest = {'identity': identity, 'n_groups': n, 'dim': dim,
                    'shapes': shapes, 'dtype': 'float32'}
        (tmp/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        os.rename(tmp, dest)
    except BaseException:
        shutil.rmtree(tmp)
        raise
    return dest


class ChainDataset(Dataset):
    def __init__(self, data, cache):
        self.cache = Path(cache)
        self.manifest = json.loads((self.cache/'manifest.json').read_text())
        split = self.manifest['identity']['split']
        self.x = np.load(Path(data)/f'{split}_x.npy', mmap_mode='r')
        self.groups = np.load(self.cache/'groups.npy')
        self.arrays = {n: np.load(self.cache/f'{n}.npy', mmap_mode='r')
                       for n in ('root', 'basis', 'projections')}
        for name, shape in self.manifest['shapes'].items():
            if list(self.arrays[name].shape) != list(shape) or self.arrays[name].dtype != np.float32:
                raise ValueError(f'invalid cache array: {name}')

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        d = {n: torch.from_numpy(np.array(a[i], copy=True)) for n, a in self.arrays.items()}
        d['target'] = torch.from_numpy(np.array(self.x[self.groups[i]], dtype=np.float32))
        d['blocks'] = torch.from_numpy(self.groups[i].copy())
        return d
