"""Static exact matching on CPU. Cache only the encoder's leaf traversal."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import networkx as nx
import time
from common import OLD,PRIOR,RUN,read,write,load,COUNTS

def path(split,d,method='dp',mode='semantic'):
    return OLD/'trees'/f'{split}_{method}_D{d}_{mode}.npz'

def plan(split,d,method='dp'):
    return read(PRIOR/'samples'/f"{split}_D{d}_{'main' if method=='dp' else 'fixed'}.json")

def windows(split,d,method):
    width=2**d
    if split=='train':
        n=int(np.load(PRIOR/'train_dp.npz')['offset'][-1])
        starts=list(range(0,n-width+1,width))
        if n%width: starts.append(n-width)
    else:
        starts=plan(split,d,method)['window_starts']
    return np.asarray(starts)[:,None]+np.arange(width)

