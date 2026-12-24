"""Explicit4096 adapter; no fallback to the historical512 training pool."""
from types import SimpleNamespace
import numpy as np
import torch
from .common import *
from .frozen.data import Data as FullData

class Data(FullData):
    def __init__(self,ctx,cfg):
        original=SimpleNamespace(**vars(ctx));original.run=ORIGINAL
        super().__init__(original);self.ctx=ctx
        rs=rows(Path(cfg['controlled_rows']));emb=np.load(cfg['controlled_embeddings'])
        assert len(rs)==4096 and emb.shape==(4096,1024) and np.isfinite(emb).all()
        assert sha(Path(cfg['controlled_rows']))==cfg['controlled_rows_sha256']
        assert sha(Path(cfg['controlled_embeddings']))==cfg['controlled_embeddings_sha256']
        original_rows=rows(Path(inventory(ctx)['controlled4096_path']))
        assert all(a['facts']==b['facts'] and a['sentence_index']==b['sentence_index'] for a,b in zip(rs,original_rows))
        if cfg['method']!='EXPRESSION':assert rs==original_rows
        self.controls['train']=rs;self.emb['train']=emb;self.config=cfg

def config(ctx,name=None):
    name=name or ctx.variant
    assert name in ['CE8','EXPRESSION','RANKING']
    c=read(latest(ctx.run,'section4_prepare')/f'{name}.json')
    token=latest(ctx.run,'section4_tokens')/'token_cache.jsonl'
    c.update(token_cache=str(token),token_cache_sha256=sha(token),status='PREPARED_PENDING_ENGINEERING')
    if name=='EXPRESSION':
        emb=latest(ctx.run,'section4_encode')/'expression_embeddings.npy'
        c.update(controlled_embeddings=str(emb),controlled_embeddings_sha256=sha(emb))
    c.update(controlled_rows_sha256=sha(Path(c['controlled_rows'])))
    return c
