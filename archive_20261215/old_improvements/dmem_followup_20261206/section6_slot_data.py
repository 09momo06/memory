import hashlib
import numpy as np
import torch
from .common import *
from .frozen.frozen_diagnosis.frozen_previous.data import Data as ParentData

def config(ctx):
    c=read(latest(ctx.run,'section6_slot_encode')/'actual_config.json');assert read(Path(c['upstream_acceptance_path']))['compress_slot_training_allowed'] and sha(Path(c['upstream_acceptance_path']))==c['upstream_acceptance_sha256'];return c
class Data(ParentData):
    def __init__(self,ctx,cfg):
        super().__init__(ctx);self.config=cfg;self.widths=tuple(cfg['widths']);self.obs=mask(self.widths,device=ctx.device);assert sha(Path(cfg['controlled_rows']))==cfg['controlled_rows_sha256'] and sha(Path(cfg['controlled_embeddings']))==cfg['controlled_embeddings_sha256'];rs=rows(Path(cfg['controlled_rows']));emb=np.load(cfg['controlled_embeddings']);source=rows(Path(cfg['source_rows']));assert len(rs)==4096 and emb.shape==(4096,1024) and len({r['ref'] for r in rs})==cfg['encoded_unique_texts']
        assert all(r['sentence_index']==s['sentence_index'] and r['source_reference']==s['ref'] and factkey(r['source_facts_from_actual_parser'])==factkey(s['facts']) for r,s in zip(rs,source));self.controls['train']=rs;self.emb['train']=emb
    def group_rows(self,source,indices):
        if source=='controlled_train':assert all(0<=g<64 for g in indices)
        return super().group_rows(source,indices)
    def tensors(self,source,indices):
        rs,target,full,gold,fullblob=super().tensors(source,indices);self.last_full_input_sha256=hashlib.sha256(fullblob).hexdigest();blob=pack(target.detach().cpu().numpy().reshape(-1,4,16,1024),self.widths);assert len(blob)==len(indices)*28672;root=torch.tensor(unpack(blob,len(indices),self.widths),device=self.ctx.device);assert torch.equal(root.masked_select(self.obs.expand_as(root)),full.masked_select(self.obs.expand_as(full)));return rs,target,root,gold,blob
