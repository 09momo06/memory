"""31/30/28KiB semantic roots with actual FP16 prefixes and matched masks."""
import hashlib
import numpy as np
import torch
from .common import *
from .section4_data import Data as OriginalData
WIDTHS={'31K':(120,120,248,504),'30K':(112,112,240,496),'28K':(96,96,224,480)}

def config(ctx):
    assert ctx.variant in WIDTHS
    c=read(Path(inventory(ctx)['new_fit'])/'actual_config.json');token=latest(ORIGINAL,'prepare')/'token_cache.jsonl';widths=WIDTHS[ctx.variant]
    c.update(status='PREPARED_MATCHED_MASK',training_started=False,method='SEMANTIC_'+ctx.variant,widths=list(widths),semantic_bytes=16*sum(widths)*2,field_cap=32768-16*sum(widths)*2,total_root_byte_cap=32768,only_intervention='Adapt A2 to shorter observed PCA prefixes; same4096 data, CE256, init, schedule and500 updates',max_updates=500,CE_sentences=256,CE_microbatch=8,token_cache=str(token),token_cache_sha256=sha(token),max_gpu_training_seconds=1800)
    assert c['semantic_bytes']+c['field_cap']==32768 and c['field_cap'] in [1024,2048,4096]
    return c

class Data(OriginalData):
    def __init__(self,ctx,cfg):
        super().__init__(ctx,cfg);self.widths=tuple(cfg['widths']);self.obs=mask(self.widths,device=ctx.device);self.semantic_bytes=cfg['semantic_bytes']
    def tensors(self,source,indices):
        rs,target,full,gold,fullblob=super().tensors(source,indices);self.last_full_input_sha256=hashlib.sha256(fullblob).hexdigest()
        blob=pack(target.detach().cpu().numpy().reshape(-1,4,16,1024),self.widths);assert len(blob)==len(indices)*self.semantic_bytes
        root=torch.tensor(unpack(blob,len(indices),self.widths),device=self.ctx.device)
        assert torch.equal(root.masked_select(self.obs.expand_as(root)),full.masked_select(self.obs.expand_as(full)))
        return rs,target,root,gold,blob
