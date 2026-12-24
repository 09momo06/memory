import hashlib
import torch
from .common import *
from .section4_data import Data as ParentData
from . import layout_codec

def config(ctx):
    assert ctx.variant in ['BALANCED','SENSITIVE','RANDOM'];c=read(latest(ctx.run,'section6_layout_prepare')/(ctx.variant+'.json'));assert sha(Path(c['layout_path']))==c['layout_sha256'];return c
class Data(ParentData):
    def __init__(self,ctx,cfg):super().__init__(ctx,cfg);self.indices=layout_codec.load(Path(cfg['layout_path']).read_bytes());self.obs=layout_codec.mask(self.indices,ctx.device)
    def tensors(self,source,indices):
        rs,target,full,gold,fullblob=super().tensors(source,indices);self.last_full_input_sha256=hashlib.sha256(fullblob).hexdigest();blob=layout_codec.pack(target.detach().cpu().numpy().reshape(-1,4,16,1024),self.indices);root=torch.tensor(layout_codec.unpack(blob,len(indices),self.indices),device=self.ctx.device);shared=self.obs & mask(device=self.ctx.device)
        assert len(blob)==len(indices)*32768 and torch.equal(root.masked_select(shared.expand_as(root)),full.masked_select(shared.expand_as(full)))
        return rs,target,root,gold,blob
