import numpy as np
import torch
from .common import *
from .frozen_diagnosis.frozen_previous.data import Data as OriginalData
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.codecs import pack,unpack

class Data(OriginalData):
    """External4096 is mandatory. Never accept the historical512 loader as training input."""
    def __init__(self,ctx):
        super().__init__(ctx)
        p=latest(ctx.run,'prepare');e=latest(ctx.run,'encode');self.config=read(e/'actual_config.json')
        assert self.config['controlled_positions']==4096 and self.config['controlled_unique_texts']==3977
        source=Path(self.config['controlled_rows']);emb=Path(self.config['controlled_embeddings'])
        assert sha(source)==self.config['controlled_rows_sha256'] and sha(emb)==self.config['controlled_embeddings_sha256']
        external=rows(source);encoded=np.load(emb);self.original_controls=self.controls['train'];self.original_embeddings=self.emb['train']
        assert len(external)==4096 and len({r['ref'] for r in external})==3977 and encoded.shape==(4096,1024)
        assert external[:512]==self.original_controls and np.array_equal(encoded[:512],self.original_embeddings)
        assert np.isfinite(encoded).all()
        self.controls['train']=external;self.emb['train']=encoded
        diag=diagnosis(ctx);self.diag_rows=rows(latest(diag,'prepare')/'diagnostic_rows.jsonl');self.diag_emb=np.load(latest(diag,'encode')/'SONAR_raw.npy');assert len(self.diag_rows)==256 and self.diag_emb.shape==(256,1024)
    def group_rows(self,source,indices):
        if source=='diagnostic':
            rs=[dict(r) for g in indices for r in self.diag_rows[g*64:g*64+64]]
            for i,r in enumerate(rs):r['diagnostic_root']=i//64
            return rs
        if source=='controlled_train':assert all(0<=g<64 for g in indices)
        return super().group_rows(source,indices)
    def tensors(self,source,indices):
        if source!='diagnostic':return super().tensors(source,indices)
        rs=self.group_rows(source,indices);gold=torch.tensor(np.concatenate([self.diag_emb[g*64:g*64+64] for g in indices]).copy(),device=self.ctx.device).reshape(-1,64,1024);target=self.tf.to_u(gold)
        blob=pack(target.cpu().numpy().reshape(-1,4,16,1024));assert len(blob)==len(indices)*32768
        return rs,target,torch.tensor(unpack(blob,len(indices)),device=self.ctx.device),gold,blob
