import numpy as np
import torch
from .util import rows,read
from .frozen_diag.legacy.data import Corpus
from .frozen_diag.legacy.transforms import Transform
from .frozen_diag.legacy.codecs import pack,unpack,mask

class Data:
    def __init__(self,ctx):
        self.ctx=ctx;self.train=Corpus(ctx.data,'train');self.valid=Corpus(ctx.data,'valid')
        self.metrics=sorted((ctx.history/'metrics').glob('*/frozen_protocol.json'))[-1].parent
        self.controls={s:rows(self.metrics/f'controlled_{s}.jsonl') for s in ('train','valid')}
        self.emb={s:np.load(self.metrics/f'controlled_{s}_emb.npy') for s in ('train','valid')}
        self.tf=Transform.load(ctx.data,ctx.device);self.obs=mask(device=ctx.device)
    def group_rows(self,source,indices):
        if source=='natural_train':rs=self.train.rows(self.train.groups[indices])
        elif source=='natural_valid':rs=self.valid.rows(np.asarray(indices))
        elif source in ('controlled_train','controlled_valid'):
            split=source.split('_')[-1];rs=[dict(r) for g in indices for r in self.controls[split][g*64:(g+1)*64]]
        else:raise ValueError('Only train and valid may be loaded')
        for i,r in enumerate(rs):r['diagnostic_root']=i//64
        return rs
    def tensors(self,source,indices):
        rs=self.group_rows(source,indices);tf=self.tf
        if source=='natural_train':
            c=self.train;g=c.groups[indices]
            legacy=tf.raw(c.raw_groups(g,self.ctx.device));target=tf.to_u(legacy)
            gold=torch.tensor(np.asarray(c.emb[g.reshape(-1,1)*16+np.arange(16)[None,:]]).reshape(-1,64,1024).copy(),device=self.ctx.device)
        elif source=='natural_valid':
            c=self.valid;g=np.asarray(indices);legacy=tf.raw(c.raw_groups(g,self.ctx.device));target=tf.to_u(legacy)
            gold=torch.tensor(np.asarray(c.emb[g.reshape(-1,1)*16+np.arange(16)[None,:]]).reshape(-1,64,1024).copy(),device=self.ctx.device)
        else:
            split=source.split('_')[-1];gold=torch.tensor(np.concatenate([self.emb[split][g*64:(g+1)*64] for g in indices]).reshape(-1,64,1024).copy(),device=self.ctx.device);target=tf.to_u(gold)
        blob=pack(target.detach().cpu().numpy().reshape(-1,4,16,1024));assert len(blob)==len(indices)*32768
        restored=torch.tensor(unpack(blob,len(indices)),device=self.ctx.device)
        return rs,target,restored,gold,blob
    def monitors(self,protocol):
        return {
          'train_natural':('natural_train',protocol['train_natural_group_indices']),
          'train_controlled':('controlled_train',protocol['train_controlled_group_indices']),
          'valid_natural':('natural_valid',protocol['valid_natural_groups']),
          'valid_controlled':('controlled_valid',[0,1]),
        }
