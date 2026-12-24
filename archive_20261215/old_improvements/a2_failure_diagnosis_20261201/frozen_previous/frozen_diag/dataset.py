import numpy as np
import torch
from .util import rows,latest
from .legacy.transforms import Transform
from .legacy.codecs import pack,unpack,mask

def load(ctx):
    audit=latest(ctx.run,'audit');selected=rows(audit/'fixed_train_rows.jsonl')
    metrics=sorted((ctx.history/'metrics').glob('*/frozen_protocol.json'))[-1].parent
    natural=np.load(ctx.data/'train_x.npy',mmap_mode='r');original=np.load(ctx.data/'train_emb.npy',mmap_mode='r');synthetic=np.load(metrics/'controlled_train_emb.npy')
    tf=Transform.load(ctx.data,ctx.device);raw=[]
    for r in selected:
        if r['split']=='train':
            raw.append(np.asarray(natural[r['sentence_index']//16,r['sentence_index']%16],dtype=np.float32))
        else:raw.append(synthetic[r['sentence_index']])
    values=torch.tensor(np.stack(raw),device=ctx.device).reshape(3,64,1024)
    legacy_gold=torch.stack([tf.raw(values[0]),tf.raw(values[1]),values[2]])
    gold=torch.tensor(np.stack([np.array(original[r['sentence_index']]) if r['split']=='train' else synthetic[r['sentence_index']] for r in selected]),device=ctx.device).reshape(3,64,1024)
    target=tf.to_u(legacy_gold)
    blob=pack(target.detach().cpu().numpy().reshape(3,4,16,1024));assert len(blob)==3*32768
    root=torch.tensor(unpack(blob,3),device=ctx.device);obs=mask(device=ctx.device)
    return selected,tf,gold,target,root,obs,blob
