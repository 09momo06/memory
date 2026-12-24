import numpy as np
import torch
from .common import *

@torch.no_grad()
def execute(ctx):
    inv=inventory(ctx);bridge=Bridge(ctx.device);tf=Transform.load(ctx.data,ctx.device);obs=mask(device=ctx.device);cached=latest(ORIGINAL,'validate')/'evaluation_inputs';rs=rows(cached/'train_original_rows.jsonl');root=torch.tensor(np.load(cached/'train_original_root.npy'),device=ctx.device);gold=torch.tensor(np.load(cached/'train_original_gold.npy'),device=ctx.device)
    oldpred=rows(latest(ORIGINAL,'evaluate')/'predictions.jsonl');records={}
    for label in ['old512_500','new4096_500']:
        item=inv['checkpoints'][label];ck=torch.load(item['path'],map_location=ctx.device,weights_only=False);m=build('A2-V',item['constructor']).to(ctx.device).eval();m.load_state_dict(ck['model']);m.requires_grad_(False);pred=m(root,obs);prefix=float((pred-root).masked_select(obs.expand_as(pred)).abs().max());assert prefix==0
        hs=bridge.generate(tf.from_u(pred).reshape(-1,1024)[:16]);modeltag=label.rsplit('_',1)[0];expected=[p['hyp'] for p in oldpred if p['model']==modeltag and p['update']==500 and p['cohort']=='train_original'][:16];assert len(expected)==16
        exact=sum(a==b for a,b in zip(hs,expected));assert exact>=14, 'Known predictions differ substantially; inspect device/transform/order before bulk evaluation'
        records[label]=dict(exact_prediction_matches=exact,n=16,prefix_max_error=prefix,examples=[dict(ref=r['ref'],prior=b,current=a) for r,a,b in zip(rs,hs,expected)],checkpoint_sha256=sha(Path(item['path'])))
    blob=(Path(rows(latest(ctx.run,'encode')/'input_manifest.jsonl')[0]['folder'])/'root.fp16').read_bytes();assert len(blob)==32768
    u=unpack(blob,1);assert pack(u.reshape(1,4,16,1024))==blob
    assert float((tf.from_u(tf.to_u(gold))-gold).abs().max())<1e-5
    write(ctx.out/'engineering.json',dict(checkpoints=records,root_bytes=32768,leaf_order_verified=True,PCA_inverse_passed=True,training_updates=0,device=ctx.device,GPU_uuid=ctx.gpu_uuid))
    return dict(known_checkpoints=2,generation_samples=32,root_budget=32768,training_updates=0)
