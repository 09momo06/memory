import numpy as np
import torch
from .common import *
from .frozen_previous.frozen_diag.legacy.transforms import Transform
from .frozen_previous.frozen_diag.legacy.models import build
from .frozen_previous.frozen_diag.legacy.codecs import mask,pack,unpack

@torch.inference_mode()
def execute(ctx):
    prep=latest(ctx.run,'prepare');enc=latest(ctx.run,'encode');gold=torch.tensor(np.load(enc/'SONAR_raw.npy'),device=ctx.device).reshape(4,64,1024);tf=Transform.load(ctx.data,ctx.device);u=tf.to_u(gold)
    raw={'SONAR_full':gold};blob=pack(u.cpu().numpy().reshape(4,4,16,1024));(ctx.out/'chain_roots.fp16').write_bytes(blob);root=torch.tensor(unpack(blob,4),device=ctx.device);obs=mask(device=ctx.device)
    raw['PCA_chain_zero']=tf.from_u(root);probes={}
    for name,path in read(prep/'checkpoint_inputs.json').items():
        checkpoint=torch.load(path,map_location=ctx.device,weights_only=False);model=build('A2-V',checkpoint['config']['model']).to(ctx.device).eval();model.load_state_dict(checkpoint['model'],strict=True);model.requires_grad_(False)
        assert model.steps==1 and checkpoint['config']['CE_policy']=='ordinary'
        restored=model(root,obs);prefix=float((restored-root).masked_select(obs.expand_as(restored)).abs().max());assert prefix==0
        raw[name]=tf.from_u(restored);probes[name]=dict(checkpoint_sha256=sha(Path(path)),checkpoint_update=checkpoint['update'],model_steps=1,trained_mask_only=True,prefix_max_error=prefix,trainable=False)
    dims=[]
    for d in [128,256,512,1024]:
        payload=u[...,:d].cpu().numpy().astype('<f2').tobytes();(ctx.out/f'uniform_{d}.fp16').write_bytes(payload);reload=torch.tensor(np.frombuffer(payload,dtype='<f2').reshape(4,64,d).copy().astype(np.float32),device=ctx.device)
        kept=torch.zeros_like(u);kept[...,:d]=reload;raw[f'PCA{d}']=tf.from_u(kept);dims.append(dict(dimensions=d,bytes_per_sentence=d*2,bytes_per_64_sentence_root=d*128,neural_recovery=False,coefficient_format='FP16 whitened PCA'))
    assert set(raw)==set(VARIANTS)
    for name,e in raw.items():assert torch.isfinite(e).all();np.save(ctx.out/f'{name}.npy',e.reshape(256,1024).cpu().numpy())
    err=float((tf.from_u(u)-gold).abs().max());assert err<1e-5
    write(ctx.out/'engineering.json',dict(PCA_roundtrip_FP32_max_error=err,raw_vs_PCA1024_FP16_max_error=float((raw['PCA1024']-gold).abs().max()),chain_root_bytes=len(blob)//4,checkpoint_probes=probes,dimensions=dims,rows_sha256=sha(prep/'diagnostic_rows.jsonl'),encoder_sha256=sha(enc/'SONAR_raw.npy'),training_updates=0))
    return dict(variants=VARIANTS,training_updates=0,root_groups=4,only_trained_mask_passed_to_A2=True)
