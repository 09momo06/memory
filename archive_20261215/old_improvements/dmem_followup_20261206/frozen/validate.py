import numpy as np
import torch
from .common import *
from .data import Data
from .frozen_diagnosis.frozen_previous.bridge import Bridge
from .frozen_diagnosis.frozen_previous.evaluate import load_token_cache
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.models import build
from .frozen_diagnosis.frozen_previous.frozen_diag.overfit import accumulate_ce_gradient


def execute(ctx):
    prep=latest(ctx.run,'prepare');data=Data(ctx);cfg=data.config;bridge=Bridge(ctx.device);load_token_cache(bridge,prep/'token_cache.jsonl')
    init=torch.load(prep/'shared_initial.pt',map_location=ctx.device,weights_only=False);model=build('A2-V',cfg['model']).to(ctx.device);model.load_state_dict(init['model']);assert tensor_sha(model)==cfg['initial_tensor_sha256']
    versions=[p._version for p in bridge.model.parameters()];rs,target,root,gold,blob=data.tensors('controlled_train',[8,9,10,63]);assert len(rs)==256 and len(blob)==4*32768
    expected=[data.controls['train'][g*64+i]['ref'] for g in [8,9,10,63] for i in range(64)];assert [r['ref'] for r in rs]==expected and rs[-1]['sentence_index']==4095
    ps=list(model.parameters());raw=data.tf.from_u(model(root,data.obs)).reshape(-1,1024)[:11];direct=bridge.weighted_ce(raw,rs[:11],policy='ordinary');gd=torch.autograd.grad(direct,ps,allow_unused=True)
    raw=data.tf.from_u(model(root,data.obs)).reshape(-1,1024)[:11];value11,g,_=accumulate_ce_gradient(raw,rs[:11],bridge,np.arange(11),8,'ordinary');gm=torch.autograd.grad(raw,ps,grad_outputs=g,allow_unused=True)
    error=norm([a-b for a,b in zip(gd,gm) if a is not None and b is not None])/max(norm(gd),1e-12);assert error<.002 and abs(value11-float(direct))<.0002 and norm(gm)>0
    raw=data.tf.from_u(model(root,data.obs)).reshape(-1,1024);value,g,_=accumulate_ce_gradient(raw,rs,bridge,np.arange(256),8,'ordinary');model_grads=torch.autograd.grad(raw,ps,grad_outputs=g,allow_unused=True);assert np.isfinite(norm(model_grads)) and norm(model_grads)>0
    active=sum(sum(w>0 for w in bridge.inspect(r)['actual_weights']) for r in rs);assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    write(ctx.out/'gradient_acceptance.json',dict(device=ctx.device,actual4096_loaded=True,positions=len(data.controls['train']),unique_texts=len({r['ref'] for r in data.controls['train']}),last_position_read=rs[-1]['sentence_index'],unequal_microbatch_gradient_relative_error=error,direct_11_sentence_CE=float(direct),micro_11_sentence_CE=value11,full256_ordinary_CE=value,CE_sentences=256,microbatches=32,effective_token_denominator=active,text_only_model_gradient_norm=norm(model_grads),decoder_unchanged=True,decoder_gradients_none=True,optimizer_updates=0,initial_tensor_sha256=tensor_sha(model)))
    # Fixed evaluation input snapshot; this is engineering preparation, not a new diagnostic selection.
    evaluation=ctx.out/'evaluation_inputs';evaluation.mkdir();manifest={}
    for name,spec in cohorts(ctx).items():
        rs,tgt,rt,gold,blob=data.tensors(spec['source'],spec['groups']);jsonl(evaluation/f'{name}_rows.jsonl',rs);np.save(evaluation/f'{name}_gold.npy',gold.cpu().numpy());np.save(evaluation/f'{name}_root.npy',rt.cpu().numpy());np.save(evaluation/f'{name}_target.npy',tgt.cpu().numpy());(evaluation/f'{name}_roots.fp16').write_bytes(blob)
        manifest[name]=dict(n=len(rs),root_bytes=len(blob),per_root_bytes=32768,scope=spec['scope'],rows_sha256=sha(evaluation/f'{name}_rows.jsonl'),root_sha256=sha(evaluation/f'{name}_root.npy'))
    write(evaluation/'manifest.json',manifest)
    result=dict(data_adapter_passed=True,full256_gradient_passed=True,device=ctx.device,GPU_validated=ctx.device.startswith('cuda'),training_updates=0,fixed_evaluation_sentences=sum(x['n'] for x in manifest.values()))
    write(ctx.out/'engineering_acceptance.json',result);return result
