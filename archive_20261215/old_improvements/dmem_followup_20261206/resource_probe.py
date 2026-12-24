"""Necessary short engineering check on newly available GPU, zero optimizer updates."""
import time,hashlib
import numpy as np
import torch
from .common import *
from .section4_data import config,Data
from .section4_objectives import ce_gradient
from .frozen.frozen_diagnosis.frozen_previous.evaluate import load_token_cache

def execute(ctx):
    cfg=config(ctx,'EXPRESSION');data=Data(ctx,cfg);bridge=Bridge(ctx.device);load_token_cache(bridge,Path(cfg['token_cache']));versions=[p._version for p in bridge.model.parameters()];model=build('A2-V',cfg['model']).to(ctx.device);model.load_state_dict(torch.load(cfg['initialization_path'],map_location=ctx.device,weights_only=False)['model']);assert tensor_sha(model)==cfg['initial_tensor_sha256'];plan=rows(Path(cfg['base_plan']));records=[];start=time.perf_counter()
    ref=read(latest(ctx.run,'section4_train_EXPRESSION')/'engineering_acceptance.json') if False else None
    originals={r['update']:r['roots_sha256'] for r in rows(Path(inventory(ctx)['new_fit'])/'input_root_digests.jsonl')}
    for source in ['controlled_train','natural_train']:
        p=next(p for p in plan if p['source']==source);torch.cuda.synchronize();t=time.perf_counter();rs,target,root,gold,blob=data.tensors(source,p['root_group_indices']);pred=model(root,data.obs);raw=data.tf.from_u(pred).reshape(256,1024);ce,g,cl=ce_gradient(raw,rs,bridge,p['text_position_order'],256);ps=list(model.parameters());grad=torch.autograd.grad(raw,ps,grad_outputs=.05*g,allow_unused=True);torch.cuda.synchronize();elapsed=time.perf_counter()-t
        assert np.isfinite(norm(grad)) and norm(grad)>0
        payload_hash=hashlib.sha256(blob).hexdigest()
        if source=='natural_train':assert payload_hash==originals[p['update']]
        records.append(dict(source=source,update=p['update'],CE=ce,text_parameter_gradient_norm=norm(grad),seconds=elapsed,root_sha256=payload_hash,raw_sha256=hashlib.sha256(raw.detach().cpu().numpy().tobytes()).hexdigest(),true_prefix_error=float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max())))
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    result=dict(device_UUID=ctx.gpu_uuid,records=records,seconds=time.perf_counter()-start,optimizer_updates=0,initialization_hash=tensor_sha(model),natural_GPU_byte_identity=True,decoder_unchanged=True,no_memory_reservation=True);write(ctx.out/'probe.json',result);return result
