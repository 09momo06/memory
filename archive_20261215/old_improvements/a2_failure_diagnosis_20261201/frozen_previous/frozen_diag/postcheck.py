import numpy as np
import torch
from pathlib import Path
from .util import latest,read,write,tensor_sha,norm,finite_grad
from .bridge import DiagnosticBridge
from .dataset import load
from .legacy.models import build
from .overfit import accumulate_ce_gradient


def execute(ctx):
    train=latest(ctx.run,'overfit');result=read(train/'result.json');checkpoint=Path(result['last_checkpoint']['path'])/'checkpoint.pt'
    ck=torch.load(checkpoint,map_location=ctx.device,weights_only=False);model=build('A2-T',ck['config']).to(ctx.device);model.load_state_dict(ck['model'],strict=True);model.eval()
    selected,tf,gold,target,root,obs,blob=load(ctx);assert blob==(train/'fixed_roots.fp16').read_bytes()
    bridge=DiagnosticBridge(ctx.device);parameters=list(model.parameters());version=[p._version for p in bridge.model.parameters()];before=tensor_sha(model)
    subset=selected[128:134]
    raw=tf.from_u(model(root,obs)).reshape(-1,1024)[128:134]
    direct=bridge.weighted_ce(raw,subset);gd=torch.autograd.grad(direct,parameters,allow_unused=True)
    raw=tf.from_u(model(root,obs)).reshape(-1,1024)[128:134]
    value,g,_=accumulate_ce_gradient(raw,subset,bridge,np.arange(6),microbatch=3)
    gm=torch.autograd.grad(raw,parameters,grad_outputs=g,allow_unused=True)
    difference=norm([a-b for a,b in zip(gd,gm) if a is not None and b is not None]);relative=difference/max(norm(gd),1e-12)
    assert abs(value-float(direct))<2e-4 and relative<.002
    model.zero_grad(set_to_none=True);raw=tf.from_u(model(root,obs)).reshape(-1,1024)[128:134]
    loss=bridge.weighted_ce(raw,subset);loss.backward();grads={name:float(p.grad.norm()) for name,p in model.named_parameters() if p.grad is not None}
    assert grads['inp.weight']>0 and grads['out.weight']>0 and grads['core.layers.0.self_attn.in_proj_weight']>0 and finite_grad(model)
    assert before==tensor_sha(model) and version==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    with torch.no_grad():
        swapped_raw=tf.from_u(model(root[torch.tensor([1,2,0],device=ctx.device)],obs)).reshape(-1,1024)
        denom=sum(sum(bridge.inspect(r)['actual_weights']) for r in selected);swapped_CE=0.
        for i in range(0,len(selected),8):
            batch=selected[i:i+8];weight=sum(sum(bridge.inspect(r)['actual_weights']) for r in batch)
            swapped_CE+=float(bridge.weighted_ce(swapped_raw[i:i+8],batch))*weight/denom
    write(ctx.out/'trained_A2_text_only_gradient.json',dict(checkpoint=str(checkpoint),loss=float(loss),direct_CE=float(direct),microbatch_CE=value,direct_gradient_norm=norm(gd),microbatch_gradient_norm=norm(gm),relative_gradient_difference=relative,actual_trained_parameter_gradient_norms=grads,decoder_gradients_none=True,decoder_unchanged=True,recovery_weights_unchanged=True,optimizer_updates=0,raw_recovery_vector_detached=False,matched_fixed_set_CE=result['last_checkpoint']['metrics']['weighted_CE'],root_permuted_fixed_set_CE=swapped_CE,permutation=[1,2,0]))
    return dict(trained_A2_text_gradient_finite_nonzero=True,microbatch_matches_direct=True,relative_error=relative,decoder_frozen=True,optimizer_updates=0)
