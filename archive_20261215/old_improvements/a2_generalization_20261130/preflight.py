import json
import numpy as np
import torch
from .util import latest,read,write,tensor_sha,norm,rows
from .bridge import Bridge
from .data import Data
from .evaluate import load_token_cache,evaluate_set,full_vector_valid,benchmark
from .frozen_diag.legacy.models import build
from .frozen_diag.overfit import accumulate_ce_gradient


def execute(ctx):
    prepared=latest(ctx.run,'prepare');protocol=read(prepared/'protocol.json');data=Data(ctx);bridge=Bridge(ctx.device);load_token_cache(bridge,prepared/'token_cache.jsonl')
    ck=torch.load(prepared/'shared_initial.pt',map_location=ctx.device,weights_only=False);model=build('A2-V',ck['constructor']).to(ctx.device);model.load_state_dict(ck['model'],strict=True);assert tensor_sha(model)==ck['tensor_sha256']
    assert all(not p.requires_grad for p in bridge.model.parameters())
    plan=rows(prepared/'shared_batch_plan.jsonl');batch=plan[0];rs,target,root,gold,blob=data.tensors(batch['source'],batch['root_group_indices'])
    assert len(rs)==256 and len(blob)==4*32768
    ps=list(model.parameters());raw=data.tf.from_u(model(root,data.obs)).reshape(-1,1024)[:11]
    probe=rs[:11];direct=bridge.weighted_ce(raw,probe);gd=torch.autograd.grad(direct,ps,allow_unused=True)
    raw=data.tf.from_u(model(root,data.obs)).reshape(-1,1024)[:11];value,g,_=accumulate_ce_gradient(raw,probe,bridge,np.arange(11),microbatch=8)
    gm=torch.autograd.grad(raw,ps,grad_outputs=g,allow_unused=True);err=norm([a-b for a,b in zip(gd,gm) if a is not None and b is not None])/max(norm(gd),1e-12)
    assert err<.002 and abs(value-float(direct))<.0002 and norm(gm)>0
    # Ordinary and critical use identical token IDs/lengths; only positive weights differ.
    tok,lens,w,masks=bridge.batch(probe);assert torch.all(w[:,:2]==0);assert all(w[i,int(n)-1]==1 for i,n in enumerate(lens));assert bridge.model.training is False
    raw=data.tf.from_u(model(root,data.obs)).reshape(-1,1024)[:11];ordinary=bridge.weighted_ce(raw,probe,policy='ordinary');go=torch.autograd.grad(ordinary,ps,allow_unused=True)
    difference=norm([a-b for a,b in zip(gd,go) if a is not None and b is not None]);assert difference>0 and all(p.grad is None for p in bridge.model.parameters())
    write(ctx.out/'gradient_acceptance.json',dict(microbatch_gradient_relative_error=err,direct_weighted_CE=float(direct),accumulated_weighted_CE=value,ordinary_CE=float(ordinary),weight_policy_gradient_difference=difference,decoder_frozen=True,optimizer_updates=0,decoder_max_sequence=bridge.model.max_target_seq_len,prepared_max_sequence=read(prepared/'tokenization_audit.json')['max_tokens'],no_truncation=True,CE_sentences_per_update=256))
    for override,folder in [('full_SONAR','ceiling'),('PCA_zero','zero')]:
        out=ctx.out/folder;out.mkdir()
        for name,(source,ids) in data.monitors(protocol).items():evaluate_set(ctx,out,name,data,source,ids,model,bridge,override)
    write(ctx.out/'initial_full_valid_vector.json',full_vector_valid(data,model));write(ctx.out/'initial_restoration_cost.json',benchmark(data,model,'natural_train',protocol['train_natural_group_indices']))
    return dict(actual_gradient_path=True,global_denominator_verified=True,CE_sentences=256,decoder_microbatch=8,no_updates=True,common_baselines_complete=True)
