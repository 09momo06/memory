import collections,random,time
import numpy as np
import torch
from .common import *
from .section4_data import Data as OriginalData
from .frozen.frozen_diagnosis.frozen_previous.evaluate import load_token_cache
from .layout_codec import dump

def execute(ctx):
    assert (ctx.run/'section5_formal_report.md').exists(),'Finish fixed-total field evaluation first'
    cases=[read(Path(x['path'])) for x in rows(latest(ctx.run,'evaluate')/'case_manifest.jsonl') if x['method']=='new4096_500'];leaf=[]
    for k,w in enumerate(CHAIN,1):
        ss=[c['per_leaf'][str(k)]['semantic'] for c in cases if c['source']=='controlled'];ref=sum(s['identifier_exact'].get('reference',0) for s in ss);hit=sum(s['identifier_exact'].get('hit',0) for s in ss);leaf.append(dict(leaf=k,prefix=w,ID_hit=hit,ID_reference=ref,ID_recall=hit/ref if ref else None))
    low=sum(x['ID_hit'] for x in leaf[:2])/sum(x['ID_reference'] for x in leaf[:2]);high=leaf[-1]['ID_recall'];trigger=high-low>=.10
    write(ctx.out/'trigger.json',dict(trigger=trigger,threshold='512-leaf ID recall exceeds pooled128-leaf recall by at least0.10; descriptive, not a causal dimension estimate',leaf=leaf,low128=low,high512=high,other_evidence='Historical same-sentence128-to1024 directPCA dimension diagnosis; not same-budget algorithm comparison'))
    if not trigger:return dict(status='NOT_TRIGGERED',evidence=leaf)
    inv=inventory(ctx);cfg=read(Path(inv['new_fit'])/'actual_config.json');cfg.update(method='LAYOUT_PROBE',controlled_rows_sha256=sha(Path(cfg['controlled_rows'])));data=OriginalData(ctx,cfg);bridge=Bridge(ctx.device);load_token_cache(bridge,latest(ORIGINAL,'prepare')/'token_cache.jsonl');versions=[p._version for p in bridge.model.parameters()];plan=rows(Path(cfg['base_plan']));p=next(p for p in plan if p['source']=='controlled_train');rs,target,root,gold,blob=data.tensors(p['source'],p['root_group_indices']);u=data.tf.to_u(gold).detach().requires_grad_(True);raw=data.tf.from_u(u).reshape(256,1024);gradient=torch.zeros_like(u);start=time.perf_counter();den=sum(sum(bool(cs) for cs in bridge.inspect(r)['categories']) for r in rs)
    raw_gradient=torch.zeros_like(raw)
    for offset in range(0,256,8):
        nll,w,masks=bridge.token_loss(raw[offset:offset+8],rs[offset:offset+8]);critical=torch.zeros_like(w,dtype=torch.bool)
        for m in masks.values():critical|=m
        critical&=w>0;loss=(nll*critical).sum()/den;raw_gradient.add_(torch.autograd.grad(loss,raw)[0])
    gradient=torch.autograd.grad(raw,u,grad_outputs=raw_gradient)[0]
    sensitivity=(gradient.detach().abs()*u.detach().abs()).reshape(-1,1024).mean(0).cpu().numpy();assert np.isfinite(sensitivity).all() and sensitivity.max()>0;np.save(ctx.out/'train_only_coordinate_sensitivity.npy',sensitivity)
    indices={'BALANCED':[list(range(256)) for _ in CHAIN],'SENSITIVE':[],'RANDOM':[]}
    for w in CHAIN:
        candidates=list(range(w,1024));selected=sorted(sorted(candidates,key=lambda j:(-float(sensitivity[j]),j))[:32]);rand=sorted(random.Random(SEED+600+w).sample(candidates,32));indices['SENSITIVE'].append(list(range(w-32))+selected);indices['RANDOM'].append(list(range(w-32))+rand)
    for name,idx in indices.items():
        path=ctx.out/(name+'_global_layout.bin');path.write_bytes(dump(idx));c=read(Path(inv['new_fit'])/'actual_config.json');token=latest(ORIGINAL,'prepare')/'token_cache.jsonl';c.update(status='PREPARED_MATCHED_MASK',training_started=False,method='LAYOUT_'+name,semantic_bytes=32768,layout_path=str(path),layout_sha256=sha(path),shared_layout_config_bytes=path.stat().st_size,per_root_index_bytes=0,indices_are_global_fixed=True,token_cache=str(token),token_cache_sha256=sha(token),max_updates=500,max_gpu_training_seconds=1800,CE_sentences=256,CE_microbatch=8,only_intervention='Fixed32KiB observed PCA coordinates; correspondingA2 trained from matchedinit')
        write(ctx.out/(name+'.json'),c)
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    write(ctx.out/'selector_protocol.json',dict(formula='mean_absolute(d critical-tokenNLL/du * u), across256 actual training sentences at fullSONAR vectors',source='controlled_train',root_indices=p['root_group_indices'],coordinate_replacement='each leaf drops last32 prefix coords, adds32 global nonprefix coords at indices>=original width',random_control='same prefix/count/candidate range, independent fixed RNG; equal-width leaves share table',selection_or_locked_used=False,valid_used_for_selector=False,probe_seconds=time.perf_counter()-start,limitation='Local first-order sensitivity heuristic; no claim of global optimality or irrecoverability',shared_coordinate_table_bytes=2064,per_root_coordinate_index_bytes=0))
    return dict(trigger=True,layouts=list(indices),selector_training_sentences=256,optimizer_updates=0)
