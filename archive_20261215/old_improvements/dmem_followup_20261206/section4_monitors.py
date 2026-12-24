import collections,time
import torch
from .common import *
from .section4_data import Data,config
from .frozen.evaluate import score
from .frozen.frozen_diagnosis.frozen_previous.evaluate import load_token_cache,losses

@torch.no_grad()
def execute(ctx):
    assert read(latest(ctx.run,'evaluate')/'device_and_rules.json')['GPU_uuid']==ctx.gpu_uuid
    bridge=Bridge(ctx.device);load_token_cache(bridge,latest(ctx.run,'section4_tokens')/'token_cache.jsonl');versions=[p._version for p in bridge.model.parameters()];inv=inventory(ctx);protocol=read(latest(ORIGINAL,'prepare')/'evaluation_protocol.json')['cohorts'];control=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in control[:512] for e in r['entities']};newpool={e.casefold() for r in control for e in r['entities']}
    outputs=[];result=[];start=time.perf_counter()
    for method in ['CE256_REUSED','CE8','EXPRESSION','RANKING']:
        cfg=read(Path(inv['new_fit'])/'actual_config.json') if method=='CE256_REUSED' else config(ctx,method);data=Data(ctx,cfg)
        train=Path(inv['new_fit']) if method=='CE256_REUSED' else latest(ctx.run,'section4_train_'+method)
        cohorts={name:(spec['source'],spec['groups'][:1]) for name,spec in protocol.items() if name in ['train_natural','train_original','train_added']};cohorts['valid_controlled_original']=('controlled_valid',[0,1])
        for step in [250,500]:
            cp=train/f'checkpoint_{step:04}.pt'
            if not cp.exists():continue
            ck=torch.load(cp,map_location=ctx.device,weights_only=False);model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False)
            for name,(source,groups) in cohorts.items():
                rs,target,root,gold,blob=data.tensors(source,groups);pred=model(root,data.obs);assert float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max())==0.;raw=data.tf.from_u(pred).reshape(-1,1024);hyps=bridge.pipeline.predict(raw.float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);m,e=score(rs,hyps,oldpool,newpool);m.update(losses(raw,rs,bridge))
                result.append(dict(method=method,checkpoint=step,cohort=name,scope='fixed_training_monitor' if name.startswith('train') else 'frozen_original_controlled_valid_regression',training_input_form='rewritten_controlled' if method=='EXPRESSION' and source=='controlled_train' else 'original',input_sha256=__import__('hashlib').sha256(blob).hexdigest(),metrics=m))
                outputs.extend(dict(method=method,checkpoint=step,cohort=name,row=r,hyp=h,evidence=ev,human_review_status='PENDING_HUMAN_REVIEW') for r,h,ev in zip(rs,hyps,e));print('train_monitor',method,step,name,flush=True)
            del model,ck
        del data
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'metrics.jsonl',result);jsonl(ctx.out/'predictions.jsonl',outputs);write(ctx.out/'completion.json',dict(sets=len(result),sentences=len(outputs),seconds=time.perf_counter()-start,scope='Fixed shared training facts; EXPRESSION controlled monitors use its own rewritten training inputs, hence not a same-input algorithm comparison',development_not_test=True))
    return dict(sets=len(result),predictions=len(outputs))
