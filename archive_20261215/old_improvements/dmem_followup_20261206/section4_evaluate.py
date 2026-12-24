"""Reuse same-device stage1 references and decode each new matched intervention."""
import time,hashlib
import numpy as np
import torch
from .common import *
from .frozen.evaluate import score
from .field_errors import code_details,unit_details

@torch.no_grad()
def execute(ctx):
    base=latest(ctx.run,'evaluate');settings=read(base/'device_and_rules.json');assert settings['GPU_uuid']==ctx.gpu_uuid,'Device changed: regenerate all reference outputs before comparing'
    assert settings['torch']==torch.__version__ and settings['field_parser_sha256']==sha(Path(__file__).with_name('field_errors.py'))
    inv=inventory(ctx);inputs=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];tf=Transform.load(ctx.data,ctx.device);obs=mask(device=ctx.device)
    control=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in control[:512] for e in r['entities']};newpool={e.casefold() for r in control for e in r['entities']}
    roots=torch.tensor(np.concatenate([unpack((Path(x['folder'])/'root.fp16').read_bytes(),1) for x in inputs]),device=ctx.device)
    case_manifest=[];registry={};generated=0;reused=0;start=time.perf_counter();cache=ctx.run/'section4_case_cache'/settings['cache_session'];cache.mkdir(parents=True,exist_ok=True)
    for variant in ['CE8','EXPRESSION','RANKING']:
        train=latest(ctx.run,'section4_train_'+variant);result=read(train/'result.json')
        for step in [250,500]:
            checkpoint=train/f'checkpoint_{step:04}.pt'
            if not checkpoint.exists():continue
            label=f'{variant}_{step}';ck=torch.load(checkpoint,map_location=ctx.device,weights_only=False);assert ck['update']==step
            cfg=ck['config'];assert ck['initial_tensor_sha256']==inv['initialization_hash']==cfg['initial_tensor_sha256']
            model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);tensor_hash=tensor_sha(model);cp_hash=sha(checkpoint)
            registry[label]=dict(path=str(checkpoint),sha256=cp_hash,tensor_sha256=tensor_hash,constructor=cfg['model'],update=step,training_result=result)
            blocks=[]
            for i in range(0,len(inputs),4):
                p=model(roots[i:i+4],obs);assert float((p-roots[i:i+4]).masked_select(obs.expand_as(p)).abs().max())==0;blocks.append(tf.from_u(p))
            rawall=torch.cat(blocks);assert tensor_sha(model)==tensor_hash;del model,ck
            for index,item in enumerate(inputs):
                raw=rawall[index].reshape(64,1024);rs=rows(Path(item['folder'])/'rows.jsonl');rawsha=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest();fp=digest(dict(device=settings['cache_session'],input=item['fingerprint'],method=label,raw_sha256=rawsha,checkpoint=cp_hash));path=cache/(fp+'.json')
                if path.exists():
                    record=read(path);assert record['fingerprint']==fp and record['root_id']==item['root_id'];reused+=64
                else:
                    tick=time.perf_counter();hyps=bridge.pipeline.predict(raw.float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);metrics,evidence=score(rs,hyps,oldpool,newpool)
                    leaves={};families={}
                    for leaf in range(1,5):
                        ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];leaves[str(leaf)]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                    for fam in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                        ids=[i for i,r in enumerate(rs) if r['facts']['relation']==fam];families[fam]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                    per=[]
                    for r,h,e in zip(rs,hyps,evidence):
                        detail=dict(row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                        if r.get('facts',{}).get('relation')=='identifier':detail['identifier']=code_details(r,h)
                        if 'facts' in r:detail['unit']=unit_details(r,h)
                        per.append(detail)
                    record=dict(fingerprint=fp,root_id=item['root_id'],condition=item['condition'],source=item['source'],replicate=item['replicate'],conversation_id=item['conversation_id'],method=label,checkpoint=registry[label],n=64,root_bytes=32768,input_sha256=item['files']['root.fp16'],raw_sha256=rawsha,metrics=metrics,per_leaf=leaves,per_relation=families,predictions=per,decode_and_score_seconds=time.perf_counter()-tick)
                    atomic(path,record);generated+=64
                case_manifest.append(dict(root_id=item['root_id'],method=label,path=str(path),sha256=sha(path),fingerprint=fp));print('section4_eval',label,index+1,len(inputs),'new',generated,'reused',reused,flush=True)
            jsonl(ctx.out/f'{label}_case_manifest.jsonl',[x for x in case_manifest if x['method']==label])
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    for x in rows(base/'case_manifest.jsonl'):assert sha(Path(x['path']))==x['sha256']
    jsonl(ctx.out/'case_manifest.jsonl',case_manifest);write(ctx.out/'checkpoint_registry.json',registry);write(ctx.out/'completion.json',dict(new_generated=generated,reused=reused,seconds=time.perf_counter()-start,reference_evaluation=str(base),same_GPU_uuid=ctx.gpu_uuid,decoder_unchanged=True,heldout_selection_or_locked_used=False))
    return dict(methods=list(registry),new_generated=generated,reused=reused)
