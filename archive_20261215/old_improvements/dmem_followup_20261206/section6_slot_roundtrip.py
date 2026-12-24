"""Required fullSONAR placeholder roundtrip before any compressed-slot training."""
import collections,time
import numpy as np
import torch
from .common import *
from .slots import rewrite_root,marker,MARKERS
from .sidecar import serialize,repair,extract
from .frozen.evaluate import score
from .frozen.frozen_diagnosis.semantics import quantity,norm_date

def same_marker(f,c):
    tag=marker(f)
    if f['kind']=='num':return quantity(c['value'])==quantity(tag)
    if f['kind']=='date':return norm_date(c['value'])==norm_date(tag)
    return c['value'].casefold()==tag.casefold()

@torch.no_grad()
def execute(ctx):
    assert (ctx.run/'section5_formal_report.md').exists()
    inv=inventory(ctx);cfg=read(Path(inv['new_fit'])/'actual_config.json');train=rows(Path(cfg['controlled_rows']));plan=rows(Path(cfg['base_plan']));first=next(p for p in plan if p['source']=='controlled_train');groups=first['root_group_indices'];train_roots=[dict(root_id='slot_train_probe:g'+str(g),source='train_probe',condition='train_only',rows=[dict(r,diagnostic_root=0) for r in train[g*64:g*64+64]]) for g in groups]
    dev=[]
    for root in rows(latest(ctx.run,'prepare')/'stage1_roots.jsonl'):
        if root['source']=='controlled' and root['replicate']==0:dev.append(dict(root_id=root['root_id'],source='development',condition=root['condition'],rows=root['rows']))
    protocol=dict(markers=MARKERS,semantic_budget_for_next_stage=28672,field_cap=4096,format='mask only protected ID/number/date/name fields, preserve units/negation and every unprotected value',scope='All64 source clauses must parse by actual extractor; unstructured natural roots unchanged',train_only_acceptance_threshold=.95,criterion='At least95% protected marker fields uniquely bound by event/role in fullSONAR generated text; tag literal retention and role swaps separately reported',fallback='No compressed-slot training if train-only upstream acceptance fails; preserve evidence and limitations',training_updates=0)
    write(ctx.out/'frozen_protocol.json',protocol)
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);encoder.model.requires_grad_(False)
    bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']};records=[];start=time.perf_counter();train_bound=0;train_total=0;field_rows=[]
    for root in train_roots+dev:
        encoded,chosen,dropped,info=rewrite_root(root['rows']);assert info['qualified'];texts=[r['ref'] for r in encoded];unique=list(dict.fromkeys(texts));emb=encoder.predict(unique,source_lang='eng_Latn',batch_size=16).float();table={t:emb[i] for i,t in enumerate(unique)};raw=torch.stack([table[t] for t in texts]);hyps=bridge.pipeline.predict(raw,target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5)
        # Diagnostic full1024-dimensionalFP32 root, not a32KiB deployment claim.
        blob=raw.cpu().numpy().astype('<f4').tobytes();payload=serialize(blob,chosen,True);assert len(payload)<=4096;corrected,audit,stats=repair(blob,payload,hyps);protected=[f for f in chosen if marker(f) is not None];bound=0;retained=0;duplicates=0;role_swaps=0
        for f in protected:
            candidates,_=extract(hyps[f['slot']]);matches=[c for c in candidates if c['kind']==f['kind'] and c['role']==f['role'] and c['event']==f['event']];ok=len(matches)==1;kept=ok and same_marker(f,matches[0]);bound+=ok;retained+=kept;tag=marker(f)
            appearances=len(re.findall(r'(?<!\w)'+re.escape(tag)+r'(?!\w)',hyps[f['slot']],re.I));duplicated=appearances>1;duplicates+=duplicated
            field_rows.append(dict(root_id=root['root_id'],scope=root['source'],condition=root['condition'],slot=f['slot'],kind=f['kind'],role=f['role'],marker=tag,unique_role_slot_bound=ok,marker_semantically_retained=kept,duplicate_literal_marker=duplicated,encoded_reference=encoded[f['slot']]['ref'],hyp=hyps[f['slot']],restored=corrected[f['slot']]))
        for e,h in zip(encoded,hyps):
            a=parse(e['ref']);b=parse(h)
            if a and b and a['object'] and b['subject']==a['object'] and b['object']==a['subject']:role_swaps+=1
        originalmetrics,evidence=score(root['rows'],corrected,oldpool,newpool)
        if root['source']=='train_probe':train_bound+=bound;train_total+=len(protected)
        folder=ctx.out/'roots'/digest(root['root_id']);folder.mkdir(parents=True);(folder/'full1024_FP32.bin').write_bytes(blob);(folder/'fields.bin').write_bytes(payload);jsonl(folder/'encoded_rows.jsonl',encoded);jsonl(folder/'predictions.jsonl',[dict(source_row=r,encoded_ref=e['ref'],hyp=h,restored=o,evidence=v,human_review_status='PENDING_HUMAN_REVIEW') for r,e,h,o,v in zip(root['rows'],encoded,hyps,corrected,evidence)]);jsonl(folder/'binding_audit.jsonl',audit)
        records.append(dict(root_id=root['root_id'],scope=root['source'],condition=root['condition'],protected_fields=len(protected),bound=bound,marker_retained=retained,duplicate_markers=duplicates,confirmed_subject_object_marker_swaps=role_swaps,full_vector_diagnostic_bytes=len(blob),field_bytes=len(payload),metrics_after_exact_refill=originalmetrics));print('slot_fullSONAR',root['root_id'],'bound',bound,'of',len(protected),flush=True)
    passed=train_bound/train_total>=.95;assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'root_results.jsonl',records);csvwrite(ctx.out/'per_field.csv',field_rows);write(ctx.out/'decision.json',dict(train_only_upstream_pass=passed,train_bound=train_bound,train_fields=train_total,train_binding_rate=train_bound/train_total,threshold=.95,compress_slot_training_allowed=passed,valid_used_to_decide_acceptance=False,development_results_descriptive_only=True))
    doc='# 占位符完整SONAR往返检查\n\n'+table([{k:r[k] for k in ['root_id','scope','protected_fields','bound','marker_retained','duplicate_markers','confirmed_subject_object_marker_swaps','field_bytes']} for r in records])+f'\n\n训练侧功能槽位绑定率{train_bound}/{train_total}，预定阈值95%，通过={passed}。字面标记保留与唯一角色绑定分别计数；这不是人工语义准确率。仅在训练侧通过才允许压缩槽位训练。当前向量为完整1024维FP32诊断，262144字节/根，不作为32KiB算法胜负。实际补回值来自已序列化字段，不来自读取端原文；所有原文、标记文本、生成及补回结果均已保留。\n'
    (ctx.out/'report.md').write_text(doc);(ctx.run/'slot_roundtrip_report.md').write_text(doc);write(ctx.out/'completion.json',dict(roots=len(records),seconds=time.perf_counter()-start,training_updates=0,upstream_pass=passed,compressed_A2_not_tested_yet=True));return dict(upstream_pass=passed,train_binding_rate=train_bound/train_total,roots=len(records),training_updates=0)
