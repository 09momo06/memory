"""Zero-training direct PCA references at33/34/36KiB, never an untrained-mask A2."""
import hashlib,time,statistics
import numpy as np
import torch
from .common import *
from .frozen.evaluate import score
from .field_errors import code_details,unit_details
from .first_report import metric_values,micro

@torch.no_grad()
def execute(ctx):
    reference=latest(ctx.run,'evaluate');rules=read(reference/'device_and_rules.json');assert rules['GPU_uuid']==ctx.gpu_uuid
    items=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];tf=Transform.load(ctx.data,ctx.device);inv=inventory(ctx);train=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']};manifest=[];flat=[];costs=[];start=time.perf_counter()
    for extra in [1024,2048,4096]:
        delta=extra//128;widths=tuple(w+delta for w in CHAIN);assert 16*sum(widths)*2==32768+extra;label=f'PCA_zero_{(32768+extra)//1024}K';cache=ctx.run/'extra_vector_case_cache'/rules['cache_session'];cache.mkdir(parents=True,exist_ok=True)
        for i,x in enumerate(items):
            rs=rows(Path(x['folder'])/'rows.jsonl');u=np.load(Path(x['folder'])/'target.npy');blob=pack(u.reshape(-1,4,16,1024),widths);assert len(blob)==32768+extra;root=torch.tensor(unpack(blob,1,widths),device=ctx.device);raw=tf.from_u(root).reshape(64,1024);fp=digest(dict(root=x['root_id'],input=x['fingerprint'],widths=widths,device=rules['cache_session'],raw_sha256=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()));folder=cache/fp;folder.mkdir(exist_ok=True);path=folder/'case.json'
            if path.exists():record=read(path);assert record['fingerprint']==fp
            else:
                (folder/'root.fp16').write_bytes(blob);tick=time.perf_counter();hyps=bridge.pipeline.predict(raw.float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);metrics,evidence=score(rs,hyps,oldpool,newpool);per=[];leaves={};families={}
                for r,h,e in zip(rs,hyps,evidence):
                    d=dict(row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                    if r.get('facts',{}).get('relation')=='identifier':d['identifier']=code_details(r,h)
                    if 'facts' in r:d['unit']=unit_details(r,h)
                    per.append(d)
                for leaf in range(1,5):
                    ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];leaves[str(leaf)]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                for fam in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                    ids=[i for i,r in enumerate(rs) if r['facts']['relation']==fam];families[fam]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                record=dict(root_id=x['root_id'],condition=x['condition'],source=x['source'],replicate=x['replicate'],conversation_id=x['conversation_id'],method=label,n=64,root_bytes=len(blob),fingerprint=fp,metrics=metrics,per_leaf=leaves,per_relation=families,predictions=per,decode_and_score_seconds=time.perf_counter()-tick,restorer='none: direct inversePCA to frozenSONAR decoder',matched_mask_A2_used=False)
                write(path,record)
            manifest.append(dict(root_id=x['root_id'],method=label,path=str(path),sha256=sha(path)));flat.append(dict(root_id=x['root_id'],condition=x['condition'],method=label,root_bytes=len(blob),**metric_values(record)));costs.append(dict(root_id=x['root_id'],method=label,widths=list(widths),actual_bytes=len(blob),extra_cap=extra,restore_model_adapted='No restorer; directPCA diagnostic only'))
            print('extra_vector',label,i+1,len(items),flush=True)
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'case_manifest.jsonl',manifest);csvwrite(ctx.out/'per_root.csv',flat);jsonl(ctx.out/'actual_bytes.jsonl',costs);write(ctx.out/'completion.json',dict(cases=len(manifest),seconds=time.perf_counter()-start,training_updates=0,budgets=[33792,34816,36864],A2_untrained_masks_never_used=True,note='Different budgets and readout adaptation; cannot infer all-vector optimality or irrecoverability from this directPCA reference'))
    return dict(cases=len(manifest),training_updates=0)
