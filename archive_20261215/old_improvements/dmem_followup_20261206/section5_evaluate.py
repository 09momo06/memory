import hashlib,time
import numpy as np
import torch
from .common import *
from .section5_data import WIDTHS
from .field_errors import code_details,unit_details
from .frozen.evaluate import score

@torch.no_grad()
def execute(ctx):
    rules=read(latest(ctx.run,'evaluate')/'device_and_rules.json');assert rules['GPU_uuid']==ctx.gpu_uuid,'Reevaluate full32KiB references on this device before comparing'
    inputs=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];tf=Transform.load(ctx.data,ctx.device);inv=inventory(ctx);train=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']};manifest=[];input_records=[];registry={};generated=0;reused=0;start=time.perf_counter()
    for variant,widths in WIDTHS.items():
        folderbase=ctx.run/'short_input_cache'/digest(dict(widths=widths,input_manifest=sha(latest(ctx.run,'encode')/'input_manifest.jsonl')));roots=[];bytes_per_root=16*sum(widths)*2
        for item in inputs:
            folder=folderbase/digest(item['root_id']);folder.mkdir(parents=True,exist_ok=True);original=Path(item['folder']);target=np.load(original/'target.npy');blob=pack(target.reshape(-1,4,16,1024),widths);assert len(blob)==bytes_per_root
            path=folder/'root.fp16'
            if path.exists():assert path.read_bytes()==blob
            else:path.write_bytes(blob)
            root=unpack(path.read_bytes(),1,widths);full=unpack((original/'root.fp16').read_bytes(),1);observed=mask(widths).numpy();assert np.array_equal(root[observed],full[observed]);roots.append(root)
            input_records.append(dict(variant=variant,root_id=item['root_id'],folder=str(folder),root_bytes=bytes_per_root,field_cap=32768-bytes_per_root,root_sha256=sha(path),source_input_fingerprint=item['fingerprint']))
        roots=torch.tensor(np.concatenate(roots),device=ctx.device);obs=mask(widths,device=ctx.device);tr=latest(ctx.run,'section5_train_'+variant);result=read(tr/'result.json')
        for step in [250,500]:
            cp=tr/f'checkpoint_{step:04}.pt'
            if not cp.exists():continue
            ck=torch.load(cp,map_location=ctx.device,weights_only=False);cfg=ck['config'];assert tuple(cfg['widths'])==widths and ck['update']==step and cfg['initial_tensor_sha256']==inv['initialization_hash'];model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);label=f'{variant}_{step}';cpsha=sha(cp);registry[label]=dict(path=str(cp),sha256=cpsha,tensor_sha256=tensor_sha(model),widths=list(widths),semantic_bytes=bytes_per_root,field_cap=32768-bytes_per_root,training_result=result)
            blocks=[]
            for i in range(0,len(roots),4):
                pred=model(roots[i:i+4],obs);assert float((pred-roots[i:i+4]).masked_select(obs.expand_as(pred)).abs().max())==0;blocks.append(tf.from_u(pred))
            rawall=torch.cat(blocks);assert tensor_sha(model)==registry[label]['tensor_sha256'];del model,ck
            cache=ctx.run/'section5_case_cache'/rules['cache_session'];cache.mkdir(parents=True,exist_ok=True)
            for index,item in enumerate(inputs):
                rs=rows(Path(item['folder'])/'rows.jsonl');raw=rawall[index].reshape(64,1024);rawsha=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest();fp=digest(dict(device=rules['cache_session'],root_id=item['root_id'],widths=widths,method=label,checkpoint=cpsha,raw_sha256=rawsha));path=cache/(fp+'.json')
                if path.exists():
                    record=read(path);assert record['root_id']==item['root_id'] and record['fingerprint']==fp;reused+=64
                else:
                    tick=time.perf_counter();hyps=bridge.pipeline.predict(raw.float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);metrics,evidence=score(rs,hyps,oldpool,newpool);leaves={};families={}
                    for leaf in range(1,5):
                        ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];leaves[str(leaf)]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                    for fam in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                        ids=[i for i,r in enumerate(rs) if r['facts']['relation']==fam];families[fam]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                    preds=[]
                    for r,h,e in zip(rs,hyps,evidence):
                        d=dict(row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                        if r.get('facts',{}).get('relation')=='identifier':d['identifier']=code_details(r,h)
                        if 'facts' in r:d['unit']=unit_details(r,h)
                        preds.append(d)
                    record=dict(root_id=item['root_id'],condition=item['condition'],source=item['source'],replicate=item['replicate'],conversation_id=item['conversation_id'],method=label,fingerprint=fp,widths=list(widths),n=64,root_bytes=bytes_per_root,input_sha256=sha(folderbase/digest(item['root_id'])/'root.fp16'),checkpoint=registry[label],metrics=metrics,per_leaf=leaves,per_relation=families,predictions=preds,decode_and_score_seconds=time.perf_counter()-tick)
                    atomic(path,record);generated+=64
                manifest.append(dict(root_id=item['root_id'],variant=variant,checkpoint=step,method=label,path=str(path),sha256=sha(path)));print('short_eval',label,index+1,len(inputs),'generated',generated,'reused',reused,flush=True)
            jsonl(ctx.out/f'{label}_case_manifest.jsonl',[x for x in manifest if x['method']==label])
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'case_manifest.jsonl',manifest);jsonl(ctx.out/'input_manifest.jsonl',input_records);write(ctx.out/'checkpoint_registry.json',registry);write(ctx.out/'completion.json',dict(generated=generated,reused=reused,seconds=time.perf_counter()-start,matched_mask_models=True,semantic_sizes=[31744,30720,28672],source_inputs_same=True,locked_or_selection_used=False,device_uuid=ctx.gpu_uuid))
    return dict(generated=generated,reused=reused,methods=list(registry))
