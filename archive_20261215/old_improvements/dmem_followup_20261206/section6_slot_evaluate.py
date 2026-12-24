import hashlib,time
import numpy as np
import torch
from .common import *
from .slots import rewrite_root
from .sidecar import serialize,repair
from .field_errors import code_details,unit_details
from .frozen.evaluate import score

@torch.no_grad()
def execute(ctx):
    settings=read(latest(ctx.run,'evaluate')/'device_and_rules.json');assert settings['GPU_uuid']==ctx.gpu_uuid
    tr=latest(ctx.run,'section6_slot_train_SLOTS28');cfg=read(tr/'actual_config.json');assert sha(Path(__file__).with_name('slots.py'))==cfg['slot_writer_sha256'] and sha(Path(__file__).with_name('sidecar.py'))==cfg['field_codec_sha256'];items=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');tf=Transform.load(ctx.data,ctx.device);widths=tuple(cfg['widths']);obs=mask(widths,device=ctx.device);inv=inventory(ctx);control=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in control[:512] for e in r['entities']};newpool={e.casefold() for r in control for e in r['entities']};prepared=[];all_unique=[]
    for x in items:
        rs=rows(Path(x['folder'])/'rows.jsonl');encoded,selected,dropped,info=rewrite_root(rs);prepared.append((x,rs,encoded,selected,dropped,info))
        if info['qualified']:all_unique.extend(r['ref'] for r in encoded)
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);encoder.model.requires_grad_(False);unique=list(dict.fromkeys(all_unique));values=[]
    for i in range(0,len(unique),128):values.append(encoder.predict(unique[i:i+128],source_lang='eng_Latn',batch_size=16).float().cpu().numpy())
    values=np.concatenate(values);table={s:values[i] for i,s in enumerate(unique)};del encoder
    cache_input=ctx.run/'slot_input_cache'/digest(dict(protocol=cfg['upstream_acceptance_sha256'],inputs=sha(latest(ctx.run,'encode')/'input_manifest.jsonl')));roots=[];input_manifest=[]
    for x,rs,encoded,selected,dropped,info in prepared:
        if info['qualified']:u=tf.to_u(torch.tensor(np.stack([table[r['ref']] for r in encoded]),device=ctx.device).reshape(1,64,1024)).cpu().numpy()
        else:u=np.load(Path(x['folder'])/'target.npy')
        blob=pack(u.reshape(1,4,16,1024),widths);assert len(blob)==28672;fields=serialize(blob,selected,True);assert len(fields)<=4096 and len(blob)+len(fields)<=32768
        folder=cache_input/digest(x['root_id']);folder.mkdir(parents=True,exist_ok=True)
        for name,data in [('semantic.fp16',blob),('fields.bin',fields),('root.bin',blob+fields)]:
            path=folder/name
            if path.exists():assert path.read_bytes()==data
            else:path.write_bytes(data)
        joint=(folder/'root.bin').read_bytes();reloaded=unpack(joint[:28672],1,widths);roots.append(reloaded)
        encoded_path=folder/'encoded_rows.jsonl'
        if encoded_path.exists():assert rows(encoded_path)==encoded
        else:jsonl(encoded_path,encoded)
        input_manifest.append(dict(root_id=x['root_id'],folder=str(folder),root_bytes=len(joint),semantic_bytes=28672,field_bytes=len(fields),qualified=info['qualified'],original_facts_unique=True,semantic_sha256=sha(folder/'semantic.fp16'),joint_sha256=sha(folder/'root.bin'),selected_fields=len(selected),dropped_fields=len(dropped)))
    roots=torch.tensor(np.concatenate(roots),device=ctx.device);bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];manifest=[];registry={};generated=0;start=time.perf_counter()
    for step in [250,500]:
        cp=tr/f'checkpoint_{step:04}.pt'
        if not cp.exists():continue
        ck=torch.load(cp,map_location=ctx.device,weights_only=False);assert ck['update']==step and ck['initial_tensor_sha256']==inv['initialization_hash'];model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);label=f'SLOTS28_{step}';registry[label]=dict(path=str(cp),sha256=sha(cp),tensor_sha256=tensor_sha(model),constructor=cfg['model'],widths=list(widths),field_cap=4096,write_encoding='protected slots',training_result=read(tr/'result.json'));blocks=[]
        for i in range(0,len(roots),4):
            pred=model(roots[i:i+4],obs);assert float((pred-roots[i:i+4]).masked_select(obs.expand_as(pred)).abs().max())==0;blocks.append(tf.from_u(pred))
        raws=torch.cat(blocks);del model,ck
        cache=ctx.run/'slot_case_cache'/settings['cache_session'];cache.mkdir(parents=True,exist_ok=True)
        for i,(x,rs,encoded,selected,dropped,info) in enumerate(prepared):
            inp=input_manifest[i];folder=Path(inp['folder']);joint=(folder/'root.bin').read_bytes();fp=digest(dict(method=label,root_sha256=sha(folder/'root.bin'),checkpoint=registry[label]['sha256'],device=settings['cache_session'],reader_sha256=cfg['field_codec_sha256'],root_id=x['root_id']));path=cache/(fp+'.json')
            if path.exists():c=read(path);assert c['fingerprint']==fp
            else:
                tick=time.perf_counter();hyps=bridge.pipeline.predict(raws[i].reshape(64,1024),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);corrected,audit,stat=repair(joint[:28672],joint[28672:],hyps);metrics,evidence=score(rs,corrected,oldpool,newpool);leaves={};families={};preds=[]
                for r,h,e in zip(rs,corrected,evidence):
                    p=dict(row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                    if r.get('facts',{}).get('relation')=='identifier':p['identifier']=code_details(r,h)
                    if 'facts' in r:p['unit']=unit_details(r,h)
                    preds.append(p)
                for leaf in range(1,5):
                    ids=[j for j,r in enumerate(rs) if r['leaf']==leaf];leaves[str(leaf)]=score([rs[j] for j in ids],[corrected[j] for j in ids],oldpool,newpool)[0]
                for fam in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                    ids=[j for j,r in enumerate(rs) if r['facts']['relation']==fam];families[fam]=score([rs[j] for j in ids],[corrected[j] for j in ids],oldpool,newpool)[0]
                c=dict(root_id=x['root_id'],condition=x['condition'],source=x['source'],replicate=x['replicate'],conversation_id=x['conversation_id'],method=label,n=64,root_bytes=len(joint),semantic_bytes=28672,field_bytes=len(joint)-28672,metrics=metrics,per_leaf=leaves,per_relation=families,predictions=preds,raw_skeleton_generation=hyps,fingerprint=fp,bindings=audit,checkpoint=registry[label],decode_and_score_seconds=time.perf_counter()-tick);write(path,c);generated+=64
            manifest.append(dict(root_id=x['root_id'],method=label,path=str(path),sha256=sha(path)));print('slot_compressed',label,i+1,len(items),flush=True)
        jsonl(ctx.out/(label+'_case_manifest.jsonl'),[x for x in manifest if x['method']==label])
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'case_manifest.jsonl',manifest);jsonl(ctx.out/'input_manifest.jsonl',input_manifest);write(ctx.out/'checkpoint_registry.json',registry);write(ctx.out/'completion.json',dict(new_generated=generated,seconds=time.perf_counter()-start,all_joint_roots_under32768=True,read_gold_for_refill=False,controlled_original_values_stored_in_fields=True,unique_semantic_root_count=len({x['semantic_sha256'] for x in input_manifest}),unique_joint_root_count=len({x['joint_sha256'] for x in input_manifest}),selection_or_locked_used=False))
    return dict(methods=list(registry),new_generated=generated)
