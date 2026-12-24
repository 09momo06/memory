import hashlib,time
import numpy as np
import torch
from .common import *
from . import layout_codec
from .frozen.evaluate import score
from .field_errors import code_details,unit_details

@torch.no_grad()
def execute(ctx):
    settings=read(latest(ctx.run,'evaluate')/'device_and_rules.json');assert settings['GPU_uuid']==ctx.gpu_uuid
    inputs=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];tf=Transform.load(ctx.data,ctx.device);inv=inventory(ctx);control=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in control[:512] for e in r['entities']};newpool={e.casefold() for r in control for e in r['entities']};manifest=[];registry={};input_manifest=[];generated=0;reused=0;started=time.perf_counter()
    for variant in ['BALANCED','SENSITIVE','RANDOM']:
        tr=latest(ctx.run,'section6_layout_train_'+variant);cfg=read(tr/'actual_config.json');assert sha(Path(cfg['layout_path']))==cfg['layout_sha256'];indices=layout_codec.load(Path(cfg['layout_path']).read_bytes());obs=layout_codec.mask(indices,ctx.device);roots=[]
        folderbase=ctx.run/'layout_input_cache'/digest(dict(indices=indices,input_sha256=sha(latest(ctx.run,'encode')/'input_manifest.jsonl')))
        for item in inputs:
            target=np.load(Path(item['folder'])/'target.npy');blob=layout_codec.pack(target.reshape(-1,4,16,1024),indices);assert len(blob)==32768;folder=folderbase/digest(item['root_id']);folder.mkdir(parents=True,exist_ok=True);p=folder/'root.fp16'
            if p.exists():assert p.read_bytes()==blob
            else:p.write_bytes(blob)
            restored=layout_codec.unpack(p.read_bytes(),1,indices);old=unpack((Path(item['folder'])/'root.fp16').read_bytes(),1);shared=layout_codec.mask(indices).numpy() & mask().numpy();assert np.array_equal(restored[shared],old[shared]);roots.append(restored);input_manifest.append(dict(root_id=item['root_id'],variant=variant,folder=str(folder),root_bytes=32768,root_sha256=sha(p),global_layout_path=cfg['layout_path'],global_layout_sha256=cfg['layout_sha256'],shared_index_bytes=Path(cfg['layout_path']).stat().st_size,per_root_index_bytes=0))
        roots=torch.tensor(np.concatenate(roots),device=ctx.device)
        for step in [250,500]:
            cp=tr/f'checkpoint_{step:04}.pt'
            if not cp.exists():continue
            ck=torch.load(cp,map_location=ctx.device,weights_only=False);assert ck['update']==step and ck['initial_tensor_sha256']==inv['initialization_hash'];model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);label=f'{variant}_{step}';cp_sha=sha(cp);registry[label]=dict(path=str(cp),sha256=cp_sha,tensor_sha256=tensor_sha(model),constructor=cfg['model'],layout_path=cfg['layout_path'],layout_sha256=cfg['layout_sha256'],root_bytes=32768,global_layout_bytes=2064,per_root_layout_index_bytes=0,training_result=read(tr/'result.json'))
            blocks=[]
            for i in range(0,len(roots),4):
                pred=model(roots[i:i+4],obs);assert float((pred-roots[i:i+4]).masked_select(obs.expand_as(pred)).abs().max())==0.;blocks.append(tf.from_u(pred))
            allraw=torch.cat(blocks);assert tensor_sha(model)==registry[label]['tensor_sha256'];del model,ck
            cache=ctx.run/'layout_case_cache'/settings['cache_session'];cache.mkdir(parents=True,exist_ok=True)
            for index,item in enumerate(inputs):
                rs=rows(Path(item['folder'])/'rows.jsonl');raw=allraw[index].reshape(64,1024);fp=digest(dict(device=settings['cache_session'],root=item['fingerprint'],checkpoint=cp_sha,layout=cfg['layout_sha256'],raw=hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()));path=cache/(fp+'.json')
                if path.exists():c=read(path);assert c['fingerprint']==fp;reused+=64
                else:
                    tick=time.perf_counter();hyps=bridge.pipeline.predict(raw.float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);metrics,evidence=score(rs,hyps,oldpool,newpool);leaf={};family={};preds=[]
                    for r,h,e in zip(rs,hyps,evidence):
                        p=dict(row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                        if r.get('facts',{}).get('relation')=='identifier':p['identifier']=code_details(r,h)
                        if 'facts' in r:p['unit']=unit_details(r,h)
                        preds.append(p)
                    for l in range(1,5):
                        ids=[i for i,r in enumerate(rs) if r['leaf']==l];leaf[str(l)]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                    for f in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                        ids=[i for i,r in enumerate(rs) if r['facts']['relation']==f];family[f]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                    c=dict(root_id=item['root_id'],condition=item['condition'],source=item['source'],replicate=item['replicate'],conversation_id=item['conversation_id'],method=label,n=64,root_bytes=32768,fingerprint=fp,metrics=metrics,per_leaf=leaf,per_relation=family,predictions=preds,checkpoint=registry[label],decode_and_score_seconds=time.perf_counter()-tick);write(path,c);generated+=64
                manifest.append(dict(root_id=item['root_id'],method=label,path=str(path),sha256=sha(path)));print('layout_eval',label,index+1,len(inputs),'new',generated,'reused',reused,flush=True)
            jsonl(ctx.out/(label+'_case_manifest.jsonl'),[x for x in manifest if x['method']==label])
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'case_manifest.jsonl',manifest);jsonl(ctx.out/'input_manifest.jsonl',input_manifest);write(ctx.out/'checkpoint_registry.json',registry);write(ctx.out/'completion.json',dict(new_generated=generated,reused=reused,seconds=time.perf_counter()-started,same_root_bytes=32768,all_masks_trained=True,shared_index_bytes_per_model=2064,per_root_selector_bytes=0,selection_or_locked_used=False))
    return dict(methods=list(registry),new_generated=generated,reused=reused)
