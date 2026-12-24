import time,platform,collections
import numpy as np
import torch
from .common import *
from .frozen.evaluate import score
from .field_errors import code_details,unit_details

@torch.no_grad()
def execute(ctx):
    latest(ctx.run,'smoke');inv=inventory(ctx);prepared=latest(ctx.run,'prepare');protocol=read(prepared/'protocol.json');policy=read(prepared/'metric_policy_frozen.json')
    assert policy['semantic_source_sha256']==sha(Path(__file__).parent/'frozen/frozen_diagnosis/semantics.py')
    inputs=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');assert len(inputs)==44 and all(x['split']=='development' for x in inputs)
    bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];tf=Transform.load(ctx.data,ctx.device);obs=mask(device=ctx.device)
    train=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']}
    device_config=dict(GPU_uuid=ctx.gpu_uuid,torch=torch.__version__,field_parser_sha256=sha(Path(__file__).with_name('field_errors.py')),score_wrapper_sha256=sha(Path(__file__).parent/'frozen/evaluate.py'),precision='float32',generation=protocol['decoder'],metric_policy=policy,input_manifest_sha256=sha(latest(ctx.run,'encode')/'input_manifest.jsonl'))
    session=digest(device_config);cache=ctx.run/'stage1_case_cache'/session;cache.mkdir(parents=True,exist_ok=True);write(ctx.out/'device_and_rules.json',dict(device_config,cache_session=session))
    roots=torch.tensor(np.concatenate([np.load(Path(x['folder'])/'root.npy') for x in inputs]),device=ctx.device);golds=torch.tensor(np.concatenate([np.load(Path(x['folder'])/'gold.npy') for x in inputs]),device=ctx.device)
    raw_by_method={'SONAR_full':golds,'PCA_zero':tf.from_u(roots)}
    for label in METHODS[2:]:
        item=inv['checkpoints'][label];assert sha(Path(item['path']))==item['sha256'];ck=torch.load(item['path'],map_location=ctx.device,weights_only=False);model=build('A2-V',item['constructor']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);blocks=[]
        for i in range(0,len(inputs),4):
            predicted=model(roots[i:i+4],obs);assert float((predicted-roots[i:i+4]).masked_select(obs.expand_as(predicted)).abs().max())==0;blocks.append(tf.from_u(predicted))
        raw_by_method[label]=torch.cat(blocks);assert tensor_sha(model)==item['tensor_sha256'];del model,ck
    case_manifest=[];new_generated=0;reused=0;started=time.perf_counter()
    for index,item in enumerate(inputs):
        folder=Path(item['folder']);rs=rows(folder/'rows.jsonl')
        assert sha(folder/'root.fp16')==item['files']['root.fp16'] and len((folder/'root.fp16').read_bytes())==32768
        for method in METHODS:
            raw=raw_by_method[method][index].reshape(64,1024);rawsha=__import__('hashlib').sha256(raw.cpu().numpy().tobytes()).hexdigest();fp=digest(dict(device=session,input=item['fingerprint'],method=method,raw_sha256=rawsha,checkpoint=inv['checkpoints'].get(method,{}).get('sha256')));path=cache/(fp+'.json')
            if path.exists():
                record=read(path);assert record['fingerprint']==fp and record['root_id']==item['root_id'] and len(record['predictions'])==64;reused+=64
            else:
                begin=time.perf_counter();hyps=bridge.pipeline.predict(raw.float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);assert len(hyps)==64
                metrics,evidence=score(rs,hyps,oldpool,newpool);leaves={};families={}
                for leaf in range(1,5):
                    ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];leaves[str(leaf)]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                for family in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                    ids=[i for i,r in enumerate(rs) if r['facts']['relation']==family];families[family]=score([rs[i] for i in ids],[hyps[i] for i in ids],oldpool,newpool)[0]
                per=[]
                for r,h,e in zip(rs,hyps,evidence):
                    detail=dict(row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                    if r.get('facts',{}).get('relation')=='identifier':detail['identifier']=code_details(r,h)
                    if 'facts' in r:detail['unit']=unit_details(r,h)
                    per.append(detail)
                record=dict(fingerprint=fp,root_id=item['root_id'],condition=item['condition'],source=item['source'],replicate=item['replicate'],conversation_id=item['conversation_id'],method=method,checkpoint=inv['checkpoints'].get(method),n=64,root_bytes=32768,input_sha256=item['files']['root.fp16'],raw_sha256=rawsha,metrics=metrics,per_leaf=leaves,per_relation=families,predictions=per,decode_and_score_seconds=time.perf_counter()-begin)
                atomic(path,record);new_generated+=64
            case_manifest.append(dict(root_id=item['root_id'],method=method,path=str(path),sha256=sha(path),fingerprint=fp))
            print('root_eval',index+1,len(inputs),method,item['root_id'],'new_sentences',new_generated,'reused',reused,flush=True)
        jsonl(ctx.out/f'progress_{index:03}.jsonl',case_manifest[-len(METHODS):])
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'case_manifest.jsonl',case_manifest);write(ctx.out/'completion.json',dict(roots=len(inputs),controlled_roots=32,natural_roots=12,sentences=len(inputs)*64,methods=METHODS,new_generated_sentences=new_generated,reused_sentences=reused,seconds=time.perf_counter()-started,training_updates=0,device=device_config,locked_or_selection_decoded=False,decoder_unchanged=True))
    return dict(roots=len(inputs),paired_conditions=4,new_generated=new_generated,reused=reused,training_updates=0)
