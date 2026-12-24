import json,os,random,time
from pathlib import Path
import numpy as np
import torch
from .io import read,write,lines,sha
from .data import Corpus
from .codecs import mask,fp16_ste,CHAIN
from .transforms import Transform
from .models import build
from .losses import vector_loss
from .checkpoint import save,load
from .evaluate import evaluate_method,vector_scores
ALLOWED={'schema_version','methods','seed','width','layers','steps','context','batch_groups','microbatch','max_updates','max_gpu_seconds','lr','text_weight','gamma','init_checkpoint','selection_rule','validation_milestones','smoke_updates','layout','precision','optimizer','split','codec','latent_shape','controlled_train_fraction','resume_checkpoints','span_policy'}
EXPECTED={'vector-pilot':['A1-V','A2-V'],'text-pilot':['A2-T','A3-T'],'codec-pilot':['B1-T','B2-T']}

def validate(c,stage):
    required=ALLOWED-{'span_policy'}
    if not required<=set(c) or set(c)-ALLOWED:raise ValueError(f'Config fields differ: missing={required-set(c)}, unknown={set(c)-ALLOWED}')
    if c.get('span_policy','explicit_gold_only') not in ('full_critical_spans','explicit_gold_only'):raise ValueError('Unknown span policy')
    if c['schema_version']!=1 or type(c['seed']) is not int or c['seed']<0 or type(c['context']) is not bool:raise ValueError('Invalid schema, seed or context flag')
    for name in ('lr','gamma','text_weight','controlled_train_fraction'):
        if type(c[name]) not in (int,float) or not np.isfinite(c[name]) or c[name]<0:raise ValueError(f'Invalid numeric field: {name}')
    if not isinstance(c['validation_milestones'],list) or any(type(x) is not int for x in c['validation_milestones']) or c['validation_milestones']!=sorted(set(c['validation_milestones'])):raise ValueError('Milestones must be unique sorted integer updates')
    if c['methods']!=EXPECTED[stage]:raise ValueError('Methods/order must match frozen protocol')
    for name in ('max_updates','max_gpu_seconds','batch_groups','microbatch','width','layers','steps','smoke_updates'):
        if type(c[name]) is not int or c[name]<=0:raise ValueError(f'{name} must be positive int')
    if c['max_updates']>2000 or c['max_gpu_seconds']>1800 or c['smoke_updates']>200 or c['max_updates']<c['smoke_updates']:raise ValueError('Pilot/smoke budget exceeded')
    if c['width']%8 or c['steps']>8:raise ValueError('Incompatible width/steps')
    if c['init_checkpoint'] is not None:raise ValueError('First-round paired initialization must be fresh; warm-start is a separate experiment')
    if c['layout']!=list(CHAIN) or c['latent_shape']!=[32,512]:raise ValueError('Frozen storage layout required')
    if c['optimizer']!='AdamW' or c['precision']!='float32' or c['split']!='train' or c['codec']!='fp16':raise ValueError('Unsupported optimizer/precision/split/codec')
    if c['selection_rule']!='valid_facts_constrained_then_vector':raise ValueError('Unknown selection rule')
    if not 0<=c['controlled_train_fraction']<1 or c['lr']<=0 or c['text_weight']<0:raise ValueError('Invalid weights')
    if not set(c['validation_milestones'])<=set(range(1,c['max_updates']+1)):raise ValueError('Validation outside budget')
    if not isinstance(c['resume_checkpoints'],dict):raise ValueError('resume_checkpoints must be mapping')
    if not set(c['resume_checkpoints'])<=set(c['methods']) or any(not isinstance(x,str) or not x for x in c['resume_checkpoints'].values()):raise ValueError('Resume methods/paths must be explicit and valid')

def config_key(method,c):
    import hashlib
    clean={k:v for k,v in c.items() if k!='resume_checkpoints'}
    clean.setdefault('span_policy','explicit_gold_only')
    return method+':'+hashlib.sha256(json.dumps(clean,sort_keys=True).encode()).hexdigest()

def existing_configs(run):
    seen={}
    for stage in EXPECTED:
        for p in sorted((run/stage).glob('*/resolved_config.json')):
            c=read(p)['config']
            for m in c['methods']:
                key=config_key(m,c);result=p.parent/m/'result.json'
                seen[key]=read(result) if result.is_file() else seen.get(key)
    return seen

def budget_plan(run,c):
    seen=existing_configs(run)
    prospective=set(seen)|{config_key(m,c) for m in c['methods']}
    if len(prospective)>6:raise ValueError('First-round maximum of six configurations reached; corrected-policy training requires a separate follow-up budget/run')
    return seen

def sync(device):
    if device.startswith('cuda'):torch.cuda.synchronize()

def execute(ctx):
    if not ctx.device.startswith('cuda'):raise ValueError('Training requires confirmed CUDA; no CPU fallback training')
    metrics=ctx.prereq('metrics');ctx.prereq('baselines')
    if ctx.stage in ('text-pilot','codec-pilot'):ctx.prereq('vector-pilot');ctx.prereq('sonar-bridge')
    if ctx.stage=='codec-pilot':ctx.prereq('text-pilot')
    c=ctx.config;tf=Transform.load(ctx.data,ctx.device);corpus=Corpus(ctx.data,'train');valid=Corpus(ctx.data,'valid')
    valid_groups=np.array(read(metrics/'valid_groups.json'))
    vg=tf.to_u(tf.raw(valid.raw_groups(valid_groups,ctx.device)))
    controlled=torch.tensor(np.load(metrics/'controlled_train_emb.npy'),device=ctx.device).reshape(-1,64,1024)
    control_rows=[json.loads(l) for l in open(metrics/'controlled_train.jsonl')]
    controlled_u=tf.to_u(controlled)
    from .sonar_bridge import Bridge
    bridge=Bridge(ctx.device)
    identity={'inputs':read(ctx.prereq('audit')/'input_manifest.json'),'protocol':read(metrics/'frozen_protocol.json')}
    prior=budget_plan(ctx.run,c)
    write(ctx.out/'resolved_config.json',dict(config=c,identity=identity,device=ctx.device,physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
    all_results={}
    for method in c['methods']:
        previous=prior.get(config_key(method,c))
        if previous is not None and method not in c['resume_checkpoints']:
            all_results[method]=previous
            print('reuse completed configuration',method,previous['selected_checkpoint'],flush=True)
            continue
        out=ctx.out/method;out.mkdir()
        torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
        model=build(method,c).to(ctx.device);opt=torch.optim.AdamW(model.parameters(),lr=c['lr'])
        initial=out/'initial.pt';torch.save(model.state_dict(),initial);initial_sha=sha(initial)
        # torch.save embeds filename; hash tensor contents separately for paired initialization evidence.
        import hashlib
        hh=hashlib.sha256()
        for k,p in model.state_dict().items():hh.update(k.encode());hh.update(p.detach().cpu().numpy().tobytes())
        init_tensor_sha=hh.hexdigest()
        start_step=0;elapsed=0.
        if method in c['resume_checkpoints']:
            ck=load(c['resume_checkpoints'][method],model,opt,c,identity,ctx.device);start_step=ck['step'];elapsed=ck['seconds']
        records=[];candidates=[];gpu_seconds=elapsed;eval_seconds=0.;best=None;stop='update_limit';obs=mask(device=ctx.device)
        params=sum(p.numel() for p in model.parameters());peak=0
        torch.cuda.reset_peak_memory_stats()
        for step in range(start_step+1,c['max_updates']+1):
            sync(ctx.device);clock=time.perf_counter()
            if gpu_seconds>=c['max_gpu_seconds']:stop='GPU_time_limit';break
            model.train();opt.zero_grad(set_to_none=True)
            use_control=np.random.random()<c['controlled_train_fraction']
            if use_control:
                ids=np.random.randint(len(controlled_u),size=c['batch_groups']);target=controlled_u[ids]
                rows=[r for j in ids for r in control_rows[j*64:(j+1)*64]]
            else:
                ids=np.random.randint(len(corpus.groups),size=c['batch_groups']);g=corpus.groups[ids]
                target=tf.to_u(tf.raw(corpus.raw_groups(g,ctx.device)));rows=corpus.rows(g)
            if method.startswith('B'):
                pred=model(target,obs)
            else:pred=model(fp16_ste(target)*obs,obs)
            loss,parts=vector_loss(pred,target,obs,tf,missing=not method.startswith('B'),gamma=c['gamma'])
            # B1 auxiliary task supervises nested lengths on the same examples, without adding stored content.
            if method.startswith('B1'):
                length=(128,256,512)[(step-1)%3];aux_obs=torch.arange(1024,device=ctx.device)[None,None,:]<length
                aux=model(target,aux_obs)
                extra,_=vector_loss(aux,target,aux_obs,tf,missing=False,gamma=c['gamma'])
                loss=loss+.25*extra;parts['nested_aux']=extra
            text_loss=None
            if method.endswith('-T'):
                chosen=np.random.choice(len(rows),size=min(c['microbatch'],len(rows)),replace=False)
                raw=tf.from_u(pred.reshape(-1,1024)[chosen]);texts=[rows[i]['ref'] for i in chosen]
                spans=[rows[i].get('spans') for i in chosen]
                # Mixed natural/controlled batches are not used, so either all spans are supplied or rules apply.
                text_loss=bridge.ce(raw,texts,spans if all(s is not None for s in spans) else None,span_policy=c.get('span_policy','explicit_gold_only'))
                parts['text']=text_loss
                total=loss+c['text_weight']*text_loss
            else:total=loss
            if not torch.isfinite(total):raise RuntimeError(f'{method} non-finite loss at step {step}')
            if step in (1,200) and text_loss is not None:
                pv=[p for p in model.parameters() if p.requires_grad]
                gv=torch.autograd.grad(loss,pv,retain_graph=True,allow_unused=True)
                gt=torch.autograd.grad(c['text_weight']*text_loss,pv,retain_graph=True,allow_unused=True)
                parts['vector_gradient_norm']=torch.sqrt(sum((x.square().sum() for x in gv if x is not None),torch.zeros((),device=ctx.device)))
                parts['weighted_text_gradient_norm']=torch.sqrt(sum((x.square().sum() for x in gt if x is not None),torch.zeros((),device=ctx.device)))
            total.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if step==1 and method.startswith('B'):
                encoder=model.encoder if method.startswith('B1') else model.inp
                assert encoder.weight.grad is not None and encoder.weight.grad.abs().sum()>0
            if any(p.grad is not None for p in bridge.model.parameters()):raise RuntimeError('Frozen decoder received gradients')
            opt.step();sync(ctx.device);gpu_seconds+=time.perf_counter()-clock
            rec=dict(step=step,total=float(total.detach()),gradient_norm=float(gn),gpu_seconds=gpu_seconds,source='controlled_train' if use_control else 'natural_train',**{k:float(v.detach()) for k,v in parts.items()})
            records.append(rec)
            if step==1 or step%100==0:print(method,json.dumps(rec),flush=True)
            if step==c['smoke_updates']:
                save(out/'smoke.pt',model,opt,step,c,identity,gpu_seconds)
                write(out/'smoke_acceptance.json',dict(updates=step,finite_loss=True,finite_gradients=True,observed_mask_separate=True,parameters=params,gpu_seconds=gpu_seconds))
            if step in c['validation_milestones']:
                vdir=out/f'validation_{step:04d}';vdir.mkdir();evstart=time.perf_counter()
                result=evaluate_method(ctx,vdir,method,model,bridge)
                eval_seconds+=time.perf_counter()-evstart
                number=result['controlled_valid']['text']['numbers_strict'];rel=result['controlled_valid']['text']['relations']
                natural=result['valid']['text']['numbers_strict'];cos=result['valid']['vector']['cosine']
                # Both hit counts and hallucinations determine ranking; includes relation correctness.
                rank=(rel['correct'] or 0,(number['hit']-number['extra']),number['f1'] or 0,(natural['hit']-natural['extra']),cos)
                path=out/f'candidate_{step:04d}.pt';save(path,model,opt,step,c,identity,gpu_seconds,dict(validation=str(vdir),rank=rank))
                candidates.append(dict(step=step,rank=list(rank),checkpoint=str(path),validation=str(vdir)))
                if best is None or rank>best[0]:best=(rank,path,vdir)
                # Validation uses only valid data; no test vectors/text inspected for selection.
        completed=records[-1]['step'] if records else start_step
        if completed<c['smoke_updates']:raise RuntimeError('Budget expired before smoke acceptance')
        # If time ended between milestones, evaluate the final state as a predeclared terminal milestone.
        if not candidates or candidates[-1]['step']!=completed:
            vdir=out/f'validation_{completed:04d}';vdir.mkdir();evstart=time.perf_counter()
            result=evaluate_method(ctx,vdir,method,model,bridge);eval_seconds+=time.perf_counter()-evstart
            number=result['controlled_valid']['text']['numbers_strict'];rel=result['controlled_valid']['text']['relations'];natural=result['valid']['text']['numbers_strict']
            rank=(rel['correct'] or 0,number['hit']-number['extra'],number['f1'] or 0,natural['hit']-natural['extra'],result['valid']['vector']['cosine'])
            path=out/f'candidate_{completed:04d}.pt';save(path,model,opt,completed,c,identity,gpu_seconds,dict(validation=str(vdir),rank=rank))
            candidates.append(dict(step=completed,rank=list(rank),checkpoint=str(path),validation=str(vdir)))
            if best is None or rank>best[0]:best=(rank,path,vdir)
        save(out/'last.pt',model,opt,completed,c,identity,gpu_seconds)
        assert best is not None
        lines(out/'training.jsonl',records);write(out/'selection.json',dict(candidates=candidates,selected_checkpoint=str(best[1]),selected_validation=str(best[2]),selection_rule=c['selection_rule']))
        result=dict(span_policy=c.get('span_policy','explicit_gold_only'),method_id=method,actual_updates=completed,stop_reason=stop,training_gpu_seconds=gpu_seconds,validation_wall_seconds=eval_seconds,gpu_hours_training=gpu_seconds/3600,peak_memory_bytes=torch.cuda.max_memory_allocated(),parameters=params,shared_parameter_bytes=params*4,initial_tensor_sha256=init_tensor_sha,initial_container_sha256=initial_sha,selected_checkpoint=str(best[1]),selected_validation=str(best[2]),text_alignment_diffs=bridge.alignment_diffs,text_truncated_samples=bridge.truncated,forward_calls=c['steps'] if method.startswith(('A3','B1')) else 1,backprop_rollout_steps=c['steps'] if method.startswith(('A3','B1')) else 1,gradient_truncation=None)
        write(out/'result.json',result);all_results[method]=result
        # Close each method with real artifacts before moving to the next configuration.
        with open(ctx.run/'RUNLOG_DMEM_V3.md','a') as f:f.write('\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        del model,opt
        torch.cuda.empty_cache()
    write(ctx.out/'training_summary.json',all_results)
    return dict(methods=list(all_results),actual_training_gpu_hours=sum(x['gpu_hours_training'] for x in all_results.values()))
