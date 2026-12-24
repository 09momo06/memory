import json,time,hashlib,collections
import numpy as np
import torch
from .util import read,write,jsonl,rows,sha,tensor_sha,norm,finite_grad,latest
from .prepare import digest
from .data import Data
from .bridge import Bridge
from .evaluate import load_token_cache,evaluate_set,full_vector_valid,benchmark
from .frozen_diag.legacy.models import build
from .frozen_diag.legacy.losses import vector_loss
from .frozen_diag.overfit import accumulate_ce_gradient

METHODS=('A2-V','A2-CE','A2-WCE')

class Coverage:
    def __init__(self):
        self.vector_positions=set();self.ce_positions=set();self.ce_literals=set();self.source=collections.defaultdict(lambda:dict(updates=0,vector_draws=0,CE_draws=0,CE_tokens=0,weighted_mass=0.));self.vector_by_source=collections.defaultdict(set);self.ce_by_source=collections.defaultdict(set);self.tokens=0;self.draws=0;self.mass=0.
    def add(self,rs,source,bridge,enabled):
        src=self.source[source];src['updates']+=1;src['vector_draws']+=len(rs)
        for r in rs:
            key=(r['split'],r['sentence_index']);self.vector_positions.add(key);self.vector_by_source[source].add(key)
            if enabled:
                item=bridge.inspect(r);n=sum(w>0 for w in item['actual_weights']);mass=sum(item['actual_weights']) if enabled=='critical' else n
                self.ce_positions.add(key);self.ce_by_source[source].add(key);self.ce_literals.add(hashlib.sha256(r['ref'].encode()).hexdigest());src['CE_draws']+=1;src['CE_tokens']+=n;src['weighted_mass']+=mass;self.tokens+=n;self.mass+=mass;self.draws+=1
        return self.summary()
    def summary(self):
        return dict(cumulative_CE_sentence_draws=self.draws,unique_CE_positions=len(self.ce_positions),unique_CE_literal_texts=len(self.ce_literals),repeat_CE_position_draws=self.draws-len(self.ce_positions),repeat_CE_literal_draws=self.draws-len(self.ce_literals),unique_vector_positions=len(self.vector_positions),cumulative_CE_tokens=self.tokens,cumulative_effective_weight_mass=self.mass,per_source={s:dict(v,unique_vector_positions=len(self.vector_by_source[s]),unique_CE_positions=len(self.ce_by_source[s]),vector_seen_never_CE=len(self.vector_by_source[s])-len(self.ce_by_source[s])) for s,v in self.source.items()})


def execute(ctx):
    prepared=latest(ctx.run,'prepare');preflight=latest(ctx.run,'preflight');cfg=read(prepared/f'{ctx.method}.json');plan=rows(prepared/'shared_batch_plan.jsonl');protocol=read(prepared/'protocol.json')
    if ctx.method!='A2-V':latest(ctx.run,METHODS[METHODS.index(ctx.method)-1])
    if any((ctx.run/ctx.method).glob('*/result.json')):raise RuntimeError('Completed variant already exists; no automatic duplicate training')
    assert cfg['max_updates']==500 and not cfg['early_stopping'] and cfg['batch_roots']==4 and cfg['CE_microbatch']==8
    assert cfg['CE_sentences']==(0 if cfg['CE_policy']=='none' else 256)
    write(ctx.out/'config.json',cfg);data=Data(ctx);bridge=Bridge(ctx.device);load_token_cache(bridge,prepared/'token_cache.jsonl')
    initial=torch.load(prepared/'shared_initial.pt',map_location=ctx.device,weights_only=False);torch.manual_seed(cfg['seed'])
    model=build('A2-V',cfg['model']).to(ctx.device);model.load_state_dict(initial['model'],strict=True);initial_hash=tensor_sha(model);assert initial_hash==cfg['initial_tensor_sha256'] and model.steps==1
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],betas=tuple(cfg['betas']),eps=cfg['epsilon'])
    versions=[p._version for p in bridge.model.parameters()];coverage=Coverage();base_sequence=[];text_sequence=[];input_hashes=[];records=[];evaluations={};spent=0.;evaluation_seconds=0.;peak=0;stop='completed_500'
    # Step 0 is provably the same zero fill for all: exact shared state and zero output projection.
    assert torch.count_nonzero(model.out.weight)==0 and torch.count_nonzero(model.out.bias)==0
    zero=ctx.out/'step_0000';zero.mkdir()
    for file in (preflight/'zero').iterdir():
        if file.is_file():__import__('shutil').copy2(file,zero/file.name)
    write(zero/'baseline_reuse_proof.json',dict(initial_tensor_sha256=initial_hash,zero_output_projection=True,actual_roots_shared=True,source=str(preflight/'zero')))
    evaluations['0']={name:read(zero/f'{name}_metrics.json') for name in data.monitors(protocol)}
    with open(ctx.out/'training.jsonl','x') as journal,open(ctx.out/'coverage.jsonl','x') as coverage_log:
        for p in plan:
            if spent>=cfg['resource_guard_gpu_training_seconds']:stop='resource_guard_INCOMPLETE';break
            step=p['update'];torch.cuda.synchronize();tick=time.perf_counter();torch.cuda.reset_peak_memory_stats();model.train();opt.zero_grad(set_to_none=True)
            rs,target,root,gold,blob=data.tensors(p['source'],p['root_group_indices']);assert len(rs)==256
            base_sequence.append({k:p[k] for k in ('update','source','root_group_indices')});input_hashes.append(dict(update=step,roots_sha256=hashlib.sha256(blob).hexdigest()))
            pred=model(root,data.obs);prefix=float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max());assert prefix==0.
            vl,parts=vector_loss(pred,target,data.obs,data.tf,gamma=cfg['gamma']);ce=None;classes=None;grads={};batch_tokens=0;mass=0.
            if cfg['CE_policy']!='none':
                order=np.array(p['text_position_order']);assert len(order)==256 and len(set(order.tolist()))==256
                raw=data.tf.from_u(pred).reshape(-1,1024);ce,gtext,classes=accumulate_ce_gradient(raw,rs,bridge,order,8,cfg['CE_policy'])
                text_sequence.append(dict(update=step,keys=[(rs[i]['split'],rs[i]['sentence_index']) for i in order]))
                batch_tokens=sum(sum(w>0 for w in bridge.inspect(r)['actual_weights']) for r in rs);mass=sum(sum(bridge.inspect(r)['actual_weights']) if cfg['CE_policy']=='critical' else sum(w>0 for w in bridge.inspect(r)['actual_weights']) for r in rs)
                if step in (1,100,250,500):
                    params=list(model.parameters());gv=torch.autograd.grad(vl,params,retain_graph=True,allow_unused=True);gt=torch.autograd.grad(raw,params,grad_outputs=gtext*cfg['text_loss_weight'],retain_graph=True,allow_unused=True);grads=dict(vector_gradient_norm=norm(gv),text_weighted_gradient_norm=norm(gt))
                torch.autograd.backward([vl,raw],[torch.ones_like(vl),gtext*cfg['text_loss_weight']])
            else:vl.backward()
            assert torch.isfinite(vl) and finite_grad(model)
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);opt.step();torch.cuda.synchronize();elapsed=time.perf_counter()-tick;spent+=elapsed;peak=max(peak,torch.cuda.max_memory_allocated())
            cov=coverage.add(rs,p['source'],bridge,cfg['CE_policy'] if cfg['CE_policy']!='none' else None)
            cov_record=dict(update=step,source=p['source'],roots=4,vector_sentences=256,CE_sentences=cfg['CE_sentences'],CE_microbatch=8,natural_sentence_fraction=1. if p['source']=='natural_train' else 0.,controlled_sentence_fraction=1. if p['source']=='controlled_train' else 0.,batch_CE_tokens=batch_tokens,batch_CE_weight_mass=mass,**cov)
            coverage_log.write(json.dumps(cov_record)+'\n');coverage_log.flush()
            rec=dict(update=step,total_loss=float(vl.detach())+(cfg['text_loss_weight']*ce if ce is not None else 0),vector_loss=float(vl.detach()),CE_objective=ce,CE_policy=cfg['CE_policy'],**{k:float(v.detach()) for k,v in parts.items()},**grads,gradient_norm_before_clip=float(gn),true_prefix_max_error=prefix,training_gpu_seconds=spent,training_seconds_this_update=elapsed,peak_training_allocated_bytes=peak,CE_sentences=cfg['CE_sentences'],CE_tokens=batch_tokens,class_losses=classes)
            records.append(rec);journal.write(json.dumps(rec,allow_nan=False)+'\n');journal.flush()
            if step==1 or step%25==0:print(ctx.method,json.dumps({k:v for k,v in rec.items() if k!='class_losses'}),flush=True)
            if step in protocol['checkpoints']:
                out=ctx.out/f'step_{step:04d}';out.mkdir()
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=cfg,update=step,training_gpu_seconds=spent,initial_tensor_sha256=initial_hash,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),base_sequence=base_sequence,text_sequence=text_sequence,input_hashes=input_hashes,coverage=cov),out/'checkpoint.pt')
                ev_start=time.perf_counter();evaluation={}
                for name,(source,ids) in data.monitors(protocol).items():evaluation[name]=evaluate_set(ctx,out,name,data,source,ids,model,bridge)
                evaluation['full_vector_valid']=full_vector_valid(data,model);write(out/'full_vector_valid.json',evaluation['full_vector_valid']);write(out/'coverage_snapshot.json',cov)
                evaluation_seconds+=time.perf_counter()-ev_start;evaluations[str(step)]=evaluation
                assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    updates=len(records)
    actual=dict(initial_tensor_sha256=initial_hash,base_batch_sequence_sha256=digest(base_sequence),actual_text_supervision_sequence_sha256=digest(text_sequence),planned_text_sequence_sha256=cfg['planned_text_sequence_sha256'],input_root_sequence_sha256=digest(input_hashes),consumed_updates=updates,CE_sentence_draws=coverage.draws,CE_tokens=coverage.tokens)
    write(ctx.out/'actual_sequence_hashes.json',actual);jsonl(ctx.out/'input_root_digests.jsonl',input_hashes);write(ctx.out/'coverage_summary.json',coverage.summary());write(ctx.out/'evaluations.json',evaluations)
    assert updates==500 and actual['base_batch_sequence_sha256']==cfg['base_batch_sequence_sha256'] and actual['actual_text_supervision_sequence_sha256']==cfg['actual_text_sequence_sha256'],'Incomplete or unmatched sequence; no comparative success flag'
    cost=benchmark(data,model,'natural_train',protocol['train_natural_group_indices']);write(ctx.out/'restoration_cost.json',cost)
    result=dict(method=ctx.method,updates=updates,stop_reason=stop,training_gpu_seconds=spent,training_GPU_hours=spent/3600,evaluation_wall_seconds=evaluation_seconds,peak_training_allocated_bytes=peak,peak_includes_frozen_SONAR_decoder=True,actual_hashes=actual,decoder_unchanged=True,decoder_gradient_none=True,config=str(ctx.out/'config.json'),checkpoints={k:str(ctx.out/f'step_{int(k):04d}') for k in evaluations},test_loaded=False,initialization_shared=True,CE_sentences_reduced=False)
    write(ctx.out/'result.json',result)
    return dict(method=ctx.method,updates=updates,training_gpu_seconds=spent,CE_draws=coverage.draws,CE_tokens=coverage.tokens,hashes_matched=True,test_evaluated=False)
