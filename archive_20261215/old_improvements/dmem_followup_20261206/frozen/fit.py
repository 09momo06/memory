import time,hashlib,collections
import numpy as np
import torch
from .common import *
from .data import Data
from .frozen_diagnosis.frozen_previous.bridge import Bridge
from .frozen_diagnosis.frozen_previous.evaluate import load_token_cache
from .frozen_diagnosis.frozen_previous.train import Coverage as BaseCoverage
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.models import build
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.losses import vector_loss
from .frozen_diagnosis.frozen_previous.frozen_diag.overfit import accumulate_ce_gradient

class Coverage(BaseCoverage):
    def __init__(self):
        super().__init__();self.literal_by_source=collections.defaultdict(set);self.position_counts=collections.defaultdict(collections.Counter)
    def add(self,rs,source,bridge,enabled):
        for r in rs:self.literal_by_source[source].add(r['ref']);self.position_counts[source][r['sentence_index']]+=1
        return super().add(rs,source,bridge,enabled)
    def summary(self):
        s=super().summary()
        for src,p in s['per_source'].items():
            p.update(unique_literal_texts=len(self.literal_by_source[src]),repeat_position_draws=p['CE_draws']-p['unique_CE_positions'],repeat_literal_draws=p['CE_draws']-len(self.literal_by_source[src]),minimum_draws_per_seen_position=min(self.position_counts[src].values(),default=0),maximum_draws_per_seen_position=max(self.position_counts[src].values(),default=0))
        return s

def execute(ctx):
    validation=latest(ctx.run,'validate');assert read(validation/'engineering_acceptance.json')['GPU_validated'],'Run engineering acceptance on the chosen confirmed GPU first'
    if list((ctx.run/'fit').glob('*/result.json')) or list((ctx.run/'fit').glob('*/checkpoint_*.pt')):raise RuntimeError('A fit has already started; preserve single-run budget and do not silently restart')
    prep=latest(ctx.run,'prepare');cfg=read(latest(ctx.run,'encode')/'actual_config.json');cfg.update(status='RUNNING',training_started=True);write(ctx.out/'actual_config.json',cfg)
    data=Data(ctx);bridge=Bridge(ctx.device);load_token_cache(bridge,prep/'token_cache.jsonl');plan=rows(prep/'shared_batch_plan.jsonl')
    torch.manual_seed(cfg['seed']);initial=torch.load(prep/'shared_initial.pt',map_location=ctx.device,weights_only=False);model=build('A2-V',cfg['model']).to(ctx.device);model.load_state_dict(initial['model']);assert tensor_sha(model)==cfg['initial_tensor_sha256'] and model.steps==1
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],betas=tuple(cfg['betas']),eps=cfg['epsilon'])
    versions=[p._version for p in bridge.model.parameters()];cov=Coverage();seq=[];text_seq=[];inputs=[];logs=[];spent=0.;peak=0;stop='completed_500';saved=[]
    oldinputs={r['update']:r['roots_sha256'] for r in rows(Path(cfg['reference_baseline'])/'input_root_digests.jsonl')};natural_proof=[]
    def save(step):
        assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=cfg,update=step,training_gpu_seconds=spent,initial_tensor_sha256=tensor_sha_from_initial,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),actual_base_sequence=seq,actual_text_sequence=text_seq,input_hashes=inputs,coverage=cov.summary()),ctx.out/f'checkpoint_{step:04}.pt');saved.append(step)
    tensor_sha_from_initial=tensor_sha(model);save(0)
    with open(ctx.out/'training.jsonl','x') as f,open(ctx.out/'coverage.jsonl','x') as cf:
        for p in plan:
            if spent>=1800 or (logs and spent+max(x['seconds_this_update'] for x in logs[-30:])*1.2>=1800):stop='training_30_minute_guard';break
            step=p['update'];torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats();model.train();optimizer.zero_grad(set_to_none=True)
            rs,target,root,gold,blob=data.tensors(p['source'],p['root_group_indices']);assert len(rs)==256 and len(blob)==4*32768
            rootsha=hashlib.sha256(blob).hexdigest()
            if p['source']=='natural_train':assert rootsha==oldinputs[step];natural_proof.append(dict(update=step,roots_sha256=rootsha,identical_to_old=True))
            inputs.append(dict(update=step,source=p['source'],roots_sha256=rootsha));seq.append({k:p[k] for k in ['update','source','root_group_indices']})
            pred=model(root,data.obs);prefix=float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max());assert prefix==0
            vl,parts=vector_loss(pred,target,data.obs,data.tf,gamma=cfg['gamma']);raw=data.tf.from_u(pred).reshape(-1,1024);order=np.array(p['text_position_order']);assert sorted(order.tolist())==list(range(256))
            ce,gtext,classes=accumulate_ce_gradient(raw,rs,bridge,order,8,'ordinary');text_seq.append(dict(update=step,keys=[(rs[i]['split'],rs[i]['sentence_index']) for i in order]))
            grads={}
            if step in [1,100,250,500]:
                ps=list(model.parameters());gv=torch.autograd.grad(vl,ps,retain_graph=True,allow_unused=True);gt=torch.autograd.grad(raw,ps,grad_outputs=gtext*.05,retain_graph=True,allow_unused=True);grads=dict(vector_gradient_norm=norm(gv),scaled_text_gradient_norm=norm(gt))
            torch.autograd.backward([vl,raw],[torch.ones_like(vl),gtext*cfg['text_loss_weight']]);assert torch.isfinite(vl) and finite_grad(model)
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step();torch.cuda.synchronize();elapsed=time.perf_counter()-start;spent+=elapsed;peak=max(peak,torch.cuda.max_memory_allocated())
            coverage=cov.add(rs,p['source'],bridge,'ordinary');rec=dict(update=step,source=p['source'],total_loss=float(vl)+ce*.05,vector_loss=float(vl),ordinary_CE=ce,**{k:float(v) for k,v in parts.items()},**grads,gradient_norm_before_clip=float(gn),true_prefix_max_error=prefix,seconds_this_update=elapsed,training_gpu_seconds=spent,peak_allocated_bytes=peak,CE_sentences=256,CE_microbatch=8,class_losses=classes)
            logs.append(rec);f.write(json.dumps(rec,allow_nan=False)+'\n');f.flush();cf.write(json.dumps(dict(update=step,source=p['source'],root_count=4,sentence_count=256,CE_sentence_count=256,**coverage))+'\n');cf.flush()
            if step==1 or step%25==0:print('train',step,'CE',round(ce,5),'V',round(float(vl),5),'GPU_seconds',round(spent,2),flush=True)
            if step in [100,250,500]:save(step)
    n=len(logs)
    if n not in saved:save(n)
    assert digest(seq)==digest([{k:p[k] for k in ['update','source','root_group_indices']} for p in plan[:n]])
    if n==500:assert digest(seq)==cfg['base_batch_sequence_sha256'] and digest(text_seq)==cfg['planned_text_sequence_sha256']
    write(ctx.out/'coverage_summary.json',cov.summary());jsonl(ctx.out/'input_root_digests.jsonl',inputs);jsonl(ctx.out/'natural_root_identity_proof.jsonl',natural_proof)
    hashes=dict(initial_tensor_sha256=tensor_sha_from_initial,actual_batch_sequence_sha256=digest(seq),actual_text_sequence_sha256=digest(text_seq),controlled_rows_sha256=cfg['controlled_rows_sha256'],controlled_embeddings_sha256=cfg['controlled_embeddings_sha256'],base_plan_sha256=sha(prep/'shared_batch_plan.jsonl'),consumed_updates=n,all_consumed_natural_roots_identical=True)
    write(ctx.out/'actual_hashes.json',hashes);result=dict(updates=n,stop_reason=stop,training_gpu_seconds=spent,peak_allocated_bytes=peak,source_updates=dict(collections.Counter(x['source'] for x in logs)),checkpoints=sorted(saved),decoder_unchanged=True,decoder_no_grad=True,initialization_matches_old=True,resumed=False,CE_sentences_reduced=False,hashes=hashes,coverage=cov.summary(),device=ctx.device)
    write(ctx.out/'result.json',result);return result
