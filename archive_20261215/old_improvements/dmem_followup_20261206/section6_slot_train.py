"""One new500-update run per intervention; existing256-CE baseline is reused."""
import time,hashlib,collections
import numpy as np
import torch
from .common import *
from .section6_slot_data import Data,config
from .section4_objectives import ce_gradient,ranking_gradient
from .frozen.frozen_diagnosis.frozen_previous.evaluate import load_token_cache
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.legacy.losses import vector_loss

class Coverage:
    def __init__(self):self.sources={}
    def add(self,rs,ids,source,bridge):
        d=self.sources.setdefault(source,dict(vector_draws=0,CE_draws=0,CE_tokens=0,vector_positions=set(),CE_positions=set(),CE_texts=set(),counts=collections.Counter()))
        d['vector_draws']+=len(rs);d['vector_positions'].update(r['sentence_index'] for r in rs)
        tok=0
        for i in ids:
            r=rs[int(i)];d['CE_draws']+=1;d['CE_positions'].add(r['sentence_index']);d['CE_texts'].add(r['ref']);d['counts'][r['sentence_index']]+=1
            tok+=sum(w>0 for w in bridge.inspect(r)['actual_weights'])
        d['CE_tokens']+=tok
        return dict(effective_tokens_this_update=tok,per_source=self.summary())
    def summary(self):
        return {s:dict(vector_draws=d['vector_draws'],CE_draws=d['CE_draws'],CE_tokens=d['CE_tokens'],unique_vector_positions=len(d['vector_positions']),unique_CE_positions=len(d['CE_positions']),unique_CE_texts=len(d['CE_texts']),repeat_CE_positions=d['CE_draws']-len(d['CE_positions']),repeat_CE_texts=d['CE_draws']-len(d['CE_texts']),vector_positions_never_CE=len(d['vector_positions']-d['CE_positions']),max_CE_draws_per_position=max(d['counts'].values(),default=0)) for s,d in self.sources.items()}

def execute(ctx):
    assert (ctx.run/'slot_roundtrip_report.md').exists(),'Finish zero-training record prototype first'
    label='section6_slot_train_'+ctx.variant
    prior=[p for p in (ctx.run/label).glob('*/checkpoint_*.pt') if p.parent!=ctx.out]
    assert not prior,'An existing training run requires explicit budget-preserving resume, not restart'
    cfg=config(ctx);data=Data(ctx,cfg);bridge=Bridge(ctx.device);load_token_cache(bridge,Path(cfg['token_cache']));plan=rows(Path(cfg['base_plan']))
    assert len(plan)==500 and cfg['max_updates']==500 and cfg['CE_microbatch']==8 and cfg['text_loss_weight']==.05
    torch.manual_seed(cfg['seed']);initial=torch.load(cfg['initialization_path'],map_location=ctx.device,weights_only=False);model=build('A2-V',cfg['model']).to(ctx.device);model.load_state_dict(initial['model']);assert tensor_sha(model)==cfg['initial_tensor_sha256'];del initial
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],betas=tuple(cfg['betas']),eps=cfg['epsilon'])
    versions=[p._version for p in bridge.model.parameters()];oldhashes={r['update']:r['roots_sha256'] for r in rows(Path(inventory(ctx)['new_fit'])/'input_root_digests.jsonl')}
    catalog=rows(Path(cfg['negative_catalog'])) if ctx.variant=='RANKING' else [];rankplan={p['update']:p['pairs'] for p in rows(Path(cfg['ranking_plan']))} if catalog else {}
    planned_text=[]
    for p in plan:
        prs=data.group_rows(p['source'],p['root_group_indices']);planned_text.append(dict(update=p['update'],keys=[(prs[i]['split'],prs[i]['sentence_index']) for i in p['text_position_order'][:cfg['CE_sentences']]]))
    cfg['reference_full256_text_sequence_sha256']=cfg['planned_text_sequence_sha256'];cfg['planned_text_sequence_sha256']=digest(planned_text)
    if cfg['CE_sentences']==256:assert cfg['planned_text_sequence_sha256']==cfg['reference_full256_text_sequence_sha256']
    spent=0.;peak=0;seq=[];textseq=[];literal_seq=[];inputs=[];logs=[];cov=Coverage();saved=[];lam=0.;calibration={}
    # Train-only engineering at identical initialization, no optimizer updates.
    first=next(p for p in plan if p['source']=='controlled_train');torch.cuda.synchronize();tick=time.perf_counter()
    rs,target,root,gold,blob=data.tensors(first['source'],first['root_group_indices']);pred=model(root,data.obs);assert float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max())==0
    raw=data.tf.from_u(pred).reshape(256,1024);ce,gce,classes=ce_gradient(raw,rs,bridge,first['text_position_order'],cfg['CE_sentences']);params=list(model.parameters());gt=torch.autograd.grad(raw,params,grad_outputs=gce*.05,retain_graph=True,allow_unused=True);ng=norm(gt);assert np.isfinite(ng) and ng>0
    # Compare8-sentence implementation with the direct same8 objective. Full256 accumulation was regression-validated in the historical run.
    if cfg['CE_sentences']==8:
        ids=np.asarray(first['text_position_order'][:8]);direct=bridge.weighted_ce(raw[ids],[rs[i] for i in ids],'ordinary');gd=torch.autograd.grad(direct,raw)[0];err=float((gd-gce).abs().max());assert err<1e-6
    else:err=0.
    if catalog:
        rank,grank,rankstats=ranking_gradient(raw,rs,bridge,rankplan[first['update']],catalog,cfg['tau']);gr=torch.autograd.grad(raw,params,grad_outputs=grank,retain_graph=True,allow_unused=True);nr=norm(gr);assert np.isfinite(nr) and nr>0
        lam=.25*ng/nr;assert np.isfinite(lam) and lam>0
        # lambda=0 is exactly ordinaryCE: compare parameter gradients, including any unused parameters.
        gzero=torch.autograd.grad(raw,params,grad_outputs=gce*.05+grank*0,retain_graph=True,allow_unused=True)
        zeroerr=max(float((a-b).abs().max()) for a,b in zip(gt,gzero) if a is not None);assert zeroerr<1e-6
        calibration=dict(tau=cfg['tau'],lambda_value=lam,scaled_CE_parameter_gradient_norm=ng,rank_parameter_gradient_norm=nr,rank_to_scaled_CE_target=.25,calibration_update=first['update'],calibration_split='train_only',lambda0_max_parameter_gradient_difference=zeroerr,initial_rank_loss=rank,initial_rank_stats=rankstats)
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    torch.cuda.synchronize();spent+=time.perf_counter()-tick
    engineering=dict(text_only_parameter_gradient_norm=ng,decoder_no_grad=True,decoder_unchanged=True,CE8_direct_gradient_max_difference=err,engineering_gpu_seconds=spent,ranking=calibration,training_optimizer_updates=0)
    write(ctx.out/'engineering_acceptance.json',engineering);cfg.update(lambda_value=lam,lambda_calibration=calibration,status='RUNNING',training_started=True,GPU_uuid=ctx.gpu_uuid);write(ctx.out/'actual_config.json',cfg)
    del pred,raw,gt,gce
    if catalog:del gr,gzero,grank
    def save(step):
        assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=cfg,update=step,training_gpu_seconds=spent,initial_tensor_sha256=cfg['initial_tensor_sha256'],torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),actual_base_sequence=seq,actual_text_sequence=textseq,input_hashes=inputs,coverage=cov.summary()),ctx.out/f'checkpoint_{step:04}.pt');saved.append(step)
    save(0);stop='completed_500'
    with open(ctx.out/'training.jsonl','x') as f,open(ctx.out/'coverage.jsonl','x') as cf:
        for p in plan:
            if spent>=1800 or (logs and spent+1.2*max(x['seconds_this_update'] for x in logs[-30:])>=1800):stop='training_30_minute_guard';break
            torch.cuda.synchronize();tick=time.perf_counter();torch.cuda.reset_peak_memory_stats();model.train();optimizer.zero_grad(set_to_none=True)
            rs,target,root,gold,blob=data.tensors(p['source'],p['root_group_indices']);assert len(rs)==256 and len(blob)==4*cfg['semantic_bytes']
            rootsha=hashlib.sha256(blob).hexdigest()
            if p['source']=='natural_train':assert data.last_full_input_sha256==oldhashes[p['update']]
            inputs.append(dict(update=p['update'],source=p['source'],roots_sha256=rootsha,semantic_bytes_per_root=cfg['semantic_bytes'],baseline_full_roots_sha256=oldhashes[p['update']],full_source_roots_sha256=data.last_full_input_sha256,full_source_identical=data.last_full_input_sha256==oldhashes[p['update']],shared_observed_values_identical=True,input_change='Natural semantic inputs unchanged; controlled protected values replaced by slots with original facts in billed records'))
            seq.append({k:p[k] for k in ['update','source','root_group_indices']});pred=model(root,data.obs);prefix=float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max());assert prefix==0
            vl,parts=vector_loss(pred,target,data.obs,data.tf,gamma=cfg['gamma']);raw=data.tf.from_u(pred).reshape(256,1024)
            ce,gce,classes=ce_gradient(raw,rs,bridge,p['text_position_order'],cfg['CE_sentences']);ids=p['text_position_order'][:cfg['CE_sentences']]
            textseq.append(dict(update=p['update'],keys=[(rs[i]['split'],rs[i]['sentence_index']) for i in ids]));literal_seq.append(dict(update=p['update'],CE_texts_sha256=digest([rs[i]['ref'] for i in ids])));rank=0.;rankstats={};g=cfg['text_loss_weight']*gce
            if p['update'] in rankplan:
                rank,grank,rankstats=ranking_gradient(raw,rs,bridge,rankplan[p['update']],catalog,cfg['tau']);g=g+lam*grank
            grads={}
            if p['update'] in [1,100,250,500]:
                gv=torch.autograd.grad(vl,params,retain_graph=True,allow_unused=True);gt=torch.autograd.grad(raw,params,grad_outputs=gce*.05,retain_graph=True,allow_unused=True);grads=dict(vector_gradient_norm=norm(gv),scaled_text_gradient_norm=norm(gt));del gv,gt
                if p['update'] in rankplan:
                    gr=torch.autograd.grad(raw,params,grad_outputs=grank*lam,retain_graph=True,allow_unused=True);grads['scaled_rank_gradient_norm']=norm(gr);del gr
            torch.autograd.backward([vl,raw],[torch.ones_like(vl),g]);assert torch.isfinite(vl) and finite_grad(model)
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step();torch.cuda.synchronize();elapsed=time.perf_counter()-tick;spent+=elapsed;peak=max(peak,torch.cuda.max_memory_allocated())
            coverage=cov.add(rs,ids,p['source'],bridge);rec=dict(update=p['update'],source=p['source'],total_loss=float(vl)+.05*ce+lam*rank,vector_loss=float(vl),ordinary_CE=ce,ranking_loss=rank,ranking_stats=rankstats,lambda_value=lam,**{k:float(v) for k,v in parts.items()},**grads,gradient_norm_before_clip=float(gn),true_prefix_max_error=prefix,seconds_this_update=elapsed,training_gpu_seconds=spent,peak_allocated_bytes=peak,CE_sentences=len(ids),CE_microbatch=8,class_losses=classes)
            logs.append(rec);f.write(json.dumps(rec,allow_nan=False)+'\n');f.flush();cf.write(json.dumps(dict(update=p['update'],source=p['source'],root_count=4,sentence_count=256,CE_sentence_count=len(ids),**coverage))+'\n');cf.flush()
            if p['update']==1 or p['update']%25==0:print('train',ctx.variant,p['update'],'CE',round(ce,5),'rank',round(rank,5),'V',round(float(vl),5),'GPU_seconds',round(spent,2),flush=True)
            if p['update'] in [100,250,500]:save(p['update'])
    n=len(logs)
    if n not in saved:save(n)
    assert digest(seq)==digest([{k:p[k] for k in ['update','source','root_group_indices']} for p in plan[:n]])
    if n==500:assert digest(seq)==cfg['base_batch_sequence_sha256']
    assert digest(textseq)==digest(planned_text[:n])
    write(ctx.out/'coverage_summary.json',cov.summary());jsonl(ctx.out/'input_root_digests.jsonl',inputs)
    jsonl(ctx.out/'actual_text_content_sequence.jsonl',literal_seq)
    hashes=dict(initial_tensor_sha256=cfg['initial_tensor_sha256'],actual_batch_sequence_sha256=digest(seq),actual_text_sequence_sha256=digest(textseq),controlled_rows_sha256=cfg['controlled_rows_sha256'],controlled_embeddings_sha256=cfg['controlled_embeddings_sha256'],base_plan_sha256=sha(Path(cfg['base_plan'])),text_contents_sequence_sha256=digest(literal_seq),consumed_updates=n)
    write(ctx.out/'actual_hashes.json',hashes);result=dict(variant=ctx.variant,updates=n,stop_reason=stop,training_gpu_seconds_including_engineering=spent,peak_allocated_bytes=peak,source_updates=dict(collections.Counter(x['source'] for x in logs)),checkpoints=saved,initialization_matches=True,decoder_unchanged=True,decoder_no_grad=True,source_schedule_matches=True,all_required_inputs_match=True,coverage=cov.summary(),hashes=hashes,ranking_calibration=calibration)
    write(ctx.out/'result.json',result);return result
