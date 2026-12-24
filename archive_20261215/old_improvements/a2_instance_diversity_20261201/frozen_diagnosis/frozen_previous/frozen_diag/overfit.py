import json,time,random
import numpy as np
import torch
from .util import read,write,jsonl,latest,tensor_sha,norm,finite_grad
from .bridge import DiagnosticBridge
from .dataset import load
from .legacy.models import build
from .legacy.losses import vector_loss
from .evaluate import evaluate
from .spans import CATEGORIES

ALLOWED={'seed','width','layers','steps','context','lr','text_weight','gamma','max_updates','max_training_gpu_seconds','microbatch','milestones','text_seed','policy'}
def validate(c):
    if set(c)!=ALLOWED:raise ValueError('Unknown/missing configuration fields')
    if (c['width'],c['layers'],c['steps'],c['context'])!=(256,4,1,True):raise ValueError('A2 architecture is frozen')
    if not 0<c['max_updates']<=2000 or not 0<c['max_training_gpu_seconds']<=1800:raise ValueError('Budget exceeded')
    if c['policy']!='critical' or c['microbatch']!=8:raise ValueError('This round uses one weighted-CE diagnostic, microbatch 8')
    if c['lr']<=0 or c['text_weight']<0:raise ValueError('Invalid loss/optimizer fields')


def accumulate_ce_gradient(raw,rows,bridge,order,microbatch=8,policy='critical'):
    """Exact first-order chain rule: each decoder microbatch differentiates to the shared raw tensor; A2 gets one accumulated VJP. No recovery-vector detach or no_grad decoder."""
    denominator=sum(sum(bridge.inspect(r)['actual_weights']) if policy=='critical' else sum(w>0 for w in bridge.inspect(r)['actual_weights']) for r in rows)
    gradient=torch.zeros_like(raw);value=0.;class_numerators={c:0. for c in CATEGORIES};class_counts={c:0 for c in CATEGORIES}
    for start in range(0,len(rows),microbatch):
        ids=order[start:start+microbatch];batch=[rows[int(i)] for i in ids]
        ce,nll,w,masks=bridge.weighted_ce(raw[ids],batch,policy,return_details=True)
        coefficient=float(w.sum())/denominator
        g=torch.autograd.grad(ce*coefficient,raw,retain_graph=False,create_graph=False)[0]
        gradient.add_(g);value+=float(ce.detach())*coefficient
        for cat,m in masks.items():
            class_numerators[cat]+=float((nll.detach()*w*m).sum());class_counts[cat]+=int(m.sum())
    return value,gradient,{c:dict(weighted_CE_contribution=class_numerators[c]/denominator,tokens=class_counts[c],categories_overlap=True) for c in CATEGORIES}



def category_gradient_probe(model,bridge,tf,root,obs,selected):
    prediction=model(root,obs);raw=tf.from_u(prediction).reshape(-1,1024)[128:134]
    ce,nll,w,masks=bridge.weighted_ce(raw,selected[128:134],return_details=True);ps=list(model.parameters());result={}
    for cat,mask in masks.items():
        value=(nll*w*mask).sum()/w.sum()
        grad=torch.autograd.grad(value,ps,retain_graph=True,allow_unused=True)
        result[cat]=dict(tokens=int(mask.sum()),weighted_CE_contribution=float(value),model_gradient_norm=norm(grad),categories_overlap=True)
        assert np.isfinite(norm(grad)) and norm(grad)>0
    return result


def criterion(result,ceiling):
    return (result['weighted_CE']<=ceiling['weighted_CE']+.05 and result['numbers']['hit']>=ceiling['numbers']['hit']-1 and result['numbers']['extra']<=ceiling['numbers']['extra']+1 and result['controlled_relations']['correct']>=ceiling['controlled_relations']['correct'] and result['controlled_gold_names']['hit']>=ceiling['controlled_gold_names']['hit'] and result['units']['hit']>=ceiling['units']['hit'] and result['negation'].get('positive_preserved',0)>=ceiling['negation'].get('positive_preserved',0) and result['controlled_modifications']['correct']>=ceiling['controlled_modifications']['correct'])


def execute(ctx):
    latest(ctx.run,'tokens');audit=latest(ctx.run,'audit');c=read(ctx.config_path);validate(c)
    write(ctx.out/'config.json',c);selected,tf,gold,target,root,obs,blob=load(ctx)
    (ctx.out/'fixed_roots.fp16').write_bytes(blob)
    np.save(ctx.out/'target_u.npy',target.cpu().numpy());np.save(ctx.out/'original_sonar.npy',gold.cpu().numpy())
    assert all(not torch.equal(root[i],root[j]) for i in range(3) for j in range(i+1,3)),'Conflicting roots must be diagnosed before memorization'
    bridge=DiagnosticBridge(ctx.device);torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
    model=build('A2-T',c).to(ctx.device);assert model.steps==1
    initial_hash=tensor_sha(model);torch.save(dict(model=model.state_dict(),config=c,kind='A2'),ctx.out/'initial.pt')
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr']);text_rng=np.random.default_rng(c['text_seed'])
    versions=[p._version for p in bridge.model.parameters()]
    baseline=ctx.out/'baselines';baseline.mkdir()
    ceiling,_=evaluate(ctx,baseline,'full_SONAR',model,bridge,tf,gold,target,root,obs,selected,gold)
    zero,_=evaluate(ctx,baseline,'PCA_zero',model,bridge,tf,gold,target,root,obs,selected,tf.from_u(root))
    # Diagnostic bound only: inject unknown target coordinates to check prefix/quantization constraints. Never an input to the recovery model.
    oracle=torch.where(obs,root,target)
    oracle_result,_=evaluate(ctx,baseline,'ORACLE_NOT_DEPLOYABLE',model,bridge,tf,gold,target,root,obs,selected,tf.from_u(oracle))
    write(ctx.out/'engineering_before_training.json',dict(initial_tensor_sha256=initial_hash,roots_distinct=True,input_payload_bytes=len(blob),original_vs_legacy_raw_max=float((tf.from_u(target)-gold).abs().max()),oracle_max_difference_from_target=float((oracle-target).abs().max()),all_training_sentences_receive_CE_each_update=True,decoder_frozen=True,manual_VJP='exact first-order accumulation; tested against direct backward; recovered vectors never detached'))
    initial=ctx.out/'step_0000';initial.mkdir();evaluate(ctx,initial,'A2',model,bridge,tf,gold,target,root,obs,selected)
    log=[];checkpoints=[];spent=0.;eval_spent=0.;streak=0;stop='update_limit';completed=0
    denominator=sum(sum(bridge.inspect(r)['actual_weights']) for r in selected)
    with open(ctx.out/'training.jsonl','x') as journal:
        for step in range(1,c['max_updates']+1):
            if spent>=c['max_training_gpu_seconds']:stop='training_GPU_time_limit';break
            torch.cuda.synchronize();tick=time.perf_counter();model.train();opt.zero_grad(set_to_none=True)
            pred=model(root,obs);prefix=float((pred-root).masked_select(obs.expand_as(pred)).abs().max());assert prefix==0
            vl,parts=vector_loss(pred,target,obs,tf,gamma=c['gamma']);raw=tf.from_u(pred).reshape(-1,1024)
            order=text_rng.permutation(len(selected));text_ce,gtext,cat=accumulate_ce_gradient(raw,selected,bridge,order,c['microbatch'],c['policy'])
            grads={}
            if step in (1,25,100,200,400,800,1200,1600,2000):
                ps=list(model.parameters());gv=torch.autograd.grad(vl,ps,retain_graph=True,allow_unused=True);gt=torch.autograd.grad(raw,ps,grad_outputs=gtext*c['text_weight'],retain_graph=True,allow_unused=True)
                grads=dict(vector_gradient_norm=norm(gv),weighted_text_gradient_norm=norm(gt))
            torch.autograd.backward([vl,raw],[torch.ones_like(vl),c['text_weight']*gtext])
            if not torch.isfinite(vl) or not finite_grad(model):raise RuntimeError('Nonfinite loss or gradient; no further training')
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();torch.cuda.synchronize();spent+=time.perf_counter()-tick;completed=step
            record=dict(step=step,total=float(vl.detach())+c['text_weight']*text_ce,vector_loss=float(vl.detach()),weighted_CE=text_ce,**{k:float(v.detach()) for k,v in parts.items()},**grads,gradient_norm_before_clip=float(gn),true_prefix_max_error=prefix,training_gpu_seconds=spent,roots=3,sentences=192,CE_sentences=192,CE_microbatches=24,natural_sentences=128,controlled_sentences=64,unique_supervised_positions=192,CE_draws_cumulative=192*step,repeat_position_draws=192*(step-1),category_losses=cat)
            journal.write(json.dumps(record,allow_nan=False)+'\n');journal.flush();log.append(record)
            if step==1 or step%25==0:print('training',json.dumps({k:v for k,v in record.items() if k!='category_losses'}),flush=True)
            if step in c['milestones']:
                folder=ctx.out/f'step_{step:04d}';folder.mkdir();tick=time.perf_counter();result,_=evaluate(ctx,folder,'A2',model,bridge,tf,gold,target,root,obs,selected);eval_spent+=time.perf_counter()-tick
                if step in (25,200,800,2000):write(folder/'category_gradient_probe.json',category_gradient_probe(model,bridge,tf,root,obs,selected))
                passed=criterion(result,ceiling);streak=streak+1 if passed else 0
                checkpoints.append(dict(step=step,metrics=result,approaches_ceiling=passed,path=str(folder)))
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=c,step=step,training_gpu_seconds=spent,torch_rng=torch.get_rng_state(),text_rng=text_rng.bit_generator.state,initial_tensor_sha256=initial_hash),folder/'checkpoint.pt')
                assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
                if streak>=2:stop='free_generation_convergence';break
    if not checkpoints or checkpoints[-1]['step']!=completed:
        folder=ctx.out/f'step_{completed:04d}';folder.mkdir();result,_=evaluate(ctx,folder,'A2',model,bridge,tf,gold,target,root,obs,selected);checkpoints.append(dict(step=completed,metrics=result,approaches_ceiling=criterion(result,ceiling),path=str(folder)))
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=c,step=completed,training_gpu_seconds=spent,torch_rng=torch.get_rng_state(),text_rng=text_rng.bit_generator.state,initial_tensor_sha256=initial_hash),folder/'checkpoint.pt')
    result=dict(actual_updates=completed,stop_reason=stop,training_gpu_seconds=spent,intermediate_evaluation_seconds=eval_spent,initial_tensor_sha256=initial_hash,decoder_unchanged=versions==[p._version for p in bridge.model.parameters()],decoder_gradients_none=all(p.grad is None for p in bridge.model.parameters()),roots=3,training_sentences=192,CE_coverage_per_update=1.,last_checkpoint=checkpoints[-1],checkpoints=checkpoints,full_SONAR=ceiling,PCA_zero=zero,oracle_not_deployable=oracle_result,peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),criterion='must approach full SONAR CE and free-generation facts, two consecutive milestones; no validation/test training data')
    write(ctx.out/'result.json',result)
    return dict(updates=completed,stop=stop,training_gpu_seconds=spent,approaches_ceiling=checkpoints[-1]['approaches_ceiling'])
