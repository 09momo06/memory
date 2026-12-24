"""One-time, validation-selected test matrix; never called implicitly by CPU finalize."""
import json,time
from pathlib import Path
import numpy as np
import torch
from .io import read,write,lines,sha
from .models import build
from .data import Corpus
from .evaluate import evaluate_method,decode_score,benchmark
from .sonar_bridge import Bridge

def method_results(ctx):
    results={}
    for stage in ('vector-pilot','text-pilot','codec-pilot'):
        p=ctx.prereq(stage)
        for method,r in read(p/'training_summary.json').items():results[method]=r
    return results

@torch.no_grad()
def execute(ctx):
    ctx.prereq('text-pilot');metrics=ctx.prereq('metrics')
    if list((ctx.run/'test-matrix').glob('*/matrix_decision.json')):raise ValueError('Final test matrix already started; cannot select or retest automatically')
    results=method_results(ctx)
    from .metrics import score,RULE_VERSION
    baseline=ctx.prereq('baselines')
    rescored=ctx.out/'valid_rescoring';rescored.mkdir()
    from .transforms import Transform
    from .evaluate import vector_scores
    import torch.nn.functional as F
    tf=Transform.load(ctx.data,ctx.device);cv=Corpus(ctx.data,'valid');valid_groups=np.array(read(metrics/'valid_groups.json'))
    valid_gold=tf.raw(cv.raw_groups(valid_groups,ctx.device))
    valid_pool=F.normalize(tf.raw(torch.tensor(np.asarray(cv.x,dtype=np.float32).reshape(-1,1024),device=ctx.device)),dim=-1)
    valid_ids=torch.tensor(valid_groups.reshape(-1,1)*16+np.arange(16)[None,:],device=ctx.device).reshape(-1)
    def rescore(path,method,label):
        ev=read(path/f'{method}_evaluation.json')
        for split in ('valid','controlled_valid'):
            rows=[json.loads(l) for l in open(path/f'{method}_{split}_predictions.jsonl')]
            ev[split]['text'],per=score(rows)
            ev[split]['text']['leaf_text_metrics']={f'm{k}':score([r for r in rows if r['leaf']==k])[0] for k in range(1,5)}
            raw=torch.tensor(np.load(path/f'{method}_{split}_restored_raw.npy'),device=ctx.device)
            root_bytes=(path/f'{method}_{split}_roots.fp16').stat().st_size
            assert root_bytes==len(raw)*32768
            ev[split]['root_total_bytes']=root_bytes//len(raw)
            gold=valid_gold if split=='valid' else torch.tensor(np.load(metrics/'controlled_valid_emb.npy'),device=ctx.device).reshape(-1,64,1024)
            pool=valid_pool if split=='valid' else F.normalize(gold.reshape(-1,1024),dim=-1)
            ids=valid_ids if split=='valid' else torch.arange(gold.numel()//1024,device=ctx.device)
            ev[split]['vector']=vector_scores(raw,gold,pool,ids)
            ev[split]['leaves']=[vector_scores(raw.reshape(-1,4,16,1024)[:,k],gold.reshape(-1,4,16,1024)[:,k],pool,ids.reshape(-1,4,16)[:,k].reshape(-1)) for k in range(4)]
            lines(rescored/f'{label}_{split}_per_sentence.jsonl',per)
        write(rescored/f'{label}_evaluation.json',ev)
        return ev
    validation={}
    for method in ('H0','H1','A0'):validation[method]=dict(evaluation=rescore(baseline,method,method),source=str(baseline),checkpoint=None)
    h0=validation['H0']['evaluation']
    thresholds=dict(min_natural_cosine=h0['valid']['vector']['cosine']-.02,max_natural_extra_numbers=h0['valid']['text']['numbers_strict']['extra']+2,max_controlled_extra_numbers=h0['controlled_valid']['text']['numbers_strict']['extra']+10,max_natural_extra_name_candidates=h0['valid']['text']['names_heuristic']['extra']+10)
    def rank(ev):
        rel=ev['controlled_valid']['text']['relations'];num=ev['controlled_valid']['text']['numbers_strict'];nat=ev['valid']['text']['numbers_strict'];cos=ev['valid']['vector']['cosine']
        feasible=(cos>=thresholds['min_natural_cosine'] and nat['extra']<=thresholds['max_natural_extra_numbers'] and num['extra']<=thresholds['max_controlled_extra_numbers'] and ev['valid']['text']['names_heuristic']['extra']<=thresholds['max_natural_extra_name_candidates'])
        return (int(feasible),rel['correct'] or 0,num['hit']-num['extra'],num['f1'] or 0,nat['hit']-nat['extra'],cos)
    ranking=[]
    for method,r in results.items():
        candidates=read(Path(r['selected_validation']).parent/'selection.json')['candidates']
        choices=[]
        for candidate in candidates:
            path=Path(candidate['validation']);ev=rescore(path,method,f'{method}_{candidate["step"]}')
            choices.append((rank(ev),candidate,ev))
        best,candidate,ev=max(choices,key=lambda x:x[0])
        r['selected_checkpoint']=candidate['checkpoint'];r['selected_validation']=candidate['validation']
        validation[method]=dict(evaluation=ev,source=candidate['validation'],checkpoint=candidate['checkpoint'],candidate_step=candidate['step'],rank=list(best),training_result=r)
        if best[0]:ranking.append((best,method))
    selected=[m for _,m in sorted(ranking,reverse=True)[:2]]
    decision=dict(selected=selected,ranking=[dict(method=m,rank=list(rk)) for rk,m in sorted(ranking,reverse=True)],thresholds=thresholds,methods=['H0','H1','A0']+selected,selection_source='fixed valid only; all milestones rescored with corrected unit checks and synthetic gold-name metrics',exposed_natural_test=True,controlled_unseen_test=True,rules_version=RULE_VERSION,rules_sha=sha(Path(__file__).with_name('metrics.py')),protocol=read(metrics/'frozen_protocol.json'),validation=validation)
    write(ctx.out/'matrix_decision.json',decision)
    bridge=Bridge(ctx.device)
    from pca_model import load_model_pca
    # Benchmark every method on valid batch one, then decode only the selected final matrix.
    for method in list(validation):
        if method=='H1':model=load_model_pca(str(ctx.root/'ckpt/pca/multi.pt'))
        elif method in ('H0','A0'):model=None
        else:
            r=results[method];ck=torch.load(r['selected_checkpoint'],map_location=ctx.device,weights_only=False)
            model=build(method,ck['config']).to(ctx.device);model.load_state_dict(ck['model'],strict=True);model.eval()
        benchmark(ctx,ctx.out,method,model)
        if method in decision['methods']:evaluate_method(ctx,ctx.out,method,model,bridge,'test')
        if method.startswith('A2'):
            # Diagnostic attention isolation with the same weights; not a trained architecture ablation.
            from .transforms import Transform
            from .codecs import roundtrip,mask
            from .evaluate import vector_scores
            tf=Transform.load(ctx.data,ctx.device);cv=Corpus(ctx.data,'valid');g=np.array(read(metrics/'valid_groups.json'))
            raw=tf.raw(cv.raw_groups(g,ctx.device));ug=tf.to_u(raw);root=roundtrip(ug.reshape(-1,4,16,1024)).to(ctx.device)
            model.context=False
            isolated=tf.from_u(model(root,mask(device=ctx.device)))
            write(ctx.out/f'{method}_context_isolation_diagnostic.json',dict(vector=vector_scores(isolated,raw),note='same trained weights with cross-sentence attention disabled at inference; not a separately trained ablation'))
            model.context=True
        del model;torch.cuda.empty_cache()
    corpus=Corpus(ctx.data,'test');rows=corpus.rows(corpus.groups)
    e=np.asarray(corpus.emb[corpus.groups.reshape(-1,1)*16+np.arange(16)[None,:]]).reshape(-1,1024)
    decode_score(ctx.out,'ceiling_test',rows,torch.tensor(e,device=ctx.device),bridge)
    rows=[json.loads(l) for l in open(metrics/'controlled_test.jsonl')]
    decode_score(ctx.out,'ceiling_controlled_test',rows,torch.tensor(np.load(metrics/'controlled_test_emb.npy'),device=ctx.device),bridge)
    write(ctx.out/'matrix_complete.json',dict(methods=decision['methods'],selected=selected))
    return dict(methods=decision['methods'],natural_sentences=len(corpus.groups)*64,controlled_sentences=len(rows),new_natural_holdout=False)
