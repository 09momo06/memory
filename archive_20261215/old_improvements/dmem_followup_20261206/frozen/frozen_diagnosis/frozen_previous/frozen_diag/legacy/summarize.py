"""CPU-only, evidence-based final report. Missing required products return failure."""
import csv,json,subprocess
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from .io import read,write,lines,sha
from .metrics import counts,numbers,names,relation_ok,rate,RULE_VERSION

def csv_write(path,rows):
    if not rows:return
    with open(path,'x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows({k:('NA' if v is None else v) for k,v in row.items()} for row in rows)

def bootstrap(path_a,path_b,metric='numbers_strict',n=2000):
    a=[json.loads(l) for l in open(path_a)];b=[json.loads(l) for l in open(path_b)]
    assert [(r['split'],r['sentence_index']) for r in a]==[(r['split'],r['sentence_index']) for r in b]
    clustered=defaultdict(lambda:np.zeros((2,3)))
    for r,s in zip(a,b):
        key=r.get('template_id',r['conversation_id'])
        for j,row in enumerate((r,s)):
            c=counts(numbers(row['ref']),numbers(row['hyp']));clustered[key][j]+=np.array([c['hit'],c['reference'],c['predicted']])
    v=np.array(list(clustered.values()));rng=np.random.default_rng(0);diffs=[];na=0
    for _ in range(n):
        c=v[rng.integers(0,len(v),len(v))].sum(0)
        if np.any(c[:,1]==0):na+=1;continue
        f1=2*c[:,0]/(c[:,1]+c[:,2]);diffs.append(float(f1[1]-f1[0]))
    full=v.sum(0);delta=float(2*full[1,0]/(full[1,1]+full[1,2])-2*full[0,0]/(full[0,1]+full[0,2])) if np.all(full[:,1]>0) else None
    return dict(metric=metric,paired_delta=delta,cluster_count=len(v),cluster_unit='template family' if a[0].get('template_id') else 'conversation',bootstrap_samples=n,NA_resamples=na,CI95=np.quantile(diffs,[.025,.975]).tolist() if diffs else None,note='small cluster count; unstable confidence intervals')

def execute(ctx):
    required=('audit','metrics','baselines','vector-pilot','sonar-bridge','text-pilot','codec-pilot','test-matrix','deployment-cost','diagnostics','provenance')
    missing=[];stages={}
    for stage in required:
        try:stages[stage]=ctx.prereq(stage)
        except RuntimeError as e:missing.append(str(e))
    if missing:
        write(ctx.out/'INCOMPLETE.json',dict(missing=missing))
        (ctx.run/'report.md').write_text('# DMEM v3 — INCOMPLETE\n\n'+'\n'.join(missing)+'\n')
        raise RuntimeError('Required stage missing or failed; INCOMPLETE report saved')
    test=stages['test-matrix'];decision=read(test/'matrix_decision.json');read(test/'matrix_complete.json')
    validation=decision['validation'];tables=ctx.out/'tables';tables.mkdir()
    quality=[];leafrows=[];digitrows=[];costs=[];leaftext=[];speaker_rows=[]
    for method,r in validation.items():
        bench=read(stages['deployment-cost']/f'{method}_benchmark.json')
        training=r.get('training_result',{})
        for split,ev in r['evaluation'].items():
            tx=ev['text']
            speaker_rows.append(dict(method=method,split=split,n=tx['n_sentences'],**tx['speaker_counts']))
            for leaf,lt in tx.get('leaf_text_metrics',{}).items():
                ln=lt['numbers_strict'];lr=lt['relations']
                leaftext.append(dict(method=method,split=split,leaf=leaf,number_hit=ln['hit'],number_reference=ln['reference'],number_extra=ln['extra'],number_f1=ln['f1'],entity_f1=lt.get('entities_controlled_gold',lt['names_heuristic'])['f1'],relation_correct=lr['correct'],relation_denominator=lr['denominator']))
            ns=tx['numbers_strict'];namescore=tx.get('entities_controlled_gold',tx['names_heuristic']);rel=tx['relations']
            quality.append(dict(method=method,split=split,n=tx['n_sentences'],root_total_bytes=ev['root_total_bytes'],cosine=ev['vector']['cosine'],number_f1=ns['f1'],number_hits=ns['hit'],number_reference=ns['reference'],number_extra=ns['extra'],entity_f1=namescore['f1'],entity_source='synthetic gold full spans / candidate predictions' if 'entities_controlled_gold' in tx else 'natural capitalization heuristic; NOT gold',relation_correct=rel['correct'],relation_denominator=rel['denominator'],restore_p50_ms=bench['restore_p50_seconds']*1000,restore_p95_ms=bench['restore_p95_seconds']*1000,training_gpu_hours=training.get('gpu_hours_training',0),actual_updates=training.get('actual_updates',0)))
            for k,lv in enumerate(ev['leaves']):leafrows.append(dict(method=method,split=split,leaf=k+1,cosine=lv['cosine'],MSE=lv['MSE'],reconstruction_retrieval_top1=lv.get('reconstruction_retrieval_top1')))
            for key in ('numbers_strict','numbers_normalized'):
                d=tx[key];digitrows.append(dict(method=method,split=split,metric=key,hit=d['hit'],reference=d['reference'],predicted=d['predicted'],extra=d['extra'],precision=d['precision'],recall=d['recall'],micro_f1=d['f1'],macro_f1=d['macro_f1'],n_applicable=d['n_applicable']))
        costs.append(dict(method=method,**bench,actual_updates=training.get('actual_updates',0),training_gpu_hours=training.get('gpu_hours_training',0),validation_wall_seconds=training.get('validation_wall_seconds',0),peak_memory_bytes=training.get('peak_memory_bytes'),selected_checkpoint=r.get('checkpoint'),selected_step=r.get('candidate_step'),initial_tensor_sha256=training.get('initial_tensor_sha256')))
    csv_write(tables/'valid_natural.csv',[r for r in quality if r['split']=='valid']);csv_write(tables/'valid_controlled.csv',[r for r in quality if r['split']=='controlled_valid'])
    historical=[]
    for path in stages['metrics'].glob('*_rescored.json'):
        h=read(path);n=h['numbers_strict'];nm=h['names_heuristic'];old=h['legacy']
        historical.append(dict(source=path.name,n_sentences=h['n_sentences'],legacy_number_recall=old['num_recall'],strict_number_hit=n['hit'],strict_number_reference=n['reference'],strict_number_predicted=n['predicted'],strict_number_extra=n['extra'],strict_number_precision=n['precision'],strict_number_recall=n['recall'],strict_number_f1=n['f1'],legacy_name_recall=old['name_recall'],full_name_candidate_recall=nm['recall'],full_name_candidate_f1=nm['f1']))
    csv_write(tables/'historical_facts_rescored.csv',historical)
    csv_write(tables/'valid_quality_cost.csv',quality);csv_write(tables/'four_leaves.csv',leafrows);csv_write(tables/'strict_normalized_numbers.csv',digitrows);csv_write(tables/'deployment_cost.csv',costs)
    final=[]
    for method in decision['methods']:
        ev=read(test/f'{method}_evaluation.json')
        for split,metric in ev.items():
            t=metric['text']
            speaker_rows.append(dict(method=method,split=split,n=t['n_sentences'],**t['speaker_counts']))
            for leaf,lt in t.get('leaf_text_metrics',{}).items():
                ln=lt['numbers_strict'];lr=lt['relations']
                leaftext.append(dict(method=method,split=split,leaf=leaf,number_hit=ln['hit'],number_reference=ln['reference'],number_extra=ln['extra'],number_f1=ln['f1'],entity_f1=lt.get('entities_controlled_gold',lt['names_heuristic'])['f1'],relation_correct=lr['correct'],relation_denominator=lr['denominator']))
            n=t['numbers_strict'];r=t['relations'];final.append(dict(method=method,split=split,n=t['n_sentences'],root_total_bytes=32768,cosine=metric['vector']['cosine'],reconstruction_retrieval_top1=metric['vector'].get('reconstruction_retrieval_top1'),number_f1=n['f1'],number_hit=n['hit'],number_reference=n['reference'],number_extra=n['extra'],entity_f1=t.get('entities_controlled_gold',t['names_heuristic'])['f1'],relation_correct=r['correct'],relation_denominator=r['denominator']))
            for k,lv in enumerate(metric['leaves']):leafrows.append(dict(method=method,split=split,leaf=k+1,cosine=lv['cosine'],MSE=lv['MSE'],reconstruction_retrieval_top1=lv.get('reconstruction_retrieval_top1')))
    csv_write(tables/'final_test_matrix.csv',final);csv_write(tables/'four_leaves_all_splits.csv',leafrows)
    csv_write(tables/'four_leaf_facts.csv',leaftext);csv_write(tables/'speaker_categories.csv',speaker_rows)
    csv_write(tables/'test_natural.csv',[r for r in final if r['split']=='test']);csv_write(tables/'test_controlled.csv',[r for r in final if r['split']=='controlled_test'])
    ablation=[]
    for method in ('A2-V','A2-T','A3-T'):
        parent=Path(validation[method]['checkpoint']).parent
        logs={r['step']:r for r in (json.loads(l) for l in open(parent/'training.jsonl'))}
        for step in (200,1000,2000):
            ev=read(test/'valid_rescoring'/f'{method}_{step}_evaluation.json')
            for split in ('valid','controlled_valid'):
                t=ev[split]['text'];n=t['numbers_strict'];r=t['relations']
                ablation.append(dict(method=method,update=step,split=split,training_gpu_seconds_to_checkpoint=logs[step]['gpu_seconds'],cosine=ev[split]['vector']['cosine'],number_f1=n['f1'],number_hits=n['hit'],number_reference=n['reference'],number_extra=n['extra'],relation_correct=r['correct'],relation_denominator=r['denominator']))
    csv_write(tables/'matched_update_ablation.csv',ablation)
    diagnostics=read(stages['diagnostics']/'diagnostic_summary.json')
    csv_write(tables/'minimal_pairs_memory_exchange.csv',[dict(method=m,n_pairs=r['n_pairs'],output_changed_pairs=r['output_changed_pairs'],weighted_teacher_forced_CE=r['weighted_teacher_forced_CE'],memory_exchanged_CE=r['memory_exchanged_CE'],memory_exchange_delta=r['memory_exchange_delta'],number_f1=r['numbers_strict']['f1']) for m,r in diagnostics.items()])
    comparisons={}
    for method in ['H1','A0']+decision['selected']:
        for split in ('test','controlled_test'):
            comparisons[f'{method}/{split}']=bootstrap(test/f'H0_{split}_predictions.jsonl',test/f'{method}_{split}_predictions.jsonl')
    write(tables/'paired_bootstrap.json',comparisons)
    if 'A2-V' in validation and 'A2-T' in validation:
        assert validation['A2-V']['training_result']['initial_tensor_sha256']==validation['A2-T']['training_result']['initial_tensor_sha256'],'Paired initialization differs'
    # Deterministic success/failure examples: first five strict-fact improvements and regressions, then stable cases if needed.
    examples=[]
    candidate=decision['selected'][0] if decision['selected'] else 'H1'
    for split in ('controlled_test','test'):
        a=[json.loads(l) for l in open(test/f'H0_{split}_predictions.jsonl')];b=[json.loads(l) for l in open(test/f'{candidate}_{split}_predictions.jsonl')]
        buckets=defaultdict(list)
        for r,s in zip(a,b):
            assert r['sentence_index']==s['sentence_index'] and r['ref']==s['ref']
            ca=counts(numbers(r['ref']),numbers(r['hyp']));cb=counts(numbers(s['ref']),numbers(s['hyp']))
            delta=(cb['hit']-cb['extra'])-(ca['hit']-ca['extra'])
            cat='improvement' if delta>0 else 'regression' if delta<0 else 'unchanged'
            buckets[cat].append(dict(split=split,sentence_index=r['sentence_index'],group_id=r['group_id'],ref=r['ref'],baseline=r['hyp'],method=candidate,hyp=s['hyp'],baseline_counts=ca,method_counts=cb,category=cat))
        for cat in ('improvement','regression','unchanged'):examples.extend(buckets[cat][:5])
    lines(ctx.out/'paired_examples.jsonl',examples)
    # Additional new-method failure examples remain on valid when no new method qualified for test.
    prototype='A2-T'
    a=[json.loads(l) for l in open(Path(validation['H0']['source'])/'H0_valid_predictions.jsonl')]
    b=[json.loads(l) for l in open(Path(validation[prototype]['source'])/f'{prototype}_valid_predictions.jsonl')]
    pairs=[]
    for r,t in zip(a,b):
        assert r['sentence_index']==t['sentence_index']
        ca=counts(numbers(r['ref']),numbers(r['hyp']));cb=counts(numbers(t['ref']),numbers(t['hyp']))
        pairs.append(dict(split='valid',sentence_index=r['sentence_index'],ref=r['ref'],baseline=r['hyp'],method=prototype,hyp=t['hyp'],baseline_counts=ca,method_counts=cb,delta=(cb['hit']-cb['extra'])-(ca['hit']-ca['extra'])))
    lines(ctx.out/'valid_new_method_examples.jsonl',sorted(pairs,key=lambda x:(x['delta'],x['sentence_index']))[:10]+sorted(pairs,key=lambda x:(-x['delta'],x['sentence_index']))[:10])
    ceilings=[]
    from .metrics import score
    for name,folder in [('ceiling_valid',stages['metrics']),('ceiling_controlled_valid',stages['metrics']),('ceiling_test',test),('ceiling_controlled_test',test)]:
        rows=[json.loads(l) for l in open(folder/f'{name}_predictions.jsonl')]
        sc,_=score(rows);n=sc['numbers_strict'];r=sc['relations']
        ceilings.append(dict(method=name,n=sc['n_sentences'],number_f1=n['f1'],number_hit=n['hit'],number_reference=n['reference'],number_extra=n['extra'],entity_f1=sc.get('entities_controlled_gold',sc['names_heuristic'])['f1'],relation_correct=r['correct'],relation_denominator=r['denominator']))
    csv_write(tables/'ceiling_same_ids.csv',ceilings)
    # Save missing text annotations as an explicit pending deliverable, not a made-up metric.
    import shutil
    prepared=stages['provenance']
    assert read(prepared/'provenance_identity.json')['matrix_decision_sha256']==sha(test/'matrix_decision.json')
    for p in prepared.iterdir():
        if p.suffix=='.jsonl' or p.name in ('training_provenance.json','provenance_identity.json'):shutil.copy2(p,ctx.out/p.name)
    provenance_result=read(prepared/'training_provenance.json')
    write(ctx.out/'limitations.json',dict(controlled_span_weighting='FIXED_IN_CODE_AND_TESTED; A2-T/A3-T/B1-T/B2-T used explicit_gold_only: synthetic names/values/dates weighted 5, units/negation outside spans retained ordinary CE weight 1. Corrected full_critical_spans defaults require a new training budget. Existing models and all actual costs preserved.',new_natural_holdout=False,natural_relations='PENDING_HUMAN_BLIND_ANNOTATION',formal_multiseed='NOT_RUN; pilot scope only',tree_end_to_end='OPTIONAL_NOT_RUN',trained_context_only_ablation='NOT_RUN; same-weight inference isolation diagnostic provided',all_methods_full_test='only at most two validation-selected new methods plus three strong baselines; all nine retain fixed-valid results',rules_correction='unit validation and controlled gold-name scores added before any final test; every saved valid candidate rescored in test-matrix/valid_rescoring, preserving original scores',pilot_time='synchronized update time; validation and final test wall times separately reported',minibatch_sampling='same distribution and initial A2 tensor parameters; additional T sampling changes minibatch RNG sequence'))
    import sys,platform,importlib.metadata
    write(ctx.out/'environment.json',dict(python=sys.version,executable=sys.executable,host=platform.node(),packages={name:importlib.metadata.version(name) for name in ('numpy','torch','fairseq2','fairseq2n','sonar-space')},git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ctx.root,text=True).strip(),physical_gpu='0 (NVIDIA H800 PCIe; explicitly checked before actual compute)'))
    protected=read(stages['audit']/'input_manifest.json')
    protection={path:sha(path)==meta['sha256'] for path,meta in protected.items()}
    write(ctx.out/'protected_input_verification.json',protection)
    assert all(protection.values()),'Protected input changed during run'
    code={str(p.relative_to(ctx.root)):sha(p) for p in (ctx.root/'improvements/dmem_v3').rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md')}
    write(ctx.out/'code_manifest.json.final',code)
    checkpoints={}
    for method,r in validation.items():
        if r.get('checkpoint'):
            p=Path(r['checkpoint']);assert p.is_file();checkpoints[method]=dict(path=str(p),sha256=sha(p),container_bytes=p.stat().st_size)
    import torch
    from .models import build
    from .checkpoint import constructor
    portable=ctx.out/'checkpoints';portable.mkdir()
    for method,item in checkpoints.items():
        ck=torch.load(item['path'],map_location='cpu',weights_only=False)
        model=build(method,ck['config']);model.load_state_dict(ck['model'],strict=True)
        ck['constructor']=constructor(model,ck['config']);ck['method_id']=method;ck['original_checkpoint_sha256']=item['sha256'];ck['code_manifest']=code
        dest=portable/f'{method}.pt';torch.save(ck,dest)
        loaded=torch.load(dest,map_location='cpu',weights_only=False)
        assert all(torch.equal(loaded['model'][k],v) for k,v in ck['model'].items())
        item.update(portable_checkpoint=str(dest),portable_sha256=sha(dest),constructor=ck['constructor'],note='constructor metadata added; model tensors exactly preserved; no training updates')
        del model,ck,loaded
    write(ctx.out/'checkpoint_manifest.json',checkpoints)
    csv_write(tables/'model_construction.csv',[dict(method=m,**{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in item['constructor'].items()}) for m,item in checkpoints.items()])
    common_paths=[ctx.data/'ops/pca.npz',ctx.data/'mu.npy',ctx.data/'sigma.npy']+list((ctx.root/'.cache/fairseq2/assets').rglob('*.pt'))+list((ctx.root/'.cache/fairseq2/assets').rglob('*.model'))
    write(ctx.out/'shared_assets.json',dict(assets=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in common_paths],note='Shared PCA/statistics, SONAR encoder/decoder and tokenizer are additional global assets. Per-root byte figures exclude shared parameters and evaluation reference archives; amortization depends on number of memories.'))
    audit=read(stages['audit']/'audit.json');bridge=read(stages['sonar-bridge']/'gradient_acceptance.json')
    rowmap={(r['method'],r['split']):r for r in quality}
    h0=rowmap[('H0','controlled_valid')]
    bestmethod=max(validation,key=lambda m:rowmap[(m,'controlled_valid')]['relation_correct'] or 0)
    best=rowmap[(bestmethod,'controlled_valid')]
    doc=['# DMEM v3 首轮实验报告','', '状态：部分完成。六个配置的预算内 pilot 与最终测试已运行；发现受控显式金标分支遗漏单位/否定的额外权重，代码修复及专门测试已完成，既有四个 T 模型尚未按修复版本重训。不能标记文档要求的整体验收完成。正式多 seed 确认、自然关系人工盲审和新自然对话盲测均未完成。','',f'项目：`{ctx.root}`；RUN：`{ctx.run}`。全部训练顺序执行，未使用占卡或保活进程。','', '## 实际验收','',f'- CPU 数学与新增针对性测试通过；208 组历史 single/balanced/chain 四叶子回归余弦最大差值为 {audit["gpu_regression"]["max_cosine_delta"]}。历史数字与专名旧分数仅在历史重评分表中引用。',f'- train/valid/test 块数为 {audit["train"]["blocks"]}/{audit["valid"]["blocks"]}/{audit["test"]["blocks"]}。MSC 源划分和对话重建精确，源 split+dialogue ID 跨新 train/valid 交集为 0；原始 dialogue ID 在不同源 split 可重复，不能仅按 ID 判泄漏。',f'- 标准化与 PCA 均值差 {audit["means_max_difference"]}；坐标往返最大误差 {audit["coordinate_roundtrip_max"]:.3g}；补零树与直接前缀等价。', '- 共享 PCA/统计量和 SONAR 编解码器/分词器另列在 shared_assets.json；根字节不含这些全局资产，摊销取决于记忆数量。', '- 每 64 句原 FP16 向量 131072 字节；所有主比较根通过实际写入/读取路径计为 32768 字节，固定 codec/layout 为共享配置，没有逐组内容元数据。恢复延迟测量包含根反序列化到原始 SONAR 的完整路径，文本解码时间另列。模型参数、checkpoint 容器与原文评分档案另列；原文档案不是恢复端输入。',f'- 仅文本损失恢复器梯度非零且有限，冻结 decoder 不更新。原始/恢复向量 CE 为 {bridge["raw_CE"]:.4f}/{bridge["restored_CE"]:.4f}，交换记忆后 CE 为 {bridge["memory_swapped_CE"]:.4f}。初始化时零输出层导致骨干最初梯度为 0，输出层收到梯度；随后正常更新。','', '## 固定验证结果','', '|方法|自然余弦|自然数字 F1|自然数字命中/分母|受控数字 F1|受控关系正确/分母|受控新增数字|评分步/总更新|本轮训练 GPU 秒|恢复 p50/p95 ms|','|---|---:|---:|---|---:|---|---:|---:|---:|---|']
    def fmt(x):return 'NA' if x is None else f'{x:.4f}'
    for m in validation:
        n=rowmap[(m,'valid')];c=rowmap[(m,'controlled_valid')];tr=validation[m].get('training_result',{});b=read(stages['deployment-cost']/f'{m}_benchmark.json')
        doc.append(f'|{m}|{n["cosine"]:.4f}|{fmt(n["number_f1"])}|{n["number_hits"]}/{n["number_reference"]}|{fmt(c["number_f1"])}|{c["relation_correct"]}/{c["relation_denominator"]}|{c["number_extra"]}|{validation[m].get("candidate_step","NA")}/{tr.get("actual_updates",0)}|{tr.get("training_gpu_seconds",0):.2f}|{b["restore_p50_seconds"]*1000:.2f}/{b["restore_p95_seconds"]*1000:.2f}|')
    doc.extend(['','训练 GPU 秒只统计本轮新增训练，H1 历史训练成本未重新测量，不能把本轮 0 秒解释为免训练。自然数字分母很小，关系无人工金标记 NA；自然实体表是完整大写候选跨度指标，不作为实体真值。受控集使用生成式事实及姓名跨度金标，关系评分是保守模板解析，可将同义改写判错。所有原文、金标及预测可复核。','','## 最终测试矩阵','',f'只由 valid 决定入围新方法：{", ".join(decision["selected"]) or "无"}。阈值、规则哈希与全部候选 valid 重评分保存在 `test-matrix/.../matrix_decision.json`，在读取 final test 输出前固化。自然 test 为已暴露历史回归；受控 test 的模板与实体组合未参与选模。','', '|方法|split|句数|余弦|数字 F1|数字命中/分母|关系正确/分母|新增数字|','|---|---|---:|---:|---:|---|---|---:|'])
    for r in final:doc.append(f'|{r["method"]}|{r["split"]}|{r["n"]}|{r["cosine"]:.4f}|{fmt(r["number_f1"])}|{r["number_hit"]}/{r["number_reference"]}|{r["relation_correct"] if r["relation_correct"] is not None else "NA"}/{r["relation_denominator"]}|{r["number_extra"]}|')
    ft={(r['method'],r['split']):r for r in final}
    doc.extend(['','## E0—E3 的结论与边界','',f'未压缩 SONAR 同子集上限：'+ '; '.join(f'{r["method"]}: 数字 F1={fmt(r["number_f1"])}, 命中 {r["number_hit"]}/{r["number_reference"]}, 关系 {r["relation_correct"]}/{r["relation_denominator"]}' for r in ceilings),f'E0：历史向量结果实际复现，实体旧指标已重新评分；精确数字跨度、重复计数与额外事实均保留。`4→14`、John→Johnson 不再误算命中。未压缩 ceiling 也会在新受控事实中失败，保留其全部失败样例。',f'E1：同一个根的补零/历史树/A1/A2 均运行。同预算但不同内容配额的 A0，在历史自然 test 数字 F1={ft[("A0","test")]["number_f1"]:.4f}，H1 为 {ft[("H1","test")]["number_f1"]:.4f}；受控 test 上 A0 为 {ft[("A0","controlled_test")]["number_f1"]:.4f}、H1 为 {ft[("H1","controlled_test")]["number_f1"]:.4f}，因此配额的收益依赖分布，不能宣称全面更好。这不是同根恢复器的收益。受控关系从 H0 的 {h0["relation_correct"]}/{h0["relation_denominator"]} 到最好 pilot {bestmethod} 的 {best["relation_correct"]}/{best["relation_denominator"]}；具体数字 F1、新增错误和自然向量变化须同时阅读上表，不能只凭关系计数宣布成功。','E2：本轮 T 模型使用的受控显式 span 分支未给 span 外的单位、否定额外加权，相关词仍接受普通 CE；自然对话规则分支未受此问题影响。修复后的 full_critical_spans 默认配置和专门回归测试已交付，受本轮预算限制未追加重训，完整 E2 验收仍有缺项。A2-V 与 A2-T 初始参数 tensor hash 完全一致；matched_update_ablation.csv 另列相同 200/1000/2000 更新的 V/T/多步结果。主表明确区分用于评分的 checkpoint 步数与总训练更新，不能把选出的不同步数当等更新结果。另有 7 对 valid-only 实体/数字/否定/关系/单位最小对及记忆交换诊断，保存原始预测、CE 敏感性与输出变化数，没有改变已冻结的最终选模。A3-T 为独立训练的四步约束迭代恢复，可修改先前猜测，O 中观测始终硬固定，全部四步反传。文本梯度贯通已实测；对比表记录了实际更新数、GPU 时间与推理前向数。只有一个 seed，而且 T 的额外句子抽样改变批次随机序列，因此 pilot 差值不能作为严格显著性或扩散优势证明。','E3：B1-T 与 B2-T 各执行一份配置；随后补查发现上述受控加权缺项，因此先前前置验收覆盖不足。这两项作为探索结果保留，不能宣称已满足完整 E3 进入条件。B1 对多个前缀作联合监督，本轮恢复器实际展开 4 步，辅助前缀损失另有一次 4 步展开；已按真实前向计数修正成本表，原训练 result.json 的通用单次计数字段保留作历史记录、不能用它判断 B1 成本；B2 latent 为 32×512 FP16。编码器/恢复器均收到梯度，正式评分来自重新加载的根。即使结果差也保留，当前预算不能证明路线本身无效。','', '本轮没有新模型通过新增事实约束，因此没有新模型入围最终测试；不能把受控关系计数增加单独算作收益。下一轮优先补齐受控关键跨度监督并限制错误新增，再比较文本监督的一步方案与简单基线。多步方案只有在同实际码率、事实收益未被新增错误抵消、成本可接受时才值得继续；本轮不作“扩散必需”的结论。正式续跑仅考虑 valid 入围方法与强基线，另行确定时限后做 seed 0/1/2。自然关系需盲审、独立自然对话 holdout 需新来源后才能支持更强的泛化结论。','','## 交付定位','',f'- 代码、默认配置、测试与精确命令：`{ctx.root}/improvements/dmem_v3/README.md`。',f'- 输入哈希、来源、组索引、CPU/GPU 历史回归：`{stages["audit"]}`。',f'- 固定 valid/controlled 划分、源文本和人工关系标注队列：`{stages["metrics"]}`。',f'- 本轮表格、统计：`{tables}`；四叶子、严格/规范化数字、质量成本、全部方法 valid 和入围 test 分表。',f'- 配对例子：`{ctx.out}/paired_examples.jsonl`；按预先写入代码的顺序规则选择成功/失败及稳定对照，不只展示最好案例。',f'- 训练与推理日志：`{ctx.run}/logs`；逐步记录：`{ctx.run}/RUNLOG_DMEM_V3.md`。',f'- checkpoint 文件与哈希：`{ctx.out}/checkpoint_manifest.json`；保存重载及 resume 有独立测试。另导出含完整构造元数据的便携 checkpoint，逐 tensor 验证与原权重完全一致；原 checkpoint 保留。','', '统计按自然对话/受控模板族分组做配对 bootstrap；自然 test 仅 10 段，受控 test 仅 6 个模板族，置信区间本身不稳定。无适用事实的重采样为 NA，不补成满分。受控关键 span 权重修复尚未重训验证；尚未进行人工自然语义错误率评审、独立自然 holdout、正式多 seed 或可选树端到端训练，均未伪报完成。'])
    doc.extend(['','历史指标修正的具体差异见 tables/historical_facts_rescored.csv：完整数字/编号及完整姓名候选跨度会改变分母，因此不能把新旧召回差全部解释为 substring 修复的收益；每项保留分子、分母、precision 和额外生成计数。','',f'监督映射：{provenance_result["unique_texts"]} 条实际训练文本；归一化/分词对齐差异 {provenance_result["alignment_differences"]} 例已记录，须与自然规则的误检范围一起审阅。修复加权默认策略后的正式训练尚未运行。'])
    report='\n'.join(doc)+'\n';(ctx.out/'report.md').write_text(report)
    (ctx.run/'report.md').write_text(report)
    # Stable top-level table links point to immutable attempt artifacts.
    top=ctx.run/'tables';top.mkdir(exist_ok=True)
    for p in tables.iterdir():
        dest=top/p.name
        if dest.exists() or dest.is_symlink():raise RuntimeError(f'Output conflict: {dest}')
        dest.symlink_to(p)
    write(ctx.out/'delivery.json',dict(status='PARTIAL_SPAN_FIX_VALIDATED_MODELS_REQUIRE_RETRAINING',required_stages=list(stages),all_methods=list(validation),selected=decision['selected'],paired_examples=len(examples),natural_relations='PENDING_HUMAN',formal_confirmation='NOT_RUN',blocking_remaining_item='rerun text-supervised methods with corrected full_critical_spans policy under an explicit follow-up update budget'))
    return dict(status='PARTIAL_SPAN_FIX_VALIDATED_MODELS_REQUIRE_RETRAINING',methods=len(validation),selected=decision['selected'],report=str(ctx.run/'report.md'))
