import csv,json,os,shutil,tarfile,time,re
from pathlib import Path
import numpy as np
from .util import read,write,jsonl,rows,latest,sha
from .controls import prepare


def csvfile(path,data):
    if not data:return
    with open(path,'x') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows({k:('NA' if v is None else v) for k,v in r.items()} for r in data)

def compact(label,s):
    return dict(method=label,weighted_CE=s['weighted_CE'],number_hit=s['numbers']['hit'],number_reference=s['numbers']['reference'],number_extra=s['numbers']['extra'],number_F1=s['numbers']['f1'],controlled_entity_hit=s['controlled_gold_names']['hit'],controlled_entity_reference=s['controlled_gold_names']['reference'],controlled_entity_extra=s['controlled_gold_names']['extra'],controlled_entity_F1=s['controlled_gold_names']['f1'],controlled_relation_correct=s['controlled_relations']['correct'],controlled_relation_denominator=s['controlled_relations']['denominator'],negation_positive_preserved=s['negation'].get('positive_preserved',0),negation_reference_positive=s['negation'].get('reference_positive',0),extra_negation=s['negation'].get('extra_negation',0),unit_hit=s['units']['hit'],unit_reference=s['units']['reference'],unit_extra=s['units']['extra'],modification_correct=s['controlled_modifications']['correct'],modification_denominator=s['controlled_modifications']['denominator'],prefix_max_error=s['true_prefix_max_error'])


def execute(ctx):
    audit=latest(ctx.run,'audit');tokens=latest(ctx.run,'tokens');train=latest(ctx.run,'overfit');post=latest(ctx.run,'postcheck')
    result=read(train/'result.json');coverage=read(audit/'coverage_summary.json');a2=coverage['methods']['A2-T'];alignment=read(audit/'alignment_summary.json');weights=read(tokens/'token_weight_summary.json');grad=read(tokens/'loss_gradient_acceptance.json')
    last=result['last_checkpoint'];final=last['metrics'];fit=last['approaches_ceiling'];ledger=read(ctx.run/'budget_ledger.json') if (ctx.run/'budget_ledger.json').exists() else dict(interrupted_updates=0,debited_training_seconds=0);all_updates=ledger['interrupted_updates']+result['actual_updates'];all_seconds=ledger['debited_training_seconds']+result['training_gpu_seconds']
    assert all_updates<=2000 and all_seconds<=1800,'Cumulative budget guard; GPU updates are indivisible, reserve debit includes interrupted work'
    log=rows(train/'training.jsonl');assert all(r['CE_sentences']==192 and r['true_prefix_max_error']==0 for r in log)
    assert result['decoder_unchanged'] and result['decoder_gradients_none']
    old_updates=rows(audit/'A2-T_per_update_coverage.jsonl')
    csvfile(ctx.out/'historical_A2_T_per_update_coverage.csv',[dict(update=r['update'],roots=r['roots'],sentences=r['vector_sentences'],CE_sentences=r['text_CE_sentences'],source=r['source'],natural_fraction=1. if r['source']=='natural_train' else 0.,controlled_fraction=1. if r['source']=='controlled_train' else 0.,cumulative_CE_draws=r['cumulative_CE_draws'],unique_positions=r['cumulative_unique_positions'],unique_literal_texts=r['cumulative_unique_literal_texts'],repeat_position_draws=r['cumulative_repeat_draws'],repeat_literal_draws=r['cumulative_CE_draws']-r['cumulative_unique_literal_texts']) for r in old_updates])
    fixed_rows=rows(audit/'fixed_train_rows.jsonl');fixed_literal=len({r['ref'] for r in fixed_rows})
    csvfile(ctx.out/'diagnostic_per_update_coverage.csv',[dict(update=r['step'],roots=r['roots'],sentences=r['sentences'],CE_sentences=r['CE_sentences'],CE_microbatches=r['CE_microbatches'],natural_fraction=128/192,controlled_fraction=64/192,cumulative_CE_draws=r['CE_draws_cumulative'],unique_positions=192,unique_literal_texts=fixed_literal,repeat_position_draws=r['repeat_position_draws'],repeat_literal_draws=r['CE_draws_cumulative']-fixed_literal) for r in log])
    summaries=[compact('full_SONAR',result['full_SONAR']),compact('PCA_zero',result['PCA_zero']),compact('ORACLE_NOT_DEPLOYABLE',result['oracle_not_deployable'])]
    summaries.append(compact('A2_step_0',read(train/'step_0000/A2_metrics.json')))
    for c in result['checkpoints']:summaries.append(compact(f'A2_step_{c["step"]}',c['metrics']))
    csvfile(ctx.out/'comparison.csv',summaries)
    full=rows(train/'baselines/full_SONAR_predictions.jsonl');oracle_predictions=rows(train/'baselines/ORACLE_NOT_DEPLOYABLE_predictions.jsonl');assert all(a['hyp']==b['hyp'] for a,b in zip(full,oracle_predictions))
    zero=rows(train/'baselines/PCA_zero_predictions.jsonl');hyp=rows(Path(last['path'])/'A2_predictions.jsonl')
    paired=[]
    for i,(a,b,c) in enumerate(zip(full,zero,hyp)):
        assert a['ref']==b['ref']==c['ref']
        paired.append(dict(flat_index=i,split=a['split'],sentence_index=a['sentence_index'],root=a['root'],ref=a['ref'],full_SONAR=a['hyp'],PCA_zero=b['hyp'],A2=c['hyp'],full_number_counts=a['numbers'],zero_number_counts=b['numbers'],A2_number_counts=c['numbers'],full_relation=a.get('controlled_relation_correct'),A2_relation=c.get('controlled_relation_correct'),full_units=a['units'],A2_units=c['units'],full_negation=a['negation_flag_correct'],A2_negation=c['negation_flag_correct']))
    jsonl(ctx.out/'paired_predictions.jsonl',paired)
    fixed_gold=rows(audit/'fixed_train_rows.jsonl');error_review=[]
    for r,prediction in zip(fixed_gold,hyp):
        if 'facts' not in r:continue
        missing=[e for e in r['entities'] if not re.search(r'(?<!\w)'+re.escape(e)+r'(?!\w)',prediction['hyp'])]
        case_only=[e for e in missing if re.search(r'(?<!\w)'+re.escape(e)+r'(?!\w)',prediction['hyp'],re.I)]
        if missing or prediction.get('controlled_relation_correct') is False:
            error_review.append(dict(sentence_index=r['sentence_index'],ref=r['ref'],hyp=prediction['hyp'],structured_gold=r['facts'],strict_missing_entities=missing,case_only_entity_variants=case_only,relation_rule_rejected=prediction.get('controlled_relation_correct') is False,review_status='requires semantic inspection; rule rejection does not automatically establish factual error'))
    jsonl(ctx.out/'remaining_error_review.jsonl',error_review)
    # Export simple actual token tables; categories overlap, they are not additive partitions.
    examples=rows(tokens/'actual_training_examples.jsonl')
    inspected=rows(tokens/'fixed_training_token_weights.jsonl')
    for label,category,word in [('fixed_train_cannot','negation','cannot'),('fixed_train_time_unit','unit','years')]:
        found=next((r for r in inspected if any(s['category']==category and s['text'].lower()==word for s in r['char_spans'])),None)
        if found is not None:examples.append(dict(found,example_category=label))
    table=[];md=['# 实际训练 token 与权重检查','']
    for k,r in enumerate(examples):
        md.extend([f'## {r["example_category"]}',r['ref'],'',json.dumps(r['char_spans'],ensure_ascii=False),'','|位置|token|权重|类别|原文字符位置|','|---:|---|---:|---|---|'])
        for j,(token,w,cats,positions) in enumerate(zip(r['tokens'],r['actual_weights'],r['categories'],r['char_offsets'])):
            md.append(f'|{j}|{token.replace("|","/ ")}|{w:g}|{",".join(cats)}|{positions}|')
            table.append(dict(example=k,category=r['example_category'],token_position=j,token=token,token_id=r['token_ids'][j],actual_weight=w,old_repaired_weight=r['legacy_repaired_weights'][j],categories=','.join(cats),original_char_offsets=str(positions)))
        md.append('')
    (ctx.out/'token_weight_examples.md').write_text('\n'.join(md)+'\n');csvfile(ctx.out/'token_weight_examples.csv',table)
    csvfile(ctx.out/'category_gradients.csv',[dict(category=c,**values) for c,values in grad['class_loss_and_gradient'].items()])
    trained_gradient=read(post/'trained_A2_text_only_gradient.json')
    write(ctx.out/'trained_gradient_summary.json',trained_gradient)
    base_comparison=read(audit/'historical_sampler_comparison.json') if (audit/'historical_sampler_comparison.json').exists() else read(ctx.run/'historical_sampler_comparison.json')
    proof={}
    for path,h in read(audit/'protected_inputs.json').items():proof[path]=sha(path)==h
    snapshot=ctx.run/'source_snapshot/dmem_v3'
    code_checks={str(p.relative_to(snapshot)):sha(p)==sha(ctx.root/'improvements/dmem_v3'/p.relative_to(snapshot)) for p in snapshot.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md')}
    hist_manifest=sorted((ctx.history/'finalize').glob('*/checkpoint_manifest.json'))[-1]
    hist_check={method:sha(v['path'])==v['sha256'] for method,v in read(hist_manifest).items()}
    assert all(proof.values()) and all(code_checks.values()) and all(hist_check.values())
    write(ctx.out/'preservation_verification.json',dict(inputs=proof,original_code=code_checks,historical_checkpoints=hist_check))
    next_plan=prepare(ctx,ctx.out/'next_round',result['initial_tensor_sha256']) if fit else dict(status='NOT_PREPARED_FOR_GENERALIZATION',reason='Fixed-set free-generation ceiling criterion not met; inspect implementation/objective/optimization evidence first')
    write(ctx.out/'next_step.json',next_plan)
    # Store small numerical inputs for review. These are training/evaluation evidence, never root metadata.
    inp=ctx.out/'review_inputs';inp.mkdir();shutil.copy2(audit/'fixed_train_rows.jsonl',inp/'fixed_train_rows.jsonl')
    for name in ('fixed_roots.fp16','target_u.npy','original_sonar.npy'):shutil.copy2(train/name,inp/name)
    p=np.load(ctx.data/'ops/pca.npz');np.savez(inp/'pca_transform.npz',mu_standardize=np.load(ctx.data/'mu.npy'),sigma=np.load(ctx.data/'sigma.npy'),mu_pca=p['mu'],U=p['U'],lam=p['lam'])
    figures=ctx.out/'figures';figures.mkdir()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        axes[0].plot([r['step'] for r in log],[r['weighted_CE'] for r in log],label='Weighted CE');axes[0].plot([r['step'] for r in log],[r['vector_loss'] for r in log],label='Vector loss');axes[0].axhline(result['full_SONAR']['weighted_CE'],ls='--',color='gray',label='Full SONAR CE')
        steps=[0]+[r['step'] for r in result['checkpoints']];scores=[read(train/'step_0000/A2_metrics.json')]+[r['metrics'] for r in result['checkpoints']]
        axes[1].plot(steps,[r['numbers']['f1'] for r in scores],marker='o',label='Free generation number F1');axes[1].plot(steps,[r['controlled_relations']['correct']/64 for r in scores],marker='o',label='Controlled relation fraction');axes[1].axhline(result['full_SONAR']['numbers']['f1'],ls='--',color='gray',label='Full SONAR number F1')
        for ax in axes:ax.set_xlabel('Updates in corrected attempt');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(figures/'overfit_progress.png',dpi=180);plt.close(fig)
    except ImportError:write(figures/'plot_unavailable.json',dict(reason='matplotlib not installed; all numerical CSV/JSON evidence retained'))
    n=a2['per_source']['natural_train'];s=a2['per_source']['controlled_train'];f=result['full_SONAR'];z=result['PCA_zero'];nominal=coverage['nominal_control_to_natural_per_position_sampling_ratio'];actual=(s['CE_draws']/s['eligible_positions'])/(n['CE_draws']/n['eligible_positions'])
    report=['# A2 一步直接根恢复诊断报告','',f'诊断运行：`{ctx.run}`。历史 RUN 保持不变。本轮只运行 A2 固定训练小集诊断，没有重训全部T配置、扩大B2或运行多seed。','',f'累计优化更新 {all_updates}（{ledger["interrupted_updates"]}次中止修复试跑 + 正式修正后 {result["actual_updates"]}）；正式训练 GPU 秒 {result["training_gpu_seconds"]:.2f}，连同中止试跑保守扣除{ledger["debited_training_seconds"]}秒共 {all_seconds:.2f} 秒。停止原因：{result["stop_reason"]}。评测、分词审计和梯度探针时间另列，不当作训练更新。','', '## 1. 关键跨度修复是否真正生效？','', '实测：生效。对ASCII合成实际训练样本，原 full_critical_spans 的 CE 与按实际token权重直接计算的 CE 一致，说明原修复进入了损失，不只是配置标志。逐token权重、字符跨度、类别和token ID保存在 token_weight_examples.md/CSV 与 tokens阶段JSONL。',f'六类跨度均有实际损失与有限非零恢复器梯度；训练后实际A2的仅文本梯度和直接/分批反传一致性也已复测（postcheck阶段）：人名、数字、单位、否定、日期、修改关系。仅文本反传通过；Decoder参数版本不变、梯度为None。A2初始输出层为零时骨干梯度为0是构造结果，输出层仍有梯度；弃用的非零输出投影探针验证了骨干梯度连通，未用于初始化训练。','',f'21例差异分类：{alignment["classes"]}。其中5条、6处弯引号否定缩写影响关键否定加权；其他是标点/非否定缩写的UNK，未发现它们把后续已匹配token整体错位。新桥接为替换片段建立原字符区间，并识别Unicode否定。词表本身不能精确表示这些标点字形，不能声称逐字恢复它们。', '另在固定实际训练样本发现 cannot 和部分时间单位遗漏，已停止自己的试跑，修复后重新进行tokens验收并从同一随机初始化开始；中止更新和时间已计入原总预算。',f'最终固定集 {weights["sentences"]} 句、{weights["tokens"]} 个token，类别token计数 {weights["category_token_counts"]}；类别可以重叠，不能把分类型梯度范数相加当总梯度。自然姓名仍是规则候选，可能漏小写姓名或误标普通大写词，未冒充人工NER金标。','', '## 2. 文本监督实际覆盖多少数据？','',f'12239的确切含义是累计抽样到的 (split, sentence_index) 位置键。A2-T四个T方法文本采样相同；不是全部可用监督集合，也不是不同字符串数。A2-T共 {a2["cumulative_CE_draws"]} 次CE句子抽样，{a2["unique_position_keys"]} 个位置、{a2["unique_literal_texts"]} 条不同字符串、{a2["repeat_position_draws"]} 次位置重复；按字符串计则重复 {a2["cumulative_CE_draws"]-a2["unique_literal_texts"]} 次。','', '每次更新4个根、256句向量监督，只抽8句参与CE，比例3.125%；其余248句当次只有向量监督。microbatch=8在旧代码中实际控制抽样量，没有把其余句子累积进文本损失。','', '|旧A2-T来源|更新数|CE抽样次数|CE唯一位置|可用完整根内位置|位置覆盖率|向量见过但从未CE|','|---|---:|---:|---:|---:|---:|---:|',f'|自然train|{n["updates"]}|{n["CE_draws"]}|{n["unique_CE_positions"]}|{n["eligible_positions"]}|{n["unique_CE_fraction_eligible"]:.2%}|{n["vector_seen_but_never_CE"]}|',f'|controlled_train|{s["updates"]}|{s["CE_draws"]}|{s["unique_CE_positions"]}|{s["eligible_positions"]}|{s["unique_CE_fraction_eligible"]:.2%}|{s["vector_seen_but_never_CE"]}|','',f'全部自然train有454144句；完整四块组只覆盖294976个位置。CE覆盖全自然集合仅 {n["unique_CE_fraction_all_natural"]:.2%}。约94.5%的已见自然向量位置从未得到CE。四叶子抽样次数接近均匀，没有发现明显叶子抽样偏置；但受控数据只512条，按位置计算的CE抽样强度是自然集合的 {actual:.1f} 倍（名义配比对应 {nominal:.1f} 倍）。这部分过采样是数据混合策略的结果，不是随机数错误。','',f'另一个实测混杂：A2-V与A2-T基础批次只有 {base_comparison["A2-V/A2-T"]["same_base_batches"]}/2000 相同，从第2步起分歧；文本抽样消耗了同一个全局NumPy RNG。A2-T/A3-T则2000/2000批次相同。因此旧V/T比较不能视作严格同批次消融。逐更新证据在audit目录及historical_sampler_comparison.json。','', '## 3. A2能否在固定训练小集恢复关键事实？','', f'仅使用两个自然train完整根（group 104/157，对话175/257）和controlled_train根0，共192句。PCA、128/128/256/512布局、4层宽256的一步A2均固定；每个更新192句全部进入CE（实际不同字符串数为{fixed_literal}），8句仅作Decoder microbatch。CE对恢复向量的梯度分批累计后统一回传A2，CPU测试与直接反传一致，恢复向量未detach，Decoder前向没有no_grad。','', '|版本|加权CE|数字命中/分母|数字F1|新增数字|受控关系正确/64|受控实体命中/分母|单位命中/分母|否定标记保留数/分母|','|---|---:|---|---:|---:|---|---|---|---|']
    for label,m in [('完整SONAR',f),('PCA补零',z),('A2最终',final)]:
        report.append(f'|{label}|{m["weighted_CE"]:.4f}|{m["numbers"]["hit"]}/{m["numbers"]["reference"]}|{m["numbers"]["f1"]:.4f}|{m["numbers"]["extra"]}|{m["controlled_relations"]["correct"]}/64|{m["controlled_gold_names"]["hit"]}/{m["controlled_gold_names"]["reference"]}|{m["units"]["hit"]}/{m["units"]["reference"]}|{m["negation"].get("positive_preserved",0)}/{m["negation"].get("reference_positive",0)}|')
    report.extend(['',f'实测判断：{"最后检查点达到了预先规定的接近完整SONAR条件" if fit else "预算内尚未达到预先规定的完整SONAR条件"}。自由生成和全部配对预测保留，不以CE下降代替事实恢复。每个训练更新真实前缀最大误差均为0。额外的ORACLE仅用于检查前缀/量化约束：注入真实缺失坐标后，其自由生成与完整SONAR相同；它不是可部署方法，未作为恢复器输入。','',f'训练后仅文本梯度非零有限、直接/微批反传相对差异 {trained_gradient["relative_gradient_difference"]:.3g}；匹配记忆CE {trained_gradient["matched_fixed_set_CE"]:.4f}，交换三个根后CE {trained_gradient["root_permuted_fixed_set_CE"]:.4f}，该交换诊断只检查输入依赖性。完整SONAR本身关系规则仅 {f["controlled_relations"]["correct"]}/64；规则可能拒绝同义改写。自然对话没有人工关系金标，数字、单位、名字和否定只做冻结规则检查（数字规则也包含英文0—12词形），75个参考数字不等于75条人工完整事实金标；remaining_error_review.jsonl保留严格实体大小写及关系规则拒绝案例，原文/生成对照保留以供审阅。没有把固定训练集当成泛化集。','', '## 4. 下一步优先改什么？',''])
    if fit:
        report.extend(['实测：当前A2实现、梯度链路和容量能够拟合这三个训练根；监督密度提高后的这一结果支持先修训练对照和监督覆盖。它不能单独证明是覆盖率造成了上一轮失败，因为本轮还改变了数据多样性、重复次数，并修复了跨度规则。','', '待验证推测：上一轮自然文本CE稀疏、受控模板过采样及V/T批次不一致可能是重要瓶颈。需要下一轮A2-V、A2-普通CE、A2-关键CE的严格对照来分解作用。next_round中已生成配置、相同初始化哈希、相同500更新基础批次、独立文本RNG和两种CE相同文本顺序；本轮未启动这些训练。'])
    else:
        report.extend(['实测：权重和文本梯度链路已验收，固定集自由生成仍未满足全部预定指标；不能将预算内未收敛判为表示或方法无效。优先检查comparison.csv中的具体事实类型、向量/文本梯度竞争、自由生成误差传播以及目标权重，而不是扩大模型/恢复步数。','', '待验证推测：如向量目标继续牵制文本目标，损失平衡可能是原因；也可能仍需更多合适训练，但本轮不追加预算。没有生成“已可进入泛化”的结论。'])
    report.extend(['', '表示方面的边界：即使固定小集能记住，网络也可能把这些训练记忆写进共享参数。这不证明在未见随机编号、新实体上，当前32KiB表示仍含有足够信息；压缩表示是否为泛化上限仍待验证。若固定集也不理想，同样不能仅凭这次预算证明PCA表示不可能恢复。','', '## 审阅材料','', '- comparison.csv：所有检查点自由生成事实、CE、前缀一致性。','- paired_predictions.jsonl：192句原文、完整SONAR、补零、最终A2逐句对照。','- token_weight_examples.md/CSV、tokens阶段JSONL：实际字符跨度、token ID/切分、实际权重和分类型梯度。','- audit阶段：每次更新根/句/CE量、唯一覆盖、重复、来源比例、21例分类。','- review_inputs：固定小集数值输入、序列化根和小型PCA统计量；不属于压缩根附加元数据。','- source_snapshot：诊断前原始代码版本；preservation_verification.json验证旧代码、历史checkpoint、输入未变。','- 本地训练checkpoint保留在overfit目录；审阅包不包含任何神经网络权重或模型缓存。','',f'本轮实际配置：`{train/"config.json"}`。精确复现命令与环境依赖见模块README。', '', f'![训练与自由生成曲线]({figures/"overfit_progress.png"})'])
    text='\n'.join(report)+'\n';(ctx.out/'report.md').write_text(text);(ctx.run/'report.md').write_text(text)
    write(ctx.out/'diagnostic_decision.json',dict(status='DIAGNOSTIC_COMPLETE',small_set_approaches_ceiling=fit,corrected_attempt_updates=result['actual_updates'],total_optimizer_updates_including_interruption=all_updates,training_gpu_seconds_conservative=all_seconds,engineering_checks_passed=True,scope='training-only A2 diagnostic, no generalized performance claim',next_round_started=False,next_plan=next_plan,limitations=['natural names are heuristic candidates','natural relation gold absent','fixed-set memorization can reside in shared parameters','no causal attribution to coverage alone']))
    # Bundle only requested review evidence, explicitly excluding neural weights/caches.
    review=ctx.run/'review_package';review.mkdir();run_dst=review/'run';run_dst.mkdir()
    allowed={'.py','.json','.jsonl','.md','.txt','.csv','.log','.png','.npy','.npz','.fp16'}
    for path in ctx.run.rglob('*'):
        if not path.is_file() or path.is_relative_to(review) or any(x in ('cache','tmp','__pycache__') for x in path.relative_to(ctx.run).parts):continue
        if path.suffix not in allowed:continue
        dest=run_dst/path.relative_to(ctx.run);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    code=review/'code/improvements/a2_diagnostics_20261130';shutil.copytree(ctx.root/'improvements/a2_diagnostics_20261130',code,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pt','*.pth','*.bin','*.safetensors'))
    (review/'README.md').write_text('A2诊断审阅包。先读 run/report.md，再查逐句配对预测和token权重。code/含独立诊断实现和legacy原代码副本。run/source_snapshot含诊断前原项目代码；review_inputs为固定训练输入和小型PCA统计量。包中无SONAR/A2神经网络权重、优化器checkpoint或模型缓存；复现需要原项目数据与既有dmem/SONAR环境。next_round如存在，仅为准备好的配置，没有执行。\n')
    manifest={str(p.relative_to(review)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in review.rglob('*') if p.is_file()}
    assert not any(Path(k).suffix in ('.pt','.pth','.bin','.safetensors') for k in manifest)
    write(review/'MANIFEST.json',manifest)
    archive=ctx.run/'a2_diagnostic_review.tar.gz'
    with tarfile.open(archive,'x:gz') as tar:tar.add(review,arcname='a2_diagnostic_review')
    with tarfile.open(archive,'r:gz') as tar:
        bad=[m.name for m in tar.getmembers() if Path(m.name).suffix in ('.pt','.pth','.bin','.safetensors')];assert not bad
    write(ctx.out/'bundle.json',dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(manifest),neural_network_weights_included=False))
    return dict(report=str(ctx.run/'report.md'),archive=str(archive),small_set_approaches_ceiling=fit,total_updates=all_updates,total_training_gpu_seconds_conservative=all_seconds,weights_in_bundle=False)
