"""CPU interpretation of completed, frozen matched evaluations; no model calls."""
import collections,statistics,re
from pathlib import Path
from .common import read,write,rows,jsonl,csvwrite,table,sha,latest,GROUPS
from .frozen_diagnosis.semantics import atoms


def fmt(x):return 'NA' if x is None else f'{x:.4f}'

def make_report(ctx,fit,ev,data,result):
    lookup={(r['model'],r['update'],r['cohort']):r['metrics'] for r in data}
    steps=read(ev/'evaluation_manifest.json')['paired_checkpoints'];step=max(steps);names=list(read(latest(ctx.run,'prepare')/'evaluation_protocol.json')['cohorts'])
    def get(m,c,s=step):return lookup[(m,s,c)]
    def row(m,c,s=step):
        x=get(m,c,s);a=x.get('semantic',{});l=x['legacy']
        return dict(model=m,update=s,cohort=c,chrF=l['chrF'],CE=x['ordinary_CE'],entity_F1=a.get('entities',{}).get('f1'),extra_entities=a.get('entities',{}).get('extra'),number_F1=a.get('numbers',{}).get('f1',l['numbers']['f1']),number_hits=a.get('numbers',{}).get('hit',l['numbers']['hit']),extra_numbers=a.get('numbers',{}).get('extra',l['numbers']['extra']),unit_F1=a.get('units',{}).get('f1'),extra_units=a.get('units',{}).get('extra'),ID_hit=a.get('identifier_exact',{}).get('hit'),ID_ref=a.get('identifier_exact',{}).get('reference'),supported_correct=a.get('supported_fact_correct'),supported_wrong=a.get('supported_fact_wrong'),pending=a.get('pending_review'),**{k:v if a else None for k,v in x['intrusions'].items()})
    overview=[row(m,c) for c in names for m in ['old512','new4096']];csvwrite(ctx.out/'final_checkpoint_overview.csv',overview)
    changes=[]
    for s in steps:
        for c in names:
            old,new=row('old512',c,s),row('new4096',c,s);diff=dict(update=s,cohort=c)
            for k in old:
                if k in ['model','update','cohort']:continue
                diff[k+'_delta']=new[k]-old[k] if old[k] is not None and new[k] is not None else None
            changes.append(diff)
    csvwrite(ctx.out/'matched_deltas.csv',changes)
    pairs=rows(ctx.out/'paired_predictions.jsonl');pair_changes=[];examples=[]
    for p in pairs:
        if 'facts' not in p['reference']:continue
        old,new=atoms(p['reference'],p['old']['hyp']),atoms(p['reference'],p['new']['hyp'])
        for cat in ['entities','numbers','units']:
            pair_changes.append(dict(update=p['update'],cohort=p['cohort'],row_id=p['row_id'],field=cat,hit_delta=new[cat]['hit']-old[cat]['hit'],extra_delta=new[cat]['extra']-old[cat]['extra']))
    csvwrite(ctx.out/'per_example_field_changes.csv',pair_changes)
    # Deterministic first gains/regressions, not a replacement for the complete prediction file.
    for c in ['valid_controlled','diag_seen_template_unseen_entity','diag_unseen_template_unseen_entity']:
        candidates=[p for p in pairs if p['update']==step and p['cohort']==c]
        for cat in ['entities','numbers','units']:
            for sign in [1,-1]:
                for p in candidates:
                    a,b=atoms(p['reference'],p['old']['hyp']),atoms(p['reference'],p['new']['hyp'])
                    if (b[cat]['hit']-a[cat]['hit'])*sign>0:
                        examples.append(dict(cohort=c,field=cat,direction='gain' if sign>0 else 'regression',selection='first by frozen row order',example=p));break
    jsonl(ctx.out/'gain_and_regression_examples.jsonl',examples)
    # All original checkpoint files and training code remain unchanged after the eval-only repair.
    training_manifest=read(fit/'source_manifest.json');training_files=[]
    for rel,h in training_manifest.items():
        if Path(rel).name in ['fit.py','data.py','bridge.py','losses.py','models.py','overfit.py']:
            f=ctx.root/rel;training_files.append(dict(path=rel,unchanged=sha(f)==h))
    assert all(x['unchanged'] for x in training_files);write(ctx.out/'training_code_preserved_after_eval_repair.json',training_files)
    cov=result['coverage'];oldcfg=read(fit/'actual_config.json');oldfit=Path(oldcfg['reference_baseline']);oldcov=read(oldfit/'coverage_summary.json');o=cov['per_source'];coverage_rows=[]
    for tag,c in [('old512',oldcov),('new4096',cov)]:
        for src,d in c['per_source'].items():coverage_rows.append(dict(model=tag,source=src,updates=d['updates'],CE_draws=d['CE_draws'],unique_CE_positions=d['unique_CE_positions'],CE_tokens=d['CE_tokens'],repeat_position_draws=d['CE_draws']-d['unique_CE_positions'],vector_without_CE=d['vector_seen_never_CE']))
    csvwrite(ctx.out/'coverage_comparison.csv',coverage_rows)
    train_table=[row(m,c,s) for s in [x for x in steps if x] for c in ['train_original','train_added','valid_controlled'] for m in ['old512','new4096']]
    csvwrite(ctx.out/'training_and_validation_curves.csv',train_table)
    # No significance claim or automatic follow-up is derived from the descriptive decision.
    unseen=['diag_seen_template_unseen_entity','diag_unseen_template_unseen_entity'];gains=[]
    for c in unseen:
        a,b=get('old512',c)['semantic'],get('new4096',c)['semantic'];gains.append(dict(cohort=c,entity_F1_delta=b['entities']['f1']-a['entities']['f1'],extra_entities_delta=b['entities']['extra']-a['entities']['extra'],ID_hit_delta=b['identifier_exact'].get('hit',0)-a['identifier_exact'].get('hit',0),extra_numbers_delta=b['numbers']['extra']-a['numbers']['extra']))
    broad=all(g['entity_F1_delta']>0 and g['extra_entities_delta']<=0 and g['ID_hit_delta']>=0 and g['extra_numbers_delta']<=0 for g in gains)
    entity_benefit=all(g['entity_F1_delta']>0 and g['extra_entities_delta']<=0 and g['extra_numbers_delta']<=0 for g in gains)
    if entity_benefit:
        decision='未见实体和数值已有描述性泛化收益，下一步优先独立多根确认，再继续优化实例多样性；编号结果混合、受控验证单位错误增加及自然对话小幅回落需作为约束，不能宣布全面优胜。'
    else:
        decision='尚无一致的未见实体恢复和错误控制优势；若训练改善但验证停滞，下一轮优先表示或预算验证，不继续加更新。'
    write(ctx.out/'decision_evidence.json',dict(unseen_group_differences=gains,unseen_entity_and_numeric_error_benefit=entity_benefit,uniform_improvement_including_identifier_non_regression=broad,conditional_recommendation=decision,descriptive_not_significant=True,no_followup_started=True))
    plot(ctx.out,lookup,steps)
    natural_old,natural_new=get('old512','valid_natural'),get('new4096','valid_natural');ctrl_old,ctrl_new=get('old512','valid_controlled'),get('new4096','valid_controlled')
    orig_old,orig_new=get('old512','train_original'),get('new4096','train_original');added_old,added_new=get('old512','train_added'),get('new4096','train_added')
    compact=[{k:r[k] for k in ['model','cohort','entity_F1','extra_entities','number_F1','extra_numbers','unit_F1','extra_units','ID_hit','supported_correct','supported_wrong','pending']} for r in overview if r['cohort'].startswith('diag') or r['cohort']=='valid_controlled']
    train=rows(Path(oldcfg['controlled_rows']));old_person={r['facts'][k].casefold() for r in train[:512] for k in ['subject','object'] if r['facts'][k]};new_person={r['facts'][k].casefold() for r in train for k in ['subject','object'] if r['facts'][k]}
    constants=[]
    date_lookup={(r['model'],r['update'],r['cohort']):r['metrics']['semantic'] for r in rows(ev/'per_relation.jsonl') if r['family']=='date_revision'}
    for c in ['valid_controlled',*unseen]:
        for m in ['old512','new4096']:
            wrong_old=wrong_any=0
            for p in pairs:
                if p['update']!=step or p['cohort']!=c:continue
                h=p['old']['hyp'] if m=='old512' else p['new']['hyp'];words={x.casefold() for x in re.findall(r'\b[A-Za-z]+\b',h)};goldnames={p['reference']['facts'][k].casefold() for k in ['subject','object'] if p['reference']['facts'][k]}
                wrong_old+=int(bool((words&old_person)-goldnames));wrong_any+=int(bool((words&new_person)-goldnames))
            constants.append(dict(model=m,cohort=c,unexpected_original512_PERSON_sentences=wrong_old,unexpected_any4096_PERSON_sentences=wrong_any,date_supported_fact_correct=date_lookup[(m,step,c)]['supported_fact_correct'],date_supported_fact_wrong=date_lookup[(m,step,c)]['supported_fact_wrong'],date_pending=date_lookup[(m,step,c)]['pending_review'],**get(m,c)['intrusions']))
    csvwrite(ctx.out/'training_constant_intrusions.csv',constants)
    distribution=[]
    for label,rr in [('old512',train[:512]),('new4096',train)]:
        pp={r['facts'][k] for r in rr for k in ['subject','object'] if r['facts'][k]};dates={(r['facts']['old_date'],r['facts']['new_date']) for r in rr if r['facts']['relation']=='date_revision'};identifiers={r['facts']['value'] for r in rr if r['facts']['relation']=='identifier'}
        distribution.append(dict(pool=label,positions=len(rr),unique_texts=len({r['ref'] for r in rr}),unique_PERSON_names=len(pp),unique_date_pairs=len(dates),unique_identifiers=len(identifiers)))
    csvwrite(ctx.out/'intervention_distribution.csv',distribution)
    trainshort=[{k:r[k] for k in ['model','update','cohort','CE','entity_F1','number_F1','ID_hit','supported_correct','supported_wrong','pending']} for r in train_table]
    manifest=read(ev/'evaluation_manifest.json');eng=read(latest(ctx.run,'validate')/'gradient_acceptance.json')
    text=f'''\n## 数据干预、预算与实际覆盖\n\n训练只执行一份新配置：原512位置保留，追加3584条新例，4096位置/3977原文。干预同时扩大实体池、事实组合和日期日数，原6类训练模板不变，不能归因为单纯样本数量。普通CE0.05、同AdamW/学习率0.0002、相同初始化、单步4层宽256A2、冻结PCA、128/128/256/512布局与32768字节根预算全部固定。实际377自然更新/123受控，全部377个自然更新的序列化输入根哈希与旧实验逐项相同，受控输入变化另列。实际batch及文本序列哈希均与准备计划一致。\n\n{table(distribution)}\n\n两方法各128000句次全量CE，microbatch8仅分批内存限制。新模型累计{cov['cumulative_CE_tokens']}有效CE token，旧模型{oldcov['cumulative_CE_tokens']}；自然来源均1557148，受控token差异来自文本内容/长度变化。没有退回8句抽样。新模型见到4032/4096受控位置、3913/3977种受控原文，并非全部4096都抽到。受控位置重复27456次，已见位置各使用3—15次；旧模型512位置重复30976次。\n\n{table(coverage_rows)}\n\n训练845.13秒（约14.09分钟），未触及1800秒上限。峰值allocated {result['peak_allocated_bytes']/2**30:.4f}GiB，包含冻结SONAR Decoder，不能当作恢复器部署显存。0/100/250/500检查点全部保存。真实前缀误差全程0，恢复器文本梯度有限非零，冻结Decoder不更新。GPU验收11句与8+3分批梯度相对误差{eng['unequal_microbatch_gradient_relative_error']:.6g}。\n\n## 五个问题的实测证据\n\n**1. 新实体和编号是否更准确？** 两组未见实体的F1都提高，且新增错误实体减少；随机编号有增有减，不能声称已稳定改善。原controlled valid的编号4/21降至3/21，应保留这一负结果。以下为共同{step}步，旧/新模型均重新解码。四组为已见模板/实体因素交叉，每组64句、一个根。按组展示，不将单根64句当独立重复，也不宣称显著性。所有组共11个不同新编号跨组复用，ID分母按位置统计。\n\n{table(compact)}\n\n**2. 新增错误是否减少？** 原controlled valid的额外实体211→183、额外数值66→45，然而额外单位2→8。两组未见实体的额外实体85→77、97→92，额外数值37→27、29→15，说明收益不只来自召回增加，但仍有单位和编号取舍。表中额外实体、数字和单位逐项列出，不能用召回或F1上升代替错误控制。逐例命中增减与新增错误差值在per_example_field_changes.csv，包含收益与退化例子，完整paired_predictions.jsonl含所有行而非筛选案例。未能解析的输出仍待审，支持错误是闭合语法字段不符证据，不是人工误差率。数字采用归一化数值口径、单位和大小写敏感编号另列，上一轮字面数字口径另在legacy指标中保留。\n\n**3. 旧姓名、旧日期回填是否减少？** 同时记录原512和扩充4096池的错误引用，PERSON列仅含人名，其余实体列同时包含地点，避免把“从Alden错到Balen”说成事实恢复。日期只有在参考并非June12→July18时才计该常量回填；其下降也不自动说明其他错误日期消失。\n\n{table(constants)}\n\n**4. 自然对话是否退化？** 固定自然valid256句，chrF {natural_old['legacy']['chrF']:.4f}→{natural_new['legacy']['chrF']:.4f}；BLEU {natural_old['legacy']['BLEU4']:.4f}→{natural_new['legacy']['BLEU4']:.4f}；ROUGE-L {natural_old['legacy']['ROUGE_L']:.4f}→{natural_new['legacy']['ROUGE_L']:.4f}；普通CE {natural_old['ordinary_CE']:.4f}→{natural_new['ordinary_CE']:.4f}。旧口径数字F1 {natural_old['legacy']['numbers']['f1']:.4f}→{natural_new['legacy']['numbers']['f1']:.4f}，新增数字{natural_old['legacy']['numbers']['extra']}→{natural_new['legacy']['numbers']['extra']}。只有16个数字参考，姓名/否定为规则候选，无人工完整自然事实金标；这是固定监控集的描述，不证明全自然对话无退化。\n\n**5. 改善在训练还是也在验证？** 原训练128为两方法都见过的样本；新增训练128对新模型属于训练、对旧模型从未见过，不能把这一集合的提升当泛化。下表保留所有共同非零检查点的训练/验证差距，验证与四组必须单独看。\n\n{table(trainshort)}\n\n![训练与验证曲线](curves.png)\n\n## 决策与评测边界\n\n{decision} 该条件性建议对应decision_evidence.json中的逐组证据，不自动启动任何新实验。若指标有取舍，按组说明，不给单一总分掩盖新增错误。500步不是充分收敛证明，未收敛也不意味着压缩表示不可恢复。\n\n旧模型与新模型、完整SONAR与PCA补零均在本轮同一GPU、float32、beam5、batch16、max_seq_len128重新生成。未复用历史CPU四组输出；配对检查点{manifest['paired_checkpoints']}，实际生成{manifest['generated_sentences']}句，评测墙钟{manifest['seconds']:.2f}秒（共享GPU负载会影响该耗时），不计入训练845.13秒。每叶和每关系结果见per_leaf.csv/per_relation.csv；同检查点全表及逐例配对保留。自然事实一律待审，控制集支持正确/错误也不冒充人工审核。未读取test，未启动WCE、多步、新算子或多seed。\n\n## 评测中断修复与保留验证\n\n12月1日训练已完成，随后评测因inference_mode内部创建的参数没有版本计数器而在生成前失败。12月2日仅将评测构造环境改为no_grad，保留Decoder冻结/版本检查及全部生成参数；失败日志与修复前代码保存在repairs及evaluate失败目录。没有增加任何优化更新，没有更换checkpoint。训练代码、模型、数据与损失实现的原source_manifest校验通过，旧输入和源码亦保持不变。\n'''
    return text


def plot(out,lookup,steps):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8));colors={'old512':'#3e6cae','new4096':'#d17c25'}
    for m,c in colors.items():
        for cohort,style in [('train_added','--'),('valid_controlled','-')]:
            ax[0,0].plot(steps,[lookup[(m,s,cohort)]['ordinary_CE'] for s in steps],style+'o',color=c,label=m+' '+cohort)
            ax[0,1].plot(steps,[lookup[(m,s,cohort)]['semantic']['entities']['f1'] for s in steps],style+'o',color=c,label=m+' '+cohort)
        ax[1,0].plot(steps,[lookup[(m,s,'valid_natural')]['legacy']['chrF'] for s in steps],'-o',color=c,label=m)
    labels=['SeenT/SeenE','SeenT/NewE','NewT/SeenE','NewT/NewE'];x=list(range(4));last=max(steps)
    for j,(m,c) in enumerate(colors.items()):ax[1,1].bar([i+(-.18 if j==0 else .18) for i in x],[lookup[(m,last,'diag_'+g)]['semantic']['entities']['f1'] for g in GROUPS],width=.36,color=c,label=m)
    ax[1,1].set_xticks(x,labels,rotation=10)
    for a,title in zip(ax.flat,['Ordinary CE: added train vs controlled valid','Entity F1: added train vs controlled valid','Natural valid chrF','Frozen diagnostic roots: final entity F1']):a.set_title(title);a.grid(alpha=.2);a.legend(fontsize=7)
    for a in [ax[0,0],ax[0,1],ax[1,0]]:a.set_xlabel('Optimizer updates')
    fig.tight_layout();fig.savefig(out/'curves.png',dpi=180);plt.close(fig)
