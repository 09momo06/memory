import collections,re,shutil,html,time
import numpy as np
from .common import *
from .semantics import aggregate,assess,atoms,norm_date,DATE
from .next_config import prepare_candidate

LABELS={'SONAR_full':'完整 SONAR','PCA_chain_zero':'PCA 原布局补零','A2_CE250':'A2-CE 250','A2_CE500':'A2-CE 500','PCA128':'PCA128','PCA256':'PCA256','PCA512':'PCA512','PCA1024':'PCA1024'}
ZH={'seen_template_seen_entity':'已见模板＋已见实体','seen_template_unseen_entity':'已见模板＋未见实体','unseen_template_seen_entity':'未见模板＋已见实体','unseen_template_unseen_entity':'未见模板＋未见实体'}
STATUS={'SUPPORTED_EQUIVALENT_BY_CLOSED_GRAMMAR':'闭合语法支持事实等价（非人工审核）','FACT_MISMATCH_BY_CLOSED_GRAMMAR':'闭合语法确认字段不符（非人工审核）','PENDING_REVIEW':'待审：无法完整解析'}

def flat(g,v,x):
    z=dict(group=g,variant=v,n=x['n'])
    for k in ['entities','numbers','units']:
        for f in ['hit','reference','predicted','extra','precision','recall','f1']:z[k+'_'+f]=x[k].get(f)
    for k in ['supported_fact_correct','supported_fact_wrong','pending_review','fact_correct_lower_bound','fact_correct_upper_bound','old_rule_correct','rule_false_negative_supported','rule_false_positive_supported','role_reversals_supported']:z[k]=x[k]
    z.update(identifier_hit=x['identifier_exact'].get('hit',0),identifier_reference=x['identifier_exact'].get('reference',0))
    return z

def review_docs(ctx,prep):
    initial=rows(prep/'review_30.jsonl');out=[];small=[];md=['# 30条旧valid错误候选：供人工审阅','', '抽样规则在新推理前已固定；每类6条，不重复。来源仅为既有controlled valid128句。分类是抽样入口，不代表错误已证实；未确认的关系反转不得计成反转。所有案例均待人工复核。闭合语法仅提供可追溯的机器证据，未解析的改写保留待审。','']
    for case in initial:
        r=case['ref_row'];i=case['review_id'];current={}
        md += [f'## {i} · {case["sampling_category"]}', '',f'原文：{r["ref"]}', '',f'金标事实：`{json.dumps(r["facts"],ensure_ascii=False)}`','']
        lines=[]
        for v,p in case['outputs'].items():
            h=p['hyp'];sem=assess(r,h);a=atoms(r,h);current[v]=dict(hyp=h,semantic=sem,atoms=a,human_review_status='PENDING_HUMAN_REVIEW')
            evidence=STATUS[sem['status']]+('; 不符字段='+','.join(sem['mismatches']) if sem['mismatches'] else '')+('; 旧关系规则误拒等价改写' if sem['rule_disagreement']=='RULE_FALSE_NEGATIVE_IN_CLOSED_GRAMMAR' else '')
            field_evidence='；数值命中'+str(a['numbers']['hit'])+'/'+str(a['numbers']['reference'])+'、新增'+str(a['numbers']['extra'])+'；单位命中'+str(a['units']['hit'])+'/'+str(a['units']['reference'])+'、新增'+str(a['units']['extra'])+'；实体命中'+str(a['entities']['hit'])+'/'+str(a['entities']['reference'])
            lines.append(dict(版本=LABELS[v],输出=h,机器辅助证据=evidence+field_evidence,人工结论='待人工复核'))
            small.append(dict(review_id=i,category=case['sampling_category'],variant=v,reference=r['ref'],hypothesis=h,status=sem['status'],mismatches=','.join(sem['mismatches']),old_rule_accept=sem['old_rule_accept'],rule_disagreement=sem['rule_disagreement'],role_reversal_confirmed=sem['role_reversal_confirmed'],human_review='PENDING_HUMAN_REVIEW'))
        md += [table(lines),''];out.append(dict(review_id=i,category=case['sampling_category'],ref_row=r,outputs=current,human_review_status='PENDING_HUMAN_REVIEW',sampling_source=str(prep/'review_30.jsonl')))
    jsonl(ctx.out/'error_review_30.jsonl',out);csvwrite(ctx.out/'error_review_30.csv',small);(ctx.out/'error_review_30.md').write_text('\n'.join(md))
    htmlrows=[]
    for c in out:
        values=[c['review_id'],c['category'],c['ref_row']['ref']]+[c['outputs'][v]['hyp']+'\n\n'+STATUS[c['outputs'][v]['semantic']['status']]+' '+','.join(c['outputs'][v]['semantic']['mismatches']) for v in ['SONAR_full','PCA_chain_zero','A2_CE250','A2_CE500']]+['待人工复核']
        htmlrows.append('<tr>'+''.join('<td>'+html.escape(str(x)).replace('\n','<br>')+'</td>' for x in values)+'</tr>')
    headers=['编号','抽样类别','原文','完整SONAR','PCA补零','CE250','CE500','人工复核']
    page='<!doctype html><meta charset="utf-8"><title>A2错误审阅30例</title><style>body{font:15px system-ui;margin:24px;color:#202632}table{border-collapse:collapse;width:100%;min-width:1600px}th,td{border:1px solid #ccd2dc;padding:12px;vertical-align:top;min-width:160px}th{background:#eef2f8;position:sticky;top:0}td:nth-child(n+3){min-width:240px}.scroll{overflow:auto}</style><h1>A2错误审阅30例</h1><p>固定规则抽样；闭合语法提供机器辅助证据，所有案例均未经人工审核。方向风险候选不等于已确认反转。完整输出保留，无裁剪。</p><div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(htmlrows)+'</tbody></table></div>'
    (ctx.out/'error_review_30.html').write_text(page)
    return out

def execute(ctx):
    prep=latest(ctx.run,'prepare');enc=latest(ctx.run,'encode');rec=latest(ctx.run,'recover');dec=latest(ctx.run,'decode');rs=rows(prep/'diagnostic_rows.jsonl');cfg=read(dec/'decoding_config.json');policy=read(ctx.run/'metric_policy_frozen.json')
    assert policy['sha256']==sha(Path(__file__).with_name('semantics.py'))
    assert cfg['rows_sha256']==sha(prep/'diagnostic_rows.jsonl') and all(cfg['inputs'][v]==sha(rec/f'{v}.npy') for v in VARIANTS)
    sets={g:dict(entities={x.casefold() for r in rs if r['group']==g for x in r['entities']},codes={r['facts']['value'] for r in rs if r['group']==g and r['facts']['relation']=='identifier'},templates={r['template_id'] for r in rs if r['group']==g}) for g in GROUPS}
    shared={f'{g} / {h}':{k:len(sets[g][k]&sets[h][k]) for k in ['entities','codes','templates']} for i,g in enumerate(GROUPS) for h in GROUPS[i+1:]}
    write(ctx.out/'additional_pairwise_intersections.json',dict(intersections=shared,identifier_unique_total=len(set.union(*(sets[g]['codes'] for g in GROUPS))),note='The same11 unseen IDs are deliberately reused across groups with different entities/fact tuples to match difficulty.44 is an occurrence denominator, not44 independent ID values.'))
    hyps={v:rows(dec/f'{v}_predictions.jsonl') for v in VARIANTS};assert all(len(a)==256 for a in hyps.values())
    metrics={};metric_rows=[];per=[];leafrows=[];baseline_legacy={}
    from .frozen_previous.metrics import extended
    for v in VARIANTS:
        assert all(p['row_id']==r['row_id'] and p['ref']==r['ref'] for p,r in zip(hyps[v],rs))
        h=[p['hyp'] for p in hyps[v]];total,details=aggregate(rs,h);metrics[v]={'all':total};metric_rows.append(flat('all',v,total));per += [dict(p,variant=v,group=rs[i]['group']) for i,p in enumerate(details)]
        legacy,_=extended(rs,h);baseline_legacy[v]=legacy
        for g in GROUPS:
            ids=[i for i,r in enumerate(rs) if r['group']==g];s,_=aggregate([rs[i] for i in ids],[h[i] for i in ids]);metrics[v][g]=s;metric_rows.append(flat(g,v,s))
        for leaf in range(1,5):
            ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];s,_=aggregate([rs[i] for i in ids],[h[i] for i in ids]);leafrows.append(dict(leaf=leaf,**flat('all_groups_by_leaf',v,s)))
    write(ctx.out/'metrics.json',metrics);write(ctx.out/'legacy_metrics_same_new_outputs.json',baseline_legacy);csvwrite(ctx.out/'metrics.csv',metric_rows);csvwrite(ctx.out/'by_leaf.csv',leafrows);jsonl(ctx.out/'per_prediction_evidence.jsonl',per)
    pairs=[]
    for i,r in enumerate(rs):pairs.append(dict(r,outputs={v:hyps[v][i]['hyp'] for v in VARIANTS},human_review_status='PENDING_HUMAN_REVIEW'))
    jsonl(ctx.out/'paired_diagnostic_predictions.jsonl',pairs)
    review=review_docs(ctx,prep)
    # Compare old rules to the new closed grammar on ALL128, not only the selected biased30.
    prev=prior(ctx);fit=latest(prev,'A2-CE');pre=latest(prev,'preflight');oldrefs=rows(fit/'step_0500/valid_controlled_reference_rows.jsonl');oldstats={};oldrows=[];oldper=[];date_intrusions={}
    for v,path in [('SONAR_full',pre/'ceiling/valid_controlled_predictions.jsonl'),('PCA_chain_zero',pre/'zero/valid_controlled_predictions.jsonl'),('A2_CE250',fit/'step_0250/valid_controlled_predictions.jsonl'),('A2_CE500',fit/'step_0500/valid_controlled_predictions.jsonl')]:
        h=[p['hyp'] for p in rows(path)];s,p=aggregate(oldrefs,h);oldstats[v]=s;oldrows.append(flat('existing_valid128',v,s));oldper += [dict(x,variant=v) for x in p]
        d=[(r,t) for r,t in zip(oldrefs,h) if r['facts']['relation']=='date_revision'];intr=0
        for r,t in d:
            dates=[norm_date(m.group()) for m in re.finditer(DATE,t,re.I)]
            intr+=int('06-12' in dates and '07-18' in dates and norm_date(r['facts']['old_date'])!='06-12')
        date_intrusions[v]=dict(reference_dates=len(d),training_June12_July18_pair_in_wrong_valid_context=intr)
    write(ctx.out/'old_valid_metrics.json',oldstats);csvwrite(ctx.out/'old_valid_rule_audit.csv',oldrows);jsonl(ctx.out/'old_valid_evidence.jsonl',oldper);write(ctx.out/'old_valid_date_intrusions.json',date_intrusions)
    memory=rows(prep/'memory_reference_rows.jsonl');memory_h=read(prep/'memory_reference_outputs.json');memstats={v:aggregate(memory,h)[0] for v,h in memory_h.items()};write(ctx.out/'memory_reference_metrics.json',memstats);csvwrite(ctx.out/'memory_reference.csv',[flat('exact_train_root0_memory_reference',v,s) for v,s in memstats.items()]);jsonl(ctx.out/'paired_memory_reference.jsonl',[dict(r,outputs={v:h[i] for v,h in memory_h.items()}) for i,r in enumerate(memory)])
    protected={p:sha(Path(p))==h for p,h in read(prep/'protected_inputs.json').items()};assert all(protected.values());write(ctx.out/'preservation.json',protected)
    nextdir=ctx.out/'next_round';nextdir.mkdir();nextaudit=prepare_candidate(ctx,nextdir,rs)
    newentity=[]
    train_path=sorted((ctx.root/'runs/dmem_v3/20261127_151738_v3/metrics').glob('*/controlled_train.jsonl'))[-1];train=rows(train_path);trainentities={x.casefold() for r in train for x in r['entities']}
    for v in VARIANTS:
        for g in [GROUPS[1],GROUPS[3]]:
            matched=[]
            for r,h in zip(rs,hyps[v]):
                if r['group']!=g:continue
                found=sorted({m.group().casefold() for m in re.finditer(r'\b[A-Za-z]+\b',h['hyp'])}&trainentities)
                if found:matched.append(dict(row_id=r['row_id'],copied_training_entities=found,hyp=h['hyp']))
            newentity.append(dict(variant=v,group=g,sentences_with_literal_training_entity=len(matched),n=64,examples=matched))
    write(ctx.out/'training_entity_intrusions.json',newentity)
    group_table=[]
    for g in GROUPS:
        for v in ['SONAR_full','PCA_chain_zero','A2_CE250','A2_CE500']:
            s=metrics[v][g];group_table.append(dict(组=ZH[g],版本=LABELS[v],实体F1=s['entities']['f1'],数字F1=s['numbers']['f1'],新增数字=s['numbers']['extra'],单位F1=s['units']['f1'],编号=f"{s['identifier_exact'].get('hit',0)}/11",完整事实支持正确=s['supported_fact_correct'],支持错误=s['supported_fact_wrong'],待审=s['pending_review']))
    dim_table=[]
    for v,d in [('PCA128',128),('PCA256',256),('PCA512',512),('PCA1024',1024),('SONAR_full',1024)]:
        s=metrics[v]['all'];dim_table.append(dict(版本=v,每句保留维度=d,每64句根字节=d*128 if v!='SONAR_full' else '原始FP32参考',实体F1=s['entities']['f1'],数字F1=s['numbers']['f1'],新增实体=s['entities']['extra'],新增数字=s['numbers']['extra'],新增单位=s['units']['extra'],单位F1=s['units']['f1'],编号=f"{s['identifier_exact'].get('hit',0)}/44",完整事实支持正确=s['supported_fact_correct'],支持错误=s['supported_fact_wrong'],待审=s['pending_review']))
    csvwrite(ctx.out/'four_group_table.csv',group_table);csvwrite(ctx.out/'dimension_table.csv',dim_table)
    factors=[]
    for v in ['SONAR_full','A2_CE250','A2_CE500']:
        a,b,c,d=[metrics[v][g]['entities']['f1'] for g in GROUPS];factors.append(dict(版本=v,已见模板下实体变化差=a-b,未见模板下实体变化差=c-d,已见实体下模板变化差=a-c,未见实体下模板变化差=b-d))
    csvwrite(ctx.out/'descriptive_entity_factor_differences.csv',factors)
    plot(ctx.out,metrics)
    fn_table=[dict(版本=LABELS[v],旧关系规则通过=s['old_rule_correct'],闭合语法支持正确=s['supported_fact_correct'],支持错误=s['supported_fact_wrong'],待审=s['pending_review'],已证实旧规则误拒=s['rule_false_negative_supported'],已证实旧规则误收=s['rule_false_positive_supported']) for v,s in oldstats.items()]
    audit=read(prep/'distribution_and_intersections.json');token=read(enc/'token_lengths.json');dist=[dict(组=ZH[g],句数=64,六类关系数='/'.join(str(audit['groups'][g]['families'][f]) for f in ['payment','negated_visit','identifier','rice_transfer','date_revision','debt']),字符范围=f"{audit['groups'][g]['chars_min']}-{audit['groups'][g]['chars_max']}",平均encoder_token=token[g]['token_mean'],编号长度=7,训练原文交集=audit['groups'][g]['train_text_overlap'],训练事实交集=audit['groups'][g]['train_fact_overlap']) for g in GROUPS]
    oldc250=oldstats['A2_CE250'];oldc500=oldstats['A2_CE500'];c250=metrics['A2_CE250'];c500=metrics['A2_CE500']
    completion=read(dec/'completion.json');sampling=read(prep/'review_sampling_audit.json');wrong_selected={v:collections.Counter(c['outputs'][v]['semantic']['status'] for c in review) for v in ['A2_CE250','A2_CE500']}
    report=f'''# A2 泛化失败原因诊断（2026-12-01）

本轮完成推理与评测诊断，新增训练更新 **0**。使用现有普通CE250和500 checkpoint；不重训WCE、不扩大结构、不延长训练，也未运行8句抽样对照。三张GPU没有足够可用显存，本轮使用CPU float32，相同beam5、batch16、max_seq_len128；新四组的所有变体均采用这一设置。旧valid和记忆参考复用历史GPU预测，单独列出，不与新组混算。

**实测指向：实体/实例泛化不足比“单纯模板变化”更突出，同时信息预算也是明确候选瓶颈；评测确有误判，但不能解释全部失败。** 以下事实正确仅指闭合语法支持的完整槽位等价，未知输出保留待审，未冒充人工审核，也不声称已隔离唯一因果。

## 1. 30条可审阅错误候选

按固定种子9632和类别优先顺序，日期修改、方向风险、单位、人名、数字各6条；同一案例不重复，类别内按SHA256排序，方向类优先选可确认的反转。抽样规则和30个ID在新推理前固定，原版保存在prepare。抽样来源为旧controlled valid128，不是自然valid的代表抽样。

[并列表HTML]({ctx.out}/error_review_30.html) · [逐条Markdown]({ctx.out}/error_review_30.md) · [可编辑CSV]({ctx.out}/error_review_30.csv) · [结构化证据]({ctx.out}/error_review_30.jsonl)。每例均显示原文、完整SONAR、PCA补零、CE250和CE500；人工结论统一标待人工复核。规则候选不等于已证实错误，不能据类别名就计入真错误。

方向候选6条中，原先自动规则能够确认的“实体身份一致、角色对调”案例为{sampling['all_valid_controlled_reversal_support']}；没有把它们伪称成6个真实反转。比如借出/借入表述中姓名也被替换、句式不完整时，保留方向待审；测试中的人工构造反转仅用于验证评测代码，从未混入真实预测样本。

可明确区分的例子：R13 CE500的`95$`与原文`95 dollars`等价，`Faronz`与`FaronZ`仅大小写；R20 CE500的`Helvil`与`HelviL`也是大小写格式差异。另一方面R03把ElnorQ改成AldenQ，且把August11→September19改回June12→July18，是真实字段不符。R09从250步较完整的629美元事实退化为500步624美元且姓名/地点改变，不是同义改写。

新闭合语法规则在查看新诊断文本输出前冻结，使用旧valid例子校准；接受明确的币种符号、大小写姓名、单位连写、日期前后次序及主动/接收者同义结构。编号保持大小写敏感，不模糊匹配、不补丢失字符。保留v1初版规则和冻结哈希。未解析不等同错误或正确；case表给出解析字段和不符字段，无法确认的案例继续等待人工复核。

为避免用偏置的30例估算总体，另对旧valid全部128条做规则审计：

{table(fn_table)}

这是可证实误判的下界，无法确认的其他改写不计成误判。旧CE250和500分别有{oldc250['supported_fact_wrong']}、{oldc500['supported_fact_wrong']}条在闭合语法内出现明确字段不符，故规则局限并不能解释全部失败。旧valid日期21条中，CE250/500输出训练常量June12→July18、而参考为August11→September19的条数分别为{date_intrusions['A2_CE250']['training_June12_July18_pair_in_wrong_valid_context']}、{date_intrusions['A2_CE500']['training_June12_July18_pair_in_wrong_valid_context']}，提示训练事实常量回填，但不能据此单独归因为模板。

## 2. 四组独立新诊断集

种子9631，每组64条、每组一个完整根。六关系顺序为payment、negated_visit、identifier、rice_transfer、date_revision、debt，所有组根内槽位顺序一致，每叶16条。各组完整句子和完整事实元组两两不交，也不复制训练；数字/编号/日期取值袋按关系固定后独立分配给不同实体/组合，用于尽量匹配分布。原训练root0的64句单列记忆参考，没有混进新组。

已见姓名与地点来自原controlled train实际池；未见姓名通过固定同长基名映射生成（Maren/Nerin/Savin/Tovin加相同单字母后缀），地点Lorvena/Pendria。已见模板保持训练6个表述，未见模板使用历史valid的6个表面形式，但不沿用valid的实体与日期常量，从而减少过去模板、实体、日期同时变化的混杂。它们是已知构造的新诊断集，不是最终盲测。

{table(dist)}

数字数值袋逐组相同、范围规则21—899；所有编号均7字符，采用相同已见A前缀但新随机四位数与后缀，且与训练编号交集0，避免把历史A/B前缀变化混进实体因素。同11个新编号跨四组复用以匹配难度，因此44是位置计数，不是44个独立编号；实体/编号/模板的组间交集另存additional_pairwise_intersections.json，完整句子和事实仍两两不交。日期各组均June/July，日期取值袋相同，避免把月份变化混进模板因素。交集检查和实体频数、按叶关系分布、字符/token长度的完整明细在distribution_and_intersections.json及token_lengths.json。每组仅一个根，因此根内句子存在依赖，不能将64句当64个独立统计重复；这里只给描述性差异，不报告伪精确显著性。

固定4组×4主要版本结果：

{table(group_table)}

数字为纯数值归一化后的计数，单位另列，随机编号另计；与上一轮“数字加单位字面串”F1口径不同，不能直接比较绝对值。本轮各变体用同一口径，旧规则在新输出上的结果另外保存，便于审阅。实体忽略英文大小写，不做模糊名称匹配；完整语法可解析时按角色取实体，否则使用大写候选，新增实体仍有自动提取局限。

描述性实体F1变化差（正数表示切换到未见因素后下降）：

{table(factors)}

可见已见模板内的新实体已明显失分，且两组已见模板的新随机编号也未被可靠恢复。模板变化还会影响部分指标与可解析覆盖，但不足以概括为只要加模板就能解决。完整SONAR在新实体组也有损失，因此应结合其天花板看差距，不能把所有失分归给A2。完整事实槽位包含主体、客体、地点、数值/编号、单位、日期方向和否定，不含说话人前缀；说话人身份及格式另见legacy_metrics_same_new_outputs.json的speakers，不能把事实等价当作整句无错。未解析输出多，完整关系只报告支持正确/支持错误/待审；上下界是逻辑边界，不是人工准确率或统计置信区间。

记忆参考的64条确实是原训练root0，复用对应原上下文与预测；详见memory_reference.csv和paired_memory_reference.jsonl。它仅说明已训练实例表现，不作为泛化证据。

## 3. 保留维度诊断：同一256句、不同预算

统一使用冻结PCA和白化系数。每句分别保留前128、256、512、1024维，实际FP16序列化/读回，缺失系数补零后直接逆PCA和SONAR解码。完整SONAR原始FP32向量单列；1024维FP16 PCA与原始向量仍有微小量化差异。PCA FP32完整逆变换最大误差为{read(rec/'engineering.json')['PCA_roundtrip_FP32_max_error']:.3g}，1024维FP16与原始最大差{read(rec/'engineering.json')['raw_vs_PCA1024_FP16_max_error']:.3g}。

{table(dim_table)}

[维度和四组全部明细]({ctx.out}/metrics.csv) · [按叶位置结果]({ctx.out}/by_leaf.csv)。新增实体、数字、单位是逐句相对参考的额外候选总数，不是人工确认的完整语义错误数。完整关系仍区分支持正确、支持错误和待审。

![诊断曲线]({ctx.out}/diagnostic_curves.png)

实测从128→256→512→1024维，数字F1从0.0085→0.1588→0.6176→0.9904，实体F1从0→0.0439→0.4852→0.9409；编号从0/44→0/44→5/44→44/44。增加信息量的改善很明显。错误新增并非每一步单调下降，例如新增实体先从641升到908，再降到321和30，不能只展示最终改善。信息量/预算必须列为候选瓶颈，不能仅用继续训练解释。该比较改变字节预算和分配，不是同预算算法优劣。A2始终只接收训练过的128/128/256/512布局；没有把未训练mask的结果当成表示不可恢复证据。

## 4. 唯一优先的后续实验（仅准备，未训练）

建议优先做 **普通CE下的受控训练实例多样性单因素对照**，参照既有CE500，重新从相同初始化训练500更新；不把250或500 checkpoint接着训。依据是已见模板内的新实体/新随机编号也失败，增加模板本身不足以解释；与此同时，维度诊断已经把预算列为候选瓶颈，不能承诺数据扩充能恢复所有丢失的信息。

[唯一配置]({nextdir}/next_round_only_priority_config.json) · [候选4096位置数据]({nextdir}/controlled_train_candidate_4096.jsonl) · [交集检查]({nextdir}/candidate_distribution_and_intersections.json) · [固定来源/自然根计划]({nextdir}/shared_source_natural_fixed_plan.jsonl) · [受控输入变化]({nextdir}/controlled_input_changes.jsonl)。

候选保留原512位置不变，追加3584条不同的新事实/句子，合计4096位置、{nextaudit['candidate_unique_texts']}种原文；保留原6个训练表述、同一Narrator前缀、7字符A系编号、同数字范围和同长度姓名构造规则，扩大训练姓名/事实组合并变化日期日数。未见诊断实体和原valid实体不进入训练；新诊断原文/事实/编号显式排除，test不读取，也不用于选配置。这是“实例多样性”这一数据干预，不再同时改变表达模板池。

来源日程仍为377自然/123受控，全部自然根顺序与原500步严格一致，CE仍每次256句、microbatch8、全有效token归一化、文本权重0.05、同AdamW与相同4层256宽单步结构。新受控root索引用独立固定随机数生成，变化123个更新均逐项保存；文本位置顺序保持旧计划。没有混合比例或损失权重搜索，也不运行V/WCE/multiseed。

候选数据与计划已经生成，embedding/token缓存和显式外部数据适配留给之后的训练工程验收，避免旧Data类静默读回512条。配置清楚标记未训练，当前无任何新增训练checkpoint。启动前应先完成人工审阅表的关键待审项并冻结评测；不能以闭合语法分数代替人工选择。未来若新实体收益仍弱，应重新权衡信息预算，不能无限加更新；若主要剩余差异来自表述变化，再把表达多样性作为后续单独变量。本轮不启动这些后续实验。

## 5. 复现与边界

新代码：`{ctx.root}/improvements/a2_failure_diagnosis_20261201`。RUN：`{ctx.run}`。prepare/encode/recover/decode/summarize/bundle阶段独立保存实际命令、配置、源码哈希与状态。共解码{completion['predictions']}条新预测，CPU解码{completion['seconds']:.1f}秒；编码另计。新旧输入与checkpoint哈希复核通过，训练更新0；权重大文件留本地，审阅包只含代码、配置、日志、样本、各维度结果与逐例预测。

限制：单种子构造、每组一个根、仅受控6类关系、诊断实体为人工生成姓名、自然对话的泛化未在此重新测量；普通CE的新组全部在CPU，记忆参考及旧valid在历史GPU，不能把小的跨设备差异当数据效应。评测仍不是人工审核，未知改写保留待审。当前数据支持候选原因的优先级，不足以证明压缩表示在当前预算绝对不可恢复，也不足以证明旧CE覆盖不足是历史失败原因。8句抽样实验继续暂缓。
'''
    (ctx.out/'report.md').write_text(report);shutil.copy2(ctx.out/'report.md',ctx.run/'report.md')
    write(ctx.out/'decision.json',dict(measured='See frozen-group metrics and dimension curves; entity novelty within seen templates already hurts; information budget and rule misses both exist',priority_experiment='controlled_instance_diversity_ordinary_CE_500_updates',next_config=str(nextdir/'next_round_only_priority_config.json'),training_started=False,training_updates=0,no_test=True,limits=['one root per group','automatic semantic evidence is not human review','instance/representation effects not isolated causally']))
    return dict(new_predictions=2048,review_cases=30,groups=4,dimensions=4,training_updates=0,report=str(ctx.out/'report.md'),next_experiment_prepared_not_run=True)

def plot(out,metrics):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,9));ds=[128,256,512,1024];colors=['#3564ad','#bc6c25','#258d76','#974cb5']
    for g,c,label in zip(GROUPS,colors,['Seen template / seen entity','Seen template / new entity','New template / seen entity','New template / new entity']):
        for a,field in [(ax[0,0],'entities'),(ax[0,1],'numbers')]:a.plot(ds,[metrics[f'PCA{d}'][g][field]['f1'] or 0 for d in ds],'-o',color=c,label=label)
    allm=[metrics[f'PCA{d}']['all'] for d in ds];ax[1,0].plot(ds,[x['supported_fact_correct']/256 for x in allm],'-o',label='Closed-grammar supported correct /256');ax[1,0].plot(ds,[x['pending_review']/256 for x in allm],'--o',label='Pending /256')
    ax[1,1].plot(ds,[x['entities']['extra'] for x in allm],'-o',label='Extra entity candidates');ax[1,1].plot(ds,[x['numbers']['extra'] for x in allm],'-o',label='Extra numbers');ax[1,1].plot(ds,[x['units']['extra'] for x in allm],'-o',label='Extra units')
    for a,title in zip(ax.flat,['Direct PCA entity F1 (case-normalized)','Direct PCA numeric-value F1','Closed-grammar evidence, NOT human accuracy','New error candidates (all256 sentences)']):
        a.set_xscale('log',base=2);a.set_xticks(ds,labels=[str(d) for d in ds]);a.set_xlabel('Retained dimensions (different byte budgets)');a.set_title(title);a.grid(alpha=.2);a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'diagnostic_curves.png',dpi=180);plt.close(fig)
