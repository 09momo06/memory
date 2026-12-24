import collections,statistics,math,shutil,json
import numpy as np
from .common import *

def metric_values(case):
    x=case['metrics'];l=x['legacy'];s=x.get('semantic');typed=s is not None
    a=s['entities'] if typed else l['names_candidate'];n=s['numbers'] if typed else l['numbers'];u=s['units'] if typed else l['units']
    idref=s['identifier_exact'].get('reference',0) if typed else 0
    extras=sum(len(p.get('identifier',{}).get('extra_candidates',[])) for p in case['predictions']) if typed else None
    return dict(entity_F1=a['f1'] if a['reference'] else None,extra_entities=a['extra'],number_F1=n['f1'] if n['reference'] else None,extra_numbers=n['extra'],identifier_hits=s['identifier_exact'].get('hit',0) if idref else None,identifier_reference=idref if typed else None,identifier_extra_candidates=extras,unit_F1=u['f1'] if u['reference'] else None,extra_units=u['extra'],date_correct=s.get('families',{}).get('date_revision',{}).get('supported_correct') if typed else None,supported_correct=s['supported_fact_correct'] if typed else None,supported_wrong=s['supported_fact_wrong'] if typed else None,pending=s['pending_review'] if typed else len(case['predictions']),role_reversals=s['role_reversals_supported'] if typed else None,training_old_entity_intrusions=x['intrusions']['unexpected_original512_entity_sentences'] if typed else None,wrong_constant_dates=x['intrusions']['wrong_training_June12_July18_pair_sentences'] if typed else None,negation_preserved=l['negation'].get('positive_preserved',0) if l['negation'].get('reference_positive',0) else None,chrF=l['chrF'])
LOWER={'extra_entities','extra_numbers','identifier_extra_candidates','extra_units','supported_wrong','role_reversals','training_old_entity_intrusions','wrong_constant_dates'}
METRICS=['entity_F1','extra_entities','number_F1','extra_numbers','identifier_hits','identifier_extra_candidates','unit_F1','extra_units','date_correct','negation_preserved','supported_correct','supported_wrong','role_reversals','training_old_entity_intrusions','wrong_constant_dates','chrF']
def direction(delta,key):
    if delta is None:return 'NA'
    benefit=-delta if key in LOWER else delta
    return '改善' if benefit>1e-12 else '退化' if benefit< -1e-12 else '持平'

def micro(cases,key):
    typed='semantic' in cases[0]['metrics'];source='semantic' if typed else 'legacy';category=key if typed or key!='entities' else 'names_candidate';tot=collections.Counter(hit=0,reference=0,predicted=0,extra=0)
    for c in cases:tot.update({k:c['metrics'][source][category][k] for k in tot})
    h,r,p=tot['hit'],tot['reference'],tot['predicted'];return dict(tot,f1=2*h/(r+p) if r else None)

def summary(ctx):
    prep=latest(ctx.run,'prepare');evaluation=latest(ctx.run,'evaluate');inventory_data=inventory(ctx);caseinfo=rows(evaluation/'case_manifest.jsonl');cases=[read(Path(c['path'])) for c in caseinfo];lookup={(c['root_id'],c['method']):c for c in cases};rootlist=[]
    for c in cases:
        if c['method']=='old512_500':rootlist.append(c)
    flat=[];leaf=[];families=[]
    for c in cases:
        flat.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],root_bytes=c['root_bytes'],conversation_id=c['conversation_id'],**metric_values(c)))
        for k,m in c['per_leaf'].items():
            cc=dict(c,metrics=m,predictions=[p for p in c['predictions'] if p['row']['leaf']==int(k)]);leaf.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],leaf=int(k),**metric_values(cc)))
        for k,m in c['per_relation'].items():
            cc=dict(c,metrics=m,predictions=[p for p in c['predictions'] if p['row'].get('facts',{}).get('relation')==k]);families.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],family=k,**metric_values(cc)))
    csvwrite(ctx.out/'per_root.csv',flat);csvwrite(ctx.out/'per_leaf.csv',leaf);csvwrite(ctx.out/'per_relation.csv',families)
    paired=[];counts=[];aggregate_rows=[];ci=[];primary=[]
    for step in [500,250]:
        for old in rootlist:
            rid=old['root_id'];a=metric_values(lookup[(rid,f'old512_{step}')]);b=metric_values(lookup[(rid,f'new4096_{step}')]);record=dict(root_id=rid,condition=old['condition'],checkpoint=step,conversation_id=old['conversation_id'])
            for k in METRICS:
                d=b[k]-a[k] if a[k] is not None and b[k] is not None else None;record[k+'_delta']=d;record[k+'_direction']=direction(d,k)
            ds=[record[k+'_direction'] for k in ['entity_F1','extra_entities','identifier_hits','extra_units'] if record[k+'_direction']!='NA'];record['Pareto_direction']='持平' if all(v=='持平' for v in ds) else '改善' if all(v in ['改善','持平'] for v in ds) else '退化' if all(v in ['退化','持平'] for v in ds) else '取舍'
            paired.append(record)
        conditions=GROUPS+['natural_new','natural_regression']
        for condition in conditions:
            prs=[x for x in paired if x['checkpoint']==step and x['condition']==condition];n=len(prs)
            for k in METRICS:
                ds=[p[k+'_delta'] for p in prs if p[k+'_delta'] is not None];ct=collections.Counter(p[k+'_direction'] for p in prs);signed=[(-d if k in LOWER else d) for d in ds]
                c=dict(condition=condition,checkpoint=step,metric=k,roots=n,改善=ct['改善'],持平=ct['持平'],退化=ct['退化'],NA=ct['NA'],median_raw_delta=statistics.median(ds) if ds else None,mean_raw_delta=statistics.mean(ds) if ds else None)
                if k=='entity_F1' and n:
                    primary.append(c)
                    if ds:
                        rng=np.random.default_rng(SEED+88);draws=np.array(ds)[rng.integers(0,len(ds),(2000,len(ds)))].mean(axis=1);ci.append(dict(condition=condition,checkpoint=step,metric=k,clusters=n,unit='root / natural conversation',mean_pair_delta=float(np.mean(ds)),lower95=float(np.quantile(draws,.025)),upper95=float(np.quantile(draws,.975)),method='paired cluster percentile bootstrap2000, descriptive'))
                counts.append(c)
            for method in ['SONAR_full','PCA_zero',f'old512_{step}',f'new4096_{step}']:
                cc=[lookup[(o['root_id'],method)] for o in rootlist if o['condition']==condition];e=micro(cc,'entities');nums=micro(cc,'numbers');u=micro(cc,'units');vals=[metric_values(c) for c in cc]
                aggregate_rows.append(dict(condition=condition,checkpoint=step,method=method,roots=n,entity_hit=e['hit'],entity_ref=e['reference'],entity_pred=e['predicted'],entity_extra=e['extra'],entity_micro_F1=e['f1'],number_hit=nums['hit'],number_ref=nums['reference'],number_pred=nums['predicted'],number_extra=nums['extra'],number_micro_F1=nums['f1'],unit_hit=u['hit'],unit_ref=u['reference'],unit_extra=u['extra'],unit_micro_F1=u['f1'],identifier_hits=sum(v['identifier_hits'] or 0 for v in vals) if condition in GROUPS else None,identifier_reference=sum(v['identifier_reference'] or 0 for v in vals) if condition in GROUPS else None,supported_correct=sum(v['supported_correct'] or 0 for v in vals) if condition in GROUPS else None,supported_wrong=sum(v['supported_wrong'] or 0 for v in vals) if condition in GROUPS else None,pending=sum(v['pending'] for v in vals),mean_chrF=statistics.mean(v['chrF'] for v in vals)))
    csvwrite(ctx.out/'paired_root_deltas.csv',paired);csvwrite(ctx.out/'direction_counts_all_metrics.csv',counts);csvwrite(ctx.out/'primary_entity_direction_counts.csv',primary);csvwrite(ctx.out/'aggregate_counts_and_micro_F1.csv',aggregate_rows);csvwrite(ctx.out/'paired_root_intervals.csv',ci)
    # Every opaque identifier and every protected unit is shown alongside both checkpoints and references.
    idcases=[];unitcases=[];preds=[]
    for old in rootlist:
        rid=old['root_id'];methods={m:lookup[(rid,m)] for m in METHODS}
        for i,p in enumerate(methods['old512_500']['predictions']):
            row=p['row'];entry=dict(root_id=rid,condition=old['condition'],row_id=row['row_id'],leaf=row['leaf'],reference=row['ref'],family=row.get('facts',{}).get('relation'),outputs={m:methods[m]['predictions'][i] for m in METHODS},human_review_status='PENDING_HUMAN_REVIEW');preds.append(entry)
            if 'identifier' in p:
                entrybase={k:entry[k] for k in ['root_id','condition','row_id','leaf','reference','family']};entrybase['expected']=p['identifier']['expected']
                for m in METHODS:
                    d=methods[m]['predictions'][i]['identifier'];entrybase[m+'_hyp']=methods[m]['predictions'][i]['hyp'];entrybase[m+'_exact']=d['exact'];entrybase[m+'_error']=d['error_type'];entrybase[m+'_candidates']=json.dumps(d['predicted_candidates'],ensure_ascii=False);entrybase[m+'_edits']=json.dumps(d['character_edits'],ensure_ascii=False)
                idcases.append(entrybase)
            if p.get('unit') is not None:
                entrybase={k:entry[k] for k in ['root_id','condition','row_id','leaf','reference','family']};entrybase['expected_unit']=p['unit']['expected']
                for m in METHODS:
                    d=methods[m]['predictions'][i]['unit'];entrybase[m+'_hyp']=methods[m]['predictions'][i]['hyp'];entrybase[m+'_correct']=d['correct'];entrybase[m+'_error']=d['error_type'];entrybase[m+'_units']=json.dumps(d['predicted']);entrybase[m+'_extra']=json.dumps(d['extra'])
                unitcases.append(entrybase)
    csvwrite(ctx.out/'identifier_all_cases.csv',idcases);csvwrite(ctx.out/'identifier_error_cases.csv',[r for r in idcases if any(r[m+'_error']!='correct' for m in ['old512_500','new4096_500'])]);csvwrite(ctx.out/'unit_all_cases.csv',unitcases);csvwrite(ctx.out/'unit_error_cases.csv',[r for r in unitcases if any(r[m+'_error']!='correct' for m in ['old512_500','new4096_500'])]);jsonl(ctx.out/'paired_predictions.jsonl',preds)
    # Check that the actual cached inference input equals deserialization of exactly32768 bytes.
    inputs=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');payload_checks=[]
    for x in inputs:
        f=Path(x['folder']);b=(f/'root.fp16').read_bytes();assert len(b)==32768 and np.array_equal(unpack(b,1),np.load(f/'root.npy'));payload_checks.append(dict(root_id=x['root_id'],bytes=len(b),sha256=sha(f/'root.fp16'),cache_equals_deserialization=True))
    jsonl(ctx.out/'root_payload_checks.jsonl',payload_checks);write(ctx.out/'preservation_verification.json',protected(ctx))
    plot(ctx.out,paired)
    main=[p for p in primary if p['checkpoint']==500 and p['condition'] in GROUPS];raw=[r for r in aggregate_rows if r['checkpoint']==500 and r['condition'] in GROUPS and r['method'] in ['old512_500','new4096_500']]
    def compact(r):return {k:r[k] for k in ['condition','method','entity_hit','entity_ref','entity_extra','entity_micro_F1','number_micro_F1','number_extra','identifier_hits','identifier_reference','unit_extra','supported_correct','supported_wrong','pending']}
    direction_table=[{k:r[k] for k in ['condition','roots','改善','持平','退化','NA','median_raw_delta']} for r in main]
    bycondition={g:{r['metric']:r for r in counts if r['condition']==g and r['checkpoint']==500} for g in GROUPS};stable=all(bycondition[g]['entity_F1']['改善']>=6 and bycondition[g]['entity_F1']['median_raw_delta']>0 for g in GROUPS if 'unseen_entity' in g)
    choice='new4096' if stable else 'mixed_keep_both'
    decision=dict(primary_direction=choice,criterion='Descriptive: at least6/8 improved entity-F1 roots and positive median in each unseen-entity condition; no significance claim. IDs/units and extra errors remain separate constraints.',future_training_recipe='new4096 ordinary CE from common initialization500 updates as pre-registered, keep both old/new references if mixed',main_checkpoint=500,auxiliary_checkpoint=250,training_updates_stage1=0,selection_or_locked_outputs_read=False)
    write(ctx.out/'stage1_decision.json',decision)
    doc=f'''# 第一份报告：独立多根checkpoint复用评测\n\n本阶段训练更新 **0**。复用已核验的old512/new4096既有checkpoint，500步为主、250步为辅助。32个独立受控新根/2048句，四格各8根；另测8个新自然验证对话根/512句和旧自然回归4根/256句。选择集及最终锁定确认集未解码。\n\n## 换一批记忆，改善出现在多少根？\n\n主指标实体F1的逐根三分类如下，Δ=new4096−old512，容差1e-12。持平仅指该指标相同，不等于所有事实都不变；NA不算持平。自然实体另用大写规则候选，不能作为人工NER真值。\n\n{table(direction_table)}\n\n每个条件下编号完整命中、额外实体、数字、单位的改善/持平/退化根数全部在direction_counts_all_metrics.csv，250步另列，不用它挑最优。逐根原始计数与差在per_root.csv/paired_root_deltas.csv；Pareto取舍另列为第四类，不用一个总分掩盖单位或编号退化。\n\n{table([compact(r) for r in raw])}\n\n## 编号与单位逐例错误\n\nidentifier_all_cases.csv保留全部{len(idcases)}条独立编号引用，identifier_error_cases.csv列出任一主模型错误的案例。每行包含原文、原始编号、两模型500/250、完整SONAR及PCA补零输出、大小写/长度/字符编辑。编号按原字符串完整匹配，保留前导零与大小写；候选抽取的启发式错误种类不冒充人工判断。此次主编号生成规则为A＋4位数字＋Q＋大写字母，未包含前导零压力样本，相关边界将在附加记录阶段单列。\n\nunit_all_cases.csv与unit_error_cases.csv保留全部{len(unitcases)}个单位事实及错误，记录缺失、单位替换、额外单位和原输出。符号美元/欧元与文字单位归一化，不将95$误判为没有单位；复杂改写的完整事实仍可待审。支持正确/支持错误/待审始终分开，未进行人工审核。paired_predictions.jsonl保留全部{len(preds)}句、6个输出和逐字段证据。\n\n## 独立性、分布与实际存储\n\n每根64句/4叶，每叶16句，实际序列化并重载32768字节；逐根检查见root_payload_checks.jsonl，恢复器输入的缓存矩阵与该载荷反序列化值逐项相同。模型不读取原文、完整gold或未存坐标，完整SONAR仅作为额外上限参照。\n\n共同已见姓名52个来自两模型实际训练采样的交集，未见实体来自两训练池并集之外。全部新根与两训练池、旧诊断以及其他根的完整事实和文本无重叠，编号跨条件/根全不同。原11条否定/根会超出可用的独立已见姓名-地点组合；排除训练与旧诊断只剩24种，因此预先固定每根13支付/1否定/16编号/13米转移/8日期修改/13借贷，四格与叶位置严格匹配。没有通过打乱旧句子来增加根数。完整审计见prepare/controlled_intersection_audit.json。\n\n八个新自然根来自八个不同valid对话，与旧四个回归对话互斥，不从train移样本。自然根的数字/单位分母见aggregate_counts_and_micro_F1.csv；无分母指标NA。自然姓名、否定是规则候选，完整自然关系没有人工金标，保留待审。\n\n## 配对差与限制\n\n按根成对bootstrap2000次，配对差中位数及区间见paired_root_intervals.csv；自然一根一个新对话，按对话作为聚类单位。只有8个起步根，区间反映本构造下根间变异，不能宣称普遍显著。四格表面模板只有同6类关系的两种形式，不意味着新关系类型或真实世界实体泛化。\n\n![逐根差值](paired_root_deltas.png)\n\n## 后续执行条件\n\n本阶段方向判断：{choice}。若未见实体两格多数根改善，后续优先采用new4096普通CE；编号/单位代价须继续检查。混合时保留两个参考模型，后续训练统一使用已预注册的new4096配方，以便监督覆盖、表达多样性和负例排序各只改一个主要因素。\n\n后续按执行书第4节继续：先做同批8句抽样vs256全监督，复用现有4096全监督500步；随后同事实清单表达多样性，以及普通CE＋事实负例排序。第一阶段不执行这些训练，下一阶段分别记录最多500更新、训练时间、失败重试及新checkpoint。随后是字段附加记录原型和满足条件的表示/多步/检索实验；未触发或资源受限需在总表说明，不伪称完成。\n\n主评测所有对象在同一GPU、float32、beam5、batch16、最大长度128重新生成，共{read(evaluation/'completion.json')['new_generated_sentences']}条新预测；共享模型/数据/代码哈希、checkpoint核验、已知预测复现、每叶每关系结果及命令均已保存。旧运行只读，未读取LoCoMo test。\n'''
    (ctx.out/'report.md').write_text(doc);shutil.copy2(ctx.out/'report.md',ctx.run/'first_report.md');atomic(ctx.run/'current_state.json',dict(stage='stage1',status='COMPLETE_ZERO_TRAINING',report=str(ctx.out/'report.md'),training_updates=0,next_stage='section4_supervision_data_negatives'))
    return dict(report=str(ctx.out/'report.md'),root_counts=direction_table,training_updates=0,next_stage='section4')

def plot(out,paired):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    for a,g in zip(ax.flat,GROUPS):
        p=[r for r in paired if r['condition']==g and r['checkpoint']==500];v=[r['entity_F1_delta'] for r in p];a.bar(range(1,len(v)+1),v,color=['#2b947f' if x>0 else '#b74b54' if x<0 else '#888' for x in v]);a.axhline(0,color='#333',lw=.8);a.set_title(g.replace('_',' '));a.set_xlabel('Independent root');a.set_ylabel('Entity F1: new4096 minus old512');a.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'paired_root_deltas.png',dpi=180);plt.close(fig)
def execute(ctx):return summary(ctx)
