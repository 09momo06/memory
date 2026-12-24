import collections,statistics,shutil
import numpy as np
from .common import *
from .first_report import metric_values,METRICS,direction,micro

def execute(ctx):
    baseeval=latest(ctx.run,'evaluate');new_eval=latest(ctx.run,'section4_evaluate');allinfo=rows(baseeval/'case_manifest.jsonl')+rows(new_eval/'case_manifest.jsonl');cases=[]
    for info in allinfo:
        assert sha(Path(info['path']))==info['sha256'];cases.append(read(Path(info['path'])))
    lookup={(c['root_id'],c['method']):c for c in cases};base_roots=[c for c in cases if c['method']=='new4096_500'];methods=list(read(new_eval/'checkpoint_registry.json'));rootrows=[];leafrows=[];famrows=[];paired=[];counts=[];agg=[]
    for c in cases:
        rootrows.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],**metric_values(c)))
        for leaf,m in c['per_leaf'].items():leafrows.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],leaf=leaf,**metric_values(dict(c,metrics=m,predictions=[p for p in c['predictions'] if p['row']['leaf']==int(leaf)]))))
        for family,m in c['per_relation'].items():famrows.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],family=family,**metric_values(dict(c,metrics=m,predictions=[p for p in c['predictions'] if p['row']['facts']['relation']==family]))))
    for method in methods:
        step=int(method.rsplit('_',1)[1]);baseline=f'new4096_{step}'
        for b in base_roots:
            rid=b['root_id'];a=metric_values(lookup[(rid,baseline)]);n=metric_values(lookup[(rid,method)])
            for k in METRICS:
                d=n[k]-a[k] if n[k] is not None and a[k] is not None else None;paired.append(dict(root_id=rid,condition=b['condition'],method=method,baseline=baseline,metric=k,delta=d,direction=direction(d,k)))
        for condition in GROUPS+['natural_new','natural_regression']:
            subset=[p for p in paired if p['condition']==condition and p['method']==method]
            for k in METRICS:
                pp=[p for p in subset if p['metric']==k];ct=collections.Counter(p['direction'] for p in pp);ds=[p['delta'] for p in pp if p['delta'] is not None]
                counts.append(dict(condition=condition,method=method,baseline=baseline,metric=k,roots=len(pp),改善=ct['改善'],持平=ct['持平'],退化=ct['退化'],NA=ct['NA'],median_delta=statistics.median(ds) if ds else None,mean_delta=statistics.mean(ds) if ds else None))
            for label in [baseline,method]:
                cc=[lookup[(b['root_id'],label)] for b in base_roots if b['condition']==condition];e=micro(cc,'entities');n=micro(cc,'numbers');u=micro(cc,'units');vs=[metric_values(c) for c in cc]
                agg.append(dict(condition=condition,method=label,comparator=method,roots=len(cc),entity_hit=e['hit'],entity_ref=e['reference'],entity_extra=e['extra'],entity_F1=e['f1'],number_hit=n['hit'],number_ref=n['reference'],number_extra=n['extra'],number_F1=n['f1'],unit_hit=u['hit'],unit_ref=u['reference'],extra_units=u['extra'],identifier_hits=sum(v['identifier_hits'] or 0 for v in vs) if condition in GROUPS else None,identifier_ref=sum(v['identifier_reference'] or 0 for v in vs) if condition in GROUPS else None,supported_correct=sum(v['supported_correct'] or 0 for v in vs) if condition in GROUPS else None,supported_wrong=sum(v['supported_wrong'] or 0 for v in vs) if condition in GROUPS else None,pending=sum(v['pending'] for v in vs),chrF=statistics.mean(v['chrF'] for v in vs)))
    csvwrite(ctx.out/'per_root.csv',rootrows);csvwrite(ctx.out/'per_leaf.csv',leafrows);csvwrite(ctx.out/'per_relation.csv',famrows);csvwrite(ctx.out/'paired_root_deltas.csv',paired);csvwrite(ctx.out/'direction_counts.csv',counts);csvwrite(ctx.out/'aggregate.csv',agg)
    paired_text=[]
    for b in base_roots:
        rid=b['root_id']
        for i,p in enumerate(b['predictions']):paired_text.append(dict(root_id=rid,condition=b['condition'],row=p['row'],outputs={m:lookup[(rid,m)]['predictions'][i] for m in METHODS+methods},human_review_status='PENDING_HUMAN_REVIEW'))
    jsonl(ctx.out/'paired_predictions.jsonl',paired_text)
    training=[];coverage=[];curves=[]
    for variant in ['CE8','EXPRESSION','RANKING']:
        tr=latest(ctx.run,'section4_train_'+variant);res=read(tr/'result.json');training.append(dict(method=variant,updates=res['updates'],seconds=res['training_gpu_seconds_including_engineering'],peak_GiB=res['peak_allocated_bytes']/1024**3,stop=res['stop_reason'],decoder_unchanged=res['decoder_unchanged'],input_identity=res['all_required_inputs_match'],initialization=res['initialization_matches']))
        for source,cov in res['coverage'].items():coverage.append(dict(method=variant,source=source,**cov))
        for r in rows(tr/'training.jsonl'):curves.append(dict(method=variant,**r))
    full=Path(inventory(ctx)['new_fit']);res=read(full/'result.json');training.append(dict(method='CE256_REUSED',updates=res['updates'],seconds=res['training_gpu_seconds'],peak_GiB=res['peak_allocated_bytes']/1024**3,stop=res['stop_reason'],decoder_unchanged=res['decoder_unchanged'],input_identity=True,initialization=True))
    for source,cov in res['coverage']['per_source'].items():coverage.append(dict(method='CE256_REUSED',source=source,**cov))
    for r in rows(full/'training.jsonl'):curves.append(dict(method='CE256_REUSED',**r))
    csvwrite(ctx.out/'training_costs.csv',training);jsonl(ctx.out/'coverage_summary.jsonl',coverage);jsonl(ctx.out/'training_curves.jsonl',curves);plot(ctx.out,curves)
    ranking_metrics=latest(ctx.run,'section4_ranking_evaluate') if list((ctx.run/'section4_ranking_evaluate').glob('*/completion.json')) else None
    monitors=latest(ctx.run,'section4_monitors');monitor_metrics=rows(monitors/'metrics.jsonl');monitor_rows=[]
    for m in monitor_metrics:
        x=m['metrics'];e=x.get('semantic',{}).get('entities',x['legacy']['names_candidate']);n=x.get('semantic',{}).get('numbers',x['legacy']['numbers'])
        monitor_rows.append(dict(method=m['method'],checkpoint=m['checkpoint'],cohort=m['cohort'],input_form=m['training_input_form'],ordinary_CE=x['ordinary_CE'],entity_F1=e['f1'] if e['reference'] else None,extra_entities=e['extra'],number_F1=n['f1'] if n['reference'] else None,supported_correct=x.get('semantic',{}).get('supported_fact_correct'),pending=x.get('semantic',{}).get('pending_review')))
    csvwrite(ctx.out/'train_monitor_summary.csv',monitor_rows)
    ranktext='成对排序结果已保存于'+str(ranking_metrics) if ranking_metrics else '成对排序评测尚未完成，不能声称排序目标已经通过验证；自由生成结果可独立审阅。'
    summary=[{k:r[k] for k in ['condition','method','roots','改善','持平','退化','median_delta']} for r in counts if r['metric']=='entity_F1' and r['method'].endswith('_500') and r['condition'] in GROUPS]
    pooled=[]
    for label in ['new4096_500','CE8_500','RANKING_500']:
        cc=[lookup[(b['root_id'],label)] for b in base_roots if b['condition'] in GROUPS and 'unseen_entity' in b['condition'] and (b['root_id'],label) in lookup]
        if not cc:continue
        e=micro(cc,'entities');n=micro(cc,'numbers');u=micro(cc,'units');vs=[metric_values(c) for c in cc]
        pooled.append(dict(method=label,roots=len(cc),entity_F1=e['f1'],extra_entities=e['extra'],number_hit=n['hit'],number_ref=n['reference'],number_F1=n['f1'],extra_numbers=n['extra'],identifier_hits=sum(v['identifier_hits'] or 0 for v in vs),identifier_ref=sum(v['identifier_reference'] or 0 for v in vs),extra_units=u['extra'],supported_correct=sum(v['supported_correct'] or 0 for v in vs),supported_wrong=sum(v['supported_wrong'] or 0 for v in vs),pending=sum(v['pending'] for v in vs)))
    csvwrite(ctx.out/'unseen_entity_pooled.csv',pooled)
    doc=f'''# 第二阶段：监督覆盖、表达替换与事实负例\n\n以new4096普通CE为统一训练配方，复用其256句全监督checkpoint。新增配置均从同一初始化训练，基础根顺序、377/123来源日程、优化器和学习率保持，文本抽样只使用冻结的独立位置排列。CE8只有前8句进入CE，其余248句仍受向量监督。\n\n{table(training)}\n\n## 500步逐根实体F1方向\n\n{table(summary)}\n\n编号、单位、新增实体/数字/单位和自然chrF的方向另见direction_counts.csv，完整配对计数在aggregate.csv。250步为预定辅助检查点，不据此挑最优。不同方法若触及30分钟上限，实际更新已列明；不存在相同checkpoint的不作配对结论。\n\n表达配置保留4096位置和原事实清单，每类换成另一组固定表达，不增加事实或实例，不宣称句式数量增加。四格的已见/未见标签仍相对于原始训练句式；新表达没有直接复制本轮未见模板。自然根保持字节一致，受控根输入的改写和重编码变化已逐更新记录。\n\n排序配置只有受控更新增加48个事实正负对，六类各8对，普通CE仍为256句。单位及否定方向各4/4平衡；日期修改训练值的June→July偏向仍可能形成顺序先验，排序收益必须结合自由生成。λ由初始化训练梯度唯一校准，τ=1，无valid参数搜索；λ=0梯度回归与文本梯度验收均保存。{ranktext}\n\n## 监督与代价\n\ncoverage_summary.jsonl记录实际CE token、唯一位置/文本、重复及向量见过但未进入CE的位置；固定256句的基础批次哈希与根字节证明在各训练目录。training_curves.jsonl和training_curves.png给出损失与耗时。不同抽样的训练CE受批次变化影响，不将其单独当作自由生成泛化证据。\n\n所有逐例输出保存在paired_predictions.jsonl；规则支持正确、支持错误及待审分开，未人工审核不报告人工准确率。8个根是起步规模，保留所有负结果。旧512与4096首阶段参考仍保留。\n\n下一阶段执行零训练关键字段记录及真实字节账单，再进行固定32KiB的匹配短mask训练；不会把未适配mask的A2失败解释成不可恢复。\n'''
    doc+='\n## 未见实体的实测取舍与下一步\n\n'+table(pooled)+'\n\n本次8句与256句覆盖差异很大，但自由生成出现取舍：8句组部分编号/数字及单位指标更好，未见实体F1没有同步改善。不能用本轮结果把历史失败简单归因为CE覆盖不足。负例组减少部分数字或单位异常、增加少量编号命中，同时未见实体F1下降且新增实体上升；排序指标即使改善，也不构成整体事实恢复更好的证据。保留本次负结果，不搜索λ或增加训练来掩盖。表达组受共享GPU耗时限制，只有250步配对证据，不能据缺少500步结果宣布方法无效。后续保持已预注册的普通256句CE作为统一配方，8句与负例结果作并列参考，进入真实字节的字段记录对照。\n\n训练计时和显存是实际运行值；训练卡与共享负载不同，不能据该墙钟表直接断言某目标本身更快。所有方法质量评测统一GPU0，参考模型重新生成且与GPU2的16896条字符串逐句一致。\n'
    doc+='\n## 固定训练根自由生成监测\n\n'+table([r for r in monitor_rows if r['checkpoint']==500 and r['cohort'].startswith('train')])+'\n\n250/500结果完整保存在train_monitor_summary.csv。表达替换组使用自己的改写训练输入，训练监测用于判断拟合，不冒充相同输入下的方法胜负。原文、逐句输出及损失见'+str(monitors)+'。训练样本结果不作为泛化证据。\n'
    regression=[r for r in monitor_rows if r['cohort']=='valid_controlled_original'];csvwrite(ctx.out/'original_controlled_valid_regression.csv',regression);doc+='\n## 原受控valid128句回归\n\n'+table(regression)+'\n\n各方法在同一GPU、同一原始受控valid输入下重新评测；它是开发回归集，不是最终盲测。原文和逐例输出见监测目录，旧512参考仍在第一阶段独立根结果中。\n'
    complete500=all(r['updates']==500 for r in training)
    (ctx.out/'report.md').write_text(doc);shutil.copy2(ctx.out/'report.md',ctx.run/'section4_report.md');atomic(ctx.run/'current_state.json',dict(stage='section4',status=('COMPLETE' if complete500 else 'COMPLETE_WITH_BUDGET_LIMITED_CONFIGURATION') if ranking_metrics else 'FREE_GENERATION_COMPLETE_RANKING_PENDING',report=str(ctx.out/'report.md'),next_stage='section5_prototype'))
    return dict(report=str(ctx.out/'report.md'),training=training,next_stage='section5')

def plot(out,curves):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for method in ['CE256_REUSED','CE8','EXPRESSION','RANKING']:
        rr=[r for r in curves if r['method']==method];xs=[r['update'] for r in rr]
        for ax,key in zip(axes,['ordinary_CE','vector_loss','training_gpu_seconds']):
            ys=[r[key] for r in rr]
            if key!='training_gpu_seconds':ys=np.convolve(ys,np.ones(20)/20,'valid');xx=xs[19:]
            else:xx=xs
            ax.plot(xx,ys,label=method);ax.set_title(key);ax.set_xlabel('optimizer update');ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=170);plt.close(fig)
