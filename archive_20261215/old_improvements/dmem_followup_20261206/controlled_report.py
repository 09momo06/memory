"""First readable controlled-root milestone while natural regression continues."""
import collections,statistics,json
from .common import *
from .first_report import metric_values,METRICS,direction,micro

def execute(ctx):
    attempts=sorted((ctx.run/'evaluate').glob('*/progress_031.jsonl'));assert attempts,'All32 controlled roots must finish'
    evaluation=attempts[-1].parent;info=[r for p in sorted(evaluation.glob('progress_*.jsonl'))[:32] for r in rows(p)];cases=[read(Path(x['path'])) for x in info];assert len(cases)==192
    lookup={(c['root_id'],c['method']):c for c in cases};roots=[c for c in cases if c['method']=='old512_500'];directions=[];agg=[];identifiers=[];units=[];perroot=[];paired=[]
    for c in cases:perroot.append(dict(root_id=c['root_id'],condition=c['condition'],method=c['method'],**metric_values(c)))
    for condition in GROUPS:
        rr=[r for r in roots if r['condition']==condition];assert len(rr)==8
        for step in [500,250]:
            for k in METRICS:
                ds=[]
                for r in rr:
                    a=metric_values(lookup[(r['root_id'],f'old512_{step}')])[k];b=metric_values(lookup[(r['root_id'],f'new4096_{step}')])[k];ds.append(b-a if a is not None and b is not None else None)
                ct=collections.Counter(direction(d,k) for d in ds);valid=[d for d in ds if d is not None];directions.append(dict(condition=condition,checkpoint=step,metric=k,改善=ct['改善'],持平=ct['持平'],退化=ct['退化'],NA=ct['NA'],median_delta=statistics.median(valid) if valid else None))
            for label in ['SONAR_full','PCA_zero',f'old512_{step}',f'new4096_{step}']:
                cc=[lookup[(r['root_id'],label)] for r in rr];e=micro(cc,'entities');n=micro(cc,'numbers');u=micro(cc,'units');vv=[metric_values(c) for c in cc]
                agg.append(dict(condition=condition,checkpoint=step,method=label,entity_F1=e['f1'],extra_entities=e['extra'],number_F1=n['f1'],extra_numbers=n['extra'],ID_hits=sum(v['identifier_hits'] for v in vv),ID_ref=sum(v['identifier_reference'] for v in vv),extra_units=u['extra'],supported_correct=sum(v['supported_correct'] for v in vv),supported_wrong=sum(v['supported_wrong'] for v in vv),pending=sum(v['pending'] for v in vv)))
    for root in roots:
        rid=root['root_id']
        for i,p in enumerate(root['predictions']):
            base=dict(root_id=rid,condition=root['condition'],row_id=p['row']['row_id'],leaf=p['row']['leaf'],reference=p['row']['ref'])
            paired.append(dict(base,outputs={m:lookup[(rid,m)]['predictions'][i] for m in METHODS},human_review_status='PENDING_HUMAN_REVIEW'))
            for kind,dest in [('identifier',identifiers),('unit',units)]:
                if p.get(kind) is None:continue
                entry=dict(base,expected=p[kind]['expected'])
                for m in METHODS:
                    pred=lookup[(rid,m)]['predictions'][i];entry[m+'_hyp']=pred['hyp'];entry[m+'_error']=pred[kind]['error_type'];entry[m+'_details']=json.dumps(pred[kind],ensure_ascii=False)
                dest.append(entry)
    csvwrite(ctx.out/'root_direction_counts.csv',directions);csvwrite(ctx.out/'per_root.csv',perroot);csvwrite(ctx.out/'aggregate.csv',agg);csvwrite(ctx.out/'identifier_all_cases.csv',identifiers);csvwrite(ctx.out/'unit_all_cases.csv',units);jsonl(ctx.out/'paired_predictions.jsonl',paired)
    iderr=[r for r in identifiers if any(r[m+'_error']!='correct' for m in ['old512_500','new4096_500'])];uerr=[r for r in units if any(r[m+'_error']!='correct' for m in ['old512_500','new4096_500'])];csvwrite(ctx.out/'identifier_error_cases.csv',iderr);csvwrite(ctx.out/'unit_error_cases.csv',uerr)
    main=[r for r in directions if r['checkpoint']==500 and r['metric']=='entity_F1'];cost=[r for r in agg if r['checkpoint']==500 and r['method'] in ['old512_500','new4096_500']]
    iddirections=[{k:r[k] for k in ['condition','metric','改善','持平','退化','NA']} for r in directions if r['checkpoint']==500 and r['metric'] in ['identifier_hits','extra_units','extra_entities','number_F1']]
    examples=[]
    for condition in GROUPS:
        for kind,rs in [('编号',iderr),('单位',uerr)]:
            a=[r for r in rs if r['condition']==condition]
            if a:
                r=a[0];examples.append(dict(condition=condition,type=kind,leaf=r['leaf'],reference=r['reference'],old512=r['old512_500_hyp'],new4096=r['new4096_500_hyp']))
    doc=f'''# 第一阶段受控多根结果（自然回归仍在生成）\n\n训练更新为0。既有old512/new4096 checkpoint已核验，同一GPU/float32/beam5重新评测四种条件各8个独立根，每根64句、32768字节。500步为主、250步辅助。以下是受控部分完整结果；自然8个新对话根及4个旧回归根仍在运行，本报告尚不判断自然语义是否退化。选择集和锁定确认集未解码。\n\n## 实体F1改善、持平、退化的根数\n\n{table(main)}\n\nΔ=new4096−old512，容差1e-12。单指标持平不表示所有事实都相同。全部指标见root_direction_counts.csv，下面另列编号和新增单位等关键代价。\n\n{table(iddirections)}\n\n## 原始汇总计数\n\n{table(cost)}\n\n支持正确/支持错误/待审来自已冻结的闭合语法评测，不是人工准确率。未解析改写保留待审。按根独立报告，8根只是起步规模，不宣称统计显著。\n\n## 编号与单位逐例错误\n\n全部512个编号和1248个单位事实分别保存在identifier_all_cases.csv、unit_all_cases.csv；错误文件保留任一主模型出错的案例，共{len(iderr)}条编号、{len(uerr)}条单位。每行并列原文、完整SONAR、PCA补零及两模型250/500输出，并保存原始编号、字符编辑/大小写和缺失/替换/新增单位证据。按每组数据原始顺序展示首个错误如下，不替代全量清单：\n\n{table(examples)}\n\n逐句6路输出在paired_predictions.jsonl。编号按原字符串完整匹配，不归一化大小写；本次编号不含前导零，边界将随字段记录阶段单列。单位符号与文字等价归一化，复杂语义仍可待审。\n\n共同已见实体来自两模型实际见过的交集，新实体取训练池并集外；训练、旧诊断、其他根的事实和文本交集为0。编号跨根/条件完全分开。四格使用同一关系数量和逐叶位置分布。后续不因这些结果重新调整已冻结的CE8/表达替换/负例单因素配置。完整自然回归完成后补齐第一阶段总报告，再按执行书第4节继续。\n'''
    (ctx.out/'report.md').write_text(doc);(ctx.run/'controlled_first_report.md').write_text(doc);return dict(report=str(ctx.out/'report.md'),entity_root_counts=main,training_updates=0,natural_status='RUNNING')
