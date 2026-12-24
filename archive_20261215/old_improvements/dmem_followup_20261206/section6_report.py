import collections,statistics
from .common import *
from .first_report import metric_values,micro,METRICS,direction

def execute(ctx):
    reference=latest(ctx.run,'evaluate');infos=[x for x in rows(reference/'case_manifest.jsonl') if x['method']=='new4096_500'];registry={};inv=inventory(ctx);registry['new4096_500']=dict(kind='chain',checkpoint=inv['checkpoints']['new4096_500']['path'],checkpoint_sha256=inv['checkpoints']['new4096_500']['sha256'],widths=list(CHAIN),semantic_bytes=32768,field_cap=0,field_mode=None,write_encoding='original',initial_tensor_sha256=inv['initialization_hash'])
    formal=latest(ctx.run,'section5_formal');formalinfo=rows(formal/'case_manifest.jsonl')
    for x in formalinfo:
        if x['mode'] not in ['extracted_roles','extracted_values_max','pure_short']:continue
        infos.append(x);label=x['method']
        if label not in registry:
            tr=latest(ctx.run,'section5_train_'+x['variant']);c=read(tr/'actual_config.json');registry[label]=dict(kind='short' if x['mode']=='pure_short' else 'hybrid',checkpoint=str(tr/'checkpoint_0500.pt'),checkpoint_sha256=sha(tr/'checkpoint_0500.pt'),widths=c['widths'],semantic_bytes=c['semantic_bytes'],field_cap=c['field_cap'] if x['mode']!='pure_short' else 0,field_mode='roles' if x['mode']=='extracted_roles' else 'values' if x['mode']=='extracted_values_max' else None,write_encoding='original',initial_tensor_sha256=c['initial_tensor_sha256'])
    for stage in ['section6_layout_evaluate','section6_slot_evaluate']:
        if not list((ctx.run/stage).glob('*/completion.json')):continue
        out=latest(ctx.run,stage);new=read(out/'checkpoint_registry.json')
        for x in rows(out/'case_manifest.jsonl'):
            if not x['method'].endswith('_500'):continue
            infos.append(x);label=x['method'];meta=new[label]
            if stage=='section6_layout_evaluate':registry[label]=dict(kind='layout',checkpoint=meta['path'],checkpoint_sha256=meta['sha256'],global_layout_path=meta['layout_path'],global_layout_sha256=meta['layout_sha256'],semantic_bytes=32768,field_cap=0,field_mode=None,write_encoding='original',initial_tensor_sha256=inv['initialization_hash'])
            else:registry[label]=dict(kind='slots',checkpoint=meta['path'],checkpoint_sha256=meta['sha256'],widths=meta['widths'],semantic_bytes=28672,field_cap=4096,field_mode='roles',write_encoding='protected_slots',initial_tensor_sha256=inv['initialization_hash'])
    cases=[read(Path(x['path'])) for x in infos];bylabel=collections.defaultdict(list)
    for c in cases:bylabel[c['method']].append(c)
    flat=[];leaf=[];family=[];summary=[];metrics_by_method={}
    for label,cc in bylabel.items():
        for c in cc:
            flat.append(dict(method=label,root_id=c['root_id'],condition=c['condition'],root_bytes=c['root_bytes'],**metric_values(c)))
            for l,m in c['per_leaf'].items():leaf.append(dict(method=label,root_id=c['root_id'],condition=c['condition'],leaf=l,**metric_values(dict(c,metrics=m,predictions=[p for p in c['predictions'] if p['row']['leaf']==int(l)]))))
            for f,m in c['per_relation'].items():family.append(dict(method=label,root_id=c['root_id'],condition=c['condition'],family=f,**metric_values(dict(c,metrics=m,predictions=[p for p in c['predictions'] if p['row']['facts']['relation']==f]))))
        for condition in GROUPS+['unseen_entity_pooled','natural_new','natural_regression']:
            cs=[c for c in cc if c['condition']==condition or condition=='unseen_entity_pooled' and c['condition'] in GROUPS and 'unseen_entity' in c['condition']]
            if not cs:continue
            e=micro(cs,'entities');n=micro(cs,'numbers');u=micro(cs,'units');vs=[metric_values(c) for c in cs];typed=cs[0]['source']=='controlled';r=dict(method=label,condition=condition,roots=len(cs),entity_F1=e['f1'],extra_entities=e['extra'],number_F1=n['f1'],extra_numbers=n['extra'],identifier_hits=sum(v['identifier_hits'] or 0 for v in vs) if typed else None,identifier_reference=sum(v['identifier_reference'] or 0 for v in vs) if typed else None,extra_units=u['extra'],supported_correct=sum(v['supported_correct'] or 0 for v in vs) if typed else None,supported_wrong=sum(v['supported_wrong'] or 0 for v in vs) if typed else None,pending=sum(v['pending'] for v in vs),mean_chrF=statistics.mean(v['chrF'] for v in vs),bytes_mean=statistics.mean(c['root_bytes'] for c in cs),bytes_max=max(c['root_bytes'] for c in cs));summary.append(r)
            if condition=='unseen_entity_pooled':metrics_by_method[label]=r
    csvwrite(ctx.out/'per_root.csv',flat);csvwrite(ctx.out/'per_leaf.csv',leaf);csvwrite(ctx.out/'per_relation.csv',family);csvwrite(ctx.out/'aggregate.csv',summary)
    prereg=read(ctx.run/'shortlist_preregistration.json');pure=[m for m in prereg['pure_vector_candidates'] if m in metrics_by_method];key=lambda m:(metrics_by_method[m]['entity_F1'],-metrics_by_method[m]['extra_entities'],metrics_by_method[m]['identifier_hits']);strong=max(pure,key=key);b=metrics_by_method[strong];hybrids=[m for m in prereg['hybrid_candidates'] if m in metrics_by_method];eligible=[]
    for m in hybrids:
        a=metrics_by_method[m];better=a['entity_F1']>=b['entity_F1']-1e-12 and a['extra_entities']<=b['extra_entities'] and a['identifier_hits']>=b['identifier_hits'];strict=a['entity_F1']>b['entity_F1']+1e-12 or a['extra_entities']<b['extra_entities'] or a['identifier_hits']>b['identifier_hits']
        if better and strict:eligible.append(m)
    chosen=max(eligible,key=key) if eligible else max(hybrids,key=key) if hybrids else None
    nat={r['method']:r['mean_chrF'] for r in summary if r['condition']=='natural_new'};guard=chosen is not None and nat.get(chosen,float('-inf'))<nat.get(strong,0)-.5
    decision=dict(strong_vector_baseline=strong,hybrid_shortlist=chosen,eligible_primary_dominance=eligible,retained_baseline=True,natural_chrF_guard_flag=guard,seed_policy=prereg['seed_policy'],seeds=[0,1,2],selection_or_locked_outputs_used=False,pre_registration_sha256=sha(ctx.run/'shortlist_preregistration.json'),no_universal_superiority_claim=True)
    write(ctx.out/'shortlist_decision.json',decision);write(ctx.out/'deployment_registry.json',registry);jsonl(ctx.out/'case_manifest.jsonl',infos);atomic(ctx.run/'shortlist_decision.json',decision)
    costs=[]
    for stage,names in [('section5_train',['31K','30K','28K']),('section6_layout_train',['BALANCED','SENSITIVE','RANDOM']),('section6_slot_train',['SLOTS28'])]:
        for name in names:
            if not list((ctx.run/(stage+'_'+name)).glob('*/result.json')):continue
            p=latest(ctx.run,stage+'_'+name);r=read(p/'result.json');costs.append(dict(stage=stage,variant=name,updates=r['updates'],seconds=r['training_gpu_seconds_including_engineering'],peak_bytes=r['peak_allocated_bytes'],stop_reason=r['stop_reason']))
    csvwrite(ctx.out/'actual_training_costs.csv',costs)
    doc='# 条件表示实验与入围决策\n\n'+table([r for r in summary if r['condition']=='unseen_entity_pooled'])+'\n\n纯向量强参考按预注册实体F1、额外实体、编号的顺序选出：'+strong+'。字段候选：'+str(chosen)+'。原基线保留。自然chrF下降超过0.5的审阅标记='+str(guard)+'，不直接等同人工语义退化。所有四格、逐根、逐叶、逐关系、原始计数与负结果在aggregate.csv及相应预测清单中。\n\n全局非前缀表由256条训练句的关键字段局部梯度敏感度一次选出，等数量随机坐标作对照；每模型共享表实际2064字节，逐根选择索引0字节，真实根32768字节。各布局均训练对应mask，未使用未适配A2的任意维度失败来断言不可恢复。\n\n槽位方案仅在训练侧完整SONAR往返达标后训练；原始关键值在已计费记录中，A2恢复的是语义骨架，不能把补回后的编号成绩解释成向量独自恢复随机编号。编码原始事实仍为3977种，但编码文本可能只有6种骨架，该变化在配置中明确记录。\n\n接下来按冻结入围规则执行seed0/1/2，seed0复用；初始化变化、基础/文本批次日程固定且方法内配对。选择集用于一次入围检查，最终锁定根仅在配置冻结后评测一次。自然人工盲审未返回前始终待审，继续独立查询评测。四步/原递归恢复当前不作优势主张，条件未触发，不以旧冷恢复代表训练过的多步比较。\n'
    (ctx.out/'report.md').write_text(doc);(ctx.run/'section6_report.md').write_text(doc);return dict(strong=strong,hybrid=chosen,natural_guard=guard,next_stage='seed_confirmation')
