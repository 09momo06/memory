"""CPU-only matched comparison; never loads test or executes a model."""
import csv,json,collections,shutil,statistics,re
from pathlib import Path
from .util import read,write,rows,jsonl,sha,latest
METHODS=['A2-V','A2-CE','A2-WCE']
COHORTS=['train_natural','train_controlled','valid_natural','valid_controlled']

def table(items):
    keys=list(items[0]);out=['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']
    def fmt(x):return 'NA' if x is None else f'{x:.4f}' if isinstance(x,float) else str(x)
    return '\n'.join(out+['| '+' | '.join(fmt(r[k]) for k in keys)+' |' for r in items])

def csvwrite(p,rs):
    with open(p,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def flatten(method,step,cohort,x):
    z=dict(method=method,update=int(step),cohort=cohort)
    for cat in ['numbers','controlled_gold_names','names_candidate','units','identifier_exact']:
        for field in ['hit','reference','predicted','extra','f1']:z[cat+'_'+field]=x[cat].get(field)
    for k in ['controlled_relations','controlled_modifications']:
        for field in ['correct','denominator']:z[k+'_'+field]=x[k].get(field)
    for k in ['flag_correct','all','reference_positive','positive_preserved','extra_negation']:z['negation_'+k]=x['negation'].get(k,0)
    for k in ['BLEU4','chrF','ROUGE_L','ordinary_CE','weighted_CE','vector_loss','raw_cosine','raw_MSE','true_prefix_max_error','effective_tokens']:z[k]=x.get(k)
    for cat,d in x['category_token_NLL'].items():z[cat+'_token_NLL']=d['mean_NLL']
    return z

def execute(ctx):
    prep=latest(ctx.run,'prepare');pre=latest(ctx.run,'preflight');dirs={m:latest(ctx.run,m) for m in METHODS}
    res={m:read(p/'result.json') for m,p in dirs.items()};ev={m:read(p/'evaluations.json') for m,p in dirs.items()}
    for a in res.values():assert a['updates']==500 and a['decoder_unchanged'] and not a['test_loaded']
    for key in ['initial_tensor_sha256','base_batch_sequence_sha256','input_root_sequence_sha256','planned_text_sequence_sha256']:
        assert len({a['actual_hashes'][key] for a in res.values()})==1,key
    assert res['A2-CE']['actual_hashes']['actual_text_supervision_sequence_sha256']==res['A2-WCE']['actual_hashes']['actual_text_supervision_sequence_sha256']
    for m in METHODS:
        logs=rows(dirs[m]/'coverage.jsonl');assert len(logs)==500
        assert all(x['roots']==4 and x['vector_sentences']==256 and x['CE_sentences']==(0 if m=='A2-V' else 256) for x in logs)
        assert all(x['true_prefix_max_error']==0 for x in rows(dirs[m]/'training.jsonl'))
    checks={str(p):sha(Path(p))==h for p,h in read(prep/'input_manifest.json').items()};assert all(checks.values())
    preserved={}
    for name in ['a2_diagnostics_20261130','dmem_v3']:
        for p in (ctx.run/'source_snapshot'/name).rglob('*'):
            if p.is_file() and p.suffix in ['.py','.md','.json']:
                dest=ctx.root/'improvements'/name/p.relative_to(ctx.run/'source_snapshot'/name)
                preserved[str(dest)]=dest.exists() and sha(dest)==sha(p)
    assert all(preserved.values())
    history_check={}
    manifest=sorted((ctx.history/'finalize').glob('*/checkpoint_manifest.json'))[-1]
    for m,v in read(manifest).items():
        history_check[m]=dict(original_checkpoint=sha(Path(v['path']))==v['sha256'],portable_checkpoint=sha(Path(v['portable_checkpoint']))==v['portable_sha256'])
    assert all(all(v.values()) for v in history_check.values())
    write(ctx.out/'historical_checkpoint_integrity.json',history_check)
    write(ctx.out/'integrity.json',dict(input_files_unchanged=checks,original_source_unchanged=preserved,matched_hashes={m:a['actual_hashes'] for m,a in res.items()},no_test=True))
    records=[flatten(m,s,c,ev[m][s][c]) for m in METHODS for s in ['0','100','250','500'] for c in COHORTS]
    csvwrite(ctx.out/'same_checkpoint_metrics.csv',records)
    family=[dict(method=m,update=int(s),cohort=c,family=f,**v) for m in METHODS for s in ['0','100','250','500'] for c in ['train_controlled','valid_controlled'] for f,v in ev[m][s][c]['relation_families'].items()]
    csvwrite(ctx.out/'relation_families.csv',family)
    vector=[dict(method=m,update=int(s),**ev[m][s]['full_vector_valid']) for m in METHODS for s in ['100','250','500']];csvwrite(ctx.out/'full_valid_vector.csv',vector)
    cov={m:read(p/'coverage_summary.json') for m,p in dirs.items()};write(ctx.out/'coverage.json',cov)
    costs=[]
    for m in METHODS:
        a=res[m];cost=read(dirs[m]/'restoration_cost.json');logs=rows(dirs[m]/'training.jsonl')
        costs.append(dict(method=m,training_seconds=a['training_gpu_seconds'],evaluation_seconds=a['evaluation_wall_seconds'],peak_allocated_GiB=a['peak_training_allocated_bytes']/2**30,restore_p50_ms=cost['p50_ms'],restore_p95_ms=cost['p95_ms'],root_bytes=cost['root_bytes'],shared_parameters=cost['parameter_count'],shared_parameter_bytes=cost['shared_parameter_bytes'],estimate_extra_500_seconds=statistics.mean(x['training_seconds_this_update'] for x in logs[-100:])*500))
    csvwrite(ctx.out/'costs.csv',costs)
    # Join every example, including negative outcomes, by its saved deterministic position.
    paired=[];delta=[]
    for step in [0,100,250,500]:
        for c in COHORTS:
            pred={m:rows(dirs[m]/f'step_{step:04d}'/f'{c}_predictions.jsonl') for m in METHODS}
            refs=rows(dirs[METHODS[0]]/f'step_{step:04d}'/f'{c}_reference_rows.jsonl')
            ceiling=rows(pre/'ceiling'/f'{c}_predictions.jsonl');zero=rows(pre/'zero'/f'{c}_predictions.jsonl')
            for i,r in enumerate(refs):
                assert all(pred[m][i]['ref']==r['ref'] for m in METHODS)
                paired.append(dict(update=step,cohort=c,sentence_index=r['sentence_index'],split=r['split'],ref=r['ref'],facts=r.get('facts'),SONAR_full=ceiling[i]['hyp'],PCA_zero=zero[i]['hyp'],predictions={m:pred[m][i] for m in METHODS}))
            for left,right in [('A2-V','A2-CE'),('A2-CE','A2-WCE')]:
                for cat in ['numbers','controlled_gold_names','units']:
                    for k in ['hit','extra']:
                        if cat not in pred[left][0]:continue
                        changes=[pred[right][i][cat][k]-pred[left][i][cat][k] for i in range(len(refs))]
                        delta.append(dict(update=step,cohort=c,comparison=right+' minus '+left,category=cat,metric=k,total_delta=sum(changes),increased_sentences=sum(x>0 for x in changes),decreased_sentences=sum(x<0 for x in changes),unchanged_sentences=sum(x==0 for x in changes)))
    jsonl(ctx.out/'paired_predictions.jsonl',paired);csvwrite(ctx.out/'paired_changes.csv',delta)
    repetition=[]
    def loops(text):
        tokens=re.findall(r'\w+|[^\w\s]',text.lower())
        counts=collections.Counter(tuple(tokens[i:i+4]) for i in range(max(0,len(tokens)-3)))
        return max(counts.values(),default=0)>=4
    for step in [0,100,250,500]:
        for c in COHORTS:
            ps=[p for p in paired if p['update']==step and p['cohort']==c]
            for m in METHODS+['SONAR_full','PCA_zero']:
                texts=[p['predictions'][m]['hyp'] if m in METHODS else p[m] for p in ps]
                repetition.append(dict(update=step,cohort=c,method=m,sentences=len(texts),repetitive_4gram_sentences=sum(loops(t) for t in texts),char_repeat_24_sentences=sum(bool(re.search(r'(.)\1{23,}',t)) for t in texts),empty_sentences=sum(not t.strip() for t in texts)))
    csvwrite(ctx.out/'generation_repetition.csv',repetition)
    # Qualitative sample is deterministic: first gain and first loss by position for each comparison.
    examples=[]
    for c in ['valid_controlled','valid_natural']:
        ps=[p for p in paired if p['update']==500 and p['cohort']==c]
        for left,right in [('A2-V','A2-CE'),('A2-CE','A2-WCE')]:
            for cat in ['numbers','controlled_gold_names','units']:
                for sign in [1,-1]:
                    found=next((p for p in ps if cat in p['predictions'][left] and (p['predictions'][right][cat]['hit']-p['predictions'][left][cat]['hit'])*sign>0),None)
                    if found:examples.append(dict(cohort=c,comparison=right+' vs '+left,category=cat,direction='gain' if sign==1 else 'regression',example=found))
    jsonl(ctx.out/'selected_examples.jsonl',examples)
    # Copy validation IDs/new names cannot be inferred as successful from train fitting.
    plot_curves(ctx.out,ev)
    ce=cov['A2-CE'];mix=read(prep/'mixture_audit.json');boundary=read(prep/'heldout_boundary_audit.json')
    compact=[]
    for m,x in [('SONAR-full (control)',read(pre/'ceiling'/'valid_controlled_metrics.json')),('PCA-zero (control)',read(pre/'zero'/'valid_controlled_metrics.json'))]+[(m,ev[m]['500']['valid_controlled']) for m in METHODS]:
        compact.append(dict(method=m,number_F1=x['numbers']['f1'],number_hit=x['numbers']['hit'],number_extra=x['numbers']['extra'],name_F1=x['controlled_gold_names']['f1'],name_extra=x['controlled_gold_names']['extra'],ID=f"{x['identifier_exact']['hit']}/21",relation=f"{x['controlled_relations']['correct']}/128",unit_F1=x['units']['f1'],unit_extra=x['units']['extra'],negation=f"{x['negation']['positive_preserved']}/22",date_revision=f"{x['controlled_modifications']['correct']}/21"))
    natural=[];gap=[];trends=[]
    for m in METHODS:
        x=ev[m]['500']['valid_natural'];natural.append(dict(method=m,number_F1=x['numbers']['f1'],number_hit=x['numbers']['hit'],number_extra=x['numbers']['extra'],unit_F1=x['units']['f1'],negation_preserved=x['negation']['positive_preserved'],extra_negation=x['negation'].get('extra_negation',0),chrF=x['chrF'],raw_cosine=x['raw_cosine']))
        for s in ['100','250','500']:
            t=ev[m][s]['train_controlled'];v=ev[m][s]['valid_controlled'];gap.append(dict(method=m,update=s,train_num_F1=t['numbers']['f1'],valid_num_F1=v['numbers']['f1'],train_name_F1=t['controlled_gold_names']['f1'],valid_name_F1=v['controlled_gold_names']['f1'],train_ordinary_CE=t['ordinary_CE'],valid_ordinary_CE=v['ordinary_CE'],train_relation=t['controlled_relations']['correct'],valid_relation=v['controlled_relations']['correct']))
        for c in COHORTS:
            a,b=ev[m]['250'][c],ev[m]['500'][c];trends.append(dict(method=m,cohort=c,ordinary_CE_250=a['ordinary_CE'],ordinary_CE_500=b['ordinary_CE'],number_F1_250=a['numbers']['f1'],number_F1_500=b['numbers']['f1'],name_F1_250=a['controlled_gold_names']['f1'],name_F1_500=b['controlled_gold_names']['f1']))
    csvwrite(ctx.out/'train_valid_gap.csv',gap);csvwrite(ctx.out/'late_trends.csv',trends)
    semantic=[dict(method=m,cohort=c,chrF=ev[m]['500'][c]['chrF'],BLEU4=ev[m]['500'][c]['BLEU4'],ROUGE_L=ev[m]['500'][c]['ROUGE_L'],ordinary_CE=ev[m]['500'][c]['ordinary_CE'],raw_cosine=ev[m]['500'][c]['raw_cosine']) for c in ['valid_controlled','valid_natural'] for m in METHODS]
    csvwrite(ctx.out/'semantic_500.csv',semantic)
    repeat_final=[x for x in repetition if x['update']==500 and x['cohort'] in ['valid_controlled','valid_natural']]
    report=f'''# A2 严格泛化对照：500 更新初筛

实测：三个方法均完成 500 次更新。普通 CE 有有限验证收益；关键位置加权没有形成全面优势。最突出的现象是受控训练/验证差距，同时训练本身尚未接近完整 SONAR 的关键事实恢复水平。500 更新不能作为已充分收敛或 A2 方法无效的证据。本轮没有继续训练，也未加载 test。

## 1. 公平性与实际执行

原 next_round 三个配置的共同字段已在 prepare 中核查，复用其原始 500 更新基础计划和初始化。独立目录保存本轮新代码、原代码快照、配置、实际序列与 checkpoint；旧输入和源码的逐项哈希复核在 integrity.json，历史6配置原始及便携checkpoint哈希复核在historical_checkpoint_integrity.json。A2 单步、4 层、宽度256、相同 PCA 与 128/128/256/512 布局、FP16 实际根载荷32768字节。共享模型3965440参数另计，不混入根字节数。

相同 AdamW、学习率0.0002、weight_decay0.01、grad_clip1、seed0、500次优化更新。V 仅向量损失；CE/WCE 均向量损失加0.05文本损失。关键权重5，普通权重1，padding及语言控制位置0，EOS1。类别可重叠，关键 token 只加权一次。所有训练更新真实前缀最大误差0，恢复器梯度有限，Decoder无梯度且参数未更新。

每次4根/256句；两种CE每句均参与、Decoder microbatch8，共32批累计后一次优化。每批先求加权CE分子，再除以本次256句有效权重总量，使用精确VJP累积回恢复器；没有按microbatch均值简单平均，也没有8句抽样降级。CPU不等长microbatch测试与GPU真实Decoder梯度核查均通过（preflight/gradient_acceptance.json）。同一评估同时保存普通及加权CE，不能横向把二者各自训练目标值当成相同量。

三个方法初始化哈希：`{res['A2-V']['actual_hashes']['initial_tensor_sha256']}`。
基础batch哈希：`{res['A2-V']['actual_hashes']['base_batch_sequence_sha256']}`。
实际输入根序列哈希：`{res['A2-V']['actual_hashes']['input_root_sequence_sha256']}`。
两种CE实际文本监督序列哈希：`{res['A2-CE']['actual_hashes']['actual_text_supervision_sequence_sha256']}`。
V具有相同计划文本顺序，但无文本损失，其实际CE序列为空；不伪称V也有文本监督。基础顺序与文本顺序使用独立随机数源，冻结共享计划后训练不再重新抽取。

## 2. 数据覆盖与受控重复

固定策略不搜索混合比例、不扩充受控数据。实际377个自然更新/123个受控更新，即自然75.4%、受控24.6%；单次更新来自一个来源，三者完全一致。自然96512句次，受控31488句次。

CE/WCE均监督128000句次、2120211个有效CE token（含EOS、不含padding/控制位置），唯一位置82304、唯一原文82038。位置重复45696次，原文重复45962次。自然唯一81792/294976个可用于完整根训练的位置（27.73%）；全部自然train有454144句，其中159168句未进入当前完整根候选集合，不能把批内全部CE当作全数据覆盖。受控唯一512/512。每个已参与向量监督的位置都参加CE，没有仅向量的遗漏样本。V有相同82304个向量位置、CE为0。

受控平均每可用位置61.5句次，自然平均0.3272句次；受控相对抽样强度约188倍。受控按位置重复30976句次，自然按位置重复14720句次。CPU重放相同计划确认：512个受控位置实际只有393种原文，本轮不同原文393、按原文重复31095句次；自然不同原文81645、按原文重复14867句次。受控各已见位置抽取51—66次，自然1—5次，明细在literal_coverage_summary.json与逐更新literal_coverage_replay.jsonl。该失衡是当前固定配方的属性，足以提示记忆训练模板风险；不能根据本轮三个损失的差异独立证明它是泛化瓶颈的原因。逐更新根数、句数、唯一覆盖、重复与token累计全部保存在各方法coverage.jsonl。加权token总质量另列，不与原始token数混淆。

受控valid128条的实体、编号、事实元组与train512条交集均0，表面模板ID不同；双方仍是同6类关系，因此这里只评估新实体/编号/事实组合及模板，不能宣称新关系类型或多跳组合泛化。训练自然监控256句和受控128句在输出出现前固定。自然valid沿用历史固定256句，数字参考只有16个；全量8640句valid仅评估向量，未全量生成。现有自然valid曾用于历史设计，不是全新盲测集。

## 3. 同检查点实测

以下固定500更新受控valid结果（完整SONAR及PCA补零为共享未训练对照）（数字/实体额外项指各句预测相对参考的新增错误项总数）：

{table(compact)}

自然valid500更新：

{table(natural)}

完整SONAR与PCA补零对照保存在preflight。受控完整SONAR数字F1=0.9960、编号21/21、关系98/128；自然完整SONAR数字F1=0.9697。完整SONAR本身并非完美，关系解析器也保守，因此不能将自动关系分数视为人工语义准确率。自然姓名及否定采用规则候选统计，未人工逐句标注；自然关系准确率标为NA。

所有0/100/250/500检查点、所有来源的完整指标在same_checkpoint_metrics.csv；关系分项在relation_families.csv，普通/加权CE、各类关键token NLL、BLEU/chrF/ROUGE、原始向量相似度均保留。paired_predictions.jsonl共3072个“检查点×句子”配对记录（含9216条方法预测），含三方法、完整SONAR、PCA补零；没有删负例。paired_changes.csv逐类列出增加正确、丢失正确及新增错误，selected_examples.jsonl按固定位置抽取收益和退化实例。

500更新其他语义指标（同一评估器）：

{table(semantic)}

事后描述性退化检查（未用于训练或配置选择）：将输出按单词/标点切分，任一4-token片段出现至少4次记为重复，同时另计同一字符连续24次；这不是人工语义标签。完整SONAR也有个别生成退化，所有方法及对照采用同一规则。逐检查点结果见generation_repetition.csv：

{table(repeat_final)}

## 4. 四个问题的回答

1. **普通CE是否改善未见记忆？实测有小幅改善，尚不足以称为可靠恢复。** 受控数字F1从V的0.1912到0.2016，新姓名F1从0.1059到0.1275，编号从3/21到4/21，关系从9/128到10/128。单位F1从0.4860到0.5686、额外单位从17到9；否定从21/22到22/22。自然数字命中仍是8/16，但新增数字从5到3，F1从0.5517到0.5926。样本和单seed限制下不声称统计显著。

2. **加权CE是否进一步改善关键事实？有选择性收益，无全面优势。** 相比普通CE，受控数字F1从0.2016到0.2186、命中25到27、新增96到93；但编号仍4/21、关系仍10/128，姓名F1降至0.1176，额外姓名234到244；单位F1从0.5686降至0.4854，额外单位9到14。修改关系三者均0/21，没有解决。自然数字新增3到5、F1降回0.5517。

3. **收益是否被新增错误或语义退化抵消？不能给出单一净收益结论。** 普通CE对多个事实指标一致改善，但还有大量错误数字/姓名，部分句子仍出现循环重复等退化。相对PCA补零，CE数字命中15→25，同时额外错误数字39→96，精确率0.2778→0.2066；F1提高不能代替新增错误审查。WCE的数字收益伴随姓名和单位退化。完整字符/词重叠、说话人、向量指标和逐句变化都留在交付表，未用一个加权总分掩盖取舍。在没有预设业务代价权重前，不宣布WCE优胜。

4. **训练好验证差，还是训练不足？两者证据并存，不能二选一。** WCE训练姓名F1=0.7735而valid=0.1176；训练关系54/128而valid10/128，说明明显泛化差距。但训练数字仅0.5313、编号5/22，离完整SONAR很远，不能称“训练已经学好”。固定训练受控监控250→500三方法普通CE均下降，姓名/事实继续改善；验证改善很小且指标波动；三方法受控验证普通CE在250→500均上升，CE的验证chrF由41.26降至38.22，WCE由41.03降至36.94，显示后半程存在泛化退化。详见下表和曲线。训练目标仍未充分优化、受控过采样及模板迁移是待验证解释；本轮没有隔离它们，也不能据此认定压缩表示不可恢复。

{table(gap)}

## 5. 训练曲线、成本与下一步

![固定检查点曲线](curves.png)

{table(costs)}

训练时间为同步CUDA实际训练循环计时，包括数据准备和梯度计算，不含定期评估/模型加载；评估单列。峰值为PyTorch allocated，含驻留冻结SONAR Decoder，不等于整卡占用，也不等于恢复器部署显存。恢复成本为真实根反序列化+传输+A2+逆PCA（20次、预热3次），不含SONAR自由生成；相同结构微秒级测量波动不能作为架构优势。三方法总实际训练约27.8分钟，使用当时确认空闲的GPU0；任务结束所有本轮训练进程退出，不启动任何占卡/保活程序。

建议优先保留普通CE作为下一轮参照，WCE保留负结果及数字局部收益，不扩大结构或换压缩器。valid在250步偏好较低CE与较高chrF，在500步某些事实指标更高，属于选择取舍；未预注册单一综合选择指标，因此CE250只能作为事后提出的候选检查点，不能宣称已选出最优配方。当前应优先审查受控重复、模板迁移与验证早停目标，证据不支持直接把训练延长作为首选，更不支持更换压缩表示。若之后获准延长，应先预注册有限的相同更新预算并继续共享基础计划，观察训练数字/编号是否仍提升、valid是否跟随，不能只看teacher forcing。表中extra500为最近100更新平均成本推算，CE/WCE约再14分钟/方法，加评估另计；这只是时间估计，不承诺质量，也没有自动启动续跑。受控重复需独立实验验证，可在后续只改变混合比例或统一扩充train，并继续锁住valid/test边界；不要与本轮损失差异混为一因。

本轮只比较新版全句CE配方下的损失差异。**没有证明上一轮失败由CE覆盖不足造成**；必须之后另做相同初始化/batch/更新下“8句抽样 vs 256句全监督”的单因素实验。本轮不执行该扩展。

## 6. 交付与复现

RUN：`{ctx.run}`。新代码：`{ctx.root}/improvements/a2_generalization_20261130`。所有大模型和训练checkpoint仅留本地，不纳入审阅包。actual config、共享顺序、token权重审计、梯度核查、训练日志、逐例预测、覆盖、成本、源码与复现命令均保留；复现方法见代码README及reproduce.sh。复现必须新建RUN、重新确认可用GPU，避免覆盖已有训练。
'''
    (ctx.out/'report.md').write_text(report);shutil.copy2(ctx.out/'report.md',ctx.run/'report.md');shutil.copy2(ctx.out/'curves.png',ctx.run/'curves.png')
    return dict(updates_each=500,methods=METHODS,all_matched=True,test_loaded=False,report=str(ctx.out/'report.md'),paired_records=len(paired))

def plot_curves(out,ev):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(14,8));colors=['#3765ac','#da7a22','#259b83'];ss=[0,100,250,500]
    for m,col in zip(METHODS,colors):
        for c,ls in [('train_controlled','--'),('valid_controlled','-')]:
            label=m+(' train' if ls=='--' else ' valid')
            for a,key in [(ax[0,0],('numbers','f1')),(ax[0,1],('controlled_gold_names','f1'))]:a.plot(ss,[ev[m][str(s)][c][key[0]][key[1]] for s in ss],ls+'o',color=col,label=label)
            ax[0,2].plot(ss,[ev[m][str(s)][c]['ordinary_CE'] for s in ss],ls+'o',color=col,label=label)
        ax[1,0].plot(ss,[ev[m][str(s)]['valid_controlled']['identifier_exact']['hit']/21 for s in ss],'-o',color=col,label=m)
        ax[1,1].plot(ss,[ev[m][str(s)]['valid_controlled']['numbers']['extra'] for s in ss],'-o',color=col,label=m)
        ax[1,2].plot(ss,[ev[m][str(s)]['valid_natural']['chrF'] for s in ss],'-o',color=col,label=m)
    for a,title in zip(ax.flat,['Controlled number F1','Controlled name F1','Controlled ordinary CE (same evaluator)','Valid unseen identifier recall','Valid extra numbers (lower better)','Natural valid chrF']):
        a.set_title(title);a.set_xlabel('Optimizer updates');a.grid(alpha=.25);a.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'curves.png',dpi=180);plt.close(fig)
