import shutil
from .common import *

def flatten(r):
    x=r['metrics'];l=x['legacy'];sem=x.get('semantic',{});z={k:r[k] for k in ['model','update','cohort']};z.update(n=l['n_sentences'],ordinary_CE=x.get('ordinary_CE'),chrF=l['chrF'],BLEU4=l['BLEU4'],ROUGE_L=l['ROUGE_L'],legacy_number_F1=l['numbers']['f1'],legacy_number_extra=l['numbers']['extra'],speaker_accuracy=l['speakers']['speaker_acc'])
    for c in ['entities','numbers','units']:
        for f in ['hit','reference','extra','f1']:z[c+'_'+f]=sem.get(c,{}).get(f)
    for k in ['supported_fact_correct','supported_fact_wrong','pending_review']:z[k]=sem.get(k)
    z.update(identifier_hit=sem.get('identifier_exact',{}).get('hit'),identifier_reference=sem.get('identifier_exact',{}).get('reference'))
    for k,v in x['intrusions'].items():z[k]=v if sem else None
    return z

def execute(ctx):
    prep=latest(ctx.run,'prepare');enc=latest(ctx.run,'encode');val=latest(ctx.run,'validate');cfg=read(enc/'actual_config.json');eng=read(val/'gradient_acceptance.json');protected={p:sha(Path(p))==v for p,v in read(prep/'protected_inputs.json').items()};assert all(protected.values());write(ctx.out/'preservation_verification.json',protected)
    fits=sorted((ctx.run/'fit').glob('*/result.json'));evals=sorted((ctx.run/'evaluate').glob('*/evaluation_manifest.json'));status='READY_WAITING_FOR_AVAILABLE_GPU';result=None
    report=f'''# 4096位置受控实例多样性实验状态

实际状态：**工程准备及CPU验收完成，GPU训练尚未开始，优化更新0。** 不将准备状态写成实验结果。

显式Data适配器已实际读取4096位置、3977种原文，并验证位置4095可达，排除旧512静默回退。3584条新增文本已用原SONAR编码，原512条向量直接复用、逐项完全相同。原训练统计量和PCA哈希保持不变，未拟合任何统计量。

初始化哈希 `{cfg['initial_tensor_sha256']}` 与旧A2-CE一致。来源计划377自然/123受控，全部自然根序列相同；123个受控更新的root变化文件已保留。基础计划哈希 `{cfg['base_batch_sequence_sha256']}`，计划文本监督序列哈希 `{cfg['planned_text_sequence_sha256']}`。

普通CE权重0.05、同AdamW/学习率0.0002、4层256宽单步A2、PCA128/128/256/512布局、32768字节根预算全部保持。每更新256句全量CE，microbatch8分32批累计后一次优化；11句与8+3不等长microbatch的普通CE梯度相对误差{eng['unequal_microbatch_gradient_relative_error']:.6g}，全256句仅文本梯度范数{eng['text_only_model_gradient_norm']:.6g}，Decoder冻结且没有梯度，验收优化更新0。当前验收设备为{eng['device']}，不能冒充已完成GPU验收。

干预包含训练实体池扩大、事实组合变化及日期日数多样化，保留原512位置并追加3584条新例；共4096位置、3977种原文。保持原6个模板和来源比例。不能把未来结果归因于单纯样本数量。

固定评测输入已保存：原自然valid256、原controlled valid128、冻结四组各64、共享自然训练监控256、原受控训练监控128、新增受控训练监控128，共1152句。规则已在新模型输出前冻结，保留支持正确/支持错误/待审。旧checkpoint将在与新模型相同GPU、float32、beam5、batch16、max_seq_len128下重新解码；不会把历史CPU四组预测混入方法比较。每叶、每关系及逐例差异均已实现输出。

训练限制为500更新或1800秒同步GPU训练计时，先到停止；checkpoint0/100/250/500，触及时限额外保存实际终点，不自动延长。仅训练这一份配置，从相同初始化开始，不接旧250/500继续训练。

当前三张GPU的空闲显存均低于所需容量。代码在GPU阶段开始前只读检查所选GPU，至少8GiB空闲才执行；不会启动显存预留、占卡或保活程序，不会终止现有VLLM进程。用户已确认暂时没有其他可用计算资源，因此当前无法产生训练日志、100/250/500新checkpoint或旧/新同检查点评测结论。

五个研究问题（新实体/编号、错误新增、常量回填、自然退化、训练与验证差距）均仍为**未验证**，不复用旧诊断冒充本次训练结果。暂不能给出基于新结果的数据/预算决策。

实际配置：`{enc}/actual_config.json`；编码与对齐清单：`{enc}/encoding_manifest.json`；CPU梯度验收：`{val}/gradient_acceptance.json`；固定评价输入：`{val}/evaluation_inputs`。代码：`{ctx.root}/improvements/a2_instance_diversity_20261201`。可用GPU出现后运行run_when_available.sh，脚本不等待、不占卡，先做GPU验收，再执行唯一训练与同设备评估。
'''
    if fits:
        fit=latest(ctx.run,'fit');result=read(fit/'result.json');status='TRAINED_PENDING_EVALUATION';report=f"# 4096位置实例多样性实验\n\n实际训练{result['updates']}更新，停止原因{result['stop_reason']}，同步GPU训练{result['training_gpu_seconds']:.2f}秒，峰值allocated {result['peak_allocated_bytes']/2**30:.3f}GiB（含冻结Decoder）。初始化与旧CE相同；仅训练本配置。\n\n"
    if evals:
        ev=latest(ctx.run,'evaluate');manifest=read(ev/'evaluation_manifest.json');data=rows(ev/'metrics.jsonl');csvwrite(ctx.out/'same_checkpoint_metrics.csv',[flatten(r) for r in data]);write(ctx.out/'evaluation_manifest.json',manifest)
        for key in ['per_leaf','per_relation']:
            records=[]
            for r in rows(ev/(key+'.jsonl')):
                z=flatten(r);z.update({k:v for k,v in r.items() if k not in ['model','update','cohort','metrics']});records.append(z)
            csvwrite(ctx.out/(key+'.csv'),records)
        ps=rows(ev/'predictions.jsonl');lookup={(p['model'],p['update'],p['cohort'],p['row_id']):p for p in ps};paired=[]
        for p in ps:
            if p['model']!='new4096':continue
            k=('old512',p['update'],p['cohort'],p['row_id']);o=lookup[k];paired.append(dict(update=p['update'],cohort=p['cohort'],row_id=p['row_id'],reference=p['ref_row'],old=o,new=p,SONAR_full=lookup[('SONAR_full',0,p['cohort'],p['row_id'])]['hyp'],PCA_zero=lookup[('PCA_zero',0,p['cohort'],p['row_id'])]['hyp'],human_review_status='PENDING_HUMAN_REVIEW'))
        jsonl(ctx.out/'paired_predictions.jsonl',paired)
        terminal=max(manifest['paired_checkpoints']);last=[flatten(r) for r in data if r['update']==terminal and r['model'] in ['old512','new4096'] and (r['cohort'].startswith('valid') or r['cohort'].startswith('diag'))]
        short=[{k:r[k] for k in ['model','cohort','chrF','entities_f1','entities_extra','numbers_f1','numbers_extra','identifier_hit','supported_fact_correct','supported_fact_wrong','pending_review','unexpected_original512_entity_sentences','unexpected_any4096_entity_sentences','wrong_training_June12_July18_pair_sentences']} for r in last]
        report+=f"同设备同精度重新评估旧新模型，配对检查点{manifest['paired_checkpoints']}。以下为最后共同检查点{terminal}；支持正确/错误/待审均为自动闭合语法证据，不是人工准确率。每组仅一个诊断根，不宣称统计显著。\n\n"+table(short)+"\n\n"
        from .reporting import make_report
        report += make_report(ctx,fit,ev,data,result)
        status='COMPLETE' if result and result['updates']==500 else 'BUDGET_STOPPED_WITH_MATCHED_PARTIAL_RESULTS'
    (ctx.out/'report.md').write_text(report);shutil.copy2(ctx.out/'report.md',ctx.run/'report.md');(ctx.run/'current_state.json').write_text(json.dumps(dict(status=status,updates=result['updates'] if result else 0,report=str(ctx.out/'report.md'),GPU_training_started=bool(result),no_unrequested_experiments=True),ensure_ascii=False,indent=2))
    return dict(status=status,updates=result['updates'] if result else 0,report=str(ctx.out/'report.md'))
