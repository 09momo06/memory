import csv,tarfile,shutil
from .common import *

def execute(ctx):
    report=latest(ctx.run,'first_report');aggregate=list(csv.DictReader(open(report/'aggregate_counts_and_micro_F1.csv')));directions=list(csv.DictReader(open(report/'direction_counts_all_metrics.csv')))
    natural=[{k:r[k] for k in ['condition','method','roots','number_hit','number_ref','number_extra','entity_micro_F1','entity_extra','mean_chrF']} for r in aggregate if r['checkpoint']=='500' and r['condition'].startswith('natural') and r['method'] in ['old512_500','new4096_500']]
    counts=[{k:r[k] for k in ['condition','metric','roots','改善','持平','退化','NA','median_raw_delta']} for r in directions if r['checkpoint']=='500' and r['condition'].startswith('natural') and r['metric'] in ['number_F1','chrF','entity_F1']]
    text=(report/'report.md').read_text()+'\n## 自然回归实测补表\n\n'+table(natural)+'\n\n'+table(counts)+'\n\n自然姓名为规则候选，chrF下降属于文本相似度变化，不能未经人工审阅宣布真实语义全面退化。新8根来自8个不同valid对话，与旧4回归对话互斥；支持事实关系仍待人工审阅。\n'
    (ctx.out/'report.md').write_text(text);shutil.copy2(ctx.out/'report.md',ctx.run/'stage1_complete_report.md')
    readme='''# 独立多根评测与后续实验复现\n\n第一阶段完整报告为stage1_complete_report.md，阶段1训练更新0。代码在improvements/dmem_followup_20261206，frozen为只读历史实现副本。所有旧RUN未修改。后续代码部分已准备，实际完成状态以manifest.jsonl和各stage/status.json为准，不以源文件存在认定实验完成。\n\n## 环境\n\n项目/home/lj/wtr/dmem，Python .conda/envs/dmem/bin/python，GPU2的UUID记录在各stage/gpu_before.json。共享大模型不打包；路径、SHA、库版本和checkpoint清单分别在shared_model_asset_hashes.json、library_versions.json及inventory。布局128/128/256/512，每根实际32768字节。输入缓存含root.fp16、原文、SONAR原向量及PCA目标，读取侧恢复器仅用root.fp16。\n\n## 复现入口\n\n在项目根设置XDG_CACHE_HOME=/home/lj/wtr/dmem/.cache、CUDA_VISIBLE_DEVICES为经过确认的可用卡及CUDA_DEVICE_ORDER=PCI_BUS_ID。使用本RUN路径调用：\n\n```bash\n.conda/envs/dmem/bin/python -m improvements.dmem_followup_20261206.run --stage evaluate --project-root /home/lj/wtr/dmem --run-dir /home/lj/wtr/dmem/runs/dmem_followup/20261206_232518 --device cuda:0\n.conda/envs/dmem/bin/python -m improvements.dmem_followup_20261206.run --stage first_report --project-root /home/lj/wtr/dmem --run-dir /home/lj/wtr/dmem/runs/dmem_followup/20261206_232518 --device cpu\n```\n\n相同设备/输入/模型/评分哈希的逐根输出按清单复用；更换设备会生成新缓存，需要整批重评。后续串行入口continue_section4.sh只跳过已PASS的阶段；已有checkpoint的训练入口拒绝静默重启。每配置最多500更新或1800秒同步训练墙钟，工程GPU检查亦计入本轮训练预算。\n\n开发集有32个独立受控根、8个新自然根和4个旧自然根。选择集和最终确认集尚未解码，不在本审阅包中包含其原文。其生成规则、种子和文件哈希保留在prepare清单，可在服务器复现。支持正确/支持错误/待审为规则证据，非人工标签。\n'''
    (ctx.run/'README.md').write_text(readme)
    repairs=[dict(stage='section4_preflight',device='cpu',error='CPU PCA/FP16 bytes compared with historicalGPU bytes',repair='CPU check now reports both hashes; trueGPU training still enforces exact byte identity perupdate',optimizer_updates_wasted=0),dict(stage='section4_rank_validation_prepare',device='cpu',error='Unseen payment surface uses sent; negation flip lacked this verb',repair='Added did not send and regenerated frozen dev pairs before any ranking training',optimizer_updates_wasted=0)]
    write(ctx.run/'engineering_repairs.json',repairs)
    chosen=set()
    for stage in ['inventory','prepare','encode','smoke','evaluate','first_report','controlled_report']:
        folder=latest(ctx.run,stage)
        for f in folder.rglob('*'):
            if f.is_file() and f.suffix not in ['.pt','.npy'] and not f.name.startswith(('selection_roots','locked_confirmation_roots')):chosen.add(f)
    for x in rows(latest(ctx.run,'evaluate')/'case_manifest.jsonl'):chosen.add(Path(x['path']))
    for x in rows(latest(ctx.run,'encode')/'input_manifest.jsonl'):
        chosen.update(f for f in Path(x['folder']).iterdir() if f.is_file())
    chosen.update(f for f in (ctx.root/'improvements/dmem_followup_20261206').rglob('*') if f.is_file() and f.suffix in ['.py','.sh','.md','.json'])
    chosen.update(f for f in ctx.run.iterdir() if f.is_file() and f.suffix in ['.json','.md'])
    chosen.add(ctx.root/'AGENT_DMEM_后续实验执行书_2026-12-06.md');chosen.add(ctx.out/'report.md')
    bundle=ctx.run/'stage1_review_bundle.tar.gz'
    assert not bundle.exists()
    with tarfile.open(bundle,'w:gz',compresslevel=5) as tar:
        for f in sorted(chosen):tar.add(f,arcname=str(f.relative_to(ctx.root)),recursive=False)
    result=dict(report=str(ctx.run/'stage1_complete_report.md'),bundle=str(bundle),bundle_bytes=bundle.stat().st_size,bundle_sha256=sha(bundle),files=len(chosen),contains_large_model_weights=False,selection_locked_text_included=False)
    write(ctx.out/'delivery_manifest.json',result);return result
