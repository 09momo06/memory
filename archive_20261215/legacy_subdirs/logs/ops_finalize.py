"""Validate only OPS outputs and render the five requested data-only answers."""
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from ops import OPS
from ops_model import RestorerP
from entity import entity_recall, split_speaker

root=Path.cwd()
R=root/'results/ops'
training=json.loads((R/'training_validation.json').read_text())
main=json.loads((root/'results/e1_main_cold.json').read_text())
rows=[]
reference=json.loads((root/'data/test_sents.json').read_text())
meta=np.load(root/'data/test_meta.npy')
speakers={}
for b,(ci,_) in enumerate(meta):
    speakers.setdefault(int(ci),set()).update(split_speaker(reference[b*16+i])[0] for i in range(16))
for op in OPS:
    baseline=json.loads((R/f'e1_{op}_none.json').read_text())
    restored=json.loads((R/f'e1_{op}_cold.json').read_text())
    decoded=json.loads((R/f'dec_ops_{op}_cold.json').read_text())
    assert baseline['n_blocks']==restored['n_blocks']==846
    assert math.isfinite(restored['consistency_err']) and restored['consistency_err']<1e-3
    assert len(restored['traj'])==8
    assert restored['traj'][-1]==[restored['cos'],restored['top1']]
    for mode in ('none','cold'):
        d=torch.load(R/f'restored_{op}_{mode}.pt',map_location='cpu',weights_only=True)
        assert d['x'].shape==(846,16,1024) and torch.isfinite(d['x']).all()
        assert d['blocks']==list(range(846))
    ck=torch.load(root/f'ckpt/ops/{op}.pt',map_location='cpu',weights_only=True)
    assert ck['op']==op and ck['K']==8
    assert (ck['args']['steps'],ck['args']['bs'],ck['args']['lr'])==(15000,256,0.0003)
    model=RestorerP()
    model.load_state_dict(ck['model'],strict=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    del model,ck
    predfile=R/f'predictions_ops_{op}_cold.jsonl'
    if predfile.exists():
        preds=[json.loads(line) for line in predfile.read_text().splitlines()]
        assert len(preds)==decoded['n_sent']==13536
        assert [p['sentence_index'] for p in preds]==list(range(13536))
        assert all(p['ref']==reference[p['sentence_index']] for p in preds)
        recomputed=entity_recall([p['ref'] for p in preds],[p['hyp'] for p in preds],[speakers[int(meta[p['block'],0])] for p in preds])
        assert all(decoded[k]==v for k,v in recomputed.items())
    assert decoded['n_sent']==13536 and (R/f'samples_ops_{op}_cold.txt').stat().st_size>0
    assert all(math.isfinite(decoded[k]) for k in ['BLEU4','ROUGE_L','chrF','num_recall','name_recall','speaker_swap'])
    rows.append({'op':op,'none_top1':baseline['top1'],'cold_top1':restored['top1'],'gain_percentage_points':round((restored['top1']-baseline['top1'])*100,4),'consistency_err':restored['consistency_err'],'text':decoded,'training':training['operators'][op]})
ranked=sorted(rows,key=lambda x:x['cold_top1'],reverse=True)
best_gain=max(rows,key=lambda x:x['gain_percentage_points'])
by_op={r['op']:r for r in rows}
svd_none=by_op['svd']['none_top1']
svd_cold=by_op['svd']['cold_top1']
closest=min((r for r in rows if r['op']!='svd'),key=lambda r:abs(r['cold_top1']-svd_cold))
exceed=[{'op':r['op'],'cold_top1':r['cold_top1']} for r in rows if r['cold_top1']>svd_none]
protected=json.loads((R/'protected_main_manifest.json').read_text())
changed=[]
for name,saved in protected.items():
    p=root/name
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    if p.stat().st_size!=saved['size'] or h.hexdigest()!=saved['sha256']: changed.append(name)
assert not changed, f'Protected main files changed: {changed}'
report={'passed':True,'timestamp':datetime.datetime.now().astimezone().isoformat(),'ranked':ranked,'largest_gain':{'op':best_gain['op'],'gain_percentage_points':best_gain['gain_percentage_points']},'merge_adj_vs_main':{'single_top1':by_op['merge_adj']['cold_top1'],'multilevel_top1':main['top1'],'difference_percentage_points':round((by_op['merge_adj']['cold_top1']-main['top1'])*100,4)},'closest_to_svd':{'op':closest['op'],'cold_top1':closest['cold_top1'],'svd_cold_top1':svd_cold,'absolute_gap':round(abs(closest['cold_top1']-svd_cold),6)},'svd_none_top1':svd_none,'exceeding_svd_none':exceed,'protected_main_files_unchanged':True,'protected_main_file_count':len(protected),'optional_none_text_decoding_executed':False,'maximum_consistency_err':max(r['consistency_err'] for r in rows)}
(R/'final_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
report=json.loads((R/'final_validation.json').read_text())
lines=['## 结果摘要','','1. 按还原后 Top-1 从高到低排序：','','| 算子 | 不还原 Top-1 | 还原 Top-1 | 增益（百分点） |','|---|---:|---:|---:|']
for r in report['ranked']: lines.append(f"| {r['op']} | {r['none_top1']:.4f} | {r['cold_top1']:.4f} | {r['gain_percentage_points']:+.2f} |")
lines += ['',f"2. 各算子还原增益见上表；最大增益为 {report['largest_gain']['op']}：{report['largest_gain']['gain_percentage_points']:+.2f} 个百分点。",'',f"3. merge_adj 单层模型 Top-1={report['merge_adj_vs_main']['single_top1']:.4f}；主实验多层模型={report['merge_adj_vs_main']['multilevel_top1']:.4f}；相差 {report['merge_adj_vs_main']['difference_percentage_points']:+.2f} 个百分点。",'','4. select_fl 与 merge_adj 的还原文本指标（同13536句）：','','| 算子 | BLEU-4 | 专名召回 | 换人率 |','|---|---:|---:|---:|']
for op in ['select_fl','merge_adj']:
    d=next(r['text'] for r in report['ranked'] if r['op']==op)
    lines.append(f"| {op} | {d['BLEU4']:.2f} | {d['name_recall']*100:.2f}% | {d['speaker_swap']*100:.2f}% |")
c=report['closest_to_svd']
lines += ['',f"5. 除svd本身外，最接近svd还原Top-1的算子是 {c['op']}：{c['cold_top1']:.4f}，svd还原为 {c['svd_cold_top1']:.4f}，绝对差 {c['absolute_gap']:.6f}。svd不还原Top-1={report['svd_none_top1']:.4f}。"]
if report['exceeding_svd_none']:
    lines += ['超过svd不还原Top-1的还原结果：'+', '.join(f"{r['op']}={r['cold_top1']:.4f}" for r in report['exceeding_svd_none'])+'。']
else: lines += ['没有算子的还原Top-1超过svd的不还原Top-1。']
lines += ['',f"一致性误差最大值：{report['maximum_consistency_err']:.8g}，全部小于1e-3。主实验保护清单中{report['protected_main_file_count']}个文件SHA256均未改变。",'','可选的不还原文本解码未运行；7组还原解码均完成。']
summary='\n'.join(lines)+'\n'
with (R/'summary_ops.md').open('a') as f: f.write('\n'+summary)
with (R/'RUNLOG_OPS.md').open('a') as f:
    f.write('\n### [步骤7] 汇总与最终验收\n\n命令：python summarize_ops.py；python logs/ops_finalize.py。验收：向量、模型、文本指标、逐句实体统计、主实验文件保护检查通过；图表等待视觉复核。\n\n'+summary)
(R/'OPS_COMPLETE').write_text(report['timestamp']+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
