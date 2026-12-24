"""PCA experiment checks and the eight-operator report; no model/method changes."""
import datetime,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch

R=Path('results/pca')
OPS=['merge_adj','merge_fixed','merge_global','dct','random','select_fl','svd']
def stamp():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(name,d):(R/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def record(s):
 with (R/'RUNLOG_PCA.md').open('a') as f:f.write('\n'+s+'\n')
def load(p):return json.loads(Path(p).read_text())
step=sys.argv[1]
if step=='prepare':
 assert not R.exists() and not Path('ckpt/pca/single.pt').exists() and not Path('data/ops/pca.npz').exists()
 R.mkdir();Path('ckpt/pca').mkdir(parents=True,exist_ok=True)
 protected=set(Path('data').glob('*.npy'))|set(Path('data/ops').glob('*.npy'))
 for directory in ('results','ckpt'):
  protected.update(p for p in Path(directory).rglob('*') if p.is_file() and not p.is_relative_to(R))
 # Preserve original and newly uploaded experiment source files exactly.
 sources=[Path(n) for n in ['ops.py','common.py','ops_model.py','tree_ops.py','pca_mem.py','pca_model.py','pca_baseline.py','test_pca.py','train_pca.py','eval_pca.py','decode_eval.py','entity.py','AGENT_PCA.md']]
 protected.update(sources)
 manifest={str(p):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(protected)}
 save('protected_manifest.json',manifest)
 record('# PCA 单层训练与8算子比较\n\n开始：'+stamp()+'\n\n用户2026-11-25最新授权：空闲GPU时直接训练，忽略累计方差和Top-1决策门槛；完成拟合、基线、30000步训练、评测及文本解码。使用GPU0（PCI 38:00.0），conda dmem，训练完成释放GPU，不使用占卡程序。make_pca.py不存在，直接使用pca_mem.py。实验源码不修改。CPU运行现有单测以避免test_pca.py目前的GPU设备混用问题。输出只写新PCA目录和logs/pca_*。保护已有'+str(len(manifest))+'个文件SHA256。\n\n参数：train_pca.py --steps 30000 --out ckpt/pca/single.pt（默认bs=256、lr=3e-4、每500步验证）。这是现有单层PCA训练和原验证loss选模，记录原SONAR cos作为最终比较指标。旧7算子单层模型为15000步，本次PCA为30000步，训练预算并不相同。')
 print('protected',len(manifest),'files',flush=True)
elif step=='fit':
 from pca_mem import load as pcaload,report
 p=pcaload();assert p['U'].shape==(1024,1024) and p['lam'].shape==(1024,) and p['mu'].shape==(1024,)
 assert all(np.isfinite(x).all() for x in p.values()) and (p['lam']>0).all()
 mu=np.load('data/mu.npy');err=float(np.max(np.abs(p['mu']-mu)))
 assert np.allclose(p['mu'],mu,atol=1e-7,rtol=1e-5),'PCA/data means differ; coordinate conversion assumes same mean'
 d={'passed':True,'fit_samples':len(np.load('data/train_emb.npy',mmap_mode='r')),'variance_ratio':report(p),'pca_mu_vs_data_mu_max_abs_error':err,'variance_threshold_ignored_by_user':True}
 save('fit_validation.json',d);record('### 拟合完成 '+stamp()+'\n\n命令：python pca_mem.py data/train_emb.npy data/ops/pca.npz\n\n```json\n'+json.dumps(d,ensure_ascii=False,indent=2)+'\n```')
elif step=='baseline':
 d=load(R/'pca_none.json');assert d['n_blocks']==846 and d['n_groups']==208
 assert len(list(R.glob('restored_pca_none_*_m*.pt')))==12
 for p in R.glob('restored_pca_none_*_m*.pt'):
  t=torch.load(p,map_location='cpu',weights_only=True);assert t['x'].shape==(208,16,1024) and torch.isfinite(t['x']).all() and len(t['blocks'])==208
 save('baseline_validation.json',{'passed':True,'n_blocks':846,'n_groups':208,'saved_leaf_files':12,'decision_threshold_ignored_by_user':True})
 record('### 不还原基线完成 '+stamp()+'\n\n命令：python pca_baseline.py\n\n```json\n'+json.dumps(d,ensure_ascii=False,indent=2)+'\n```\n按用户授权，不执行Top-1停止门槛，继续训练。')
elif step=='training':
 from pca_model import RestorerPCA
 log=load('ckpt/pca/single_log.json');assert len(log)==61 and log[-1]['step']==29999
 assert all(math.isfinite(row[k]) for row in log for k in ('train','val','val_base'))
 ck=torch.load('ckpt/pca/single.pt',map_location='cpu',weights_only=True);m=RestorerPCA();m.load_state_dict(ck['model'],strict=True)
 assert ck['K']==8 and ck['levels']==0 and all(torch.isfinite(p).all() for p in m.parameters())
 best=min(log,key=lambda r:r['val'])
 line=Path('logs/pca_single.log').read_text().strip().splitlines()[-1];assert line.startswith('saved best ckpt')
 d={'passed':True,'completed_steps':30000,'best_logged_step':best['step'],'step_indexing':'zero-based original train_pca.py log','best_val':best['val'],'val_base':best['val_base'],'reduction_percent':100*(best['val_base']-best['val'])/best['val_base'],'bs':256,'lr':3e-4,'final_line':line,'checkpoint_strict_load_and_finite':True}
 save('training_validation.json',d);record('### 训练完成 '+stamp()+'\n\n```json\n'+json.dumps(d,ensure_ascii=False,indent=2)+'\n```')
elif step=='eval':
 none=load(R/'e1_pca_none.json');cold=load(R/'e1_pca_cold.json');base=load(R/'pca_none.json')
 assert none['n_blocks']==cold['n_blocks']==846
 assert [none['cos'],none['top1']]==none['x_K']==cold['x_K']==base['single_all']
 assert len(cold['traj'])==8 and cold['traj'][-1]==[cold['cos'],cold['top1']]
 assert math.isfinite(cold['consistency_err']) and cold['consistency_err']<1e-3
 for mode in ('none','cold'):
  t=torch.load(R/f'restored_pca_{mode}.pt',map_location='cpu',weights_only=True)
  assert t['x'].shape==(846,16,1024) and torch.isfinite(t['x']).all() and t['blocks']==list(range(846))
 save('evaluation_validation.json',{'passed':True,'none':none,'cold':cold})
 record('### 单层评测完成 '+stamp()+'\n\n```json\n'+json.dumps({'none':none,'cold':cold},ensure_ascii=False,indent=2)+'\n```')
elif step=='finish':
 from entity import entity_recall,split_speaker
 rows=[]
 for op in OPS:
  n=load(f'results/ops/e1_{op}_none.json');c=load(f'results/ops/e1_{op}_cold.json');text=load(f'results/ops/dec_ops_{op}_cold.json')
  rows.append({'op':op,'none_cos':n['cos'],'none_top1':n['top1'],'cold_cos':c['cos'],'cold_top1':c['top1'],'gain_cos':c['cos']-n['cos'],'gain_top1_pp':100*(c['top1']-n['top1']),'text_cold':text,'training_steps':15000})
 n=load(R/'e1_pca_none.json');c=load(R/'e1_pca_cold.json');text=load(R/'dec_pca_cold.json');text_none=load(R/'dec_pca_none.json')
 rows.append({'op':'pca','none_cos':n['cos'],'none_top1':n['top1'],'cold_cos':c['cos'],'cold_top1':c['top1'],'gain_cos':c['cos']-n['cos'],'gain_top1_pp':100*(c['top1']-n['top1']),'text_cold':text,'text_none':text_none,'training_steps':30000})
 refs=load('data/test_sents.json');meta=np.load('data/test_meta.npy');speakers={}
 for b,(ci,_) in enumerate(meta):speakers.setdefault(int(ci),set()).update(split_speaker(refs[b*16+i])[0] for i in range(16))
 for mode in ('none','cold'):
  dec=load(R/f'dec_pca_{mode}.json');pred=[json.loads(l) for l in (R/f'predictions_pca_{mode}.jsonl').read_text().splitlines()]
  assert len(pred)==dec['n_sent']==13536
  assert [p['sentence_index'] for p in pred]==list(range(13536)) and all(p['ref']==refs[p['sentence_index']] for p in pred)
  ent=entity_recall([p['ref'] for p in pred],[p['hyp'] for p in pred],[speakers[int(meta[p['block'],0])] for p in pred])
  assert all(dec[k]==v for k,v in ent.items())
 for row in rows:assert row['text_cold']['n_sent']==13536
 save('comparison_8ops.json',{'scope':'846 full LoCoMo blocks / 13536 sentences','rows':rows,'pca_fit':load(R/'fit_validation.json'),'pca_training':load(R/'training_validation.json'),'budget_note':'Previous seven operators: 15000 steps; PCA: 30000 steps. Different network conditioning; not a strictly equal-training-budget comparison.'})
 lines=['# 8算子单层比较','','测试范围：相同846个完整LoCoMo块、13536句。cos为反标准化SONAR空间余弦；Top-1为原句检索命中率，两者不是同一指标。','',
 '## 向量空间：不还原与还原后','','| 算子 | 不还原cos | 还原cos | cos变化 | 不还原Top-1 | 还原Top-1 | Top-1增益（百分点） |','|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['op']} | {r['none_cos']:.4f} | {r['cold_cos']:.4f} | {r['gain_cos']:+.4f} | {r['none_top1']:.2%} | {r['cold_top1']:.2%} | {r['gain_top1_pp']:+.2f} |")
 lines+=['','## 还原后文本（相同13536句）','','| 算子 | BLEU-4 | ROUGE-L | chrF | 数字召回 | 专名召回 | 换人率 |','|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  d=r['text_cold'];lines.append(f"| {r['op']} | {d['BLEU4']:.2f} | {d['ROUGE_L']:.2f} | {d['chrF']:.2f} | {d['num_recall']:.2%} | {d['name_recall']:.2%} | {d['speaker_swap']:.2%} |")
 lines+=['','## PCA不还原与还原的文本对照','','| 模式 | BLEU-4 | ROUGE-L | 专名召回 | 换人率 |','|---|---:|---:|---:|---:|']
 for mode,d in [('none',text_none),('cold',text)]:lines.append(f"| {mode} | {d['BLEU4']:.2f} | {d['ROUGE_L']:.2f} | {d['name_recall']:.2%} | {d['speaker_swap']:.2%} |")
 lines+=['','## 范围与成本说明','','- 旧7算子单层训练15000步，PCA训练30000步；这是已有结果补充比较，不是完全相同训练预算的受控实验。','- PCA在白化坐标训练，按原验证loss选模；未修改用户本次指定脚本的训练目标。最终同时报告语义cos与Top-1。','- PCA拟合只使用train原始SONAR向量；共享PCA基及其他附加信息需计入实际存储成本，不能只比较向量数量。','- 向量与解码文本分属不同质量层面，指标不能解释为事实正确率。','- 历史7算子的不还原文本解码未运行；本次另补PCA none文本，其余7个none文本指标没有编造。']
 summary='\n'.join(lines)+'\n';(R/'summary_8ops.md').write_text(summary)
 changed=[];manifest=load(R/'protected_manifest.json')
 for name,m in manifest.items():
  p=Path(name)
  if not p.exists() or p.stat().st_size!=m['size'] or sha(p)!=m['sha256']:changed.append(name)
 assert not changed,f'protected files changed: {changed}'
 d={'passed':True,'finished_at':stamp(),'operators':8,'n_blocks':846,'n_sent':13536,'pca_baseline_groups':208,'pca_train_steps':30000,'pca_consistency_err':c['consistency_err'],'protected_files_unchanged':len(manifest),'new_code_changes_to_experiment':False,'thresholds_ignored_as_user_authorized':True,'idle_gpu_reservation':False}
 save('delivery_validation.json',d);record('### 全部完成 '+stamp()+'\n\n'+summary+'\n```json\n'+json.dumps(d,ensure_ascii=False,indent=2)+'\n```')
 (R/'PCA_COMPLETE').write_text(stamp()+'\n');print(json.dumps(d,ensure_ascii=False),flush=True)
else:raise ValueError(step)
