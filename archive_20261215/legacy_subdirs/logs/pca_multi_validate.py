"""Validate only the new multi-level PCA run; retain all previous artifacts."""
import datetime,hashlib,json,math,shutil,sys
from pathlib import Path
import numpy as np
import torch
R=Path('results/pca/tree_multi')
def stamp():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(name,d):(R/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def record(s):
 with (R/'RUNLOG_MULTI.md').open('a') as f:f.write('\n'+s+'\n')
step=sys.argv[1]
if step=='prepare':
 assert not R.exists() and not Path('ckpt/pca/multi.pt').exists()
 assert not any(Path('data/ops').glob('train_u_lv*.npy'))
 R.mkdir()
 files=set(Path('data').glob('*.npy'))|set(Path('data/ops').glob('*'))
 for folder in ('results','ckpt'):
  files.update(p for p in Path(folder).rglob('*') if p.is_file() and not p.is_relative_to(R))
 files.update(Path(n) for n in ('ops.py','common.py','pca_mem.py','pca_model.py','test_pca.py','train_pca.py','make_tree_pca.py','eval_tree_pca.py','decode_eval.py','entity.py','AGENT_PCA.md'))
 files={p for p in files if p.is_file()}
 save('protected_manifest.json',{str(p):{'size':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)})
 record('# PCA多层训练与树评测\n\n开始：'+stamp()+'\n\n用户明确要求：make_tree_pca.py；train_pca.py --multilevel --steps 30000 --out ckpt/pca/multi.pt；不还原/还原树评测；不平衡树m1、m4解码。使用GPU0，默认bs=256、lr=3e-4，从头训练3层级RestorerPCA。复用已拟合data/ops/pca.npz，不重新拟合；不占卡。\n\n已有none叶子文件保留：评测先写results/pca/tree_multi，逐一核对none结果与原pca_none.json及对应208组tensor相同后，仅复制原来不存在的e3 JSON和cold张量到results/pca。原单层结果不改。指南关于single与全846块x_K相等的描述存在查询样本范围差异；以同208组旧基线作为严格一致性核验，同时把差别记录下来。\n\n此实验是原单节点多层混合训练，验证仍为第0层PCA空间loss选模，不是svd_chain的完整树端到端训练。实验源码不修改，只新增logs/pca_multi_*编排和验收。')
 print('preflight protected',len(files),flush=True)
elif step=='data':
 from pca_mem import load as pcaload,to_u,LEAF,LAY,compress_node
 old=np.load('data/train_x_lv1.npy',mmap_mode='r');n=len(old);assert n==14641
 arrays={lv:np.load(f'data/ops/train_u_lv{lv}.npy',mmap_mode='r') for lv in (1,2)}
 for lv,a in arrays.items():
  assert a.shape==(n,16,1024) and a.dtype==np.float16
  for i in range(0,n,512):assert np.isfinite(a[i:i+512]).all()
 meta=np.load('data/train_meta.npy');starts=np.array([i for i in range(len(meta)-2) if meta[i+2,0]==meta[i,0]])
 starts=starts[np.random.RandomState(0).permutation(len(starts))[:15000]]
 assert len(starts)==n
 x=np.load('data/train_x.npy',mmap_mode='r');p=pcaload();sg=np.load('data/sigma.npy')
 for j in (0,n//2,n-1):
  s=starts[j];assert np.all(meta[s:s+3,0]==meta[s,0]) and np.array_equal(meta[s:s+3,1],np.arange(meta[s,1],meta[s,1]+3))
  u=to_u(x[s:s+3].astype(np.float32),p,sg);z=compress_node(u,LEAF)
  c1=np.concatenate((z[0],z[1]),axis=-1);c2=np.concatenate((compress_node(c1,LAY['c1']),z[2]),axis=-1)
  assert np.array_equal(arrays[1][j],c1.astype(np.float16)) and np.array_equal(arrays[2][j],c2.astype(np.float16))
 d={'passed':True,'samples_per_level':[28384,n,n],'upper_shape':[n,16,1024],'dtype':'float16','sampled_reconstruction_exact':True}
 save('data_validation.json',d);record('### 数据生成完成 '+stamp()+'\n\n```json\n'+json.dumps(d,indent=2)+'\n```')
elif step=='training':
 from pca_model import RestorerPCA
 log=load('ckpt/pca/multi_log.json');assert len(log)==61 and log[-1]['step']==29999
 assert all(math.isfinite(r[k]) for r in log for k in ('train','val','val_base'))
 ck=torch.load('ckpt/pca/multi.pt',map_location='cpu',weights_only=True);assert ck['K']==8 and ck['levels']==3
 model=RestorerPCA(levels=3);model.load_state_dict(ck['model'],strict=True)
 assert all(torch.isfinite(p).all() for p in model.parameters())
 text=Path('logs/pca_multi.log').read_text();assert 'samples per level [28384, 14641, 14641]' in text
 final=text.strip().splitlines()[-1];assert final.startswith('saved best ckpt')
 best=min(log,key=lambda r:r['val']);d={'passed':True,'steps':30000,'bs':256,'lr':3e-4,'best_logged_step':best['step'],'step_indexing':'zero-based original log','best_val':best['val'],'no_restore_val':best['val_base'],'reduction_percent':100*(best['val_base']-best['val'])/best['val_base'],'final_line':final}
 save('training_validation.json',d);record('### 训练完成 '+stamp()+'\n\n```json\n'+json.dumps(d,ensure_ascii=False,indent=2)+'\n```')
elif step=='eval':
 mode=sys.argv[2];d=load(R/f'e3_pca_{mode}.json');assert d['n_groups']==208
 assert all(math.isfinite(v) and v>0 for v in d['leaf_min_pairwise_diff'].values())
 if mode=='cold':assert math.isfinite(d['consistency_err']) and d['consistency_err']<1e-3
 else:
  old=load('results/pca/pca_none.json')
  for s in ('single','balanced','chain'):assert d[s]==old[s] and d[s+'_mean_top1']==old[s+'_mean_top1']
 meta=np.load('data/test_meta.npy');st=[i for i in range(len(meta)-3) if meta[i+3,0]==meta[i,0] and meta[i,1]%4==0]
 st=np.array(st)[np.random.RandomState(0).permutation(len(st))[:300]]
 for s in ('single','balanced','chain'):
  for k in range(1,5):
   p=R/f'restored_pca_{mode}_{s}_m{k}.pt';t=torch.load(p,map_location='cpu',weights_only=True)
   assert t['x'].shape==(208,16,1024) and torch.isfinite(t['x']).all() and t['blocks']==(st+k-1).tolist()
   dest=Path('results/pca')/p.name
   if dest.exists():
    assert mode=='none'
    old=torch.load(dest,map_location='cpu',weights_only=True)
    assert t['blocks']==old['blocks'] and torch.equal(t['x'],old['x']),f'baseline changed {p.name}'
   else:shutil.copy2(p,dest)
 dest=Path('results/pca')/f'e3_pca_{mode}.json';assert not dest.exists();shutil.copy2(R/dest.name,dest)
 save(f'eval_{mode}_validation.json',{'passed':True,'n_groups':208,'leaf_tensor_count':12,'same_group_baseline_match':mode=='none','previous_files_not_overwritten':True})
 record('### 树评测 '+mode+' '+stamp()+'\n\n```json\n'+json.dumps(d,ensure_ascii=False,indent=2)+'\n```')
elif step=='finish':
 from entity import entity_recall,split_speaker
 n=load(R/'e3_pca_none.json');c=load(R/'e3_pca_cold.json');old=load('results/pca/pca_none.json')
 assert n['single']==old['single']
 refs=load('data/test_sents.json');meta=np.load('data/test_meta.npy');speakers={}
 for b,(ci,_) in enumerate(meta):speakers.setdefault(int(ci),set()).update(split_speaker(refs[b*16+i])[0] for i in range(16))
 decs={}
 for k in (1,4):
  name=f'pca_cold_chain_m{k}';dec=load(f'results/pca/dec_{name}.json');t=torch.load(f'results/pca/restored_{name}.pt',map_location='cpu',weights_only=True)
  preds=[json.loads(l) for l in Path(f'results/pca/predictions_{name}.jsonl').read_text().splitlines()]
  assert len(preds)==dec['n_sent']==3328
  expected=[b*16+i for b in t['blocks'] for i in range(16)]
  assert [p['sentence_index'] for p in preds]==expected and all(p['ref']==refs[p['sentence_index']] for p in preds)
  ent=entity_recall([p['ref'] for p in preds],[p['hyp'] for p in preds],[speakers[int(meta[p['block'],0])] for p in preds]);assert all(dec[key]==v for key,v in ent.items())
  decs[f'm{k}']=dec
 # Explicitly save all derived numeric comparisons before rendering tables.
 operators={}
 for op in ['merge_adj','merge_fixed','merge_global','dct','random','select_fl','svd']:
  base=load(f'results/ops_tree/e3_{op}_none.json');cold=load(f'results/ops_tree/e3_{op}_cold.json')
  operators[op]={mode:{s:{'mean_cos':sum(d[s][f'm{k}'][0] for k in range(1,5))/4,'mean_top1':d[s+'_mean_top1']} for s in ('single','balanced','chain')} for mode,d in [('none',base),('cold',cold)]}
 operators['pca']={mode:{s:{'mean_cos':sum(d[s][f'm{k}'][0] for k in range(1,5))/4,'mean_top1':d[s+'_mean_top1']} for s in ('single','balanced','chain')} for mode,d in [('none',n),('cold',c)]}
 pca={'structures':{s:{'none_mean_cos':operators['pca']['none'][s]['mean_cos'],'cold_mean_cos':operators['pca']['cold'][s]['mean_cos'],'none_mean_top1':n[s+'_mean_top1'],'cold_mean_top1':c[s+'_mean_top1']} for s in ('single','balanced','chain')},'chain':{f'm{k}':{'times_compressed':[3,3,2,1][k-1],'none_cos':n['chain'][f'm{k}'][0],'cold_cos':c['chain'][f'm{k}'][0],'none_top1':n['chain'][f'm{k}'][1],'cold_top1':c['chain'][f'm{k}'][1]} for k in range(1,5)},'top1_by_times_compressed':{'none':n['top1_by_times_compressed'],'cold':c['top1_by_times_compressed']},'decoded':decs}
 save('comparison.json',{'operators':operators,'pca':pca,'training':load(R/'training_validation.json'),'query_groups':208})
 lines=['# PCA多层树实验结果','','同208组LoCoMo测试数据；每个叶子3328句。cos为反标准化SONAR空间相似度，Top-1为原句检索。','',
 '## PCA各结构：直接展开与多层网络还原','','| 结构 | 不还原cos | 还原cos | 不还原Top-1 | 还原Top-1 |','|---|---:|---:|---:|---:|']
 for s,d in pca['structures'].items():lines.append(f"| {s} | {d['none_mean_cos']:.4f} | {d['cold_mean_cos']:.4f} | {d['none_mean_top1']:.2%} | {d['cold_mean_top1']:.2%} |")
 lines+=['','## 不平衡树各叶子','','| 叶子 | 压缩次数 | 不还原cos | 还原cos | 不还原Top-1 | 还原Top-1 |','|---|---:|---:|---:|---:|---:|']
 for k,d in pca['chain'].items():lines.append(f"| {k} | {d['times_compressed']} | {d['none_cos']:.4f} | {d['cold_cos']:.4f} | {d['none_top1']:.2%} | {d['cold_top1']:.2%} |")
 lines+=['','## 8算子多层网络：各结构平均余弦相似度','','| 算子 | 单层参照 | 平衡树 | 不平衡树 |','|---|---:|---:|---:|']
 for op,d in operators.items():lines.append('| '+op+' | '+' | '.join(f"{d['cold'][s]['mean_cos']:.4f}" for s in ('single','balanced','chain'))+' |')
 lines+=['','## 压缩次数与不还原Top-1','','| 算子 | 1次 | 2次 | 3次 |','|---|---:|---:|---:|']
 for op in ('pca','svd','dct','merge_adj'):
  b=n if op=='pca' else load(f'results/ops_tree/e3_{op}_none.json');d=b['top1_by_times_compressed'];lines.append(f"| {op} | {d['1']:.2%} | {d['2']:.2%} | {d['3']:.2%} |")
 lines+=['','## 不平衡树m1/m4解码','','| 叶子 | BLEU-4 | ROUGE-L | 数字召回 | 专名召回 | 换人率 |','|---|---:|---:|---:|---:|---:|']
 for k,d in decs.items():lines.append(f"| {k} | {d['BLEU4']:.2f} | {d['ROUGE_L']:.2f} | {d['num_recall']:.2%} | {d['name_recall']:.2%} | {d['speaker_swap']:.2%} |")
 lines+=['','说明：多层模型只用各层节点独立退化训练，按valid第0层PCA空间loss选模，未改为完整树端到端监督或原SONAR cos选模。各结构根节点存储方式不同于单层参照，不能视为相同总压缩预算。PCA共享基和算子附加信息应计入实际存储成本。','', '一致性核验：none三种结构与前一阶段同208组基线及12份叶子张量完全一致。全846块x_K=[0.9458,0.9925]只用于全部块口径，不要求与各208组叶子查询的分数完全相同。']
 summary='\n'.join(lines)+'\n';(R/'summary_multi.md').write_text(summary)
 changed=[];manifest=load(R/'protected_manifest.json')
 for name,m in manifest.items():
  p=Path(name)
  if not p.exists() or p.stat().st_size!=m['size'] or sha(p)!=m['sha256']:changed.append(name)
 assert not changed,f'protected files changed: {changed}'
 report={'passed':True,'finished_at':stamp(),'completed_training_steps':30000,'n_groups':208,'sentences_per_decoded_leaf':3328,'consistency_err':c['consistency_err'],'all_leaf_pairwise_diffs_positive':True,'old_none_tensors_exactly_preserved':True,'old_files_protected':len(manifest),'experiment_source_unchanged':True,'gpu_idle_reservation':False}
 save('delivery_validation.json',report);record('### 完成 '+stamp()+'\n\n'+summary+'\n```json\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n```');(R/'PCA_MULTI_COMPLETE').write_text(stamp()+'\n');print(json.dumps(report),flush=True)
else:raise ValueError(step)
