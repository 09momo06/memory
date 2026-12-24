import argparse,csv,hashlib,importlib.util,json,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
P=Path(__file__).absolute().parents[2]
S=P/'runs/dmem_followup/20261206_232518'
C=P/'improvements/route_probe_20261208'
W=(128,128,256,512)

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def lines(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def jl(p,rows):
 with Path(p).open('x') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def table(p,rows,fields=None):
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def latest(stage):
 a=[p.parent for p in sorted((S/stage).glob('*/status.json')) if json.loads(p.read_text()).get('status')=='PASS']
 if not a:raise RuntimeError('No PASS manifest: '+stage)
 return a[-1]
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def eligible(a,b):return a-b>=.05

def scores(gold):
 a=np.asarray(gold,dtype=np.float64).reshape(64,1024);n=np.linalg.norm(a,axis=1)
 if not np.isfinite(a).all() or not np.all(n>0):raise ValueError('Nonfinite or zero-norm SONAR query')
 a=a/n[:,None];sim=a@a.T;np.fill_diagonal(sim,-np.inf);leaf=np.arange(64)//16;out=[]
 for slot in range(64):
  same=np.where(leaf==leaf[slot],sim[slot],-np.inf);other=np.where(leaf!=leaf[slot],sim[slot],-np.inf)
  i,j=int(same.argmax()),int(other.argmax());out.append((float(same[i]),float(other[j]),i,j))
 return out

def status(out,stage,value,detail,artifacts=()):
 f=out/stage;f.mkdir(exist_ok=True)
 write(f/'status.json',{'stage':stage,'status':value,'time':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'detail':detail,'artifacts':{str(p.relative_to(out)):sha(p) for p in artifacts}})
def snapshot():
 old=json.loads((latest('inventory')/'protected_inputs.json').read_text())
 paths={p.absolute() for p in S.rglob('*') if p.is_file()}|{Path(p).absolute() for p in old}
 paths|={P/'AGENTS.md',P/'AGENT.md',P/'AGENT_ROUTE_PROBE_执行书.md',P/'improvements/dmem_followup_20261206/layout_codec.py',P/'improvements/dmem_followup_20261206/frozen/frozen_diagnosis/frozen_previous/frozen_diag/legacy/codecs.py'}
 result=[]
 for p in sorted(paths):
  h=sha(p)
  if str(p) in old and old[str(p)]!=h:raise RuntimeError('Historical protected SHA mismatch: '+str(p))
  result.append({'path':str(p),'bytes':p.stat().st_size,'sha256':h,'role':'protected_input'})
 return result

def recheck(rows):
 before={r['path'] for r in rows if Path(r['path']).is_relative_to(S)}
 after={str(p.absolute()) for p in S.rglob('*') if p.is_file()}
 if before!=after:raise RuntimeError('Protected source RUN file set changed')
 for r in rows:
  if sha(r['path'])!=r['sha256']:raise RuntimeError('Protected input changed: '+r['path'])

def audit(out,frozen):
 roots=lines(latest('prepare')/'stage1_roots.jsonl');inputs=lines(latest('encode')/'input_manifest.jsonl');cases=lines(latest('evaluate')/'case_manifest.jsonl')
 assert len(roots)==len(inputs)==44 and len({r['root_id'] for r in roots})==44
 assert {r['root_id'] for r in roots}=={r['root_id'] for r in inputs}
 assert {r['root_id'] for r in roots}<={r['root_id'] for r in cases}
 rootmap={r['root_id']:r for r in roots}
 lc=module('probe_old_layout',P/'improvements/dmem_followup_20261206/layout_codec.py')
 pc=module('probe_old_prefix',P/'improvements/dmem_followup_20261206/frozen/frozen_diagnosis/frozen_previous/frozen_diag/legacy/codecs.py')
 ids=[list(range(w)) for w in W];blobtable=lc.dump(ids);assert lc.load(blobtable)==ids
 obs=np.concatenate([np.broadcast_to(np.arange(1024)<w,(16,1024)) for w in W]);stats=[]
 for m in inputs:
  f=Path(m['folder'])
  for name,digest in m['files'].items():assert sha(f/name)==digest,(m['root_id'],name)
  rows=lines(f/'rows.jsonl');assert rows==rootmap[m['root_id']]['rows'] and len(rows)==64
  for slot,r in enumerate(rows):assert r['leaf']==slot//16+1
  blob=(f/'root.fp16').read_bytes();assert len(blob)==32768
  target=np.load(f/'target.npy').reshape(1,64,1024);stored=np.load(f/'root.npy').reshape(1,64,1024)
  assert np.load(f/'gold.npy').shape==(1,64,1024)
  decoded=lc.unpack(blob,1,lc.load(blobtable))
  assert np.array_equal(decoded,stored) and np.array_equal(decoded,pc.unpack(blob,1))
  assert lc.pack(decoded.reshape(1,4,16,1024),ids)==blob
  assert lc.pack(target.reshape(1,4,16,1024),ids)==blob
  x=target[0][obs].astype(np.float64);y=decoded[0][obs].astype(np.float64);err=np.abs(x-y);nonzero=np.abs(x)>0
  stats.append({'stage':'audit','source':m['source'],'condition':m['condition'],'root_id':m['root_id'],'root_count':1,'query_total':64,'root_bytes':len(blob),'layout_table_bytes':len(blobtable),'layout_roundtrip_max_error':float(np.max(np.abs(decoded-stored))),'fp16_abs_error_max':float(err.max()),'fp16_relative_error_max_nonzero':float((err[nonzero]/np.abs(x[nonzero])).max()),'fp16_relative_l2_error':float(np.linalg.norm(x-y)/np.linalg.norm(x))})
 table(out/'audit_per_root.csv',stats);recheck(frozen)
 a={'protected_unchanged':True,'training_optimizer_updates':0,'read_locemo_test':False,'read_locomo_test':False,'a2_forward_calls':0,'sonar_forward_calls':0,'root_count':44,'sentences_per_root':64,'root_bytes':32768,'layout_table_bytes':len(blobtable),'layout_roundtrip_max_error':0.0,'quantization':'Nonzero float32-to-fp16 error: audit_per_root.csv','protected_file_count':len(frozen),'assets':{x:str(latest(x)) for x in ('prepare','encode','inventory','evaluate')}}
 write(out/'audit.json',a);status(out,'audit','PASS',a,[out/'audit.json',out/'audit_per_root.csv']);print('AUDIT',json.dumps(a),flush=True)
 return inputs,rootmap,stats

def queries(out,inputs,rootmap):
 records=[]
 for m in inputs:
  rows=rootmap[m['root_id']]['rows'];ss=scores(np.load(Path(m['folder'])/'gold.npy'));margins=[a-b for a,b,_,_ in ss]
  for slot,(a,b,i,j) in enumerate(ss):
   records.append({'root_id':m['root_id'],'slot':slot,'leaf':slot//16,'row_id':rows[slot]['row_id'],'text':rows[slot]['ref'],'source':m['source'],'split':m['split'],'condition':m['condition'],'s_same':a,'s_other':b,'margin':a-b,'status':'ELIGIBLE' if eligible(a,b) else 'AMBIGUOUS','nearest_same_slot':i,'nearest_other_slot':j,'nearest_same_text':rows[i]['ref'],'nearest_other_text':rows[j]['ref'],'mutual_cross_leaf_nearest':ss[j][3]==slot,'nearest_other_also_ambiguous':margins[j]<.05,'query_variant':'Q_exact'})
 assert len(records)==2816;jl(out/'queries.jsonl',records);grouped=[]
 for src,cond in [('all','all')]+sorted({(r['source'],r['condition']) for r in records}):
  rr=records if src=='all' else [r for r in records if (r['source'],r['condition'])==(src,cond)];n=sum(r['status']=='ELIGIBLE' for r in rr)
  grouped.append({'stage':'query_gate','source':src,'condition':cond,'root_count':len({r['root_id'] for r in rr}),'query_total':len(rr),'eligible':n,'ambiguous':len(rr)-n,'usable_fraction':n/len(rr),'excluded_fraction':1-n/len(rr),'margin_min':min(r['margin'] for r in rr),'margin_median':float(np.median([r['margin'] for r in rr])),'margin_max':max(r['margin'] for r in rr)})
 decision='STOP' if grouped[0]['usable_fraction']<.30 else 'PASS'
 for r in records:r['routing_status']='NOT_RUN_QUERY_GATE_'+decision
 table(out/'per_query.csv',records);write(out/'query_gate.json',{'decision':decision,'threshold':.30,'query_sha256':sha(out/'queries.jsonl'),**grouped[0]})
 status(out,'queries','PASS',{'measurement_complete':True,'gate':decision,**grouped[0]},[out/'queries.jsonl',out/'per_query.csv',out/'query_gate.json'])
 return grouped,records,decision

def finish(out,frozen,groups,records,stats):
 fields=list(dict.fromkeys(k for r in groups+stats for k in r));table(out/'aggregate.csv',groups+stats,fields)
 reason='未运行：阶段1可用query不足30%，触发停止条件。'
 for stage in ('keys','evaluate','ablation','counterfactual'):status(out,stage,'SKIP',reason)
 for name in ('keys','confusion'):write(out/(name+'.json'),{'status':'SKIP','reason':reason})
 for name in ('ablation','counterfactual'):table(out/(name+'.csv'),[{'status':'SKIP','reason':reason}])
 t=groups[0];report=f'''# 前缀路由探针：唯一性门停止报告

完成资产审计与query冻结后停止。可用 **{t['eligible']}/{t['query_total']}（{t['usable_fraction']:.2%}）**，低于预注册30%门槛；排除{t['ambiguous']}条。未降低阈值或更换候选集继续跑。来源：`aggregate.csv`，stage=query_gate，source=all。

## 实测结果

|来源／条件|根数|全部query|可用|排除|可用率|
|---|---:|---:|---:|---:|---:|
'''
 for g in groups:report+=f"|{g['source']} / {g['condition']}|{g['root_count']}|{g['query_total']}|{g['eligible']}|{g['ambiguous']}|{g['usable_fraction']:.2%}|\n"
 report+='''
上表来自 `aggregate.csv` 的stage=query_gate行。每条原文、同叶/异叶最近句、余弦、margin、歧义标记及互为异叶最近邻标记在 `per_query.csv`；冻结query在 `queries.jsonl`。

唯一性使用原始SONAR 1024维向量，float64计算余弦，同叶比较排除自身。margin<0.05即排除。“异叶同时满足”的描述按相同逐query条件解释，额外保存双方近邻及歧义标记；不将一个歧义标记传播为全根歧义。解释和阈值在 `protocol.json` 先于计算冻结。

资产核验44根、每根64句、每根32768字节，布局表2064字节，存储值反序列化最大误差0。逐根数值来自 `aggregate.csv` 的stage=audit行。FP16量化误差见fp16_abs_error_max、fp16_relative_error_max_nonzero和fp16_relative_l2_error三列；存储值零误差不代表没有量化误差。

## R1–R6

|问题|结果|
|---|---|
|R1 根内前缀路由命中率|未运行：query唯一性门未通过|
|R2 配额与叶选择偏置|未运行：同上|
|R3 池化消融|未运行：同上|
|R4 A2还原收益与耗时|未运行：同上|
|R5 BM25与向量比较|未运行：同上|
|R6 全局176叶检索|未运行：同上|

走错叶、分数接近和跨根抢占的路由失败案例未生成。以下只是最接近0.05门槛、仍被排除的三个审计样本，不冒充路由错误（来源：per_query.csv）。
'''
 for r in sorted((r for r in records if r['status']=='AMBIGUOUS'),key=lambda r:r['margin'],reverse=True)[:3]:
  report+=f"\n- `{r['root_id']}`，slot={r['slot']}，margin={r['margin']:.8f}。\n  - 原文：{r['text']}\n  - 同叶最近：{r['nearest_same_text']}\n  - 异叶最近：{r['nearest_other_text']}\n"
 report+='''
## 证据边界与下一步

实测只说明当前query集未通过同叶/异叶最大相似度差门槛。该规则也会排除孤立但可定位的句子；低可用率不能单独证明实际事实重复、前缀不可路由或树路线失败。

下一步需单独冻结修订协议，例如跨根干扰任务或文档提及的0.03阈值备选。本轮没有运行备选，也没有用后验结果选阈值。即使query门通过，Q_exact包含答案自身，仍是缓存自检索证据，不代表改写问句检索能力。Q_para按门限停止，未进行模板改写或SONAR编码。

本轮optimizer更新、A2前向和SONAR前向均为0；GPU未使用，LoCoMo test未读取。输入前后SHA与源RUN文件集合一致，见audit.json、manifest.jsonl、protected_after.json。每阶段PASS/SKIP见status.json。新代码只在指定目录，历史方法文件与结果未改动。

**当前不应启动树训练：可用率未达到30%的预设门槛，路由指标尚未测量，不能据此判定树是否值得做。**
'''
 (out/'report.md').write_text(report);recheck(frozen)
 write(out/'protected_after.json',{'protected_unchanged':True,'files_verified':len(frozen),'manifest_sha256':sha(out/'manifest.jsonl')})
 status(out,'report','PASS','Stopped at uniqueness gate; no routing claims.',[out/'aggregate.csv',out/'report.md',out/'protected_after.json'])
 write(out/'status.json',{'status':'SKIP','stop_reason':'QUERY_USABLE_BELOW_30_PERCENT','training_optimizer_updates':0,'stages':{p.parent.name:json.loads(p.read_text()) for p in out.glob('*/status.json')}})

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('audit','queries','all'),default='all');p.add_argument('--out',type=Path);a=p.parse_args()
 out=a.out.absolute() if a.out else P/'runs/route_probe'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);start=time.time();sys.pycache_prefix=str(out/'python_cache')
 protocol={'frozen_before_query_scores':True,'execution_book_sha256':sha(P/'AGENT_ROUTE_PROBE_执行书.md'),'margin_threshold':.05,'usable_fraction_gate':.30,'self_excluded':True,'leaf_label':'slot//16, zero based','similarity_space':'original full SONAR, float64 cosine','ambiguous':'per-query margin<.05; cross-leaf nearest metadata recorded; no propagation','stop_policy':'Stop and report; no automatic threshold relaxation or task replacement','training_optimizer_updates':0,'R_questions':['R1','R2','R3','R4','R5','R6'],'ablation_rules_verbatim':['mean-max>.05: important, future max','max-mean<.03: simplify','abs(K5-K2)<.03: centroid alternative','balanced gain>=.05 and lower bias: balanced preferred'],'command':sys.argv,'source_run':str(S)}
 write(out/'protocol.json',protocol);print('RUN',out,flush=True)
 try:
  frozen=snapshot();code=[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'role':'new_code'} for p in sorted(C.glob('*.py'))];jl(out/'manifest.jsonl',frozen+code)
  inputs,roots,stats=audit(out,frozen)
  if a.stage=='audit':write(out/'status.json',{'status':'PASS','stage':'audit'});return
  groups,records,decision=queries(out,inputs,roots)
  if decision=='STOP':finish(out,frozen,groups,records,stats)
  else:
   recheck(frozen);write(out/'status.json',{'status':'SKIP','reason':'QUERY_GATE_PASS_CONTINUE_STAGE_2','training_optimizer_updates':0})
  (out/'RUNLOG.md').write_text(f'# RUNLOG\n\n### [0–1] 资产审计与query唯一性门\n开始：{datetime.fromtimestamp(start,ZoneInfo("Asia/Shanghai")).isoformat()}\n结束：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}\n命令：`{sys.executable} -m improvements.route_probe_20261208.run --stage all --out {out}`\n结果：门限{decision}；耗时{time.time()-start:.2f}秒，逐组见aggregate.csv。\n验收：阶段0和1测量完成；门未通过时阶段2–5按文档停止。\n改动：新增独立CPU审计，旧方法未改；未启用阈值备选。\n')
  state=json.loads((out/'status.json').read_text());state['artifacts']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'};write(out/'status.json',state)
  print('QUERY_GATE',decision,json.dumps(groups[0]),flush=True)
 except Exception as e:
  status(out,'failure','FAIL',repr(e));write(out/'status.json',{'status':'FAIL','error':repr(e),'training_optimizer_updates':0});raise
if __name__=='__main__':main()
