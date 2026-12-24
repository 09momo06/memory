"""Frozen LoCoMo gold audit; human signoff required before downstream evaluation."""
import argparse,csv,hashlib,json,os,random,re,subprocess,sys,time
from pathlib import Path
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from . import locomo_qa as mapper
P=Path(__file__).resolve().parents[2]
def sha(p):return mapper.sha256_file(p)
def write(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def jl(p,rs):
 with p.open('x') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def tab(p,rs,fields=None):
 with p.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rs[0]));w.writeheader();w.writerows(rs)
def stage(out,name,s,detail,files=()):
 d=out/name;d.mkdir(exist_ok=True);write(d/'status.json',{'status':s,'detail':detail,'artifacts':{str(p.relative_to(out)):sha(p) for p in files}})
def snapshot():
 src=P/'runs/dmem_followup/20261206_232518';inv=src/'inventory/20261206_233214_6b0344/protected_inputs.json'
 prior=json.loads(inv.read_text());paths={p for p in src.rglob('*') if p.is_file()}|{Path(p) for p in prior}
 paths|={P/x for x in ('data/raw/locomo10.json','data/test_sents.json','data/test_meta.npy','data/test_x.npy','data/locomo_qa_blocks.jsonl','data/locomo_qa_blocks.manifest.json','AGENTS.md','AGENT_DMEM_真实数据执行书.md','prep_data.py','improvements/dmem_dataset_v1/locomo_qa.py')}
 result=[]
 for p in sorted(paths):
  h=sha(p)
  if str(p) in prior and prior[str(p)]!=h:raise RuntimeError('Protected historical hash mismatch: '+str(p))
  result.append({'path':str(p),'sha256':h,'bytes':p.stat().st_size,'role':'protected_input'})
 return result

def execute(out):
 frozen=snapshot();jl(out/'manifest.jsonl',frozen+[{'path':str(Path(__file__).resolve()),'sha256':sha(__file__),'role':'new_code'}])
 manifest=json.loads((P/'data/locomo_qa_blocks.manifest.json').read_text())
 for path,key in [('data/raw/locomo10.json','source_raw_sha256'),('data/test_sents.json','source_sentences_sha256'),('data/locomo_qa_blocks.jsonl','output_sha256')]:assert sha(P/path)==manifest[key]
 cmd=[sys.executable,'-m','improvements.dmem_dataset_v1.locomo_qa','--check'];r=subprocess.run(cmd,cwd=P,text=True,capture_output=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
 (out/'verify.log').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 raw=json.loads((P/'data/raw/locomo10.json').read_text());sent=json.loads((P/'data/test_sents.json').read_text());meta=np.load(P/'data/test_meta.npy');x=np.load(P/'data/test_x.npy',mmap_mode='r')
 assert len(sent)==13536 and meta.shape==(846,2) and x.shape==(846,16,1024) and len(raw)==10
 qa=mapper.load_qa(P/'data/locomo_qa_blocks.jsonl');assert len(qa)==1986
 # Recompute every mapping without overwriting the historical data file.
 offset=0;expected=[];spans_by_conv={};full_by_conv={};retained_by_conv={}
 for ci,sample in enumerate(raw):
  ss,spans=mapper.conversation_sentences(sample);kept=len(ss)//16*16
  spans_by_conv[ci]=spans;full_by_conv[ci]=ss;retained_by_conv[ci]=kept
  keptspans={k:[i for i in v if i<kept] for k,v in spans.items()}
  for qi,q in enumerate(sample['qa']):
   ev=mapper.evidence_list(q);ids=sorted({i for e in ev for i in keptspans.get(e,[])})
   expected.append({'qa_id':f'c{ci:02d}_q{qi:03d}','sent_ids':[offset+i for i in ids],'blocks':sorted({offset//16+i//16 for i in ids}),'missing_evidence':[e for e in ev if not keptspans.get(e)]})
  for block in range(kept//16):assert tuple(meta[offset//16+block])==(ci,block)
  offset+=kept
 for q,e in zip(qa,expected):
  for k in e:assert q[k]==e[k],(q['qa_id'],k)
  for b in q['blocks']:assert int(meta[b,0])==q['conv']
 stage(out,'verify','PASS',{'sentences':len(sent),'blocks':len(meta),'conversations':len(raw),'qa':len(qa),'all_mapping_records_reproduced':True},[out/'verify.log'])
 audit=out/'audit';audit.mkdir(exist_ok=True)
 rng=random.Random(20261209);selected=[]
 for cat in range(1,6):selected+=rng.sample(sorted([q for q in qa if q['category']==cat],key=lambda q:q['qa_id']),6)
 selected=sorted(selected,key=lambda q:q['qa_id'])
 jl(audit/'sample.jsonl',selected)
 per=[];review=['# 金标人工审阅：30条固定抽样','', '每类6条，seed=20261209，先按qa_id排序，再用独立Python random.Random逐类抽样。', '', '本文件尚无人类审阅。逐条检查是否足以回答、是否缺其他块。类别5为对抗题，answer=null不是自动失败；必须核对问题是否确实不可回答，adversarial_answer是干扰答案。时间题需留意当前16句是否缺会话日期。', '', '请在human_review.csv填写supported / unsupported / uncertain及缺块说明；supported至少27条才能进入阶段2。','']
 reviewrows=[]
 for q in selected:
  text='\n'.join(sent[b*16+i] for b in q['blocks'] for i in range(16));answer=str(q['answer'] or '')
  lexical=bool(answer.strip()) and answer.casefold() in text.casefold()
  review+=['## '+q['qa_id'],f"类别：{q['category']}；split：{q['split']}；对话：{q['conv']}",f"问题：{q['question']}",f"答案：{json.dumps(q['answer'],ensure_ascii=False)}",f"干扰答案：{json.dumps(q['adversarial_answer'],ensure_ascii=False)}",f"evidence：{q['evidence']}；missing：{q['missing_evidence']}",'审阅结论：待人工；是否缺其他块：待人工','']
  for b in q['blocks']:
   review+=[f'### 块{b}，metadata={meta[b].tolist()}']
   review +=[f'{b*16+i}: {sent[b*16+i]}' for i in range(16)]
  if not q['blocks']:review+=['没有映射块。']
  review+=['']
  per.append({'qa_id':q['qa_id'],'split':q['split'],'category':q['category'],'blocks':json.dumps(q['blocks']),'block_count':len(q['blocks']),'answer_literal_in_blocks':lexical,'human_status':'PENDING','semantic_verdict':'UNREVIEWED'})
  reviewrows.append({'qa_id':q['qa_id'],'category':q['category'],'verdict':'','missing_blocks':'','reason':'','reviewer':''})
 (audit/'review.md').write_text('\n'.join(review));tab(audit/'human_review.csv',reviewrows);tab(out/'per_query.csv',per)
 missing=[]
 for q in qa:
  if not q['missing_evidence']:continue
  spans=spans_by_conv[q['conv']];details=[]
  for ev in q['missing_evidence']:
   tokens=re.findall(r'D\d+:\d+',ev);candidates=[]
   if len(tokens)>1:reason='compound_reference_not_split'
   elif re.fullmatch(r'D:\d+:\d+',ev):reason='malformed_extra_colon';tokens=[ev.replace('D:','D',1)]
   elif not re.fullmatch(r'D\d+:\d+',ev):reason='malformed_reference'
   elif ev in spans and not spans[ev]:reason='empty_turn_or_no_sentences'
   elif ev in spans and all(i>=retained_by_conv[q['conv']] for i in spans[ev]):reason='tail_truncation'
   else:
    normalized=re.sub(r':0+(\d+)$',r':\1',ev)
    if normalized!=ev and normalized in spans:reason='leading_zero_id_mismatch';tokens=[normalized]
    else:reason='reference_absent_from_raw_conversation'
   for token in tokens:
    if token in spans:candidates.append({'evidence':token,'local_sentence_ids':spans[token],'text':[full_by_conv[q['conv']][i] for i in spans[token]]})
   details.append({'original_reference':ev,'reason':reason,'candidate_matches':candidates,'applied':False})
  missing.append({**q,'classification':details})
 jl(audit/'missing_evidence.jsonl',missing)
 md=['# 13条缺失evidence逐条归因','', '候选修正仅用于审阅；未更新既有映射。','']
 for q in missing:
  md += ['## '+q['qa_id'],q['question'],json.dumps(q['classification'],ensure_ascii=False,indent=2),'']
 (audit/'missing_evidence.md').write_text('\n'.join(md))
 multi=[q for q in qa if q['category']==1];dist={split:dict(sorted(Counter(len(q['blocks']) for q in multi if q['split']==split).items())) for split in ('dev','test')};write(audit/'multihop_blocks.json',{'category':1,'block_count_distribution':dist,'denominator':len(multi),'includes_unmapped':True})
 agg=[{'metric':'sample_count','group':'all','value':30,'status':'MEASURED'},{'metric':'human_reviewed','group':'all','value':0,'status':'PENDING'},{'metric':'human_supported','group':'all','value':'NA','status':'PENDING'},{'metric':'missing_evidence_qa','group':'all','value':len(missing),'status':'MEASURED'},{'metric':'mapping_reproduced','group':'all','value':len(qa),'status':'MEASURED'},{'metric':'sentences','group':'all','value':len(sent),'status':'MEASURED'},{'metric':'blocks','group':'all','value':len(meta),'status':'MEASURED'},{'metric':'conversations','group':'all','value':len(raw),'status':'MEASURED'}]
 for reason,n in Counter(d['reason'] for q in missing for d in q['classification']).items():agg.append({'metric':'missing_reference_reason','group':reason,'value':n,'status':'MEASURED'})
 for split,hist in dist.items():
  for n,count in hist.items():agg.append({'metric':'multihop_block_count','group':f'{split}:blocks={n}','value':count,'status':'MEASURED'})
 tab(out/'aggregate.csv',agg)
 stage(out,'audit','SKIP',{'reason':'HUMAN_REVIEW_REQUIRED','sample_complete':True,'human_reviewed':0,'human_supported':'NA','gate':'PENDING_NOT_FAILED'},list(audit.iterdir()))
 for name in ('phase2','phase3','phase4'):stage(out,name,'SKIP',{'reason':'Stage1 human gold audit is pending; no downstream metrics','trigger':'NOT_EVALUATED'})
 for r in frozen:
  if sha(r['path'])!=r['sha256']:raise RuntimeError('Protected input changed: '+r['path'])
 write(out/'protected_after.json',{'protected_unchanged':True,'files_verified':len(frozen),'training_optimizer_updates':0,'gpu_forward_calls':0})
 reasons=Counter(d['reason'] for q in missing for d in q['classification'])
 (out/'report.md').write_text(f'''# 真实数据执行：阶段0通过，阶段1待人工审阅

阶段0核验通过：13536句、846块、10段对话；1986条映射逐条复算一致，既有manifest SHA一致。数字来源：aggregate.csv。复算一致只证明复现既有规则，不证明金标语义正确。

Q1：已按20261209固定种子、每类6条抽取30条，并在audit/review.md并列展示问题、答案、原文块和句号。人工已审0条，支持数和命中率为NA，未声明达到27/30。来源：aggregate.csv、per_query.csv。类别5对抗题的null答案不能视为映射错误；时间题还需检查日期上下文是否充分。

缺失evidence共{len(missing)}条QA，原因计数：{dict(reasons)}。来源：aggregate.csv的missing_reference_reason行；逐条原始编号、候选匹配文本在audit/missing_evidence.jsonl。复合编号、异常标点等候选修正均未应用；既有QA映射只读。多跳按split的块数分布见audit/multihop_blocks.json，并同步记入aggregate.csv；零块样本保留。

Q2、Q3、Q4：未运行，执行书要求人工金标审计先通过。

Q5：触发条件尚未评估，不能写成未触发；未运行新增训练。

reader尚未选定或调用，阶段2前需冻结可用reader、prompt、模型版本/哈希和解码参数。没有QA准确率、路由准确率或失败预测可报告。

接续材料：audit/human_review.csv。由人类审阅者逐条填写supported/unsupported/uncertain、缺块说明与reviewer。达到27条supported后才能进入阶段2；不足则按执行书先审映射。当前不是27/30失败，而是人工结果尚缺。

旧输入前后哈希一致，未使用GPU，训练更新为0，LoCoMo只用于此次授权的评测审计。见protected_after.json。旧RUN未更改。

**目前尚不能判定路线走不走得通：金标人工验收未完成，压缩后问答与定位均未测量。**
''')
 write(out/'status.json',{'status':'SKIP','reason':'HUMAN_GOLD_AUDIT_PENDING','training_optimizer_updates':0,'stages':{p.parent.name:json.loads(p.read_text()) for p in out.glob('*/status.json')},'artifacts':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='status.json'}})
 print('RUN',out,flush=True);print('MISSING_REASONS',dict(reasons),flush=True);print('HUMAN_AUDIT_PENDING',flush=True)

def main():
 a=argparse.ArgumentParser();a.add_argument('--stage',choices=['audit'],default='audit');a.add_argument('--sample',type=int,default=30);args=a.parse_args();assert args.sample==30
 out=P/'runs/realmem'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
 write(out/'protocol.json',{'questions':['Q1','Q2','Q3','Q4','Q5'],'seed':20261209,'sampling':'random.Random(seed), category ascending, qa_id sorted pools, sample 6 each, final qa_id sort','audit_required_supported':27,'audit_size':30,'human_only_signoff':True,'sample_sha_frozen_before_review':True,'phase2_thresholds':{'A_minus_C_pass':.20,'A_minus_C_stop':.10,'D_minus_A_trigger':.10},'phase3_thresholds':{'pass':.60,'weak':.40},'book_sha256':sha(P/'AGENT_DMEM_真实数据执行书.md')})
 start=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
 try:
  execute(out)
  (out/'RUNLOG.md').write_text(f'### [0–1] 句块与映射核验、固定抽样\n开始：{start}\n结束：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}\n命令：PYTHONDONTWRITEBYTECODE=1 .conda/envs/dmem/bin/python -m improvements.dmem_dataset_v1.run --stage audit --sample 30\n结果：阶段0 PASS，30条审阅包与13条缺失归因已生成；阶段1人工结果PENDING。\n验收：人工27/30门槛尚未评估，后续SKIP。\n改动：补齐原本缺失的run.py审计入口，旧映射与数据未变；未进行模型改动。\n')
  st=json.loads((out/'status.json').read_text());st['artifacts']['RUNLOG.md']=sha(out/'RUNLOG.md');write(out/'status.json',st)
 except Exception as e:
  write(out/'status.json',{'status':'FAIL','error':repr(e),'training_optimizer_updates':0});raise
if __name__=='__main__':main()
