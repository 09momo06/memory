"""Read-only CPU audit/export of existing predictions; no training or generation entrypoint."""
import argparse,collections,csv,hashlib,json,math,pathlib,statistics,sys,time,zipfile
from datetime import datetime
from zoneinfo import ZoneInfo
from .sidecar import extract,deserialize,oracle_fields
from .first_report import metric_values,micro,direction,METRICS

P=pathlib.Path
GROUPS=['seen_template_seen_entity','seen_template_unseen_entity','unseen_template_seen_entity','unseen_template_unseen_entity']
SCOPES=['controlled_all','controlled_unseen_entities']+GROUPS+['natural_new','natural_regression']
MODES=['pure_short','extracted_values_max','extracted_roles']
LABEL={'new4096_500':'32K CE','31K_pure_short':'31K 纯短根','30K_pure_short':'30K 纯短根','28K_pure_short':'28K 纯短根'}
for v in ['31K','30K','28K']:
 for mode,zh in [('extracted_values_max','仅值'),('extracted_roles','角色')]:LABEL[v+'_'+mode]=v+'＋'+zh
KEYS=['entity_F1','extra_entities','number_F1','extra_numbers','ID_hits','ID_ref','unit_missing','unit_extra','unit_error_sentences','supported_correct','supported_wrong','pending','chrF']
LOW={'extra_entities','extra_numbers','unit_missing','unit_extra','unit_error_sentences','supported_wrong'}

def read(p):return json.loads(P(p).read_text())
def lines(p):return [json.loads(l) for l in P(p).open() if l.strip()]
def sha(p):
 h=hashlib.sha256()
 with P(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):P(p).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def csvout(p,rs):
 rs=list(rs);keys=list(dict.fromkeys(k for r in rs for k in r))
 with P(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def jout(p,rs):
 with P(p).open('w') as f:
  for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def latest(r,s):
 paths=[p.parent for p in (r/s).glob('*/status.json') if read(p).get('status')=='PASS'];assert paths,(s,'no PASS');return sorted(paths)[-1]
def scope(c,s):return c['source']=='controlled' if s=='controlled_all' else c['condition'] in [GROUPS[1],GROUPS[3]] if s=='controlled_unseen_entities' else c['condition']==s
def truth(p):return p['evidence'].get('semantic',{}).get('semantic_correct')
def status(p):return 'correct' if truth(p) is True else 'wrong' if truth(p) is False else 'pending'
def close(a,b):return a is b if a is None or b is None else math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10)
def table(rs,cols=None):
 if not rs:return '（无此类案例）'
 cols=cols or list(rs[0]);s=lambda v:str(v).replace('|','\\|').replace('\n','<br>')
 return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(s(r.get(k,'')) for k in cols)+' |' for r in rs])
def fmt(x,d=4):return 'NA' if x is None else f'{x:.{d}f}' if isinstance(x,float) else str(x)
def summary(cc):
 assert cc
 typed=cc[0]['source']=='controlled';es=micro(cc,'entities');ns=micro(cc,'numbers');us=micro(cc,'units');vs=[metric_values(c) for c in cc];ps=[p for c in cc for p in c['predictions']];unit=[p['unit'] for p in ps if p.get('unit')]
 return dict(roots=len(cc),sentences=len(ps),entity_F1=es['f1'],entity_hit=es['hit'],entity_ref=es['reference'],entity_pred=es['predicted'],extra_entities=es['extra'],number_F1=ns['f1'],number_hit=ns['hit'],number_ref=ns['reference'],number_pred=ns['predicted'],extra_numbers=ns['extra'],ID_hits=sum(v['identifier_hits'] or 0 for v in vs) if typed else None,ID_ref=sum(v['identifier_reference'] or 0 for v in vs) if typed else None,unit_missing=us['reference']-us['hit'],unit_extra=us['extra'],unit_reference=us['reference'],unit_error_sentences=sum(u['error_type']!='correct' for u in unit) if typed else None,unit_sentence_reference=len(unit) if typed else None,supported_correct=sum(v['supported_correct'] or 0 for v in vs) if typed else None,supported_wrong=sum(v['supported_wrong'] or 0 for v in vs) if typed else None,pending=sum(v['pending'] for v in vs),chrF=statistics.mean(v['chrF'] for v in vs),root_bytes_mean=statistics.mean(c['root_bytes'] for c in cc),root_bytes_max=max(c['root_bytes'] for c in cc))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--out',required=True);args=ap.parse_args();r=P(args.run);out=P(args.out);out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
 fs=latest(r,'section5_formal');pr=latest(r,'section5_prototype');ev=latest(r,'evaluate');se=latest(r,'section5_evaluate');iv=latest(r,'inventory');inv=read(iv/'inventory.json');registry=read(se/'checkpoint_registry.json');protected=read(iv/'protected_inputs.json');inputs={}
 def track(p,expected=None):
  p=P(p);h=sha(p);assert expected is None or expected==h,(str(p),'SHA mismatch');inputs[str(p)]=h;return h
 for folder,files in [(fs,['aggregate.csv','direction_counts.csv','case_manifest.jsonl','payload_costs.csv','per_leaf.csv','per_relation.csv','protocol.json']),(pr,['case_manifest.jsonl','payload_costs.csv','extraction_by_sentence.csv','payload_summary.csv','frozen_protocol.json']),(ev,['case_manifest.jsonl','completion.json']),(se,['case_manifest.jsonl','checkpoint_registry.json','completion.json']),(iv,['inventory.json','protected_inputs.json'])]:
  for f in files:track(folder/f)
 cases={};paths={};meta={};checks=[]
 base_entries=[x for x in lines(ev/'case_manifest.jsonl') if x['method']=='new4096_500'];assert len(base_entries)==44
 for e in base_entries:
  track(e['path'],e['sha256']);c=read(e['path']);cases.setdefault('new4096_500',{})[c['root_id']]=c;paths['new4096_500',c['root_id']]=e['path']
 bck=inv['checkpoints']['new4096_500'];track(bck['path'],bck['sha256']);baseline_result=read(P(bck['path']).parent/'result.json');track(P(bck['path']).parent/'result.json');bcfg=P(bck['path']).parent/'actual_config.json';track(bcfg);cfg=read(bcfg)
 meta['new4096_500']=dict(checkpoint=bck['path'],checkpoint_sha256=bck['sha256'],update=500,semantic_bytes=32768,field_cap=0,widths=[128,128,256,512],actual_config=str(bcfg),training_gpu_seconds=baseline_result['training_gpu_seconds'],peak_allocated_bytes=baseline_result['peak_allocated_bytes'],initial_tensor_sha256=bck['initial_tensor_sha256'],base_sequence_sha256=cfg.get('base_batch_sequence_sha256'),text_sequence_sha256=cfg.get('actual_text_sequence_sha256'),checkpoint_file_bytes=P(bck['path']).stat().st_size)
 formal_entries=[e for e in lines(fs/'case_manifest.jsonl') if e['mode'] in MODES];assert len(formal_entries)==396
 costs={(x['variant']+'_'+x['mode'],x['root_id']):x for x in csv.DictReader((fs/'payload_costs.csv').open())}
 for e in formal_entries:
  track(e['path'],e['sha256']);track(e['root_path'],e['root_sha256']);c=read(e['path']);method=e['method'];rid=e['root_id'];cases.setdefault(method,{})[rid]=c;paths[method,rid]=e['path'];assert c['root_bytes']==P(e['root_path']).stat().st_size<=32768;assert c['root_id'] in cases['new4096_500'];assert [p['row'] for p in c['predictions']]==[p['row'] for p in cases['new4096_500'][rid]['predictions']]
  if method not in meta:
   ck=registry[e['variant']+'_500'];track(ck['path'],ck['sha256']);cp=P(ck['path']).parent/'actual_config.json';track(cp);ac=read(cp);tr=ck['training_result'];assert tr['updates']==500 and tr['initialization_matches'] and tr['source_schedule_matches'];assert tr['hashes']['initial_tensor_sha256']==bck['initial_tensor_sha256']
   meta[method]=dict(checkpoint=ck['path'],checkpoint_sha256=ck['sha256'],update=500,semantic_bytes=ck['semantic_bytes'],field_cap=0 if e['mode']=='pure_short' else ck['field_cap'],widths=ck['widths'],actual_config=str(cp),training_gpu_seconds=tr['training_gpu_seconds_including_engineering'],peak_allocated_bytes=tr['peak_allocated_bytes'],initial_tensor_sha256=tr['hashes']['initial_tensor_sha256'],base_sequence_sha256=tr['hashes']['actual_batch_sequence_sha256'],text_sequence_sha256=tr['hashes']['actual_text_sequence_sha256'],checkpoint_file_bytes=P(ck['path']).stat().st_size)
   assert meta[method]['base_sequence_sha256']==cfg['base_batch_sequence_sha256'];assert meta[method]['text_sequence_sha256']==cfg['actual_text_sequence_sha256']
 for m,cc in cases.items():assert len(cc)==44
 order=['new4096_500']+[v+'_'+mo for v in ['31K','30K','28K'] for mo in MODES];mainrows=[];summaries={}
 for s in SCOPES:
  for m in order:
   cc=[c for c in cases[m].values() if scope(c,s)];z=summary(cc);summaries[m,s]=z;row=dict(scope=s,method=m,label=LABEL[m],**meta[m],**z)
   if m!='new4096_500':
    for ref,rm in [('same_restorer_pure_short',m.split('_')[0]+'_pure_short'),('full32_baseline','new4096_500')]:
     rz=summary([cases[rm][c['root_id']] for c in cc])
     for k in KEYS:row['delta_'+ref+'_'+k]=z[k]-rz[k] if z[k] is not None and rz[k] is not None else None
   mainrows.append(row)
 csvout(out/'main_table.csv',mainrows);write(out/'configuration_manifest.json',meta)
 # Reconcile all requested cells against the official aggregate rather than trusting a fresh calculation.
 sourcecols={'entity_F1':'entity_F1','extra_entities':'extra_entities','number_F1':'number_F1','extra_numbers':'extra_numbers','unit_extra':'unit_extra','ID_hits':'ID_hits','ID_ref':'ID_ref','supported_correct':'supported_correct','supported_wrong':'supported_wrong','pending':'pending','chrF':'chrF'};nchecked=0
 for x in csv.DictReader((fs/'aggregate.csv').open()):
  if x['mode'] not in MODES:continue
  z=summaries[x['variant']+'_'+x['mode'],x['condition']]
  for src,dst in sourcecols.items():
   value=None if x[src]=='' else float(x[src]);assert close(z[dst],value),(x,src,z[dst]);nchecked+=1
 # Recalculate per-root directions, retain every source row for the requested methods.
 rootrows=[];deltarows=[];directions=[];sourcechecks=0
 official=list(csv.DictReader((fs/'direction_counts.csv').open()));official_lookup={(x['variant']+'_'+x['mode'],x['condition'],x['reference'],x['metric']):x for x in official if x['mode'] in MODES}
 for m in order:
  for rid,c in cases[m].items():rootrows.append(dict(method=m,root_id=rid,condition=c['condition'],root_bytes=c['root_bytes'],**metric_values(c)))
  if m=='new4096_500':continue
  for s in SCOPES:
   cc=[c for c in cases[m].values() if scope(c,s)];z=summaries[m,s]
   for ref,rm in [('pure_short',m.split('_')[0]+'_pure_short'),('full32','new4096_500')]:
    rz=summaries[rm,s];deltarows.append(dict(scope=s,method=m,reference=ref,roots=len(cc),**{k: z[k]-rz[k] if z[k] is not None and rz[k] is not None else None for k in KEYS}))
    for k in METRICS:
     ds=[metric_values(c)[k]-metric_values(cases[rm][c['root_id']])[k] if metric_values(c)[k] is not None and metric_values(cases[rm][c['root_id']])[k] is not None else None for c in cc];ct=collections.Counter(direction(d,k) for d in ds);row=dict(method=m,scope=s,reference=ref,metric=k,roots=len(cc),improved=ct['改善'],tied=ct['持平'],degraded=ct['退化'],NA=ct['NA'],median_delta=statistics.median([d for d in ds if d is not None]) if any(d is not None for d in ds) else None);directions.append(row)
     if s in GROUPS+['natural_new','natural_regression']:
      sr=official_lookup[m,s,ref,k]
      for a,b in [('改善','improved'),('持平','tied'),('退化','degraded'),('NA','NA')]:assert int(sr[a])==row[b];sourcechecks+=1
      assert close(None if sr['median_delta']=='' else float(sr['median_delta']),row['median_delta'])
 csvout(out/'per_root.csv',rootrows);csvout(out/'paired_differences.csv',deltarows);csvout(out/'direction_counts.csv',directions)
 # Same-checkpoint250 pure-root references are existing predictions; do not manufacture unrun hybrid250 results.
 aux=[]
 for e in lines(ev/'case_manifest.jsonl')+lines(se/'case_manifest.jsonl'):
  if e['method'] not in ['new4096_250','31K_250','30K_250','28K_250']:continue
  c=read(e['path']);aux.append(c)
 auxrows=[]
 for m in ['new4096_250','31K_250','30K_250','28K_250']:
  for s in SCOPES:
   cc=[c for c in aux if c['method']==m and scope(c,s)];auxrows.append(dict(method=m,scope=s,update=250,**summary(cc)))
 csvout(out/'auxiliary_250_existing_pure_roots.csv',auxrows)
 partial=[]
 for f in sorted(r.glob('section*_train_*/*/training_result.json')):
  x=read(f);up=x.get('updates');
  if up is not None and up<500:partial.append(dict(variant=x.get('variant'),updates=up,stop_reason=x.get('stop_reason'),training_gpu_seconds=x.get('training_gpu_seconds_including_engineering'),source=str(f),comparison='outside fixed-budget requested family;250 only with matching250 reference'))
 # Also report expression result when named result.json.
 for f in sorted(r.glob('section4_train_EXPRESSION/*/result.json')):
  x=read(f)
  if x.get('updates',500)<500 and not any(y['source']==str(f) for y in partial):partial.append(dict(variant='EXPRESSION',updates=x['updates'],stop_reason=x.get('stop_reason'),source=str(f),comparison='outside fixed-budget requested family; use250 vs250; never278 vs500'))
 csvout(out/'partial_configurations.csv',partial)
 # Consolidated review file uses cached outputs only; parser evidence remains automatic, never labelled human.
 def allpairs():
  for rid,b in sorted(cases['new4096_500'].items()):
   for i,p in enumerate(b['predictions']):yield dict(root_id=rid,condition=b['condition'],row=p['row'],predictions={m:{k:v for k,v in cases[m][rid]['predictions'][i].items() if k!='row'} for m in order},human_review_status='PENDING_HUMAN_REVIEW')
 jout(out/'paired_predictions.jsonl',allpairs())
 unitrows=[];idrows=[]
 for m in order:
  for rid,c in cases[m].items():
   for p in c['predictions']:
    base=dict(method=m,root_id=rid,condition=c['condition'],row_id=p['row']['row_id'],leaf=p['row']['leaf'],reference=p['row']['ref'],hyp=p['hyp'])
    if p.get('unit'):unitrows.append(dict(base,**{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in p['unit'].items()}))
    if p.get('identifier'):idrows.append(dict(base,**{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in p['identifier'].items()},complete_fact=status(p)))
 csvout(out/'unit_all_cases.csv',unitrows);csvout(out/'identifier_all_cases.csv',idrows)
 # Prototype4096 isolation: exact same chosen value fields; check binary deserialization and replay.
 protos={(e['root_id'],e['method']):e for e in lines(pr/'case_manifest.jsonl') if e['source']=='extracted' and e['cap']==4096};enc=latest(r,'encode');roots={e['root_id']:P(e['folder'])/'root.fp16' for e in lines(enc/'input_manifest.jsonl')};auditpairs=[];naturalpairs=[];transition=collections.Counter();rel=collections.defaultdict(collections.Counter);protobytes=[]
 from .sidecar import repair
 for rid,b in sorted(cases['new4096_500'].items()):
  es={name:protos[rid,name] for name in ['roles','values_same_fields_as_roles']};cs={name:read(e['path']) for name,e in es.items()};bs={name:lines(P(e['path']).parent/'bindings.jsonl') for name,e in es.items()};root=roots[rid].read_bytes();recordsets={};
  for name,e in es.items():
   track(e['path'],e['sha256']);payload=P(e['path']).parent/'fields.bin';track(payload);rr,st=deserialize(root,payload.read_bytes());recordsets[name]=[(v['slot'],v['kind'],v['occurrence'],v['value']) for v in rr];replayed,_,_=repair(root,payload.read_bytes(),[p['hyp'] for p in b['predictions']]);assert replayed==[p['hyp'] for p in cs[name]['predictions']];protobytes.append(dict(root_id=rid,condition=b['condition'],mode=name,actual_fields=len(rr),record_bytes=st['total_bytes'],total_bytes=32768+st['total_bytes']))
  assert recordsets['roles']==recordsets['values_same_fields_as_roles'];checks.append(dict(root_id=rid,identical_field_values=True,fields=len(recordsets['roles']),replay_exact=True))
  for i,(a,v,original) in enumerate(zip(cs['roles']['predictions'],cs['values_same_fields_as_roles']['predictions'],b['predictions'])):
   assert a['row']==v['row']==original['row'];fam=a['row'].get('facts',{}).get('relation','natural');sa,sv=status(a),status(v);transition[b['condition'],sv,sa]+=1;cat='roles_only_correct' if truth(a) is True and truth(v) is not True else 'values_only_correct' if truth(v) is True and truth(a) is not True else 'both_correct' if truth(a) is True else 'neither_confirmed';rel[fam][cat]+=1;rel[fam]['sentences']+=1;rel[fam]['text_changed']+=int(a['hyp']!=v['hyp'])
   row=dict(root_id=rid,condition=b['condition'],row_id=a['row']['row_id'],leaf=a['row']['leaf'],family=fam,category=cat,reference=a['row']['ref'],gold_facts=a['row'].get('facts'),before=original['hyp'],values_hyp=v['hyp'],roles_hyp=a['hyp'],values_status=sv,roles_status=sa,values_parse=v['evidence'].get('semantic'),roles_parse=a['evidence'].get('semantic'),values_bindings=bs['values_same_fields_as_roles'][i],roles_bindings=bs['roles'][i],human_review_status='PENDING_HUMAN_REVIEW')
   if b['source']=='controlled':auditpairs.append(row)
   else:naturalpairs.append(row)
 relations=[dict(family=f,**{k:ct[k] for k in ['sentences','roles_only_correct','values_only_correct','both_correct','neither_confirmed','text_changed']},net_correct=ct['roles_only_correct']-ct['values_only_correct']) for f,ct in sorted(rel.items())];assert sum(x['net_correct'] for x in relations if x['family']!='natural')==61;assert all(x['values_only_correct']==0 for x in relations)
 jout(out/'prototype_4k_sentence_pairs.jsonl',auditpairs);jout(out/'prototype_4k_exclusive_successes.jsonl',[x for x in auditpairs if x['category'] in ['roles_only_correct','values_only_correct']]);jout(out/'prototype_4k_natural_pairs.jsonl',naturalpairs);csvout(out/'prototype_4k_by_relation.csv',relations);csvout(out/'prototype_4k_transitions.csv',[dict(condition=k[0],values_status=k[1],roles_status=k[2],sentences=v) for k,v in sorted(transition.items())]);csvout(out/'prototype_4k_bytes.csv',protobytes);write(out/'prototype_binary_replay_checks.json',checks)
 # Per-kind budget accounting separates role-byte overhead from reader behavior.
 allocations=[];proto_metric_rows=[];proto_metric_deltas=[]
 for m in order[1:]:
  if m.endswith('pure_short'):continue
  for s in SCOPES:
   selected_cases=[(e,cases[m][e['root_id']]) for e in formal_entries if e['method']==m and scope(cases[m][e['root_id']],s)];counts=collections.defaultdict(collections.Counter)
   for e,c in selected_cases:
    data=P(e['root_path']).read_bytes();rr,_=deserialize(data[:c['semantic_bytes']],data[c['semantic_bytes']:]);ss=collections.Counter(x['kind'] for x in rr)
    for p in c['predictions']:
     fields,_=extract(p['row']['ref'])
     for f in fields:counts[f['kind']]['available']+=1
    for k,v in ss.items():counts[k]['selected']+=v
    for a in lines(P(e['path']).parent/'bindings.jsonl'):
     for b in a['bindings']:counts[b['record']['kind']][b['state']]+=1
   for k,ct in sorted(counts.items()):allocations.append(dict(method=m,scope=s,kind=k,available=ct['available'],selected=ct['selected'],dropped=ct['available']-ct['selected'],replaced=ct['REPLACED'],unchanged=ct['UNCHANGED'],no_match=ct['NO_MATCH_KEEP_ORIGINAL'],ambiguous=ct['AMBIGUOUS_KEEP_ORIGINAL'],other=sum(v for key,v in ct.items() if key not in ['available','selected','REPLACED','UNCHANGED','NO_MATCH_KEEP_ORIGINAL','AMBIGUOUS_KEEP_ORIGINAL'])))
 for s in SCOPES:
  pc={}
  for mode in ['roles','values_same_fields_as_roles']:
   cc=[read(protos[rid,mode]['path']) for rid,b in cases['new4096_500'].items() if scope(b,s)];pc[mode]=summary(cc);proto_metric_rows.append(dict(scope=s,mode=mode,**pc[mode]))
  a,b=pc['roles'],pc['values_same_fields_as_roles'];proto_metric_deltas.append(dict(scope=s,comparison='roles minus same-fields values',**{k:a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in KEYS}))
 csvout(out/'field_allocation_by_kind.csv',allocations);csvout(out/'prototype_4k_quality.csv',proto_metric_rows);csvout(out/'prototype_4k_quality_deltas.csv',proto_metric_deltas)
 # Describe ordinal-vs-role literal regressions independently of full-fact confirmation.
 prototype_literal=[]
 for rid,b in sorted(cases['new4096_500'].items()):
  if b['source']!='controlled':continue
  a=read(protos[rid,'roles']['path']);v=read(protos[rid,'values_same_fields_as_roles']['path'])
  for pa,pv in zip(a['predictions'],v['predictions']):
   atom_a=pa['evidence']['atoms'];atom_v=pv['evidence']['atoms'];loss={}
   for k in ['entities','numbers','units']:
    loss[k+'_hit_delta']=atom_a[k]['hit']-atom_v[k]['hit'];loss[k+'_extra_delta']=atom_a[k]['extra']-atom_v[k]['extra']
   ida=pa.get('identifier');idv=pv.get('identifier')
   if ida:loss['ID_hit_delta']=int(ida['exact'])-int(idv['exact'])
   if any(x!=0 for x in loss.values()):prototype_literal.append(dict(root_id=rid,condition=b['condition'],row=pa['row'],roles_hyp=pa['hyp'],values_hyp=pv['hyp'],roles_complete_fact=status(pa),values_complete_fact=status(pv),deltas=loss,human_review_status='PENDING_HUMAN_REVIEW'))
 jout(out/'prototype_4k_literal_changes.jsonl',prototype_literal)

 prototype_family_quality=[]
 for fam in sorted({x['family'] for x in auditpairs}):
  xx={}
  for mode in ['roles','values_same_fields_as_roles']:
   cc=[]
   for rid,b in cases['new4096_500'].items():
    if b['source']!='controlled':continue
    case=read(protos[rid,mode]['path']);cc.append(dict(case,metrics=case['per_relation'][fam],predictions=[p for p in case['predictions'] if p['row']['facts']['relation']==fam]))
   xx[mode]=summary(cc)
  aa,bb=xx['roles'],xx['values_same_fields_as_roles'];prototype_family_quality.append(dict(family=fam,sentences=aa['sentences'],**{'roles_'+k:aa[k] for k in KEYS},**{'values_'+k:bb[k] for k in KEYS},**{'delta_'+k:aa[k]-bb[k] if aa[k] is not None and bb[k] is not None else None for k in KEYS}))
 csvout(out/'prototype_4k_relation_quality.csv',prototype_family_quality)

 # Natural coverage: no human field recall denominator exists; report extraction incidence, never label it recall.
 exrows=list(csv.DictReader((pr/'extraction_by_sentence.csv').open()));coverage=[];fieldtypes=[]
 for s in ['controlled_all','natural_new','natural_regression']:
  cc=[c for c in cases['new4096_500'].values() if scope(c,s)];ps=[p for c in cc for p in c['predictions']];ex=[]
  for c in cc:
   for p in c['predictions']:
    ff,info=extract(p['row']['ref']);ex.append((c,p,ff,info))
    for f in ff:fieldtypes.append(dict(scope=s,root_id=c['root_id'],row_id=p['row']['row_id'],kind=f['kind'],role=f['role'],event=f['event'],value=f['value']))
  records=sum(len(a[2]) for a in ex);typed=collections.Counter(f['kind'] for a in ex for f in a[2]);roles=sum(f['role']!='unknown' for a in ex for f in a[2]);scov=sum(bool(a[2]) for a in ex);parsed=sum(a[3]['parsed'] for a in ex);gold=sum(int(x['gold_fields']) for x in exrows if x['root_id'] in {c['root_id'] for c in cc} and x['gold_fields']);covered=sum(int(x['gold_covered']) for x in exrows if x['root_id'] in {c['root_id'] for c in cc} and x['gold_covered']);coverage.append(dict(scope=s,roots=len(cc),sentences=len(ps),sentences_with_extracted_fields=scov,sentence_extraction_incidence=scov/len(ps),closed_grammar_parsed=parsed,role_known_fields=roles,fields=records,fields_per_sentence=records/len(ps),controlled_gold_fields=gold if s=='controlled_all' else None,controlled_gold_covered=covered if s=='controlled_all' else None,natural_recall='NA:not a natural dataset' if s=='controlled_all' else 'NA:no human field annotation',**dict(typed)))
 csvout(out/'extraction_coverage.csv',coverage);csvout(out/'extracted_fields.csv',fieldtypes)
 # Failure decomposition. Field-level exhaustive categories, sentence-level overlapping flags rather than false exclusive causation.
 attribution=[];residual=[]
 for e in formal_entries:
  if e['mode']=='pure_short':continue
  m=e['method'];c=cases[m][e['root_id']];pure=cases[e['variant']+'_pure_short'][c['root_id']];ba=lines(P(e['path']).parent/'bindings.jsonl');rootbytes=P(e['root_path']).read_bytes();root=rootbytes[:c['semantic_bytes']];rr,st=deserialize(root,rootbytes[c['semantic_bytes']:]);actual_by_slot={};selected=collections.Counter((a['slot'],a['kind'],a['occurrence'],a['value']) for a in rr)
  for i,p in enumerate(c['predictions']):
   fsent,info=extract(p['row']['ref']);actual_by_slot[i]=fsent
   key=lambda a:(i,a['kind'],a['occurrence'],a['value'])
   gold=oracle_fields(p['row']) if c['source']=='controlled' else []
   aset={(a['kind'],a['role'],a['value']) for a in fsent};missing=[a for a in gold if (a['kind'],a['role'],a['value']) not in aset];dropped=[a for a in fsent if not selected[key(a)]];bl=ba[i]['bindings'];ct=collections.Counter();
   for f in missing:ct['source_extraction_missing']+=1
   for f in dropped:ct['budget_overflow_dropped']+=1
   for bind in bl:
    state=bind['state'];record=bind['record'];parsed=ba[i]['candidate_extraction']['parsed'];relbefore=ba[i]['candidate_extraction']['relation'];srcrel=p['row'].get('facts',{}).get('relation')
    if state in ['REPLACED','UNCHANGED']:kind='bound_'+state.lower()
    elif not parsed:kind='generated_schema_unrecognized'
    elif srcrel and relbefore!=srcrel:kind='generated_relation_type_wrong'
    else:kind='binding_unresolved_with_compatible_schema'
    ct[kind]+=1
   detail=dict(method=m,scope=c['condition'],root_id=c['root_id'],row_id=p['row']['row_id'],family=p['row'].get('facts',{}).get('relation','natural'),source_fields=len(fsent),source_gold_available=c['source']=='controlled',selected_fields=len(bl),after_status=status(p),pure_status=status(pure['predictions'][i]),before_schema_parsed=ba[i]['candidate_extraction']['parsed'],before_relation=ba[i]['candidate_extraction']['relation'],**ct);attribution.append(detail)
   if c['source']=='controlled' and truth(p) is not True:residual.append(dict(detail,reference=p['row']['ref'],before=pure['predictions'][i]['hyp'],after=p['hyp'],gold_facts=p['row']['facts'],semantic_evidence=p['evidence']['semantic'],source_extraction_missing=missing,budget_dropped=dropped,bindings=ba[i]['bindings'],human_review_status='PENDING_HUMAN_REVIEW'))
 csvout(out/'failure_attribution_by_sentence.csv',attribution);jout(out/'residual_failures.jsonl',residual);fa=[]
 fieldkeys=['source_extraction_missing','budget_overflow_dropped','bound_replaced','bound_unchanged','generated_schema_unrecognized','generated_relation_type_wrong','binding_unresolved_with_compatible_schema']
 for m in [v+'_'+mo for v in ['31K','30K','28K'] for mo in ['extracted_values_max','extracted_roles']]:
  for s in SCOPES:
   aa=[x for x in attribution if x['method']==m and scope(cases[m][x['root_id']],s)]
   fa.append(dict(method=m,scope=s,sentences=len(aa),remaining_not_confirmed=sum(x['after_status']!='correct' for x in aa),source_gold_available=s not in ['natural_new','natural_regression'],**{k+'_fields':sum(x.get(k,0) for x in aa) for k in fieldkeys},**{k+'_affected_sentences':sum(x.get(k,0)>0 for x in aa) for k in fieldkeys}))
 csvout(out/'failure_attribution_summary.csv',fa)
 # Per-leaf and relation metrics preserve the original aggregation inputs, plus baseline.
 leafrows=[];famrows=[]
 for m in order:
  for c in cases[m].values():
   for key,met in c['per_leaf'].items():leafrows.append(dict(method=m,root_id=c['root_id'],condition=c['condition'],leaf=key,**metric_values(dict(c,metrics=met,predictions=[p for p in c['predictions'] if p['row']['leaf']==int(key)]))))
   for key,met in c['per_relation'].items():famrows.append(dict(method=m,root_id=c['root_id'],condition=c['condition'],family=key,**metric_values(dict(c,metrics=met,predictions=[p for p in c['predictions'] if p['row']['facts']['relation']==key]))))
 csvout(out/'per_leaf.csv',leafrows);csvout(out/'per_relation.csv',famrows)
 write(out/'reconciliation.json',dict(official_aggregate_cells_matched=nchecked,official_direction_cells_matched=sourcechecks,rootsets_exactly_paired=True,all_4_requested_recoverers_have_500=True,prototype_net_confirmed_correct=61,prototype_roles_exclusive_correct=61,prototype_values_exclusive_correct=0,prototype_replayed_roots=44,new_training_updates=0,new_generation_sentences=0,device='CPU only; no model loaded; no CUDA calls',locked_or_selection_outputs_read=False))
 write(out/'input_manifest.json',inputs);write(out/'checkpoint_availability.json',dict(requested500={m:True for m in order},existing250_pure_methods=['new4096_250','31K_250','30K_250','28K_250'],hybrid250='NOT_RUN; no newly manufactured predictions',partial_outside_requested_family=partial))
 # Select one balanced candidate transparently after this dev audit; preserve original preregistration separately.
 previous=P(r/'shortlist_preregistration.json');track(previous);oldprereg=read(previous);ranked=sorted([m for m in order if m.endswith('values_max') or m.endswith('roles')],key=lambda m:(-summaries[m,'controlled_unseen_entities']['entity_F1'],summaries[m,'controlled_unseen_entities']['extra_entities'],-summaries[m,'controlled_unseen_entities']['ID_hits']));decision=dict(selected='30K_extracted_values_max',reference='new4096_500',parallel_tradeoff='28K_extracted_roles',additional_tradeoff='28K_extracted_values_max',selection_basis='POST_HOC development quality/cost audit requested by user; ID256/256, fewer extra entities, smaller natural chrF loss, nearly same E_F1 and supported-correct count as28Kvalues; not an unbiased test estimate',previous_preregistered_E_first_choice=ranked[0],previous_preregistration_path=str(previous),previous_preregistration_sha256=sha(previous),override_status='explicitly amend next confirmation candidate; do not mislabel this choice as pre-registered',why_not_overall_winner='28Kroles confirms more fullfacts and fewer supported wrong;30Kvalues has near-perfect literal IDs but ordinal role reversal can remain; keep parallel Pareto alternatives visible',next_seeds=[0,1,2],seed_policy=oldprereg['seed_policy'],next_config=dict(meta['30K_extracted_values_max'],mode='extracted_values_max',total_root_byte_cap=32768,source_data='same4096 positions3977original texts',train_steps=500,ordinary_CE_sentences=256,CE_microbatch=8,source_updates={'natural':377,'controlled':123},optimization='same model/loss/AdamW/lr0.0002; paired initialization across baseline/candidate'),selection_or_locked_evaluation_launched=False,new_training_updates_this_step=0)
 write(out/'next_confirmation_decision.json',decision)
 make_report(out,cases,mainrows,summaries,deltarows,directions,relations,auditpairs,naturalpairs,coverage,fa,meta,partial,decision,protobytes)
 # Human-readable representative traces are extracted from complete caches, no human correctness labels invented.
 examples=[]
 for cond in GROUPS:
  sub=[x for x in auditpairs if x['condition']==cond and x['category']=='roles_only_correct'];
  if sub:examples.append(sub[0])
 for x in auditpairs:
  if x['category']=='neither_confirmed' and x['before']!=x['roles_hyp'] and x['family'] in ['payment','identifier'] and not any(y['family']==x['family'] for y in examples):examples.append(x)
 text='# 4 KiB 原型：逐句角色与仅值对照\n\n全2048受控句见prototype_4k_sentence_pairs.jsonl；61条独有成功见prototype_4k_exclusive_successes.jsonl；自然768句另列。此处规则支持不等于人工审核。语义根本身32KiB，加字段后超过32KiB，不纳入主表同预算胜负。\n'
 for x in examples:
  text+='\n## '+x['row_id']+' / '+x['category']+'\n\n'+'\n\n'.join(['**原文**：'+x['reference'],'**修正前**：'+x['before'],'**仅值**：'+x['values_hyp'],'**角色**：'+x['roles_hyp']])+'\n\n```json\n'+json.dumps({k:x[k] for k in ['gold_facts','values_parse','roles_parse','values_bindings','roles_bindings']},ensure_ascii=False,indent=2)+'\n```\n'
 (out/'prototype_4k_examples.md').write_text(text)
 write(out/'scope_and_paused_work.json',dict(scope='existing fixed32KiB section5 comparison and4KiB prototype audit only',zero_training_this_step=True,next_pipeline_automatically_started=False,section6_slot_roundtrip='earlier attempt FAIL:name re not defined; no slot or layout training results used in this report',other_future_experiments='paused at user request to establish quality/cost table first'))
 # Unique file list permits portable review without packaging model weights.
 sources=out/'sources';sources.mkdir();
 import shutil
 for name,fp in [('official_aggregate.csv',fs/'aggregate.csv'),('official_direction_counts.csv',fs/'direction_counts.csv'),('official_case_manifest.jsonl',fs/'case_manifest.jsonl'),('official_checkpoint_registry.json',se/'checkpoint_registry.json'),('prototype_extraction_by_sentence.csv',pr/'extraction_by_sentence.csv'),('prototype_payload_summary.csv',pr/'payload_summary.csv'),('prior_shortlist_preregistration.json',previous)]:shutil.copy2(fp,sources/name)
 for method in ['new4096_500','31K_pure_short','30K_pure_short','28K_pure_short']:shutil.copy2(meta[method]['actual_config'],sources/(method+'_actual_config.json'))
 write(out/'input_manifest.json',inputs)
 ownsource=P(__file__);(out/'quality_cost32.py').write_bytes(ownsource.read_bytes());write(out/'execution.json',dict(client_date='2026-12-08',created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),command=sys.argv,training_updates=0,new_generation_sentences=0,elapsed_seconds=time.monotonic()-started,source_sha256=sha(ownsource),old_files_read_only=True))
 print(json.dumps(dict(output=str(out),summary=read(out/'reconciliation.json'),decision=decision['selected']),ensure_ascii=False,indent=2))


def make_report(out,cases,mainrows,S,deltas,dirs,relations,pairs,naturalpairs,coverage,fa,meta,partial,decision,protobytes):
 order=list(LABEL);order=['new4096_500']+[v+'_'+mo for v in ['31K','30K','28K'] for mo in MODES]
 def compact(s):
  z=[]
  for m in order:
   a=S[m,s];z.append(dict(方案=LABEL[m],根数=a['roots'],平均字节=fmt(a['root_bytes_mean'],1),最大字节=a['root_bytes_max'],实体F1=fmt(a['entity_F1']),额外实体=a['extra_entities'],数字F1=fmt(a['number_F1']),编号=f"{fmt(a['ID_hits'])}/{fmt(a['ID_ref'])}",单位缺失_额外=f"{a['unit_missing']}/{a['unit_extra']}",单位错误句=f"{fmt(a['unit_error_sentences'])}/{fmt(a['unit_sentence_reference'])}",事实正_错_待审=f"{fmt(a['supported_correct'])}/{fmt(a['supported_wrong'])}/{a['pending']}",chrF=fmt(a['chrF'],3)))
  return z
 def dtable(s):
  z=[]
  for m in order[1:]:
   if m.endswith('pure_short'):continue
   a=S[m,s];b=S[m.split('_')[0]+'_pure_short',s];f=S['new4096_500',s]
   def desc(ref):
    items=[]
    for k in ['entity_F1','extra_entities','number_F1','ID_hits','unit_missing','unit_extra','supported_correct','supported_wrong','pending','chrF']:
     d=a[k]-ref[k] if a[k] is not None and ref[k] is not None else None;items.append('NA' if d is None else f'{d:+.4f}' if k.endswith('F1') else f'{d:+.3f}' if k=='chrF' else f'{d:+d}')
    return ' / '.join(items)
   z.append(dict(方案=LABEL[m],字段补回_相对同恢复器纯短根=desc(b),最终净变化_相对完整32K=desc(f)))
  return z
 doc='# 固定 32 KiB 的质量与成本对照\n\n本次新增训练更新 **0**，新增模型生成 **0**；只重算既有缓存、核对正式CSV和二进制记录。32 KiB指每根上限32768字节，不表示每根都填满。主表为同一GPU0/float32/beam5/batch16/max128已生成结果，全部500步；32个受控独立根（四格各8根，仅描述性证据，不宣称统计显著）、8个新自然对话根、4个旧自然回归根严格配对。选择集、锁定集输出未读取。\n\n'
 doc+='## 结论与候选\n\n不能选出一个全面占优的配置。陌生实体两格合计16根中，28K＋仅值的实体F1最高；30K＋仅值的额外实体更少、编号256/256，自然chrF代价更小；28K＋角色确认的完整事实最多、已确认错误最少，但编号只有152/256，自然chrF损失更大。编号是原字符串出现即完整命中，不能代表编号归属关系正确。\n\n'
 trade=[]
 for m in ['new4096_500','30K_extracted_values_max','28K_extracted_values_max','28K_extracted_roles']:
  a=S[m,'controlled_unseen_entities'];nat=S[m,'natural_new'];old=S[m,'natural_regression'];trade.append(dict(方案=LABEL[m],实体F1=fmt(a['entity_F1']),额外实体=a['extra_entities'],数字F1=fmt(a['number_F1']),编号=f"{a['ID_hits']}/{a['ID_ref']}",事实正_错_待审=f"{a['supported_correct']}/{a['supported_wrong']}/{a['pending']}",新自然chrF=fmt(nat['chrF'],3),新自然Δ=fmt(nat['chrF']-S['new4096_500','natural_new']['chrF'],3),旧自然Δ=fmt(old['chrF']-S['new4096_500','natural_regression']['chrF'],3)))
 doc+=table(trade)+'\n\n本轮据质量与成本表，选择 **30K＋仅值（2048B字段上限）** 进入下一轮与完整32K普通CE的配对多seed和锁定集确认；保留28K＋角色为完整事实优先的并列候选，28K＋仅值保留实体/数字召回取舍。选择30K＋仅值是本次查看development结果后的决策，**不是原“实体F1优先”预注册规则的选择**（原规则会选28K＋仅值），不能倒写为预注册胜出；具体修订及理由见next_confirmation_decision.json。本步仅冻结下一轮配置，未启动任何新训练或锁定集评估。\n\n'
 doc+='## 主表：同500步、实际字节与质量\n\nmain_table.csv每行包含实际checkpoint完整路径、SHA256、初始化和日程哈希、布局、语义字节、字段上限、根数、平均/最大实际字节，以及各项配对差。每根root.bin已核对长度、SHA256及预测原文一致。字段头、字典、索引、类型、可选角色和填充全部计费；不足上限的剩余空间未补回语义坐标。纯短根只用于分解让出空间的代价，不把其较小存储冒充完整32K。仅值主表使用同预算最大字段覆盖，隔离角色效果的相同字段子集另列原型审计。\n\n**计数口径**：实体/数字F1先汇总hit/reference/predicted再算micro-F1；chrF为逐根平均、自然一根一对话。单位“缺失”=reference−hit、“额外”=predicted−hit；单位错误句另按原逐句unit检查，含缺失、错类、多余单位，不把额外单位数单独称总错误。受控事实分为闭合语法支持正确／支持错误／待审，未人工复核。自然实体为规则候选而非NER金标；自然完整事实及编号分母未知，NA，全部自然句保留待审。\n\n'
 for s,title in [('controlled_all','受控32根/2048句总表'),('controlled_unseen_entities','陌生实体16根/1024句'),('natural_new','新自然对话8根/512句'),('natural_regression','旧自然回归4根/256句')]:doc+='### '+title+'\n\n'+table(compact(s))+'\n\n'
 doc+='### 受控四格分表\n\n'
 for s in GROUPS:doc+='#### '+s+'\n\n'+table(compact(s))+'\n\n'
 doc+='## 两种配对差：补回多少，最终净赚/损多少\n\n以下每个单元依次为 **Δ实体F1 / Δ额外实体 / Δ数字F1 / Δ编号命中 / Δ单位缺失 / Δ额外单位 / Δ完整事实正确 / Δ错误 / Δ待审 / ΔchrF**。计数为同一批根相减；F1为micro差值，不是平均每根差。正负号为原数值方向，额外错误减少时为负值。编号分母固定，见主表。CSV同时提供所有指标、每根配对和改善/持平/退化计数。\n\n'
 for s,title in [('controlled_all','受控全部'),('controlled_unseen_entities','陌生实体'),('natural_new','新自然'),('natural_regression','旧自然回归')]+[(g,g) for g in GROUPS]:doc+='### '+title+'\n\n'+table(dtable(s))+'\n\n'
 doc+='## 改善／持平／退化发生在多少根\n\n以下为相对完整32K，列分别是实体F1、编号命中、完整事实正确、chrF的“改善/持平/退化/NA”。所有指标及相对同恢复器纯短根版本均在direction_counts.csv，并已逐格核对正式direction_counts.csv。NA不计持平；某一指标改善不意味着该根全面改善。\n\n'
 for s in ['controlled_unseen_entities','natural_new','natural_regression']:
  tt=[]
  for m in order[1:]:
   if m.endswith('pure_short'):continue
   rr={'方案':LABEL[m]}
   for k in ['entity_F1','identifier_hits','supported_correct','chrF']:
    x=next(x for x in dirs if x['scope']==s and x['method']==m and x['reference']=='full32' and x['metric']==k);rr[k]='/'.join(str(x[n]) for n in ['improved','tied','degraded','NA'])
   tt.append(rr)
  doc+='### '+s+'\n\n'+table(tt)+'\n\n'
 doc+='## “角色多确认61事实”的逐句来源\n\n这是 **32KiB原语义根＋最多4KiB额外字段的原型**，不是固定32KiB正式结果。角色与仅值使用逐项相同的字段（slot/type/occurrence/value）；44根二进制反序列化逐项相等，读回重放与历史缓存完全一致。角色记录多出的字节也在prototype_4k_bytes.csv逐根列出。\n\n'+table(relations)+'\n\n61条全部是借贷（debt），角色独有成功61、仅值独有成功0，净增61；支付、编号、日期等关系没有独有成功。不能解释为角色对所有关系全面有效。完整2048句配对、双方解析、源事实及字段绑定轨迹见prototype_4k_sentence_pairs.jsonl，61条单独在prototype_4k_exclusive_successes.jsonl；所有状态转换另列。此处“成功”始终是冻结闭合语法确认，不是人工准确率。\n\n'
 ex=next(x for x in pairs if x['category']=='roles_only_correct');doc+=f"典型原文：`{ex['reference']}`\n\n修正前：`{ex['before']}`\n\n仅值：`{ex['values_hyp']}`\n\n角色：`{ex['roles_hyp']}`\n\n解析依据：源事实subject为出借人、object为借入人；`X borrowed ... from Y`的subject=Y、object=X。仅值按文本姓名出现次序替换，姓名本身均命中仍可把出借/借入关系反转；角色按subject/object匹配，冻结解析中subject/object错项消失。典型逐绑定JSON见prototype_4k_examples.md。\n\n"
 pq=list(csv.DictReader((out/'prototype_4k_quality.csv').open()));pd=list(csv.DictReader((out/'prototype_4k_quality_deltas.csv').open()));qt=[]
 for x in pq:
  if x['scope']=='controlled_all':qt.append({k:x[k] for k in ['mode','entity_F1','extra_entities','number_F1','ID_hits','ID_ref','unit_missing','unit_extra','supported_correct','supported_wrong','pending']})
 doc+='### 同字段角色收益是否伴随其他退化\n\n'+table(qt)+'\n\n这61条是完整事实的净增，并不代表所有字段指标都改善。对全部受控句，角色版相对同字段仅值的编号完整命中**少191/512**，数字F1下降0.17295、额外数字增加289、单位错误句增加9；这些负结果和借贷关系收益必须同时解释。仅值可以在输出关系模板不被识别时按类型/序号替换编号、数字；角色版要求兼容事件与角色，因而可能保留错误编号或数字。具体数值、逐句字面命中下降和双方状态见prototype_4k_quality_deltas.csv及prototype_4k_literal_changes.jsonl。完整事实“支持正确→非正确”的角色独有退化为0；其他wrong/pending转换仍在完整状态表中保留。按六种关系的所有质量指标及差值另见prototype_4k_relation_quality.csv。\n\n'
 doc+='### 自然对话中能否观察到角色收益\n\n原型12个自然根768句的角色/相同字段仅值输出 **逐字相同768/768**；没有观察到角色带来的自由生成差异，更不能声称多确认自然完整事实。自然字段全部来自literal fallback，闭合关系提取为0/768句、已知角色字段0/133条，新自然有字段83/512句（16.21%）、旧自然39/256句（15.23%）；这既限制角色策略的应用，也限制按模板提取器对真实对话的外推。\n\n'+table(coverage)+'\n\n“句子有字段比例”是提取触发比例，不是召回率。自然没有人工关键字段全集，无法给出漏提率；姓名的闭合语法提取为0，fallback不做自然姓名NER。自动提取数字等的133条记录不能替代自然事实金标。\n\n'
 doc+='## 剩余失败在哪里\n\n字段级分解为：源提取缺失、序列化预算丢弃、成功绑定，以及生成句结构无法识别／已识别成其他关系／同关系中仍无法唯一对齐。每条生成与逐字段状态保留于residual_failures.jsonl；failure_attribution_summary.csv另有全部条件、涉及句数和字段数。按id/num/date/unit/name/polarity拆分的可用/入库/丢弃/绑定计数见field_allocation_by_kind.csv。自然源没有字段全集，表中提取缺失0只表示未提供该金标，不能解读为自然漏提率0。各失败标志可在同一句同时出现，**不能把这些字段计数当作互斥因果占比**。pending包括规则覆盖不足和实际生成损坏，两者无法仅靠当前自动解析完全区分。\n\n'
 for s in ['controlled_all','controlled_unseen_entities','natural_new']:
  ff=[]
  for x in fa:
   if x['scope']==s:ff.append(dict(方案=LABEL[x['method']],未确认句=x['remaining_not_confirmed'],提取缺失字段=x['source_extraction_missing_fields'],预算丢弃字段=x['budget_overflow_dropped_fields'],已绑定字段=x['bound_replaced_fields']+x['bound_unchanged_fields'],生成结构无法解析=x['generated_schema_unrecognized_fields'],生成关系类别错误=x['generated_relation_type_wrong_fields'],同结构仍无法对齐=x['binding_unresolved_with_compatible_schema_fields']))
  doc+='### '+s+'\n\n'+table(ff)+'\n\n'
 doc+='例如30K＋仅值的1934个丢弃字段中，1927是极性、7是姓名；30K＋角色丢弃3674个，其中2048极性、1626姓名。角色的额外记录字节在同预算下直接减少姓名保护覆盖。两者编号字段均已存全512个，但仅值有1个无法绑定、角色有220个无法绑定，故不能把角色版编号落后解释为编号未入库。\n\n受控提取覆盖可直接对照受控源金标，不能把未绑定归咎于训练样本没提供字段。31K/30K字段上限确实造成丢弃；28K所有字段能装下，仍有大量原生成不满足目标事件结构，角色记录因此无兼容落点。仅值按类型与出现序号更容易补回编号、数字，但不保证人物角色正确；其错误事实不能用高ID命中掩盖。剩余错误说明当前“先自由生成、后替换”受生成骨架和对齐规则双重限制，不能据此宣布压缩表示不可恢复。\n\n新自然对话的字段非常少：固定保留1/2/4KiB字段空间，实际记录远未填满，未用字节并未还给语义根。加记录相对纯短根只带来很小chrF补偿，抵不过缩短语义根的损失；自然没有关系金标，不能把chrF下降直接定性为人工语义退化。\n\n'
 doc+='## checkpoint、其他成本与复现\n\n'+table([dict(方案=k,checkpoint=v['checkpoint'],SHA256=v['checkpoint_sha256'],步数=v['update'],原训练秒=fmt(v['training_gpu_seconds'],3),峰值GiB=fmt(v['peak_allocated_bytes']/(1024**3),3) if v['peak_allocated_bytes'] else '未从本表来源核验') for k,v in meta.items() if k=='new4096_500' or k.endswith('pure_short')])+'\n\n三个短根方法训练均500步、同初始化/同batch/同文本日程，使用普通CE256句、microbatch8；混合方案复用其对应短根恢复器，字段后处理没有额外训练。原训练费用只计一次，不能把共享同一checkpoint的纯/仅值/角色分别当三次训练成本。模型checkpoint文件含优化器，文件大小不等于推理参数大小；A2为3,965,440参数，float32参数15,861,760字节，SONAR与PCA等共享资产另见源模型清单。上述共享模型费用不计入每根32768B，不能当不存在。\n\n本次没有重新计时推理；缓存未提供可靠的逐方案A2恢复与字段后处理独立P50/P95，因此不编造延迟或吞吐比较。正式成本结论限于已核对的载荷字节及已有训练资源记录。短根仍一次恢复64句，后处理增加串行工作量；是否减少实际恢复延迟须另测。原始64×1024维FP16为131072B，本对照≤32768B，均包含实际字段账目；但这些根的原文字节本身更小，已有UTF8直存参考44根均≤4744B，应保留其存储参考，不能称这里比原文省空间。\n\n'
 doc+='本表请求的四种恢复器均有500步，不存在需降到250共同检查点的缺项；已有250纯根结果另列auxiliary_250_existing_pure_roots.csv，混合250未运行，不由500推算。其他部分完成配置见partial_configurations.csv（表达改写278步受时间上限停止，只允许250对250，属于本表范围外）。\n\n'
 doc+='## 下一轮冻结边界\n\n选择30K＋仅值与32K普通CE进行seed0/1/2配对：复用双方seed0，seed1/2只改初始化；来源377自然/123受控、基础根和文本序列、4096位置3977原文、普通CE256、micro8、500更新/30分钟上限、优化器与学习率全部固定。先冻结配置，再一次性检查保留选择根，最后对锁定根做一次确认，不根据锁定输出调参。保留28K＋角色和28K＋仅值的取舍结果，暂不把它们一并扩成多方案搜索。本步新增训练0，未自动启动多seed，也未解码选择/锁定集。自然完整事实继续待人工审阅，不能以本表自动分数替代。\n\n复现命令和输入SHA见execution.json/input_manifest.json；CPU导出脚本quality_cost32.py，只读取历史结果，不加载训练模型。正式CSV单元格及根方向核对计数见reconciliation.json，所有负结果保留。\n'
 (out/'固定32KiB的质量与成本对照.md').write_text(doc)

if __name__=='__main__':main()
