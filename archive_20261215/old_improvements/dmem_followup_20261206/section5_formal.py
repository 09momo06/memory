"""Matched-mask deployment comparison, every actual joint root at most32768 bytes."""
import collections,statistics
import numpy as np
from .common import *
from .sidecar import extract,oracle_fields,select,serialize,repair
from .field_errors import code_details,unit_details
from .frozen.evaluate import score
from .first_report import metric_values,METRICS,direction,micro

def execute(ctx):
    evaluation=latest(ctx.run,'section5_evaluate');entries=[x for x in rows(evaluation/'case_manifest.jsonl') if x['checkpoint']==500];assert entries,'No matched500 checkpoint available; preserve partial training/evaluation, formal500 comparison remains incomplete'
    inputs={(x['variant'],x['root_id']):x for x in rows(evaluation/'input_manifest.jsonl')};references={x['root_id']:read(Path(x['path'])) for x in rows(latest(ctx.run,'evaluate')/'case_manifest.jsonl') if x['method']=='new4096_500'}
    inv=inventory(ctx);train=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']};manifest=[];costs=[];deltas=[];flat=[];leaves=[];families=[];protected=[];cache=ctx.out/'deployments';cache.mkdir();budget=[]
    write(ctx.out/'protocol.json',dict(total_byte_cap=32768,semantic_layouts={'31K':[120,120,248,504],'30K':[112,112,240,496],'28K':[96,96,224,480]},field_policy='unchanged from zero-training prototype',matched_pure_semantic=True,all_field_headers_dictionary_indices_padding_billed=True,writer_can_read_source=True,reader='joint serialized bytes + base generated text, no scoring references',main_checkpoint=500,oracle_separate=True))
    for entry in entries:
        base=read(Path(entry['path']));rid=base['root_id'];inp=inputs[(entry['variant'],rid)];root=(Path(inp['folder'])/'root.fp16').read_bytes();assert len(root)==inp['root_bytes'];cap=inp['field_cap'];full=references[rid];rs=[p['row'] for p in base['predictions']];hyps=[p['hyp'] for p in base['predictions']];actual=[];oracle=[]
        for slot,row in enumerate(rs):
            fs,ex=extract(row['ref']);actual.extend(dict(f,slot=slot) for f in fs);oracle.extend(dict(f,slot=slot) for f in oracle_fields(row))
        variants=[('pure_short',None,None,None,None)]
        for source,records in [('extracted',actual)]+([('oracle',oracle)] if base['source']=='controlled' else []):
            rp,rc,rd=select(root,records,cap,True,source=='oracle');vp,vc,vd=select(root,records,cap,False,source=='oracle');mp=serialize(root,rc,False,source=='oracle');assert len(mp)<=cap
            variants.extend([(source+'_values_max',vp,vc,vd,records),(source+'_roles',rp,rc,rd,records),(source+'_values_same_fields',mp,rc,rd,records)])
        for mode,payload,chosen,dropped,records in variants:
            method=entry['variant']+'_'+mode;folder=cache/digest(dict(root_id=rid,method=method));folder.mkdir(parents=True);file=folder/'root.bin';joint=root+(payload or b'');file.write_bytes(joint);assert len(file.read_bytes())<=32768
            if payload is None:corrected=hyps;audit=[];stats=dict(total_bytes=0,header_bytes=0,dictionary_bytes=0,record_bytes=0,padding_bytes=0,records=0,unique_strings=0)
            else:
                read_bytes=file.read_bytes();semantic=read_bytes[:len(root)];fields=read_bytes[len(root):];corrected,audit,stats=repair(semantic,fields,hyps);assert semantic==root
            metrics,evidence=score(rs,corrected,oldpool,newpool);perleaf={};perfamily={};preds=[]
            for row,h,e in zip(rs,corrected,evidence):
                p=dict(row=row,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                if row.get('facts',{}).get('relation')=='identifier':p['identifier']=code_details(row,h)
                if 'facts' in row:p['unit']=unit_details(row,h)
                preds.append(p)
            for leaf in range(1,5):
                ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];perleaf[str(leaf)]=score([rs[i] for i in ids],[corrected[i] for i in ids],oldpool,newpool)[0]
            for fam in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                ids=[i for i,r in enumerate(rs) if r['facts']['relation']==fam];perfamily[fam]=score([rs[i] for i in ids],[corrected[i] for i in ids],oldpool,newpool)[0]
            case=dict(root_id=rid,condition=base['condition'],source=base['source'],replicate=base['replicate'],conversation_id=base['conversation_id'],variant=entry['variant'],method=method,n=64,root_bytes=len(joint),semantic_bytes=len(root),field_bytes=stats['total_bytes'],field_cap=cap,metrics=metrics,per_leaf=perleaf,per_relation=perfamily,predictions=preds)
            write(folder/'case.json',case);jsonl(folder/'bindings.jsonl',audit);manifest.append(dict(root_id=rid,variant=entry['variant'],mode=mode,method=method,path=str(folder/'case.json'),sha256=sha(folder/'case.json'),root_path=str(file),root_sha256=sha(file),actual_root_bytes=len(joint)))
            flat.append(dict(root_id=rid,condition=base['condition'],variant=entry['variant'],mode=mode,root_bytes=len(joint),semantic_bytes=len(root),field_bytes=stats['total_bytes'],**metric_values(case)))
            for label,ref in [('pure_short',base),('full32',full)]:
                a=metric_values(ref);b=metric_values(case)
                for k in METRICS:
                    d=b[k]-a[k] if a[k] is not None and b[k] is not None else None;deltas.append(dict(root_id=rid,condition=base['condition'],variant=entry['variant'],mode=mode,reference=label,metric=k,delta=d,direction=direction(d,k)))
            bindings=[b for a in audit for b in a['bindings']];ct=collections.Counter(b['state'] for b in bindings)
            lost=sum(p['evidence'].get('semantic',{}).get('semantic_correct') is True and e.get('semantic',{}).get('semantic_correct') is not True for p,e in zip(base['predictions'],evidence))
            costs.append(dict(root_id=rid,condition=base['condition'],variant=entry['variant'],mode=mode,semantic_bytes=len(root),**stats,total_root_bytes=len(joint),cap=cap,available_fields=len(records) if records else 0,selected_fields=len(chosen) if chosen else 0,dropped_fields=len(dropped) if dropped else 0,bound=ct['REPLACED']+ct['UNCHANGED'],no_match=ct['NO_MATCH_KEEP_ORIGINAL'],ambiguous=ct['AMBIGUOUS_KEEP_ORIGINAL'],supported_facts_lost=lost,compression_vs_raw_FP16=131072/len(joint),root_to_UTF8_text_ratio=len(joint)/sum(len(r['ref'].encode()) for r in rs)))
            for key,met in perleaf.items():leaves.append(dict(root_id=rid,condition=base['condition'],method=method,leaf=key,**metric_values(dict(case,metrics=met,predictions=[p for p in preds if p['row']['leaf']==int(key)]))))
            for key,met in perfamily.items():families.append(dict(root_id=rid,condition=base['condition'],method=method,family=key,**metric_values(dict(case,metrics=met,predictions=[p for p in preds if p['row']['facts']['relation']==key]))))
            if mode=='extracted_roles':
                for p,before in zip(preds,base['predictions']):
                    if 'identifier' in p:protected.append(dict(root_id=rid,variant=entry['variant'],row=p['row'],pure_short=before['hyp'],with_fields=p['hyp'],identifier=p['identifier'],complete_semantics=p['evidence']['semantic']))
        print('formal_root',entry['variant'],rid,flush=True)
    jsonl(ctx.out/'case_manifest.jsonl',manifest);csvwrite(ctx.out/'per_root.csv',flat);csvwrite(ctx.out/'payload_costs.csv',costs);csvwrite(ctx.out/'paired_root_deltas.csv',deltas);csvwrite(ctx.out/'per_leaf.csv',leaves);csvwrite(ctx.out/'per_relation.csv',families);jsonl(ctx.out/'identifier_binding_cases.jsonl',protected)
    counts=[];summary=[]
    for variant in sorted({x['variant'] for x in manifest}):
        for mode in sorted({x['mode'] for x in manifest if x['variant']==variant}):
            for condition in GROUPS+['natural_new','natural_regression']:
                sub=[x for x in manifest if x['variant']==variant and x['mode']==mode];cc=[read(Path(x['path'])) for x in sub if read(Path(x['path']))['condition']==condition]
                if not cc:continue
                e=micro(cc,'entities');n=micro(cc,'numbers');u=micro(cc,'units');vs=[metric_values(c) for c in cc]
                summary.append(dict(variant=variant,mode=mode,condition=condition,roots=len(cc),entity_F1=e['f1'],extra_entities=e['extra'],number_F1=n['f1'],extra_numbers=n['extra'],unit_extra=u['extra'],ID_hits=sum(v['identifier_hits'] or 0 for v in vs) if condition in GROUPS else None,ID_ref=sum(v['identifier_reference'] or 0 for v in vs) if condition in GROUPS else None,supported_correct=sum(v['supported_correct'] or 0 for v in vs) if condition in GROUPS else None,supported_wrong=sum(v['supported_wrong'] or 0 for v in vs) if condition in GROUPS else None,pending=sum(v['pending'] for v in vs),chrF=statistics.mean(v['chrF'] for v in vs)))
                for ref in ['pure_short','full32']:
                    for k in METRICS:
                        ds=[d for d in deltas if d['variant']==variant and d['mode']==mode and d['condition']==condition and d['reference']==ref and d['metric']==k];ct=collections.Counter(d['direction'] for d in ds);vv=[d['delta'] for d in ds if d['delta'] is not None]
                        counts.append(dict(variant=variant,mode=mode,condition=condition,reference=ref,metric=k,改善=ct['改善'],持平=ct['持平'],退化=ct['退化'],NA=ct['NA'],median_delta=statistics.median(vv) if vv else None))
    csvwrite(ctx.out/'aggregate.csv',summary);csvwrite(ctx.out/'direction_counts.csv',counts)
    byte_summary=[]
    for variant in sorted({x['variant'] for x in manifest}):
        for mode in ['pure_short','extracted_roles','extracted_values_max','extracted_values_same_fields']:
            cs=[c for c in costs if c['variant']==variant and c['mode']==mode];byte_summary.append(dict(variant=variant,mode=mode,roots=len(cs),total_bytes_max=max(c['total_root_bytes'] for c in cs),total_bytes_mean=statistics.mean(c['total_root_bytes'] for c in cs),field_bytes_p95=float(np.quantile([c['total_bytes'] for c in cs],.95)),selected_fields=sum(c['selected_fields'] for c in cs),dropped_fields=sum(c['dropped_fields'] for c in cs),bound=sum(c['bound'] for c in cs),no_match=sum(c['no_match'] for c in cs),facts_lost=sum(c['supported_facts_lost'] for c in cs)))
    csvwrite(ctx.out/'byte_summary.csv',byte_summary)
    doc='# 第三阶段B：固定32768字节正式对照\n\n语义部分31/30/28KiB均用真实短载荷和匹配mask训练恢复器，同一恢复器比较纯短根及短根加记录，再与完整32KiB普通CE比较。所有部署root.bin实际重载并逐根验证不超过32768字节，字段头部、类型、角色、索引、字典和填充全部计入。\n\n'+table(byte_summary)+'\n\n指标原始计数见aggregate.csv，相对纯短根和完整32KiB基线的逐根改善/持平/退化在direction_counts.csv。纯短根与加记录始终共享恢复器，不把未训练mask的失败解释成不可恢复。oracle单列，部署仅用实际提取。每叶、每关系、实际字节及全部绑定轨迹已保留。原本正确事实被修正破坏的数量单列；新增错误与漏绑不能被独立字段命中掩盖。\n\n原始FP16向量基准为131072字节/根；另报相对原文UTF8字节，较短文本下本系统可能比原文大。共享SONAR与A2参数成本见模型清单，不计成每根0成本，只作为全系统共享成本另列。主检查点500，不存在该检查点的配置保留为预算内部分完成，不纳入正式500步胜负。\n'
    (ctx.out/'report.md').write_text(doc);(ctx.run/'section5_formal_report.md').write_text(doc)
    write(ctx.out/'completion.json',dict(roots_per_mask=len(entries)//len({e['variant'] for e in entries}),masks=sorted({e['variant'] for e in entries}),all_actual_joint_roots_under_32768=True,main_checkpoint=500,placeholder_trigger=any(c['no_match']>0 for c in costs if c['mode']=='extracted_roles'),reader_access_audited=True))
    return dict(cases=len(manifest),report=str(ctx.out/'report.md'))
