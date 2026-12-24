"""No-training field-record prototype. Extra-byte diagnosis precedes matched-mask training."""
import collections,statistics
import numpy as np
from .common import *
from .sidecar import extract,oracle_fields,serialize,deserialize,select,repair
from .frozen.evaluate import score
from .first_report import metric_values,METRICS,direction

def execute(ctx):
    assert (ctx.run/'section4_report.md').exists(),'Finish supervision/data/negative stage first'
    protocol=dict(caps=[1024,2048,4096],semantic_bytes=32768,writer='literal closed grammar extraction; fallback literal ID/date/number/unit/negation, no gold names',reader='root bytes + serialized records + base free generation only; generated-text spans rebuilt, never source offsets',priority=['id','num','date','unit','name','polarity','negation'],overflow='greedy priority, then sentence-slot and occurrence; skip field that would exceed actual serialized cap',binary='DMFRv2;18byte header, root SHA prefix, local UTF8 dictionary lengths, slot/type/occurrence/string indices, optional event/role,explicit polarity,8byte alignment',methods=['no_record','values_maxcoverage','roles','values_same_fields_as_roles'],oracle='separate controlled gold extraction only, no natural oracle',roles_limit='Unsupported source or output grammar has unknown roles; unresolved bindings keep original',training_updates=0)
    write(ctx.out/'frozen_protocol.json',protocol)
    inv=inventory(ctx);train=rows(Path(inv['controlled4096_path']));oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']}
    entries=[x for x in rows(latest(ctx.run,'evaluate')/'case_manifest.jsonl') if x['method']=='new4096_500'];lookup={x['root_id']:x for x in rows(latest(ctx.run,'encode')/'input_manifest.jsonl')}
    outputs=[];payload_stats=[];field_audits=[];all_root=[];delta=[];case_manifest=[];extraction=[];counter=collections.Counter()
    for x in entries:
        base=read(Path(x['path']));rid=base['root_id'];root=(Path(lookup[rid]['folder'])/'root.fp16').read_bytes();assert len(root)==32768;rs=[p['row'] for p in base['predictions']];hyps=[p['hyp'] for p in base['predictions']];oracle=[];actual=[]
        for slot,row in enumerate(rs):
            fields,info=extract(row['ref']);g=oracle_fields(row);actual.extend(dict(f,slot=slot) for f in fields);oracle.extend(dict(f,slot=slot) for f in g)
            aset={(f['kind'],f['role'],f['value']) for f in fields};goldset={(f['kind'],f['role'],f['value']) for f in g};extraction.append(dict(root_id=rid,row_id=row['row_id'],source=base['source'],grammar_parsed=info['parsed'],gold_fields=len(goldset) if 'facts' in row else None,actual_fields=len(aset),gold_covered=len(goldset&aset) if 'facts' in row else None,extraction_extra=len(aset-goldset) if 'facts' in row else None,pending_natural_no_gold='facts' not in row))
        for source,records in [('extracted',actual)]+([('oracle',oracle)] if base['source']=='controlled' else []):
            for cap in protocol['caps']:
                role_payload,role_chosen,role_dropped=select(root,records,cap,True,source=='oracle')
                value_payload,chosen,dropped=select(root,records,cap,False,source=='oracle')
                matching_payload=serialize(root,role_chosen,False,source=='oracle');assert len(matching_payload)<=cap
                for name,payload,selected,discarded in [('values_maxcoverage',value_payload,chosen,dropped),('roles',role_payload,role_chosen,role_dropped),('values_same_fields_as_roles',matching_payload,role_chosen,role_dropped)]:
                    key=digest(dict(root_id=rid,source=source,cap=cap,method=name));folder=ctx.out/'payloads'/key;folder.mkdir(parents=True);path=folder/'fields.bin';path.write_bytes(payload)
                    # Reader receives no reference text, facts, gold, source offsets or scoring rows.
                    corrected,audit,stat=repair(root,path.read_bytes(),hyps);assert stat['total_bytes']==len(path.read_bytes())<=cap
                    bindings=[b for a in audit for b in a['bindings']];states=collections.Counter(b['state'] for b in bindings);metrics,evidence=score(rs,corrected,oldpool,newpool);leaves={};families={}
                    for leaf in range(1,5):
                        ids=[i for i,r in enumerate(rs) if r['leaf']==leaf];leaves[str(leaf)]=score([rs[i] for i in ids],[corrected[i] for i in ids],oldpool,newpool)[0]
                    for family in sorted({r['facts']['relation'] for r in rs if 'facts' in r}):
                        ids=[i for i,r in enumerate(rs) if r['facts']['relation']==family];families[family]=score([rs[i] for i in ids],[corrected[i] for i in ids],oldpool,newpool)[0]
                    from .field_errors import code_details,unit_details
                    preds=[]
                    for i,(row,h,e) in enumerate(zip(rs,corrected,evidence)):
                        detail=dict(row=row,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW')
                        if row.get('facts',{}).get('relation')=='identifier':detail['identifier']=code_details(row,h)
                        if 'facts' in row:detail['unit']=unit_details(row,h)
                        preds.append(detail)
                        before=base['predictions'][i]['evidence'];after=e
                        # Score only after reading; these facts never enter repair().
                        def truth(e):return e.get('semantic',{}).get('semantic_correct')
                        lost=truth(before) is True and truth(after) is not True;gained=truth(before) is not True and truth(after) is True
                        counter[(source,cap,name,'lost')]+=int(lost);counter[(source,cap,name,'gained')]+=int(gained)
                    record=dict(root_id=rid,condition=base['condition'],source=base['source'],method=f'{source}_{name}_{cap}',replicate=base['replicate'],conversation_id=base['conversation_id'],n=64,root_bytes=32768+len(payload),semantic_bytes=32768,field_bytes=len(payload),metrics=metrics,per_leaf=leaves,per_relation=families,predictions=preds)
                    file=folder/'case.json';write(file,record);case_manifest.append(dict(root_id=rid,source=source,cap=cap,method=name,path=str(file),sha256=sha(file)));jsonl(folder/'bindings.jsonl',audit)
                    m=metric_values(record);b=metric_values(base);all_root.append(dict(root_id=rid,condition=base['condition'],extraction=source,cap=cap,method=name,**m))
                    for k in METRICS:
                        d=m[k]-b[k] if m[k] is not None and b[k] is not None else None;delta.append(dict(root_id=rid,condition=base['condition'],extraction=source,cap=cap,method=name,metric=k,delta=d,direction=direction(d,k)))
                    textbytes=sum(len(r['ref'].encode('utf-8')) for r in rs)
                    payload_stats.append(dict(root_id=rid,condition=base['condition'],extraction=source,cap=cap,method=name,**stat,fields_available=len(records),fields_selected=len(selected),fields_dropped=len(discarded),matched_bindings=states['REPLACED']+states['UNCHANGED'],unchanged=states['UNCHANGED'],changed=states['REPLACED'],no_match=states['NO_MATCH_KEEP_ORIGINAL'],ambiguous=states['AMBIGUOUS_KEEP_ORIGINAL'],raw_vector_bytes=131072,compression_vs_FP16=131072/(32768+len(payload)),root_over_original_text=(32768+len(payload))/textbytes,original_text_utf8_bytes=textbytes))
        print('sidecar_root',len(extraction)//64,len(entries),rid,flush=True)
    csvwrite(ctx.out/'extraction_by_sentence.csv',extraction);csvwrite(ctx.out/'per_root.csv',all_root);csvwrite(ctx.out/'paired_root_deltas.csv',delta);csvwrite(ctx.out/'payload_costs.csv',payload_stats);jsonl(ctx.out/'case_manifest.jsonl',case_manifest)
    summary=[]
    for source in ['extracted','oracle']:
        for cap in protocol['caps']:
            for method in ['values_maxcoverage','roles','values_same_fields_as_roles']:
                ps=[p for p in payload_stats if p['extraction']==source and p['cap']==cap and p['method']==method]
                summary.append(dict(extraction=source,cap=cap,method=method,roots=len(ps),bytes_mean=statistics.mean(p['total_bytes'] for p in ps),bytes_p95=float(np.quantile([p['total_bytes'] for p in ps],.95)),bytes_max=max(p['total_bytes'] for p in ps),fields_available=sum(p['fields_available'] for p in ps),fields_selected=sum(p['fields_selected'] for p in ps),fields_dropped=sum(p['fields_dropped'] for p in ps),bound=sum(p['matched_bindings'] for p in ps),no_match=sum(p['no_match'] for p in ps),ambiguous=sum(p['ambiguous'] for p in ps),complete_supported_facts_lost=counter[(source,cap,method,'lost')],complete_supported_facts_gained=counter[(source,cap,method,'gained')]))
    csvwrite(ctx.out/'payload_summary.csv',summary);write(ctx.out/'stage_decision.json',dict(placeholder_trigger=any(p['no_match']+p['ambiguous']>0 for p in payload_stats if p['method']=='roles' and p['extraction']=='extracted'),reason='Serialized extracted field exists but no unique compatible generated-text binding; investigate placeholders before claiming restoration',fixed_total_requires_new_matched_masks=True))
    doc=f'''# 第三阶段A：零训练关键字段附加记录\n\n基线为new4096/500的同一批既有自由生成。部署提取与受控金标oracle分列。全部读取从fields.bin反序列化，仅收到PCA根、字段及原生成，不读取评分原文或金标。\n\n{table(summary)}\n\n头部、根绑定校验、字典、索引、类型、角色及8字节对齐均计费，空记录24字节。1/2/4KiB是额外硬上限，本原型总预算为32KiB语义根加实际记录，不能冒充同32KiB胜出。相同字段子集values_same_fields_as_roles隔离了角色绑定与保护覆盖变化。实际部署提取器只接受闭合关系语法；自然实体不填金标，未知关系标待审。\n\n逐句提取覆盖在extraction_by_sentence.csv，实际字节/溢出/绑定在payload_costs.csv，逐根指标在per_root.csv及paired_root_deltas.csv，各文件夹保存完整绑定轨迹及修正前后文本。无匹配、多候选时保留原输出；原本支持正确但修正后不再正确也记为丢失。记录值仍可能出现在错误事件中，因此独立字段命中不能代替完整事实。\n\n本阶段不训练，未对未训练mask使用A2。下一步执行31/30/28KiB语义部分匹配恢复器，再共享它比较纯短根与短根加字段，并与32KiB普通CE基线比较。额外预算的同总字节纯向量参考需要分别构造真实较长载荷并仅做直接PCA解码，另列恢复器未适配的限制。\n'''
    (ctx.out/'report.md').write_text(doc);(ctx.run/'section5_prototype_report.md').write_text(doc)
    return dict(roots=len(entries),cases=len(case_manifest),training_updates=0,report=str(ctx.out/'report.md'))
