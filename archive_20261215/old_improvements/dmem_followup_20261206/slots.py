"""Actual write-time extraction; only protected fields are replaced with shared markers."""
import collections,re
from .common import parse
from .sidecar import extract,select
from .section4_prepare import annotate

MARKERS={'id':'ALPHA','num':'one','old_date':'June 1','new_date':'July 2','subject':'Alice','object':'Bob','place':'Paris'}

def marker(field):
    if field['kind'] in ['id','num']:return MARKERS[field['kind']]
    if field['kind']=='date':return MARKERS.get(field['role'])
    if field['kind']=='name':return MARKERS.get(field['role'])
    return None

def rewrite_root(source_rows,semantic_bytes=28672,cap=4096):
    allfields=[];infos=[]
    for slot,row in enumerate(source_rows):
        fs,info=extract(row['ref']);allfields.extend(dict(f,slot=slot) for f in fs);infos.append(info)
    _,chosen,dropped=select(bytes(semantic_bytes),allfields,cap,True)
    qualified=all(info['parsed'] for info in infos) and len(source_rows)==64
    if not qualified:return [dict(r) for r in source_rows],chosen,dropped,dict(qualified=False,masked_fields=0,reason='All64 clauses must parse into the supported write-time schema; otherwise semantic text remains original')
    byslot=collections.defaultdict(list)
    for f in chosen:
        if marker(f) is not None:byslot[f['slot']].append(f)
    output=[];nmasked=0
    for slot,row in enumerate(source_rows):
        original=row['ref'];fact=dict(parse(original) or dict(subject=None,object=None,place=None,value=None,old_date=None,new_date=None,unit=None,negated=False,relation=infos[slot]['relation']));all_here=[f for f in allfields if f['slot']==slot]
        for f in all_here:
            if f['role'] in ['subject','object','place','old_date','new_date']:fact[f['role']]=f['value']
            if f['kind'] in ['id','num']:fact['value']=f['value']
            if f['kind']=='polarity':fact['negated']=f['value']=='1'
        source_fact=dict(fact);edits=[]
        for f in byslot[slot]:
            tag=marker(f);edits.append((f['start'],f['end'],tag));nmasked+=1
            if f['kind'] in ['id','num']:fact['value']=tag
            else:fact[f['role']]=tag
        intervals=sorted((a,b) for a,b,t in edits);assert all(b<=c for (a,b),(c,d) in zip(intervals,intervals[1:]))
        text=original
        for a,b,tag in sorted(edits,reverse=True):text=text[:a]+tag+text[b:]
        encoded=annotate(row,text,fact);encoded.update(source_reference=original,source_facts_from_actual_parser=source_fact,placeholder_fields=[dict(kind=f['kind'],role=f['role'],tag=marker(f)) for f in byslot[slot]])
        output.append(encoded)
    return output,chosen,dropped,dict(qualified=True,masked_fields=nmasked,original_unique_texts=len({r['ref'] for r in source_rows}),encoded_unique_texts=len({r['ref'] for r in output}),reason='Only stored protected fields replaced; unprotected fields/units/polarity stay original')
