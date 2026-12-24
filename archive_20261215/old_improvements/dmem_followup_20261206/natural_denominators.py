"""Literal candidate denominators, explicitly not natural factual gold."""
import re,collections
from .common import *
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.legacy.metrics import numbers,IDENTIFIER,body

def execute(ctx):
    inputs=[x for x in rows(latest(ctx.run,'encode')/'input_manifest.jsonl') if x['source']=='natural'];records=[];root_stats=[]
    for item in inputs:
        rs=rows(Path(item['folder'])/'rows.jsonl');withnum=0;numocc=0;strong=0;weak=0
        for r in rs:
            ns=list(numbers(r['ref']));s=IDENTIFIER.findall(body(r['ref']));w=[m.group() for m in re.finditer(r'\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b',body(r['ref'])) if not re.fullmatch(r'\d+(?:kg|usd|eur|dollars?|euros?|kilograms?)',m.group(),re.I)]
            withnum+=bool(ns);numocc+=len(ns);strong+=len(s);weak+=len(w);records.append(dict(root_id=item['root_id'],condition=item['condition'],conversation_id=item['conversation_id'],row=r,number_candidates=ns,legacy_strict_code_candidates=s,broad_mixed_alphanumeric_candidates=w,natural_fact_ID_gold='PENDING_HUMAN_REVIEW: candidates may be disease names, product names, etc.'))
        root_stats.append(dict(root_id=item['root_id'],condition=item['condition'],conversation_id=item['conversation_id'],sentences=64,number_containing_sentences=withnum,number_reference_occurrences=numocc,legacy_strict_code_occurrences=strong,broad_mixed_alphanumeric_occurrences=weak,identifier_gold_denominator=None))
    jsonl(ctx.out/'per_sentence_candidates.jsonl',records);csvwrite(ctx.out/'per_root_denominators.csv',root_stats);summary=[]
    for condition in ['natural_new','natural_regression']:
        ss=[s for s in root_stats if s['condition']==condition];summary.append(dict(condition=condition,conversations=len(ss),roots=len(ss),sentences=sum(s['sentences'] for s in ss),number_containing_sentences=sum(s['number_containing_sentences'] for s in ss),number_reference_occurrences=sum(s['number_reference_occurrences'] for s in ss),strict_code_candidates=sum(s['legacy_strict_code_occurrences'] for s in ss),broad_mixed_candidates=sum(s['broad_mixed_alphanumeric_occurrences'] for s in ss),human_ID_gold='NA; not annotated'))
    csvwrite(ctx.out/'summary.csv',summary);write(ctx.out/'scope.json',dict(number_rule='unchanged legacy number extractor used in natural metrics',ID_rules='strict historical format and broad alphanumeric scan separately; no conversion into factual gold',human_labels=False,training_updates=0));return dict(summary=summary)
