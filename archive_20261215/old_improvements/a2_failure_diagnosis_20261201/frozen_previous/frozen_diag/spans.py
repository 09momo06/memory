"""Typed candidate spans with original character offsets; annotations override name heuristics."""
import re,unicodedata,difflib
from .legacy.metrics import NUMBER,IDENTIFIER,NAME,STOP,body
CATEGORIES=('name','number','unit','negation','date','modification')
MONTHS='January February March April May June July August September October November December'.split()
UNIT=re.compile(r'\b(?:kg|kilograms?|grams?|milligrams?|liters?|litres?|pounds?|ounces?|meters?|metres?|centimeters?|feet|inches|dollars?|euros?|USD|EUR|km|miles?|hours?|minutes?|seconds?|days?|weeks?|months?|years?)\b|[$€£%]',re.I)
NEG=re.compile(r"\b(?:not|never|no|neither|without|cannot)\b|\b\w+n['’]t\b",re.I)
DATE=re.compile(r'\b(?:'+'|'.join(MONTHS)+r')\s+\d{1,2}(?:,?\s+\d{4})?|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b',re.I)
MOD=re.compile(r'\b(?:from|to|changed|moved|rescheduled|instead|previously|revised|updated|postponed)\b',re.I)

def typed_spans(row):
    text=row['ref'];start=len(text)-len(body(text));out=[]
    def add(a,b,c,source):
        if b>a:out.append(dict(start=a,end=b,category=c,text=text[a:b],source=source))
    if 'entities' in row:
        for name in row['entities']:
            for m in re.finditer(r'(?<!\w)'+re.escape(name)+r'(?!\w)',text):add(*m.span(),'name','synthetic_gold')
    else:
        for m in NAME.finditer(text[start:]):
            if m.group() not in STOP and m.group() not in MONTHS:add(m.start()+start,m.end()+start,'name','capitalization_candidate_not_gold')
    for cat,pattern in [('number',NUMBER),('number',IDENTIFIER),('unit',UNIT),('negation',NEG),('date',DATE),('modification',MOD)]:
        for m in pattern.finditer(text[start:]):add(m.start()+start,m.end()+start,cat,'synthetic_rule' if 'facts' in row else 'frozen_rule_candidate')
    return list({(s['start'],s['end'],s['category']):s for s in out}.values())

def normalize_map(text):
    chars=[];mapping=[];space=False
    for i,ch in enumerate(text):
        for c in unicodedata.normalize('NFKC',ch):
            if c.isspace():
                if space or not chars:continue
                c=' ';space=True
            else:space=False
            chars.append(c);mapping.append(i)
    norm=''.join(chars).rstrip()
    return norm,mapping[:len(norm)]

def token_offsets(pieces,text):
    """Known pieces use exact aligned characters; UNK/normalization replacements map to source intervals."""
    surfaces=[p.replace('▁',' ') for p in pieces]
    if surfaces:surfaces[0]=surfaces[0].lstrip()
    joined=''.join(surfaces);norm,mapping=normalize_map(text)
    links={};diffs=[]
    for op,a,b,c,d in difflib.SequenceMatcher(None,joined,norm,autojunk=False).get_opcodes():
        if op=='equal':
            for j in range(b-a):links[a+j]=[mapping[c+j]]
        else:
            original=[mapping[j] for j in range(c,d)]
            for j in range(a,b):links[j]=original
            diffs.append(dict(operation=op,piece_range=[a,b],normalized_range=[c,d],piece_surface=joined[a:b],original_surface=norm[c:d],original_offsets=original))
    offsets=[];cursor=0
    for surface in surfaces:
        positions=sorted({p for j in range(cursor,cursor+len(surface)) for p in links.get(j,[])})
        offsets.append(positions);cursor+=len(surface)
    return offsets,diffs
