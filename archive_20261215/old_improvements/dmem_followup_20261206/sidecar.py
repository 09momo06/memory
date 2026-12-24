"""Auditable binary field records. Reader gets root bytes, payload and generated text only."""
import re,struct,hashlib,collections
from .common import parse,DATE
from .frozen.frozen_diagnosis.semantics import norm_date,quantity,unit,A,strip_prefix

KINDS=['id','num','date','unit','name','polarity','negation'];ROLES=['unknown','identifier','amount','old_date','new_date','unit','subject','object','place','negation']
EVENTS=['unknown','payment','negated_visit','identifier','rice_transfer','date_revision','debt']
UNIT=r'[$€]|(?<![A-Za-z])(?:dollars?|USD|euros?|EUR|kg|kilograms?)(?![A-Za-z])'
CODE=r'\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b'
PRIORITY={x:i for i,x in enumerate(KINDS)}
HEADER=struct.Struct('<4sBBHH8s')
NEGATIVE={'paid':'did not pay','sent':'did not send','transferred':'did not transfer','gave':'did not give','delivered':'did not deliver','lent':'did not lend','loaned':'did not loan','borrowed':'did not borrow','moved':'did not move','changed':'did not change','rescheduled':'did not reschedule','is':'is not','has':'does not have'}
VISIT=r"\b(?:did not visit|never traveled to|never travelled to|has not been to|hasn't been to|hasn’t been to|visited|traveled to|travelled to)\b"

def role_spans(text,f):
    """Use generated-text clause roles to disambiguate repeated names, without gold."""
    body=strip_prefix(text);offset=len(text)-len(body);leading=len(body)-len(body.lstrip());body=body.strip().rstrip('.!?').strip();offset+=leading
    subj=rf'(?P<subject>{A})';obj=rf'(?P<object>{A})';place=rf'(?P<place>{A})';aux=r'(?:has\s+|had\s+)?'
    patterns={
      'payment':[rf'{subj}\s+{aux}(?:paid|did not pay)\s+{obj}\s+.+\s+in\s+{place}',rf'{subj}\s+{aux}(?:paid|sent|transferred|did not send|did not transfer)\s+.+\s+to\s+{obj}\s+(?:in|while in)\s+{place}',rf'{obj}\s+received\s+.+\s+from\s+{subj}\s+in\s+{place}'],
      'rice_transfer':[rf'{subj}\s+{aux}(?:gave|handed|sent|did not give|did not send)\s+{obj}\s+.+\s+rice',rf'{subj}\s+{aux}(?:delivered|gave|sent|shipped|did not deliver|did not send)\s+.+\s+rice\s+to\s+{obj}',rf'{obj}\s+received\s+.+\s+rice\s+from\s+{subj}'],
      'debt':[rf'{obj}\s+{aux}(?:borrowed|did not borrow)\s+.+\s+from\s+{subj}',rf'{subj}\s+{aux}(?:lent|loaned|did not lend|did not loan)\s+{obj}\s+.+',rf'{obj}\s+owes\s+{subj}\s+.+'],
      'identifier':[rf'(?:The\s+)?(?:booking\s+)?code\s+for\s+{subj}\s+is\s+(?P<value>[A-Za-z0-9_-]+)',rf'{subj}\s+(?:has\s+(?:reservation\s+)?(?:identifier|code)|uses\s+confirmation\s+number)\s+(?P<value>[A-Za-z0-9_-]+)',rf"{subj}'s\s+(?:booking\s+)?code\s+is\s+(?P<value>[A-Za-z0-9_-]+)"],
      'date_revision':[rf'{subj}\s+.+'],
      'negated_visit':[rf'{subj}\s+.+\s+{place}']}
    for pattern in patterns.get(f['relation'],[]):
        m=re.fullmatch(pattern,body,re.I)
        if m:
            fields=m.groupdict()
            if all((v==f.get(k) if k=='value' else v.casefold()==f.get(k)) for k,v in fields.items()):return {k:(offset+m.start(k),offset+m.end(k)) for k in fields}
    return {}

def extract(text):
    """No gold facts or annotated entity list. Closed grammar, otherwise literal typed fields."""
    f=parse(text);found=[];negative_match=None;negative_positive=None
    if not f:
        for positive,negative in NEGATIVE.items():
            m=re.search(r'\b'+re.escape(negative)+r'\b',text,re.I)
            if m:
                normalized=text[:m.start()]+positive+text[m.end():];f=parse(normalized)
                if f:f=dict(f,negated=True);negative_match=m;negative_positive=positive;break
    def add(kind,value,role='unknown',event='unknown',span=None):
        if value is None:return
        if span is None:
            matches=list(re.finditer(r'(?<!\w)'+re.escape(str(value))+r'(?!\w)',text,re.I))
            if len(matches)!=1:return
            span=matches[0].span()
        a,b=span;found.append(dict(kind=kind,value=text[a:b],role=role,event=event,start=a,end=b))
    if f:
        event=f['relation'];bound=role_spans(text,f)
        if event=='identifier':add('id',f['value'],'identifier',event,bound.get('value'))
        elif event in ['payment','rice_transfer','debt']:
            from .frozen.frozen_diagnosis.semantics import N
            for m in re.finditer(r'(?<![A-Za-z0-9_])'+N+r'(?![A-Za-z0-9_])',text,re.I):
                if quantity(m.group())==f['value']:add('num',m.group(),'amount',event,m.span());break
        for role in ['old_date','new_date']:
            if f.get(role):
                for m in re.finditer(DATE,text,re.I):
                    if norm_date(m.group())==f[role]:add('date',m.group(),role,event,m.span());break
        for m in re.finditer(UNIT,text,re.I):add('unit',m.group(),'unit',event,m.span())
        for role in ['subject','object','place']:
            if f.get(role):add('name',f[role],role,event,bound.get(role))
        if event=='negated_visit':
            m=re.search(VISIT,text,re.I);positive_verb='visited';negative_verb='did not visit'
        elif negative_match:
            m=negative_match;positive_verb=negative_positive;negative_verb=NEGATIVE[negative_positive]
        else:
            allowed={'payment':['paid','sent','transferred'],'rice_transfer':['gave','delivered','sent'],'debt':['lent','loaned','borrowed'],'date_revision':['moved','changed','rescheduled'],'identifier':['is','has']}.get(event,[])
            m=re.search(r'\b(?:'+'|'.join(allowed)+r')\b',text,re.I) if allowed else None
            positive_verb=m.group().lower() if m else None;negative_verb=NEGATIVE.get(positive_verb)
        found.append(dict(kind='polarity',value='1' if f.get('negated') else '0',role='negation',event=event,start=m.start() if m else 0,end=m.end() if m else 0,positive_verb=positive_verb,negative_verb=negative_verb))
    else:
        for m in re.finditer(CODE,text):add('id',m.group(),span=m.span())
        for m in re.finditer(DATE,text,re.I):add('date',m.group(),span=m.span())
        occupied=[(x['start'],x['end']) for x in found]
        for m in re.finditer(r'(?<![\w.])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)',text):
            if not any(a<m.end() and m.start()<b for a,b in occupied):add('num',m.group(),span=m.span())
        for m in re.finditer(UNIT,text,re.I):add('unit',m.group(),span=m.span())
        for m in re.finditer(r"\b(?:not|never)\b|n't",text,re.I):add('negation',m.group(),span=m.span())
    counts=collections.Counter()
    for x in sorted(found,key=lambda x:(x['start'],x['end'],x['kind'])):
        x['occurrence']=counts[x['kind']];counts[x['kind']]+=1
    return sorted(found,key=lambda x:(x['start'],x['end'],x['kind'])),dict(parsed=bool(f),relation=f['relation'] if f else None,entity_extraction='closed_grammar_only',fallback='literal_id_date_number_unit_negation; roles unknown')

def oracle_fields(row):
    """Controlled gold oracle kept distinct; raw string must actually occur in the source."""
    if 'facts' not in row:return []
    f=row['facts'];event=f['relation'];items=[]
    mapping=[('value','id' if event=='identifier' else 'num','identifier' if event=='identifier' else 'amount'),('old_date','date','old_date'),('new_date','date','new_date'),('subject','name','subject'),('object','name','object'),('place','name','place')]
    for key,kind,role in mapping:
        v=f.get(key)
        if not v:continue
        matches=list(re.finditer(r'(?<!\w)'+re.escape(v)+r'(?!\w)',row['ref']))
        if not matches:continue
        m=matches[0];items.append(dict(kind=kind,value=m.group(),role=role,event=event,start=m.start(),end=m.end()))
    for m in re.finditer(UNIT,row['ref'],re.I):items.append(dict(kind='unit',value=m.group(),role='unit',event=event,start=m.start(),end=m.end()))
    items.append(dict(kind='polarity',value='1' if f.get('negated') else '0',role='negation',event=event,start=0,end=0))
    counts=collections.Counter()
    for x in sorted(items,key=lambda x:(x['start'],x['end'],x['kind'])):x['occurrence']=counts[x['kind']];counts[x['kind']]+=1
    return items

def serialize(root,records,roles,oracle=False):
    strings=[];index={}
    for r in records:
        if r['value'] not in index:index[r['value']]=len(strings);strings.append(r['value'])
    assert len(strings)<65536 and len(records)<65536
    flags=int(roles)+2*int(oracle);body=bytearray(HEADER.pack(b'DMFR',2,flags,len(strings),len(records),hashlib.sha256(root).digest()[:8]))
    for value in strings:
        b=value.encode('utf-8');assert len(b)<65536;body+=struct.pack('<H',len(b))+b
    for r in records:
        assert 0<=r['slot']<64 and 0<=r['occurrence']<256
        if roles:body+=struct.pack('<BBBBBH',r['slot'],KINDS.index(r['kind']),r['occurrence'],ROLES.index(r['role']),EVENTS.index(r['event']),index[r['value']])
        else:body+=struct.pack('<BBBH',r['slot'],KINDS.index(r['kind']),r['occurrence'],index[r['value']])
    body+=bytes((-len(body))%8);return bytes(body)

def deserialize(root,payload):
    magic,version,flags,nstr,nrec,binding=HEADER.unpack_from(payload);assert magic==b'DMFR' and version==2 and binding==hashlib.sha256(root).digest()[:8]
    pos=HEADER.size;strings=[];roles=bool(flags&1)
    for i in range(nstr):
        n=struct.unpack_from('<H',payload,pos)[0];pos+=2;strings.append(payload[pos:pos+n].decode('utf-8'));pos+=n
    records=[];fmt=struct.Struct('<BBBBBH' if roles else '<BBBH')
    for i in range(nrec):
        xs=fmt.unpack_from(payload,pos);pos+=fmt.size;slot,kind,occ=xs[:3]
        role,event,j=xs[3:] if roles else (0,0,xs[3]);records.append(dict(slot=slot,kind=KINDS[kind],occurrence=occ,value=strings[j],role=ROLES[role],event=EVENTS[event]))
    assert len(payload)%8==0 and len(payload)-pos<8 and not any(payload[pos:])
    return records,dict(roles=roles,oracle=bool(flags&2),header_bytes=HEADER.size,dictionary_bytes=sum(2+len(s.encode('utf-8')) for s in strings),record_bytes=nrec*fmt.size,padding_bytes=len(payload)-pos,total_bytes=len(payload),records=nrec,unique_strings=nstr)

def select(root,records,cap,roles,oracle=False):
    ordered=sorted(records,key=lambda r:(PRIORITY[r['kind']],r['slot'],r['occurrence']));chosen=[];dropped=[]
    for r in ordered:
        trial=serialize(root,chosen+[r],roles,oracle)
        if len(trial)<=cap:chosen.append(r)
        else:dropped.append(r)
    payload=serialize(root,chosen,roles,oracle);assert len(payload)<=cap
    return payload,chosen,dropped

def repair(root,payload,hyps):
    """No source sentences, reference fields, original facts or target vectors at read time."""
    records,stats=deserialize(root,payload);byslot=collections.defaultdict(list)
    for r in records:byslot[r['slot']].append(r)
    corrected=[];audit=[]
    for slot,hyp in enumerate(hyps):
        candidates,info=extract(hyp);replacements=[];used=set();attempts=[]
        for r in byslot[slot]:
            if stats['roles'] and r['role']!='unknown':match=[c for c in candidates if c['kind']==r['kind'] and c['role']==r['role'] and c['event']==r['event']]
            else:match=[c for c in candidates if c['kind']==r['kind'] and c['occurrence']==r['occurrence']]
            if not match:state='NO_MATCH_KEEP_ORIGINAL'
            elif len(match)>1:state='AMBIGUOUS_KEEP_ORIGINAL'
            elif (match[0]['start'],match[0]['end']) in used:state='DUPLICATE_BINDING_KEEP_ORIGINAL'
            else:
                c=match[0];replacement=r['value'];equivalent=c['value']==r['value']
                if r['kind']=='polarity' and not equivalent:
                    replacement=c.get('negative_verb') if r['value']=='1' else c.get('positive_verb')
                    if not replacement or c['start']==c['end']:
                        attempts.append(dict(record=r,state='NO_MATCH_KEEP_ORIGINAL',reason='Polarity predicate span unresolved',candidates=match));continue
                if r['kind']=='unit':
                    desired=unit(r['value']);equivalent=unit(c['value'])==desired
                    if c['value'] in ['$','€'] and desired in ['usd','eur']:replacement='$' if desired=='usd' else '€'
                    elif c['value'] in ['$','€'] and c['end']<len(hyp) and re.match(r'\s*\d',hyp[c['end']:]):
                        attempts.append(dict(record=r,state='NO_MATCH_KEEP_ORIGINAL',reason='Changing prefix currency into suffix mass unit requires unresolved span movement',candidates=match));continue
                    elif c['start'] and hyp[c['start']-1].isdigit() and replacement[0].isalpha():replacement=' '+replacement
                if r['kind']=='negation':equivalent=True # not/never/n't all mark the extracted negative predicate; do not break verb grammar.
                state='UNCHANGED' if equivalent else 'REPLACED';used.add((c['start'],c['end']))
                if not equivalent:replacements.append((c['start'],c['end'],replacement))
            attempts.append(dict(record=r,state=state,candidates=match))
        # Do not apply overlapping character edits; never use source character offsets.
        intervals=sorted((a,b) for a,b,v in replacements)
        if any(b>c for (a,b),(c,d) in zip(intervals,intervals[1:])):
            result=hyp;global_state='OVERLAPPING_BINDINGS_KEEP_ORIGINAL'
        else:
            result=hyp
            for a,b,value in sorted(replacements,reverse=True):result=result[:a]+value+result[b:]
            global_state='APPLIED_OR_UNCHANGED'
        corrected.append(result);audit.append(dict(slot=slot,original_hyp=hyp,corrected_hyp=result,candidate_extraction=info,status=global_state,bindings=attempts))
    return corrected,audit,stats
