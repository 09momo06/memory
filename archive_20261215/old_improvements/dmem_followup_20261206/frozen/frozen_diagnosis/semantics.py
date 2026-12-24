"""Conservative, explicit closed-grammar semantic evidence. Never human annotation.
Unknown paraphrases remain PENDING_REVIEW. Identity is case-insensitive; no fuzzy name matching.
"""
import re,collections
from decimal import Decimal
from .frozen_previous.frozen_diag.legacy.metrics import relation_ok,numbers,counts,rate,names,body
MONTHS={name.lower():i+1 for i,name in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'])}
MONTH_RE='(?:'+ '|'.join(MONTHS)+')'
NUM_WORDS={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10,'eleven':11,'twelve':12,'thirteen':13,'fourteen':14,'fifteen':15,'sixteen':16,'seventeen':17,'eighteen':18,'nineteen':19,'twenty':20,'thirty':30,'forty':40,'fifty':50,'sixty':60,'seventy':70,'eighty':80,'ninety':90}
WN='(?:'+ '|'.join(list(NUM_WORDS)+['hundred','thousand','and'])+')'
FIRST='(?:'+ '|'.join(NUM_WORDS)+')'
N=rf'(?:[+-]?\d+(?:,\d{{3}})*(?:\.\d+)?|{FIRST}(?:[- ]{WN})*)'
A=r"[A-Za-z][A-Za-z0-9'_-]*"
C=r'(?:dollars?|USD|euros?|EUR|\$|€|kg|kilograms?)'
DATE=rf'(?:{MONTH_RE}\s*\d{{1,2}}(?:st|nd|rd|th)?|\d{{1,2}}(?:st|nd|rd|th)?\s*{MONTH_RE})'

def quantity(x):
    if x is None:return None
    x=x.lower().replace(',','').strip()
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',x):return format(Decimal(x).normalize(),'f')
    total=cur=0
    for w in re.split('[- ]+',x):
        if w=='and':continue
        if w in NUM_WORDS:cur+=NUM_WORDS[w]
        elif w=='hundred':cur*=100
        elif w=='thousand':total+=cur*1000;cur=0
        else:return None
    return str(total+cur)
def unit(x):
    x=x.lower();return 'usd' if x in ['$','usd','dollar','dollars'] else 'eur' if x in ['€','eur','euro','euros'] else 'kg' if x in ['kg','kilogram','kilograms'] else x

def norm_date(x):
    if not x:return None
    m=re.fullmatch(r'('+MONTH_RE+r')\s*(\d{1,2})(?:st|nd|rd|th)?',x,re.I)
    if m:return f'{MONTHS[m[1].lower()]:02d}-{int(m[2]):02d}'
    m=re.fullmatch(r'(\d{1,2})(?:st|nd|rd|th)?\s*('+MONTH_RE+r')',x,re.I)
    return f'{MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}' if m else None

def normalize(f):
    r={k:(v.casefold() if isinstance(v,str) else v) for k,v in f.items() if k in ['subject','object','place','relation','negated','value','old_date','new_date','unit']}
    for k in ['object','place','old_date','new_date','value']:r.setdefault(k,None)
    r.setdefault('negated',False)
    if r.get('relation')=='identifier':r['value']=f.get('value')
    elif r.get('value') is not None:r['value']=quantity(r['value'])
    for k in ['old_date','new_date']:r[k]=norm_date(r[k])
    if 'unit' in r:r['unit']=unit(r['unit'])
    else:r['unit']={'payment':'usd','rice_transfer':'kg','debt':'eur'}.get(r.get('relation'))
    return r

def strip_prefix(text):
    return re.sub(r'^[A-Za-z][A-Za-z _-]{0,30}:\s*','',text,count=1)

def parse(text):
    s=strip_prefix(text).strip().rstrip('.!?').strip()
    s=re.sub(rf'^({A})\s+(?:has|had)\s+(?=paid|sent|transferred|delivered|given|moved|changed|rescheduled|postponed|lent|loaned|borrowed|shipped)',r'\1 ',s,flags=re.I)
    s=re.sub(r'([$€])\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)',lambda m:m[2]+(' usd' if m[1]=='$' else ' eur'),s)
    patterns=[]
    # Complete clauses only. Role assignment is explicit for both active and receiver forms.
    def add(rel,pat,swap=False):patterns.append((rel,pat,swap))
    add('payment',rf'(?P<subject>{A})\s+paid\s+(?P<object>{A})\s+(?P<value>{N})\s*(?P<unit>{C})\s+in\s+(?P<place>{A})')
    add('payment',rf'(?P<subject>{A})\s+(?:paid|sent|transferred)\s+(?P<unit>{C})?\s*(?P<value>{N})\s*(?P<unit_after>{C})?\s+to\s+(?P<object>{A})\s+(?:in|while in)\s+(?P<place>{A})')
    add('payment',rf'(?P<object>{A})\s+received\s+(?P<value>{N})\s*(?P<unit>{C})\s+from\s+(?P<subject>{A})\s+in\s+(?P<place>{A})')
    add('rice_transfer',rf'(?P<subject>{A})\s+(?:gave|handed|sent)\s+(?P<object>{A})\s+(?P<value>{N})\s*(?P<unit>{C})\s+(?:of\s+)?rice')
    add('rice_transfer',rf'(?P<subject>{A})\s+(?:delivered|gave|sent|shipped)\s+(?P<value>{N})\s*(?P<unit>{C})\s+(?:of\s+)?rice\s+to\s+(?P<object>{A})')
    add('rice_transfer',rf'(?P<object>{A})\s+received\s+(?P<value>{N})\s*(?P<unit>{C})\s+(?:of\s+)?rice\s+from\s+(?P<subject>{A})')
    add('debt',rf'(?P<object>{A})\s+borrowed\s+(?P<value>{N})\s*(?P<unit>{C})\s+from\s+(?P<subject>{A})')
    add('debt',rf'(?P<subject>{A})\s+(?:lent|loaned)\s+(?P<object>{A})\s+(?P<value>{N})\s*(?P<unit>{C})')
    add('debt',rf'(?P<object>{A})\s+owes\s+(?P<subject>{A})\s+(?P<value>{N})\s*(?P<unit>{C})')
    add('identifier',rf'(?:The\s+)?(?:booking\s+)?code\s+for\s+(?P<subject>{A})\s+is\s+(?P<value>[A-Za-z0-9_-]+)')
    add('identifier',rf'(?P<subject>{A})\s+(?:has\s+(?:reservation\s+)?(?:identifier|code)|uses\s+confirmation\s+number)\s+(?P<value>[A-Za-z0-9_-]+)')
    add('identifier',rf"(?P<subject>{A})'s\s+(?:booking\s+)?code\s+is\s+(?P<value>[A-Za-z0-9_-]+)")
    add('date_revision',rf'(?P<subject>{A})\s+(?:moved|changed|rescheduled|postponed)\s+(?:the\s+)?(?:meeting|appointment|visit)\s+from\s+(?P<old_date>{DATE})\s+to\s+(?P<new_date>{DATE})')
    add('date_revision',rf'(?P<subject>{A})\s+(?:moved|changed|rescheduled|postponed)\s+(?:the\s+)?(?:meeting|appointment|visit)\s+to\s+(?P<new_date>{DATE})\s+from\s+(?P<old_date>{DATE})')
    for rel,pat,_ in patterns:
        m=re.fullmatch(pat,s,re.I)
        if m:
            f=m.groupdict();after=f.pop('unit_after',None)
            if after:
                if f.get('unit') and unit(f['unit'])!=unit(after):return None
                f['unit']=after
            if rel in ['payment','rice_transfer','debt'] and not f.get('unit'):return None
            f.update(relation=rel,negated=False);return normalize(f)
    m=re.fullmatch(rf'(?P<subject>{A})\s+(?P<verb>did not visit|never traveled to|never travelled to|has not been to|hasn.t been to|visited|traveled to|travelled to)\s+(?P<place>{A})',s,re.I)
    if m:
        f=m.groupdict();verb=f.pop('verb').lower();f.update(relation='negated_visit',negated=any(w in verb for w in ['not','never',"n't"]));return normalize(f)
    return None

def assess(row,hyp):
    gold=normalize(row['facts']);pred=parse(hyp);old=bool(relation_ok(row,hyp))
    if pred is None:return dict(status='PENDING_REVIEW',old_rule_accept=old,semantic_correct=None,parsed=None,mismatches=[],role_reversal_confirmed=False,rule_disagreement='UNRESOLVED' if not old else 'OLD_RULE_ONLY')
    fields=['relation','subject','object','place','value','old_date','new_date','negated','unit'];bad=[k for k in fields if gold.get(k)!=pred.get(k)]
    correct=not bad;reverse=gold['object'] is not None and pred['subject']==gold['object'] and pred['object']==gold['subject'] and pred['relation']==gold['relation']
    return dict(status='SUPPORTED_EQUIVALENT_BY_CLOSED_GRAMMAR' if correct else 'FACT_MISMATCH_BY_CLOSED_GRAMMAR',old_rule_accept=old,semantic_correct=correct,parsed=pred,mismatches=bad,role_reversal_confirmed=reverse,rule_disagreement='RULE_FALSE_NEGATIVE_IN_CLOSED_GRAMMAR' if correct and not old else 'RULE_FALSE_POSITIVE_IN_CLOSED_GRAMMAR' if not correct and old else 'AGREE')

def atoms(row,hyp):
    # Independent field-level evidence; do not turn missing tokens into complete semantic judgments.
    s=strip_prefix(hyp);gold=normalize(row['facts']);pred=parse(hyp)
    entity_gold=[x.casefold() for x in row['entities']]
    months=set(MONTHS)
    entity_pred=([pred[k] for k in ['subject','object','place'] if pred.get(k)] if pred else [x.casefold() for x in names(strip_prefix(hyp)) if x.lower() not in months])
    ec=counts(entity_gold,entity_pred)
    def qtokens(text):
        t=strip_prefix(text)
        def scrub(m):
            x=m.group()
            return x if re.fullmatch(r'[+-]?\d+(?:\.\d+)?(?:kg|kilograms?|usd|eur|dollars?|euros?)',x,re.I) else ' '
        t=re.sub(r'\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b',scrub,t)
        pat=rf'(?<![A-Za-z0-9_]){N}(?=(?:\s*(?:kg|kilograms?|usd|eur|dollars?|euros?)\b)|[^A-Za-z0-9_]|$)'
        return [quantity(m.group()) for m in re.finditer(pat,t,re.I)]
    def us(text):return [unit(m.group()) for m in re.finditer(r'[$€]|(?<![A-Za-z])(?:dollars?|USD|euros?|EUR|kg|kilograms?)(?![A-Za-z])',strip_prefix(text),re.I)]
    return dict(entities=ec,numbers=counts(qtokens(row['ref']),qtokens(hyp)),units=counts(us(row['ref']),us(hyp)),identifier_exact=gold['relation']=='identifier' and re.search(r'(?<!\w)'+re.escape(gold['value'])+r'(?!\w)',s) is not None,role_reversal_confirmed=bool(pred and gold['object'] is not None and pred['subject']==gold['object'] and pred['object']==gold['subject']))

def aggregate(rows_,hyps):
    total={k:collections.Counter(hit=0,reference=0,predicted=0,extra=0) for k in ['entities','numbers','units']};per=[];states=collections.Counter();ids=collections.Counter();family=collections.defaultdict(collections.Counter)
    for r,h in zip(rows_,hyps):
        a=assess(r,h);b=atoms(r,h);states[a['status']]+=1;states[a['rule_disagreement']]+=1
        for k in total:total[k].update(b[k])
        if r['facts']['relation']=='identifier':ids['reference']+=1;ids['hit']+=int(b['identifier_exact'])
        family[r['facts']['relation']]['n']+=1;family[r['facts']['relation']]['supported_correct']+=int(a['semantic_correct'] is True);family[r['facts']['relation']]['supported_wrong']+=int(a['semantic_correct'] is False);family[r['facts']['relation']]['pending']+=int(a['semantic_correct'] is None)
        per.append(dict(row_id=r.get('row_id',r['sentence_index']),ref=r['ref'],hyp=h,semantic=a,atoms=b,human_review_status='PENDING_HUMAN_REVIEW'))
    n=len(rows_);out={k:rate(v) for k,v in total.items()};out.update(n=n,supported_fact_correct=states['SUPPORTED_EQUIVALENT_BY_CLOSED_GRAMMAR'],supported_fact_wrong=states['FACT_MISMATCH_BY_CLOSED_GRAMMAR'],pending_review=states['PENDING_REVIEW'],fact_correct_lower_bound=states['SUPPORTED_EQUIVALENT_BY_CLOSED_GRAMMAR']/n,fact_correct_upper_bound=(n-states['FACT_MISMATCH_BY_CLOSED_GRAMMAR'])/n,old_rule_correct=sum(p['semantic']['old_rule_accept'] for p in per),rule_false_negative_supported=states['RULE_FALSE_NEGATIVE_IN_CLOSED_GRAMMAR'],rule_false_positive_supported=states['RULE_FALSE_POSITIVE_IN_CLOSED_GRAMMAR'],role_reversals_supported=sum(p['semantic']['role_reversal_confirmed'] for p in per),identifier_exact=dict(ids),families=dict(family),not_human_reviewed=True)
    return out,per
