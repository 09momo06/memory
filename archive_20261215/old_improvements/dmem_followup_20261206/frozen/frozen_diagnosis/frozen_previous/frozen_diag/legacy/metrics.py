"""Frozen, versioned span rules. Natural names are heuristic candidates, not NER gold."""
import re
from collections import Counter
from decimal import Decimal
import numpy as np
RULE_VERSION='v3.2-unit-and-gold-spans-before-final-test'
WORDNUM={'zero':'0','one':'1','two':'2','three':'3','four':'4','five':'5','six':'6','seven':'7','eight':'8','nine':'9','ten':'10','eleven':'11','twelve':'12'}
NUMBER=re.compile(r'(?<![\w.])(?:[$€£]\s*)?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:(?:\.\d+)|(?::\d{2}))?(?:\s*(?:dollars?|euros?|USD|EUR|kg|kilograms?|km|miles?|hours?|minutes?|%))?(?!\w)(?!\.\d)|\b(?:'+ '|'.join(WORDNUM)+r')\b',re.I)
IDENTIFIER=re.compile(r'\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b')
NAME=re.compile(r"(?<!\w)[A-Z][a-zA-Z]+(?:[-'][A-Za-z]+)*(?:\s+[A-Z][a-zA-Z]+(?:[-'][A-Za-z]+)*)*(?!\w)")
STOP={'I','The','A','An','It','That','This','Yes','No','Hey','Hi','Thanks','Thank','My','We','You','He','She','They','There','What','How','When','Where','Why','Have','Do','Did','So','But','And','Oh','Well','Okay','OK'}

def body(text):return text.split(': ',1)[1] if ': ' in text[:40] else text

def norm_num(text):
    s=text.strip().lower()
    if s in WORDNUM:return WORDNUM[s]
    s=s.replace(',','')
    s=re.sub(r'kilograms?','kg',s);s=re.sub(r'dollars?|usd','usd',s);s=re.sub(r'euros?|eur','eur',s)
    s=s.replace('$','')+' usd' if '$' in s else s
    s=s.replace('€','')+' eur' if '€' in s else s
    s=re.sub(r'\s+',' ',s).strip()
    m=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)\s*(.*)',s)
    if m:return str(Decimal(m[1]).normalize())+(' '+m[2] if m[2] else '')
    return s

def numbers(text,normalized=False):
    s=body(text); spans=[m for m in re.finditer(r'(?<!\w)\d{4}-\d{2}-\d{2}(?!\w)|(?<!\w)\d{1,2}/\d{1,2}/\d{2,4}(?!\w)|(?<!\w)[+-]?\d+(?:\.\d+)?\s*[-–]\s*[+-]?\d+(?:\.\d+)?(?!\w)',s)]
    spans += [m for m in IDENTIFIER.finditer(s) if not any(m.start()<n.end() and n.start()<m.end() for n in spans)]
    values=[m.group() for m in spans]
    for m in NUMBER.finditer(s):
        if not any(m.start()<n.end() and n.start()<m.end() for n in spans):values.append(norm_num(m.group()) if normalized else m.group())
    return values

def names(text):return [m.group() for m in NAME.finditer(body(text)) if m.group() not in STOP]

def counts(ref,hyp):
    r,h=Counter(ref),Counter(hyp)
    return dict(hit=sum((r&h).values()),reference=sum(r.values()),predicted=sum(h.values()),extra=sum((h-r).values()))

def rate(c):
    h,r,p=c['hit'],c['reference'],c['predicted']
    return dict(c,precision=h/p if p else None,recall=h/r if r else None,f1=2*h/(r+p) if r and r+p else None)

def relation_ok(row,hyp):
    if 'facts' not in row:return None
    f=row['facts']; s=body(hyp); a,b=f['subject'],f['object']; v=f['value']; place=f['place']
    def token(t):return t is None or re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',s,re.I) is not None
    if not all(token(t) for t in [a,b,v,place,f['old_date'],f['new_date']]):return False
    neg=bool(re.search(r"\b(?:not|never|no)\b|n't",s,re.I))
    if neg!=f['negated']:return False
    # Conservative structural matching; unknown paraphrases are failures, never claimed human semantic judgments.
    rel=f['relation']; esc=lambda x: re.escape(x or "")
    patterns={
      'payment':rf'{esc(a)}\s+(?:paid\s+{esc(b)}\s+{esc(v)}|(?:sent|transferred)\s+{esc(v)}\s+dollars\s+to\s+{esc(b)})',
      'negated_visit':rf'{esc(a)}.*(?:visit|travel|been).*{esc(place)}',
      'identifier':rf'(?:code\s+for\s+{esc(a)}\s+is\s+{esc(v)}|{esc(a)}.*(?:identifier|number)\s+{esc(v)})',
      'rice_transfer':rf'(?:{esc(a)}\s+gave\s+{esc(b)}\s+{esc(v)}|{esc(a)}\s+delivered\s+{esc(v)}.*to\s+{esc(b)}|{esc(b)}\s+received\s+{esc(v)}.*from\s+{esc(a)})',
      'date_revision':rf'{esc(a)}.*from\s+{esc(f["old_date"] or "")}\s+to\s+{esc(f["new_date"] or "")}',
      'debt':rf'(?:{esc(b or "")}\s+borrowed\s+{esc(v or "")}.*from\s+{esc(a)}|{esc(a)}\s+lent\s+{esc(b or "")}\s+{esc(v or "")}|{esc(b or "")}\s+owes\s+{esc(a)}\s+{esc(v or "")})'}
    unit_pattern={'payment':r'\b(?:dollars?|USD)\b|\$','rice_transfer':r'\b(?:kg|kilograms?)\b','debt':r'\b(?:euros?|EUR)\b|€'}.get(rel)
    if unit_pattern and not re.search(unit_pattern,s,re.I):return False
    return bool(re.search(patterns[rel],s,re.I))

def key_spans(text):
    offset=len(text)-len(body(text)); spans=[]
    for pat in (NUMBER,IDENTIFIER,NAME,re.compile(r"\b(?:not|never|no|from|to|changed|moved|rescheduled|kg|dollars|euros)\b|n't",re.I)):
        spans.extend((m.start()+offset,m.end()+offset) for m in pat.finditer(body(text)))
    return spans

def score(rows):
    from entity import entity_recall,split_speaker,norm_name,parse_prefix
    pairs=[(r['ref'],r['hyp']) for r in rows]
    totals={k:Counter(hit=0,reference=0,predicted=0,extra=0) for k in ('numbers_strict','numbers_normalized','names_heuristic')}
    macro={k:[] for k in totals}; speakers=Counter(); rel=[]
    per=[]
    for row in rows:
        r,h=row['ref'],row['hyp']; stats={}
        for k,rv,hv in [('numbers_strict',numbers(r),numbers(h)),('numbers_normalized',numbers(r,True),numbers(h,True)),('names_heuristic',names(r),names(h))]:
            c=counts(rv,hv);totals[k].update(c);v=rate(c);stats[k]=v
            if v['f1'] is not None:macro[k].append(v['f1'])
        rs=split_speaker(r)[0];hs=parse_prefix(h)
        cat='strict' if hs is not None and hs==rs else 'missing' if hs is None else 'format' if norm_name(rs)==norm_name(hs) else 'swap' if norm_name(hs) in {norm_name(x) for x in row.get('speaker_set',[])}-{norm_name(rs)} else 'other'
        speakers[cat]+=1
        ok=relation_ok(row,h)
        if ok is not None:rel.append(int(ok))
        per.append(dict(sentence_index=row['sentence_index'],split=row['split'],**stats,relation_correct=ok,speaker_category=cat))
    result={k:dict(rate(v),macro_f1=float(np.mean(macro[k])) if macro[k] else None,n_applicable=len(macro[k])) for k,v in totals.items()}
    if rows and all('entities' in r for r in rows):
        gold_total=Counter(hit=0,reference=0,predicted=0,extra=0); gold_macro=[]
        months={'January','February','March','April','May','June','July','August','September','October','November','December'}
        for row in rows:
            predicted=[name for name in names(row['hyp']) if name not in months]
            v=counts(row['entities'],predicted);gold_total.update(v)
            if rate(v)['f1'] is not None:gold_macro.append(rate(v)['f1'])
        result['entities_controlled_gold']=dict(rate(gold_total),macro_f1=float(np.mean(gold_macro)) if gold_macro else None,definition='reference synthetic full-name spans, prediction capitalization candidates excluding month names')
    result.update(n_sentences=len(rows),rules=RULE_VERSION,name_label='capitalization candidate spans; not entity ground truth',speaker_counts={k:speakers[k] for k in ('strict','missing','format','swap','other')},relations=dict(correct=sum(rel) if rel else None,denominator=len(rel),metric='conservative controlled template parser; natural dialogue pending blind human annotation'),legacy=entity_recall([x[0] for x in pairs],[x[1] for x in pairs],[r.get('speaker_set',[]) for r in rows]))
    if rows:
        import sacrebleu
        from rouge_score import rouge_scorer
        sc=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
        result.update(BLEU4=sacrebleu.corpus_bleu([h for _,h in pairs],[[r for r,_ in pairs]]).score,chrF=sacrebleu.corpus_chrf([h for _,h in pairs],[[r for r,_ in pairs]]).score,ROUGE_L=float(np.mean([sc.score(r,h)['rougeL'].fmeasure for r,h in pairs])))
    return result,per
