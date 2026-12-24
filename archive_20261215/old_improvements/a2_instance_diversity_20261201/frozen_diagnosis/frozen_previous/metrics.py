import re,collections
import numpy as np
import torch
from .util import write,jsonl
from .frozen_diag.legacy.metrics import numbers,names,counts,rate,relation_ok,body
from .frozen_diag.spans import NEG,UNIT,DATE


def stats(rows,hyps):
    totals={k:collections.Counter(hit=0,reference=0,predicted=0,extra=0) for k in ('numbers','names_candidate','controlled_gold_names')}
    neg=collections.Counter();units=collections.Counter();relations=[];mod=[];per=[]
    for row,hyp in zip(rows,hyps):
        d=dict(split=row['split'],sentence_index=row['sentence_index'],root=row['diagnostic_root'],ref=row['ref'],hyp=hyp)
        for key,r,h in [('numbers',numbers(row['ref']),numbers(hyp)),('names_candidate',names(row['ref']),names(hyp))]:
            c=counts(r,h);totals[key].update(c);d[key]=c
        controlled='facts' in row
        if controlled:
            gold=row['entities'];pred=[n for n in names(hyp) if n not in ('January','February','March','April','May','June','July','August','September','October','November','December')];c=counts(gold,pred);totals['controlled_gold_names'].update(c);d['controlled_gold_names']=c
            ok=relation_ok(row,hyp);relations.append(int(ok));d['controlled_relation_correct']=ok
            if row['facts']['relation']=='date_revision':mod.append(int(ok))
        refneg=bool(NEG.search(body(row['ref'])));hypneg=bool(NEG.search(body(hyp)))
        neg['all']+=1;neg['flag_correct']+=int(refneg==hypneg)
        if refneg:neg['reference_positive']+=1;neg['positive_preserved']+=int(hypneg)
        if hypneg and not refneg:neg['extra_negation']+=1
        def unittokens(s):
            return [re.sub(r'kilograms?','kg',re.sub(r'euros?','eur',re.sub(r'dollars?','usd',m.group().lower()))) for m in UNIT.finditer(body(s))]
        uc=counts(unittokens(row['ref']),unittokens(hyp));units.update(uc);d['units']=uc;d['negation_flag_correct']=refneg==hypneg
        per.append(d)
    result={k:rate(v) for k,v in totals.items()};result.update(negation=dict(neg),units=rate(units),controlled_relations=dict(correct=sum(relations),denominator=len(relations)),controlled_modifications=dict(correct=sum(mod),denominator=len(mod)),notes='Natural names and negation flags are rule candidates, not human semantic labels. Controlled relations use fixed conservative parser, identical for SONAR ceiling and all methods.')
    return result,per


def extended(rows,hyps):
    result,per=stats(rows,hyps)
    ids=collections.Counter(hit=0,reference=0,predicted=0,extra=0);families={}
    from .frozen_diag.legacy.metrics import IDENTIFIER
    from entity import speaker_stats
    for row,hyp,item in zip(rows,hyps,per):
        if 'facts' not in row:continue
        f=row['facts'];family=f['relation'];familycount=families.setdefault(family,dict(correct=0,denominator=0));familycount['denominator']+=1;familycount['correct']+=int(item['controlled_relation_correct'])
        if family=='identifier':
            c=counts([f['value']],IDENTIFIER.findall(body(hyp)));ids.update(c);item['identifier_counts']=c
    if not result['controlled_relations']['denominator']:result['controlled_relations']['correct']=None
    if not result['controlled_modifications']['denominator']:result['controlled_modifications']['correct']=None
    result.update(identifier_exact=rate(ids),relation_families=families)
    refs=[r['ref'] for r in rows];ss=speaker_stats(refs,hyps,[r.get('speaker_set',[]) for r in rows]);result['speakers']=ss
    import sacrebleu
    from rouge_score import rouge_scorer
    scorer=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
    result.update(n_sentences=len(rows),BLEU4=sacrebleu.corpus_bleu(hyps,[refs]).score,chrF=sacrebleu.corpus_chrf(hyps,[refs]).score,ROUGE_L=float(np.mean([scorer.score(r,h)['rougeL'].fmeasure for r,h in zip(refs,hyps)])))
    return result,per
