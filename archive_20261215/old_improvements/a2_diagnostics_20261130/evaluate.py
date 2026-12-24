import re,collections
import numpy as np
import torch
from .util import write,jsonl
from .legacy.metrics import numbers,names,counts,rate,relation_ok,body
from .spans import NEG,UNIT,DATE


def stats(rows,hyps):
    totals={k:collections.Counter(hit=0,reference=0,predicted=0,extra=0) for k in ('numbers','names_candidate','controlled_gold_names')}
    neg=collections.Counter();units=collections.Counter();relations=[];mod=[];per=[]
    for row,hyp in zip(rows,hyps):
        d=dict(split=row['split'],sentence_index=row['sentence_index'],root=row['diagnostic_root'],ref=row['ref'],hyp=hyp)
        for key,r,h in [('numbers',numbers(row['ref']),numbers(hyp)),('names_candidate',names(row['ref']),names(hyp))]:
            c=counts(r,h);totals[key].update(c);d[key]=c
        controlled='facts' in row
        if controlled:
            gold=row['entities'];pred=[n for n in names(hyp) if n not in ('June','July')];c=counts(gold,pred);totals['controlled_gold_names'].update(c);d['controlled_gold_names']=c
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

@torch.no_grad()
def evaluate(ctx,out,name,model,bridge,tf,gold,target,root,obs,selected,raw_override=None):
    if raw_override is not None:raw=raw_override;prefix=None
    else:
        was=model.training;model.eval();pred=model(root,obs);raw=tf.from_u(pred);prefix=float((pred-root).masked_select(obs.expand_as(pred)).abs().max());assert prefix==0
        model.train(was)
    hyps=bridge.generate(raw.reshape(-1,1024));summary,predictions=stats(selected,hyps)
    ce=0.;denom=sum(sum(bridge.inspect(r)['actual_weights']) for r in selected)
    for i in range(0,len(selected),8):
        batch=selected[i:i+8];weight=sum(sum(bridge.inspect(r)['actual_weights']) for r in batch)
        loss=bridge.weighted_ce(raw.reshape(-1,1024)[i:i+8],batch);ce+=float(loss)*weight/denom
    summary.update(weighted_CE=ce,raw_MSE=float((raw-gold).square().mean()),raw_cosine=float(torch.nn.functional.cosine_similarity(raw,gold,dim=-1).mean()),true_prefix_max_error=prefix)
    write(out/f'{name}_metrics.json',summary);jsonl(out/f'{name}_predictions.jsonl',predictions)
    np.save(out/f'{name}_raw.npy',raw.cpu().numpy())
    print(name,'CE',round(ce,5),'number F1',summary['numbers']['f1'],'relations',summary['controlled_relations'],flush=True)
    return summary,predictions
