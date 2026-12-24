"""Freeze supervision-only, expression-only and training-fact negative interventions."""
import random,collections,re,shutil
from .common import *
from .frozen.frozen_diagnosis.prepare import render


def rewrite(f):
    a,b,v,p=f['subject'],f['object'],f['value'],f['place'];o,n=f['old_date'],f['new_date']
    return 'Narrator: '+{'payment':f'{b} received {v} dollars from {a} in {p}.','negated_visit':f"{a} hasn't been to {p}.",'identifier':f"{a}'s booking code is {v}.",'rice_transfer':f'{a} sent {v} kilograms of rice to {b}.','date_revision':f'{a} rescheduled the visit to {n} from {o}.','debt':f'{a} loaned {b} {v} euros.'}[f['relation']]

def annotate(r,text,facts):
    out=dict(r,ref=text,facts=dict(facts));out['entities']=[facts['subject']]+([facts['object']] if facts['object'] else [])+([facts['place']] if facts['place'] else []);out['spans']=[]
    for token in out['entities']+[facts['value'],facts['old_date'],facts['new_date']]:
        if token:out['spans'] += [list(m.span()) for m in re.finditer(re.escape(token),text)]
    return out

def negative(row,kind,rng,people,direction=1):
    f=dict(row['facts']);a,b,v,p=f['subject'],f['object'],f['value'],f['place'];change={}
    if kind=='name':
        target=rng.choice([x for x in people if x not in row['entities']]);f['subject']=target;text=render(f,False);change=dict(field='subject',before=a,after=target)
    elif kind=='identifier':
        if f['relation']!='identifier':return None
        pos=rng.randrange(1,5);alphabet='123456789' if pos==1 else '0123456789';i=alphabet.index(v[pos]);char=alphabet[(i+direction)%len(alphabet)];nv=v[:pos]+char+v[pos+1:];f['value']=nv;text=render(f,False);change=dict(field='identifier_one_digit',before=v,after=nv,character_index=pos)
    elif kind=='unit':
        if f['relation'] not in ['payment','debt']:return None
        old='dollars' if f['relation']=='payment' else 'euros';new='euros' if old=='dollars' else 'dollars';text=row['ref'].replace(old,new);f['unit']='eur' if old=='dollars' else 'usd';change=dict(field='unit',before=old,after=new)
    elif kind=='negation':
        if f['relation']=='negated_visit':text=row['ref'].replace('did not visit','did visit');f['negated']=False;change=dict(field='negated',before=True,after=False)
        elif f['relation']=='payment':text=row['ref'].replace(' paid ',' did not pay ');f['negated']=True;change=dict(field='negated',before=False,after=True)
        else:return None
    elif kind=='date':
        if f['relation']!='date_revision':return None
        f['old_date'],f['new_date']=f['new_date'],f['old_date'];text=render(f,False);change=dict(field='old_new_date_roles',before=[row['facts']['old_date'],row['facts']['new_date']],after=[f['old_date'],f['new_date']])
    elif kind=='role':
        if f['relation'] not in ['payment','rice_transfer','debt'] or a==b:return None
        f['subject'],f['object']=b,a;text=render(f,False);change=dict(field='subject_object_roles',before=[a,b],after=[b,a])
    else:raise ValueError(kind)
    assert text!=row['ref'] and factkey(f)!=factkey(row['facts'])
    out=annotate(row,text,f);out['negative_kind']=kind;out['change']=change;return out

def execute(ctx):
    inv=inventory(ctx);previous=Path(inv['new_fit']);base=read(previous/'actual_config.json');train=rows(Path(inv['controlled4096_path']));plan=rows(Path(base['base_plan']));assert len(train)==4096 and len(plan)==500
    expr=[annotate(r,rewrite(r['facts']),r['facts']) for r in train]
    assert all(a['facts']==b['facts'] for a,b in zip(train,expr));assert len({r['ref'] for r in expr})==3977
    jsonl(ctx.out/'expression_train4096.jsonl',expr)
    prep=latest(ctx.run,'prepare');heldout=[r for split in ['development','selection','locked_confirmation'] for root in rows(prep/f'{split}_roots.jsonl') for r in root['rows'] if 'facts' in r]
    reserved={digest(r['ref'].casefold()) for r in heldout};reserved_ids={r['facts']['value'] for r in heldout if r['facts']['relation']=='identifier'}
    people=sorted({r['facts'][k] for r in train for k in ['subject','object'] if r['facts'][k]});rng=random.Random(SEED+401);catalog=[];by_index=collections.defaultdict(dict)
    for i,r in enumerate(train):
        for j,k in enumerate(['name','identifier','unit','negation','date','role']):
            for retry in range(100):
                neg=negative(r,k,rng,people,1 if (i//6)%2==0 else -1)
                if neg is None:break
                if digest(neg['ref'].casefold()) not in reserved and (k!='identifier' or neg['facts']['value'] not in reserved_ids):break
            else:raise ValueError('Negative overlaps reserved evaluation')
            if neg is None:continue
            # A negative is a single contrast to its own source, not a claim that it is globally false in every memory.
            key=len(catalog);catalog.append(dict(negative_id=key,positive_index=i,negative=neg,category=k));by_index[i][k]=key
    jsonl(ctx.out/'negative_catalog.jsonl',catalog)
    # Negatives must not expose any held-out evaluation text, including the untouched confirmation roots.
    forbidden=[x for x in catalog if digest(x['negative']['ref'].casefold()) in reserved];assert not forbidden
    pairrng=random.Random(SEED+402);ranking_plan=[]
    for p in plan:
        if p['source']!='controlled_train':continue
        indices=[g*64+i for g in p['root_group_indices'] for i in range(64)];pairs=[]
        for category in ['name','identifier','unit','negation','date','role']:
            if category=='unit':
                for relation in ['payment','debt']:
                    eligible=[(pos,idx) for pos,idx in enumerate(indices) if train[idx]['facts']['relation']==relation and category in by_index[idx]]
                    for pos,idx in pairrng.sample(eligible,4):pairs.append(dict(position=pos,negative_id=by_index[idx][category],category=category))
            elif category=='negation':
                for relation in ['payment','negated_visit']:
                    eligible=[(pos,idx) for pos,idx in enumerate(indices) if train[idx]['facts']['relation']==relation and category in by_index[idx]]
                    for pos,idx in pairrng.sample(eligible,4):pairs.append(dict(position=pos,negative_id=by_index[idx][category],category=category))
            else:
                eligible=[(pos,idx) for pos,idx in enumerate(indices) if category in by_index[idx]]
                for pos,idx in pairrng.sample(eligible,8):pairs.append(dict(position=pos,negative_id=by_index[idx][category],category=category))
        assert len(pairs)==48;ranking_plan.append(dict(update=p['update'],pairs=pairs))
    jsonl(ctx.out/'ranking_pairs_plan.jsonl',ranking_plan)
    text8=[dict(update=p['update'],positions=p['text_position_order'][:8]) for p in plan];jsonl(ctx.out/'sampled8_positions.jsonl',text8)
    for name,policy,ce_count in [('CE8','ordinary',8),('EXPRESSION','ordinary',256),('RANKING','ranking',256)]:
        c=dict(base);c.update(method=name,training_started=False,seed=0,max_updates=500,max_gpu_training_seconds=1800,stage='section4',CE_sentences=ce_count,CE_microbatch=8,controlled_rows=str(ctx.out/'expression_train4096.jsonl') if name=='EXPRESSION' else inv['controlled4096_path'],base_plan=str(base['base_plan']),reference_full256_checkpoint=inv['checkpoints']['new4096_500']['path'],only_intervention={'CE8':'CE sentence count8 instead of256; vector batch still256','EXPRESSION':'same4096 fact list, change one fixed expression per family','RANKING':'add factual ranking objective; ordinary CE/data/order unchanged'}[name],ranking_policy=policy)
        if name=='RANKING':c.update(tau=1.,lambda_policy='One train-only initial-gradient calibration: lambda=0.25*norm(0.05*gCE)/norm(gRank), then freeze; no validation tuning',rank_pairs_per_controlled_update=48,ranking_categories=['name','identifier','unit','negation','date','role'],ranking_plan=str(ctx.out/'ranking_pairs_plan.jsonl'),negative_catalog=str(ctx.out/'negative_catalog.jsonl'))
        write(ctx.out/f'{name}.json',c)
    write(ctx.out/'audit.json',dict(n=4096,unique_positive=3977,expression_same_facts=True,expression_unique_texts=len({r['ref'] for r in expr}),negative_categories=dict(collections.Counter(x['category'] for x in catalog)),positive_names_all_used_in_train=True,currency_directions_balanced_per_update=True,negation_add_remove_balanced_per_update=True,heldout_text_leakage=0,heldout_identifier_values_in_negatives=0,reserved_use='Hash-only contamination rejection; no heldout model outputs used',source_natural377_controlled123=True,negative_limitations='Date train positives allJune-to-July, so reversed-date contrasts may teach chronology priors; unit contrasts onlycurrency and may teach relation/unit priors. Free generation is required, ranking gains alone do not prove memory recovery.',new_training_updates=0))
    return dict(configs=['CE8','EXPRESSION','RANKING'],negative_pairs=len(catalog),training_updates=0)
