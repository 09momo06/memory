"""Frozen development contrasts: preserve the source template and edit one factual field."""
import random,collections,re
from .common import *
from .section4_prepare import annotate

def contrast(row,kind,rng,pool,direction):
    f=dict(row['facts']);before=row['ref'];after=before;changes={};rel=f['relation']
    def swap(a,b):
        s=before.replace(a,'__DMEM_TEMP__',1);s=s.replace(b,a,1);return s.replace('__DMEM_TEMP__',b,1)
    if kind=='name':
        a=f['subject'];b=rng.choice([x for x in pool if x not in row['entities']]);after=re.sub(r'(?<!\w)'+re.escape(a)+r'(?!\w)',b,before,count=1);f['subject']=b;changes=dict(field='subject',before=a,after=b)
    elif kind=='identifier':
        if rel!='identifier':return
        a=f['value'];pos=rng.randrange(1,5);chars='123456789' if pos==1 else '0123456789';b=a[:pos]+chars[(chars.index(a[pos])+direction)%len(chars)]+a[pos+1:];after=before.replace(a,b,1);f['value']=b;changes=dict(field='identifier',before=a,after=b,character=pos)
    elif kind=='unit':
        if rel not in ['payment','debt']:return
        a='dollars' if rel=='payment' else 'euros';b='euros' if a=='dollars' else 'dollars';after=before.replace(a,b,1);f['unit']='eur' if b=='euros' else 'usd';changes=dict(field='unit',before=a,after=b)
    elif kind=='negation':
        if rel=='negated_visit':
            after=before.replace('did not visit','did visit',1).replace('never traveled to','traveled to',1);f['negated']=False
        elif rel=='payment':
            after=before.replace(' paid ',' did not pay ',1).replace(' transferred ',' did not transfer ',1).replace(' sent ',' did not send ',1);f['negated']=True
        else:return
        changes=dict(field='negation',before=row['facts']['negated'],after=f['negated'])
    elif kind=='date':
        if rel!='date_revision':return
        a,b=f['old_date'],f['new_date'];after=swap(a,b);f['old_date'],f['new_date']=b,a;changes=dict(field='date_roles',before=[a,b],after=[b,a])
    elif kind=='role':
        if rel not in ['payment','rice_transfer','debt']:return
        a,b=f['subject'],f['object'];after=swap(a,b);f['subject'],f['object']=b,a;changes=dict(field='role',before=[a,b],after=[b,a])
    assert after!=before and factkey(f)!=factkey(row['facts']);neg=annotate(row,after,f);return dict(negative=neg,change=changes)

def execute(ctx):
    assert not list((ctx.run/'section4_train_RANKING').glob('*/checkpoint_*.pt')),'Freeze contrast rules before ranking training'
    roots=[r for r in rows(latest(ctx.run,'prepare')/'stage1_roots.jsonl') if r['source']=='controlled'];pairs=[];rng=random.Random(SEED+990)
    for root in roots:
        pool=sorted({r['facts'][k] for r in root['rows'] for k in ['subject','object'] if r['facts'][k]})
        for i,row in enumerate(root['rows']):
            for kind in ['name','identifier','unit','negation','date','role']:
                neg=contrast(row,kind,rng,pool,1 if (i//2)%2==0 else -1)
                if neg:pairs.append(dict(root_id=root['root_id'],condition=root['condition'],slot=i,category=kind,positive=row,**neg))
    jsonl(ctx.out/'pairs.jsonl',pairs);result=dict(pairs=len(pairs),categories=dict(collections.Counter(p['category'] for p in pairs)),same_template_per_pair=True,only_development=True,all256_positive_CE_unchanged=True,policy='Per-category accuracy and log-probability margin; lexical/template priors remain a limitation, free generation required',new_training_updates=0)
    write(ctx.out/'audit.json',result);return result
