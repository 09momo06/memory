import json,collections,random,re
from pathlib import Path
import numpy as np
from .common import *
from .semantics import assess,atoms,normalize

FAMILIES=['payment','negated_visit','identifier','rice_transfer','date_revision','debt']
NAME_MAP={'Alden':'Maren','Brina':'Nerin','Cevin':'Savin','Doria':'Tovin'}
PLACE_MAP={'Veldora':'Lorvena','Mirelia':'Pendria'}
SEED=9631

def render(f,unseen):
    a,b,v,p=f['subject'],f['object'],f['value'],f['place'];o,n=f['old_date'],f['new_date']
    if not unseen:
        t={'payment':f'{a} paid {b} {v} dollars in {p}.','negated_visit':f'{a} did not visit {p}.','identifier':f'The booking code for {a} is {v}.','rice_transfer':f'{a} gave {b} {v} kg of rice.','date_revision':f'{a} moved the meeting from {o} to {n}.','debt':f'{b} borrowed {v} euros from {a}.'}
    else:
        t={'payment':f'{a} sent {v} dollars to {b} in {p}.','negated_visit':f'{a} never traveled to {p}.','identifier':f'{a} has reservation identifier {v}.','rice_transfer':f'{a} delivered {v} kg of rice to {b}.','date_revision':f'{a} changed the appointment from {o} to {n}.','debt':f'{a} lent {b} {v} euros.'}
    return 'Narrator: '+t[f['relation']]

def keyfacts(f):return digest(normalize(f))
def generate(train):
    rng=np.random.default_rng(SEED);people=sorted({r['facts'][k] for r in train for k in ['subject','object'] if r['facts'][k]});places=sorted({r['facts']['place'] for r in train if r['facts']['place']})
    assert set(places)==set(PLACE_MAP)
    def newname(x):
        for a,b in NAME_MAP.items():
            if x.startswith(a):return b+x[len(a):]
        if x in PLACE_MAP:return PLACE_MAP[x]
        raise ValueError(x)
    oldtexts={r['ref'].casefold() for r in train};oldfacts={keyfacts(r['facts']) for r in train};oldcodes={r['facts']['value'] for r in train if r['facts']['relation']=='identifier'}
    bags={};counts=collections.Counter(FAMILIES[i%6] for i in range(64))
    for family,n in counts.items():
        vals=[str(x) for x in rng.choice(np.arange(21,900),size=n,replace=False)]
        codes=[]
        while len(codes)<n:
            x=f'A{rng.integers(1000,9999)}Q{chr(65+int(rng.integers(26)))}'
            if x not in oldcodes and x not in codes:codes.append(x)
        dates=[(f'June {10+i}',f'July {19-i}') for i in range(n)]
        bags[family]=dict(values=vals,codes=codes,dates=dates)
    allrows=[];usedfacts=set();usedtexts=set()
    for gi,g in enumerate(GROUPS):
        rr=random.Random(SEED+100+gi);indexes={fam:rr.sample(list(range(n)),n) for fam,n in counts.items()};seen=collections.Counter()
        for slot in range(64):
            fam=FAMILIES[slot%6];j=indexes[fam][seen[fam]];seen[fam]+=1;unseen_entity='unseen_entity' in g;unseen_template=g.startswith('unseen_template')
            for attempt in range(10000):
                a,b=rr.sample(people,2);p=rr.choice(places)
                if unseen_entity:a,b,p=newname(a),newname(b),newname(p)
                f=dict(subject=a,object=b if fam in ['payment','rice_transfer','debt'] else None,relation=fam,value=bags[fam]['values'][j] if fam in ['payment','rice_transfer','debt'] else bags[fam]['codes'][j] if fam=='identifier' else None,place=p if fam in ['payment','negated_visit'] else None,negated=fam=='negated_visit',old_date=bags[fam]['dates'][j][0] if fam=='date_revision' else None,new_date=bags[fam]['dates'][j][1] if fam=='date_revision' else None)
                text=render(f,unseen_template);fk=keyfacts(f)
                if text.casefold() not in oldtexts|usedtexts and fk not in oldfacts|usedfacts:break
            else:raise ValueError('Could not generate independent novel fact')
            usedfacts.add(fk);usedtexts.add(text.casefold());entities=[f['subject']]+([f['object']] if f['object'] else [])+([f['place']] if f['place'] else [])
            allrows.append(dict(row_id=f'{g}:{slot:02}',split=g,group=g,group_id=gi,conversation_id=gi,diagnostic_root=gi,sentence_index=gi*64+slot,leaf=slot//16+1,position=slot%16,ref=text,facts=f,entities=entities,spans=[],speaker_set=['Narrator'],template_seen=not unseen_template,entity_seen=not unseen_entity,template_id=('train_' if not unseen_template else 'valid_surface_')+fam,generation_seed=SEED+100+gi,canonical_slot=slot))
    return allrows

def audit(train,rs):
    olde={x.casefold() for r in train for x in r['entities']};oldt={r['ref'].casefold() for r in train};oldf={keyfacts(r['facts']) for r in train};oldid={r['facts']['value'] for r in train if r['facts']['relation']=='identifier'}
    result={};sets={}
    for g in GROUPS:
        a=[r for r in rs if r['group']==g];ent={x.casefold() for r in a for x in r['entities']};txt={r['ref'].casefold() for r in a};fact={keyfacts(r['facts']) for r in a};sets[g]=(txt,fact)
        ids=[r['facts']['value'] for r in a if r['facts']['relation']=='identifier'];nums=[int(r['facts']['value']) for r in a if r['facts']['relation'] in ['payment','rice_transfer','debt']];chars=[len(r['ref']) for r in a]
        result[g]=dict(sentences=len(a),unique_texts=len(txt),unique_facts=len(fact),train_text_overlap=len(txt&oldt),train_fact_overlap=len(fact&oldf),entity_unique=len(ent),train_entity_overlap=len(ent&olde),all_entities_seen=ent<=olde,all_entities_unseen=not ent&olde,new_codes=len(set(ids)-oldid),train_code_overlap=len(set(ids)&oldid),code_lengths=dict(collections.Counter(map(len,ids))),families=dict(collections.Counter(r['facts']['relation'] for r in a)),leaf_counts=dict(collections.Counter(r['leaf'] for r in a)),family_by_leaf={str(k):dict(collections.Counter(r['facts']['relation'] for r in a if r['leaf']==k)) for k in range(1,5)},numeric_values=sorted(nums),numeric_min=min(nums),numeric_max=max(nums),chars_min=min(chars),chars_max=max(chars),chars_mean=float(np.mean(chars)),entity_counts=dict(collections.Counter(x for r in a for x in r['entities'])),templates=sorted({r['template_id'] for r in a}))
        assert len(a)==len(txt)==len(fact)==64 and not(txt&oldt or fact&oldf or set(ids)&oldid)
        assert result[g]['all_entities_seen'] if g.endswith('_seen_entity') else result[g]['all_entities_unseen']
    pairs={f'{g} / {h}':dict(text_overlap=len(sets[g][0]&sets[h][0]),fact_overlap=len(sets[g][1]&sets[h][1])) for i,g in enumerate(GROUPS) for h in GROUPS[i+1:]}
    assert all(v['text_overlap']==v['fact_overlap']==0 for v in pairs.values())
    assert len({digest(result[g]['numeric_values']) for g in GROUPS})==1
    return dict(groups=result,pairwise=pairs,not_final_blind_test=True,test_loaded=False,independence_note='Four disjoint text/fact sets, shared per-family numeric/code/date bags and position schedule. One 64-sentence root per group; sentences within a root are not independent statistical replicates.',number_range_rule=[21,899],ID_rule='A + four digits + Q + one letter; every code unseen in train, length7; same seen A prefix for all groups to avoid old A/B prefix confound',unseen_entity_mapping=dict(NAME_MAP,**PLACE_MAP),unseen_template_origin='historical valid surface forms with identical fact rules and month distribution; not a new blind evaluation')

def select_review(ctx,out):
    prev=prior(ctx);fit=latest(prev,'A2-CE');pre=latest(prev,'preflight')
    refs=rows(fit/'step_0500/valid_controlled_reference_rows.jsonl');ps={v:rows(p) for v,p in [('SONAR_full',pre/'ceiling/valid_controlled_predictions.jsonl'),('PCA_chain_zero',pre/'zero/valid_controlled_predictions.jsonl'),('A2_CE250',fit/'step_0250/valid_controlled_predictions.jsonl'),('A2_CE500',fit/'step_0500/valid_controlled_predictions.jsonl')]}
    pred={v:{r['sentence_index']:r for r in rr} for v,rr in ps.items()}
    sem={v:{r['sentence_index']:assess(r,pred[v][r['sentence_index']]['hyp']) for r in refs} for v in pred}
    categories=['date_modification_failure','relation_direction_review','unit_error','name_substitution','number_error'];chosen=[];used=set();selection=[]
    for cat in categories:
        candidates=[]
        for r in refs:
            i=r['sentence_index'];p250,p500=pred['A2_CE250'][i],pred['A2_CE500'][i];f=r['facts']['relation'];both=[p250,p500]
            if cat=='date_modification_failure':ok=f=='date_revision' and any(not p['controlled_relation_correct'] for p in both)
            elif cat=='relation_direction_review':ok=f in ['payment','rice_transfer','debt'] and any(not p['controlled_relation_correct'] for p in both)
            elif cat=='unit_error':ok=f in ['payment','rice_transfer','debt'] and any(p['units']['hit']<p['units']['reference'] or p['units']['extra'] for p in both)
            elif cat=='name_substitution':ok=any(p['controlled_gold_names']['hit']<p['controlled_gold_names']['reference'] for p in both)
            else:ok=f in ['payment','rice_transfer','debt','identifier'] and any(p['numbers']['hit']<p['numbers']['reference'] for p in both)
            if ok:
                reverse=any(sem[v][i]['role_reversal_confirmed'] for v in ['A2_CE250','A2_CE500'])
                candidates.append((0 if cat=='relation_direction_review' and reverse else 1,digest([9632,cat,i]),r))
        candidates.sort(key=lambda x:(x[0],x[1]));picked=[r for _,_,r in candidates if r['sentence_index'] not in used][:6]
        for r in picked:
            i=r['sentence_index'];used.add(i);chosen.append(dict(review_id=f'R{len(chosen)+1:02}',sampling_category=cat,ref_row=r,outputs={v:dict(hyp=pred[v][i]['hyp'],semantic=sem[v][i],atoms=atoms(r,pred[v][i]['hyp'])) for v in pred},human_review_status='PENDING_HUMAN_REVIEW'))
        selection.append(dict(category=cat,eligible=len(candidates),picked=len(picked),actual_reversal_support=sum(any(sem[v][r['sentence_index']]['role_reversal_confirmed'] for v in ['A2_CE250','A2_CE500']) for r in picked)))
    assert len(chosen)==30
    jsonl(out/'review_30.jsonl',chosen);write(out/'review_sampling_audit.json',dict(seed=9632,categories_in_priority_order=categories,quota_each=6,selection=selection,order='confirmed role reversals first within relation category, then SHA256(seed,category,sentence_index); no duplicates',warning='Relation-direction fallback selects role-risk cases, not confirmed reversals. Unknown or unparsed outputs remain pending. None are human annotations.',all_valid_controlled_reversal_support=sum(any(sem[v][r['sentence_index']]['role_reversal_confirmed'] for v in ['A2_CE250','A2_CE500']) for r in refs)))
    return refs,ps

def execute(ctx):
    prev=prior(ctx);fit=latest(prev,'A2-CE');metric=sorted((ctx.root/'runs/dmem_v3/20261127_151738_v3/metrics').glob('*/controlled_train.jsonl'))[-1].parent;train=rows(metric/'controlled_train.jsonl')
    protocol=dict(seed=SEED,groups=GROUPS,n_each=64,no_training=True,no_test=True,model='existing A2-CE 250 and 500 only, frozen trained chain mask',dimensions=[128,256,512,1024],uniform_dimension_quantization='PCA whitened coefficients, actual FP16 serialize/reload, zero omitted coordinates; inverse same frozen PCA',full_SONAR='raw FP32 encoder vector; PCA1024 is full inverse after FP16 coefficient storage and is reported separately',root_rule='64 contiguous sentences, 4 leaves of16, same six-family slot sequence for each diagnostic group, one root per group, all Narrator',decoder=dict(model='text_sonar_basic_decoder',target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5,dtype='float32',sampling=False),encoder=dict(model='text_sonar_basic_encoder',source_lang='eng_Latn',batch_size=16,dtype='float32'),memory_reference='exact old controlled_train root0, 64 positions; separate from novel diagnostic groups',next_training_not_started=True)
    write(ctx.out/'protocol.json',protocol);rs=generate(train);jsonl(ctx.out/'diagnostic_rows.jsonl',rs);write(ctx.out/'distribution_and_intersections.json',audit(train,rs));select_review(ctx,ctx.out)
    memory=[dict(r,diagnostic_root=0,group='memorized_train_reference') for r in train[:64]];jsonl(ctx.out/'memory_reference_rows.jsonl',memory)
    # Independently read immutable existing memory predictions, never use them as novel evidence.
    oldrefs=rows(fit/'step_0500/train_controlled_reference_rows.jsonl');memory_preds={}
    for v,step in [('A2_CE250','0250'),('A2_CE500','0500')]:
        ps=rows(fit/f'step_{step}/train_controlled_predictions.jsonl');lookup={(r['split'],r['sentence_index']):p['hyp'] for r,p in zip(oldrefs,ps)};memory_preds[v]=[lookup[(r['split'],r['sentence_index'])] for r in memory]
    pre=latest(prev,'preflight')
    for v,base in [('SONAR_full','ceiling'),('PCA_chain_zero','zero')]:
        ps=rows(pre/base/'train_controlled_predictions.jsonl');lookup={(r['split'],r['sentence_index']):p['hyp'] for r,p in zip(oldrefs,ps)};memory_preds[v]=[lookup[(r['split'],r['sentence_index'])] for r in memory]
    write(ctx.out/'memory_reference_outputs.json',memory_preds)
    paths=[fit/'config.json',fit/'step_0250/checkpoint.pt',fit/'step_0500/checkpoint.pt',metric/'controlled_train.jsonl',ctx.root/'data/ops/pca.npz',ctx.root/'data/mu.npy',ctx.root/'data/sigma.npy']
    # Prior code and every consumed existing checkpoint/result file remain read-only.
    paths+=list((ctx.root/'improvements/a2_generalization_20261130').rglob('*.py'))
    paths+=list(prev.glob('A2-CE/*/step_*/*predictions.jsonl'))+list(pre.glob('*/valid_controlled_predictions.jsonl'))
    write(ctx.out/'protected_inputs.json',{str(p):sha(p) for p in paths});write(ctx.out/'checkpoint_inputs.json',{v:str(fit/f'step_{s}/checkpoint.pt') for v,s in [('A2_CE250','0250'),('A2_CE500','0500')]})
    return dict(groups=4,new_sentences=256,review_rows=30,memory_reference=64,test_loaded=False,training_updates=0)
