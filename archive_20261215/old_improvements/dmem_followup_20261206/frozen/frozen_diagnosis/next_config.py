"""Prepare one unexecuted instance-diversity intervention; never encode or train it."""
import random,re,collections
import numpy as np
from .common import *
from .prepare import render,keyfacts,FAMILIES

def prepare_candidate(ctx,out,diagnostic_rows):
    prev=prior(ctx);oldprep=latest(prev,'prepare');fit=latest(prev,'A2-CE');metric=sorted((ctx.root/'runs/dmem_v3/20261127_151738_v3/metrics').glob('*/controlled_train.jsonl'))[-1].parent
    train=rows(metric/'controlled_train.jsonl');valid=rows(metric/'controlled_valid.jsonl');rng=random.Random(58401)
    # Same base-name length and single-letter suffix rule; exclude prior valid/test name bases and the new diagnostic bases.
    bases=['Alden','Brina','Cevin','Doria','Balen','Corin','Daven','Elric','Ferin','Galen','Halen','Javin','Kerin','Lerin','Meron','Niven','Orlen','Pavel','Ralen','Serin','Valen','Waren','Zerin']
    assert all(len(x)==5 for x in bases)
    people=[p+chr(s) for p in bases for s in range(65,91)];places=['Veldora','Mirelia']
    refs={r['ref'].casefold() for r in train};facts={keyfacts(r['facts']) for r in train}
    heldout_facts={keyfacts(r['facts']) for r in diagnostic_rows+valid};heldout_text={r['ref'].casefold() for r in diagnostic_rows+valid};forbidden_entities={x.casefold() for r in diagnostic_rows if not r['entity_seen'] for x in r['entities']}|{x.casefold() for r in valid for x in r['entities']}
    assert not {x.casefold() for x in people+places}&forbidden_entities
    codes={r['facts']['value'] for r in train+valid+diagnostic_rows if r['facts']['relation']=='identifier'};candidate=list(train)
    for i in range(512,4096):
        family=FAMILIES[i%6]
        for trial in range(10000):
            a,b=rng.sample(people,2);place=rng.choice(places);value=str(rng.randrange(21,900));code=f'A{rng.randrange(1000,9999)}Q{chr(rng.randrange(65,91))}'
            f=dict(subject=a,object=b if family in ['payment','rice_transfer','debt'] else None,relation=family,value=value if family in ['payment','rice_transfer','debt'] else code if family=='identifier' else None,place=place if family in ['payment','negated_visit'] else None,negated=family=='negated_visit',old_date=f'June {rng.randrange(10,20)}' if family=='date_revision' else None,new_date=f'July {rng.randrange(10,20)}' if family=='date_revision' else None)
            text=render(f,False);key=keyfacts(f)
            if text.casefold() in refs|heldout_text or key in facts|heldout_facts or (family=='identifier' and code in codes):continue
            break
        else:raise ValueError('Candidate uniqueness exhausted')
        entities=[a]+([b] if f['object'] else [])+([place] if f['place'] else []);spans=[]
        for token in entities+[f['value'],f['old_date'],f['new_date']]:
            if token:spans += [list(m.span()) for m in re.finditer(re.escape(token),text)]
        candidate.append(dict(split='controlled_train',group_id=i//64,conversation_id=i//64,sentence_index=i,leaf=i%64//16+1,position=i%16,ref=text,facts=f,entities=entities,spans=spans,template_id=f'train_{i%6}',generation_seed=58401,speaker_set=['Narrator']))
        refs.add(text.casefold());facts.add(key)
        if family=='identifier':codes.add(code)
    assert candidate[:512]==train
    jsonl(out/'controlled_train_candidate_4096.jsonl',candidate)
    from .frozen_previous.frozen_diag.legacy.data import Corpus
    corpus=Corpus(ctx.data,'train');planned_text=[]
    oldplan=rows(oldprep/'shared_batch_plan.jsonl');newplan=[];random_roots=np.random.default_rng(58402);changes=[];source=[];natural=[];textorder=[];controlled_input=[]
    for p in oldplan:
        q=dict(p);source.append((p['update'],p['source']));textorder.append((p['update'],p['text_position_order']))
        if p['source']=='natural_train':natural.append((p['update'],p['root_group_indices']))
        else:
            q['root_group_indices']=random_roots.integers(0,64,size=4).tolist()
            changes.append(dict(update=p['update'],original_controlled_roots=p['root_group_indices'],candidate_controlled_roots=q['root_group_indices']))
            controlled_input.append(dict(update=p['update'],text_sha256=digest([r['ref'] for g in q['root_group_indices'] for r in candidate[g*64:g*64+64]])))
        batch=corpus.rows(corpus.groups[q['root_group_indices']]) if q['source']=='natural_train' else [r for g in q['root_group_indices'] for r in candidate[g*64:g*64+64]]
        planned_text.append(dict(update=q['update'],keys=[(batch[j]['split'],batch[j]['sentence_index']) for j in q['text_position_order']]))
        newplan.append(q)
    jsonl(out/'shared_source_natural_fixed_plan.jsonl',newplan);jsonl(out/'controlled_input_changes.jsonl',changes);jsonl(out/'controlled_batch_text_hashes.jsonl',controlled_input)
    assert all(p['source']==q['source'] and p['text_position_order']==q['text_position_order'] and (p['source']!='natural_train' or p['root_group_indices']==q['root_group_indices']) for p,q in zip(oldplan,newplan))
    audit=dict(original_positions=512,candidate_positions=4096,original_first512_preserved=True,candidate_unique_texts=len(refs),new_unique_positions=3584,diagnostic_text_overlap=len(refs&heldout_text),diagnostic_fact_overlap=len(facts&heldout_facts),unseen_diagnostic_or_valid_entity_overlap=0,source_updates=dict(collections.Counter(p['source'] for p in newplan)),natural_root_sequence_sha256=digest(natural),source_schedule_sha256=digest(source),text_position_order_sha256=digest(textorder),controlled_updates_changed=len(changes),families=dict(collections.Counter(r['facts']['relation'] for r in candidate)),data_seed=58401,controlled_root_seed=58402,test_loaded=False,prospective=True)
    assert not audit['diagnostic_text_overlap'] and not audit['diagnostic_fact_overlap'];write(out/'candidate_distribution_and_intersections.json',audit)
    cfg=read(fit/'config.json');cfg.update(method='A2-CE-controlled-instance-diversity',status='PREPARED_ONLY_NOT_TRAINED',only_intervention='controlled training instance set; retain six training templates, original512 positions, append3584 novel examples and enlarge the controlled entity/fact pool',controlled_rows=str(out/'controlled_train_candidate_4096.jsonl'),controlled_rows_sha256=sha(out/'controlled_train_candidate_4096.jsonl'),controlled_embeddings='NOT_CREATED: must encode fixed candidate texts with unchanged SONAR before future run',base_plan=str(out/'shared_source_natural_fixed_plan.jsonl'),base_plan_sha256=sha(out/'shared_source_natural_fixed_plan.jsonl'),reference_baseline=str(fit),initialization_path=str(oldprep/'shared_initial.pt'),planned_text_sequence_sha256=digest(planned_text),actual_text_sequence_sha256=digest(planned_text),base_batch_sequence_sha256=digest([{k:p[k] for k in ['update','source','root_group_indices']} for p in newplan]),token_cache_sha256='REGENERATE_FROM_FIXED_CANDIDATE_TEXTS_BEFORE_FUTURE_TRAINING',do_not_resume_old_checkpoint=True,do_not_change_source_ratio=True,do_not_change_loss_weight=True,no_hyperparameter_search=True,required_future_engineering='Explicit external controlled rows/embedding adapter; reject mismatched rows/counts/hashes. Existing historical Data loader must not silently load512. Re-run full256 CE gradient acceptance.',training_started=False)
    write(out/'next_round_only_priority_config.json',cfg)
    return audit
