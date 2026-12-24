import random,collections,re
import numpy as np
from .common import *
from .frozen.frozen_diagnosis.prepare import render

NAME_MAP={'Alden':'Noran','Brina':'Rovin','Cevin':'Taren','Doria':'Velin'}
PLACE_MAP={'Veldora':'Lorvida','Mirelia':'Pernova'}
SPLITS={'development':8,'selection':1,'locked_confirmation':2}

def unseen(x):
    if x in PLACE_MAP:return PLACE_MAP[x]
    for a,b in NAME_MAP.items():
        if x.startswith(a):return b+x[len(a):]
    raise ValueError(x)

def generate(inv):
    train=rows(Path(inv['controlled4096_path']));prior=[r for p in inv['old_diagnostic_paths'] for r in rows(Path(p))];forbidden=train+prior
    used_text={r['ref'].casefold() for r in forbidden};used_fact={factkey(r['facts']) for r in forbidden};used_ids={r['facts']['value'] for r in forbidden if r['facts']['relation']=='identifier'}
    people=inv['common_seen_people'];places=inv['common_seen_places'];assert not {unseen(x) for x in people+places}&set(inv['union_training_entities'])
    rng=random.Random(SEED);neg_available=[tuple(x) for x in inv['remaining_unique_seen_negation_pairs']];rng.shuffle(neg_available);roots=[];root_index=0
    for split,nroots in SPLITS.items():
        for root_number in range(nroots):
            schedules=[f for f in FAMILIES for _ in range(FAMILY_COUNTS[f])];random.Random(SEED+10000*list(SPLITS).index(split)+root_number).shuffle(schedules)
            # Quantities/date bags are matched by replicate across conditions. Codes are never shared.
            bagrng=random.Random(SEED+100000*list(SPLITS).index(split)+100*root_number);qbags={f:bagrng.sample(range(21,900),FAMILY_COUNTS[f]) for f in FAMILIES}
            dbags=[(f'June {10+i}',f'July {10+((i+root_number+3)%10)}') for i in bagrng.sample(range(10),8)]
            for gi,condition in enumerate(GROUPS):
                rr=random.Random(SEED+1000000*list(SPLITS).index(split)+1000*root_number+gi);new_entity='unseen_entity' in condition;new_template=condition.startswith('unseen_template');counts=collections.Counter();rs=[];root_id=f'{split}:{condition}:r{root_number:02}'
                for slot,fam in enumerate(schedules):
                    j=counts[fam];counts[fam]+=1
                    for attempt in range(20000):
                        a,b=rr.sample(people,2);place=rr.choice(places)
                        if fam=='negated_visit' and not new_entity:
                            if attempt:raise ValueError('Reserved negation fact collided unexpectedly')
                            a,place=neg_available.pop()
                        if new_entity:a,b,place=unseen(a),unseen(b),unseen(place)
                        code=f'A{rr.randrange(1000,10000):04d}Q{chr(rr.randrange(65,91))}'
                        facts=dict(subject=a,object=b if fam in ['payment','rice_transfer','debt'] else None,relation=fam,value=str(qbags[fam][j]) if fam in ['payment','rice_transfer','debt'] else code if fam=='identifier' else None,place=place if fam in ['payment','negated_visit'] else None,negated=fam=='negated_visit',old_date=dbags[j][0] if fam=='date_revision' else None,new_date=dbags[j][1] if fam=='date_revision' else None)
                        text=render(facts,new_template);key=factkey(facts)
                        if text.casefold() not in used_text and key not in used_fact and (fam!='identifier' or code not in used_ids):break
                    else:raise ValueError('Novel root generation exhausted')
                    used_text.add(text.casefold());used_fact.add(key)
                    if fam=='identifier':used_ids.add(code)
                    entities=[facts['subject']]+([facts['object']] if facts['object'] else [])+([facts['place']] if facts['place'] else []);spans=[]
                    for token in entities+[facts['value'],facts['old_date'],facts['new_date']]:
                        if token:spans.extend([list(m.span()) for m in re.finditer(re.escape(token),text)])
                    rs.append(dict(row_id=root_id+f':s{slot:02}',root_id=root_id,split=split,condition=condition,group_id=root_index,conversation_id=root_id,diagnostic_root=root_index,sentence_index=root_index*64+slot,leaf=slot//16+1,position=slot%16,ref=text,facts=facts,entities=entities,spans=spans,speaker_set=['Narrator'],template_seen=not new_template,entity_seen=not new_entity,template_id=('train_' if not new_template else 'valid_surface_')+fam,replicate=root_number,generation_seed=SEED))
                roots.append(dict(root_id=root_id,source='controlled',split=split,condition=condition,replicate=root_number,rows=rs));root_index+=1
    return roots

def audit(inv,roots):
    train=rows(Path(inv['controlled4096_path']));prior=[r for p in inv['old_diagnostic_paths'] for r in rows(Path(p))];forbidden=train+prior;ft={r['ref'].casefold() for r in forbidden};ff={factkey(r['facts']) for r in forbidden};fi={r['facts']['value'] for r in forbidden if r['facts']['relation']=='identifier'}
    texts=set();facts=set();ids=set();records=[]
    for root in roots:
        rr=root['rows'];ts={r['ref'].casefold() for r in rr};fs={factkey(r['facts']) for r in rr};ii={r['facts']['value'] for r in rr if r['facts']['relation']=='identifier'};ent={e for r in rr for e in r['entities']}
        assert len(rr)==len(ts)==len(fs)==64 and len(ii)==16
        assert not (ts&ft or fs&ff or ii&fi or ts&texts or fs&facts or ii&ids)
        if root['condition'].endswith('_seen_entity'):assert ent<=set(inv['common_entities'])
        else:assert not ent&set(inv['union_training_entities'])
        texts|=ts;facts|=fs;ids|=ii
        assert collections.Counter(r['facts']['relation'] for r in rr)==FAMILY_COUNTS
        records.append(dict(root_id=root['root_id'],split=root['split'],condition=root['condition'],n=64,unique_facts=64,unique_ids=len(ii),train_or_prior_text_overlap=0,train_or_prior_fact_overlap=0,prior_or_other_root_ID_overlap=0,entity_unique=len(ent),chars_min=min(len(r['ref']) for r in rr),chars_max=max(len(r['ref']) for r in rr),family_counts=FAMILY_COUNTS,family_by_leaf={str(l):dict(collections.Counter(r['facts']['relation'] for r in rr if r['leaf']==l)) for l in range(1,5)}))
    return dict(roots=len(roots),sentences=sum(len(r['rows']) for r in roots),unique_texts=len(texts),unique_facts=len(facts),unique_ID_values=len(ids),ID_occurrences=sum(len(r['rows']) for r in roots)*16//64,all_cross_root_and_cross_condition_IDs_disjoint=True,common_seen_people=len(inv['common_seen_people']),negation_domain_size_before_generation=len(inv['remaining_unique_seen_negation_pairs']),relation_count_reason='Only24 unseen-in-training-and-prior-diagnostic negated subject/place facts remain within the52 shared names and2 places. Use one negation per root;44 roots reserve22 such facts in the two seen-entity conditions. Original11/root could not be independently generated.',records=records)

def natural_roots(ctx,inv):
    c=Corpus(ctx.data,'valid');oldproto=read(Path(inv['natural_old_protocol']));old=oldproto['cohorts']['valid_natural']['groups'];oldconv={int(c.meta[g[0],0]) for g in old};byconv=collections.defaultdict(list)
    for g in c.groups:
        ci=int(c.meta[g[0],0])
        if ci not in oldconv:byconv[ci].append(g.tolist())
    rnd=random.Random(SEED+808);conversations=sorted(byconv);rnd.shuffle(conversations);needed={'development':8,'selection':2,'locked_confirmation':2};rootlist=[];index=0
    for split,n in needed.items():
        for j in range(min(n,len(conversations)-index)):
            ci=conversations[index];index+=1;g=rnd.choice(byconv[ci]);rr=c.rows(np.array([g]));rid=f'natural:{split}:c{ci}:r{j:02}'
            for i,r in enumerate(rr):r.update(root_id=rid,row_id=rid+f':s{i:02}',condition='natural_new',eval_split=split,diagnostic_root=0)
            rootlist.append(dict(root_id=rid,source='natural',split=split,condition='natural_new',replicate=j,conversation_id=ci,blocks=g,rows=rr))
    for j,g in enumerate(old):
        rr=c.rows(np.array([g]));rid=f'natural:regression:c{int(c.meta[g[0],0])}:r{j:02}'
        for i,r in enumerate(rr):r.update(root_id=rid,row_id=rid+f':s{i:02}',condition='natural_regression',eval_split='development',diagnostic_root=0)
        rootlist.append(dict(root_id=rid,source='natural',split='development',condition='natural_regression',replicate=j,conversation_id=int(c.meta[g[0],0]),blocks=g,rows=rr))
    blocks=[i for root in rootlist for i in root['blocks']];assert len(set(blocks))==len(blocks)
    return rootlist,dict(available_full_valid_roots=len(c.groups),available_new_conversations=len(byconv),selected_root_counts=dict(collections.Counter(r['split'] for r in rootlist)),development_new_conversations=len({r['conversation_id'] for r in rootlist if r['condition']=='natural_new' and r['split']=='development'}),regression_conversations=len(oldconv),train_source_never_used='all rows come from valid_meta/valid_emb/valid_sents, never transplanted from train',test_loaded=False)

def execute(ctx):
    inv=inventory(ctx);protocol=dict(seed=SEED,split_counts=SPLITS,controlled_root_relation_counts=FAMILY_COUNTS,main_checkpoint=500,auxiliary_checkpoint=250,methods=METHODS,root_bytes=32768,layout=list(CHAIN),decoder=dict(model='text_sonar_basic_decoder',dtype='float32',beam_size=5,batch_size=16,max_seq_len=128,target_lang='eng_Latn'),root_restore_batch_size=4,root_judgment=dict(primary='entity_F1',comparison='new4096 minus old512, tolerance1e-12; positive improved, zero tied, negative degraded',additional='Report separate directions for extra entities, ID hits, numbers and units. Mixed Pareto roots remain a separate category, not forced into a scalar score.',zero_denominators='NA, never zero or tied'),bootstrap=dict(resamples=2000,seed=SEED+88,unit='paired root; natural one root per conversation, cluster by conversation'),metrics='frozen prior closed-grammar-v2 plus exact ID/unit per-example evidence, no human accuracy claim',followup_training_recipe_pre_registered='new4096 ordinary CE, same init/schedule500, retain old512 reference if stage1 mixed',final_confirmation='locked manifests not decoded or used for development/selection',training_updates=0)
    write(ctx.out/'protocol.json',protocol);rs=generate(inv);aud=audit(inv,rs);write(ctx.out/'controlled_intersection_audit.json',aud)
    natural,na=natural_roots(ctx,inv);write(ctx.out/'natural_audit.json',na)
    for split in SPLITS:
        selected=[r for r in rs+natural if r['split']==split];jsonl(ctx.out/f'{split}_roots.jsonl',selected)
    stage=[r for r in rs+natural if r['split']=='development'];jsonl(ctx.out/'stage1_roots.jsonl',stage)
    write(ctx.out/'split_manifest.json',{split:dict(path=str(ctx.out/f'{split}_roots.jsonl'),sha256=sha(ctx.out/f'{split}_roots.jsonl'),roots=sum(r['split']==split for r in rs+natural),decoded=False) for split in SPLITS})
    metricfile=Path(__file__).parent/'frozen/frozen_diagnosis/semantics.py';write(ctx.out/'metric_policy_frozen.json',dict(semantic_source_sha256=sha(metricfile),legacy_source_sha256=sha(Path(__file__).parent/'frozen/frozen_diagnosis/frozen_previous/metrics.py'),decoder=protocol['decoder'],strict_ID='original opaque string, case and leading zeros retained, no normalization',units='usd/dollars/$ and eur/euros/€ and kg/kilogram synonyms; missing/extra/mismatch retained, unknown complete semantics pending',frozen_before_new_generation=True))
    write(ctx.out/'stage_plan.json',dict(stages=[dict(section=3,status='RUNNING_ZERO_TRAINING',command='encode, smoke, evaluate, first_report'),dict(section=4,status='PENDING_STAGE1_REPORT',experiments=['CE8 matched new4096','expression diversity same4096 facts','ordinary CE plus factual negative ranking']),dict(section=5,status='PENDING_STAGE2',experiments=['serialized sidecar zero-training1/2/4KiB','fixed total32KiB matchedmask training']),dict(section=6,status='CONDITIONAL_ON_EVIDENCE'),dict(section=7,status='PENDING_SHORTLIST',seeds=[0,1,2])],no_unrequested_parallel_training=True))
    return dict(controlled_development_roots=32,controlled_development_sentences=2048,natural_development_roots=len([r for r in natural if r['split']=='development']),locked_roots_not_decoded=sum(r['split']=='locked_confirmation' for r in rs+natural),training_updates=0)
