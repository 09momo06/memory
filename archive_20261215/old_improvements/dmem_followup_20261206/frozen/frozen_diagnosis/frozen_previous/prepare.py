import collections,json,shutil,hashlib
from pathlib import Path
import numpy as np
import torch
from .util import read,write,jsonl,rows,sha,tensor_sha
from .data import Data
from .bridge import Bridge
from .frozen_diag.legacy.models import build


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def execute(ctx):
    prepared=sorted((ctx.diagnostic/'finalize').glob('*/next_round/shared_batch_plan.jsonl'))[-1].parent
    old={m:read(prepared/f'{m}.json') for m in ('A2-V','A2-ordinaryCE','A2-criticalCE')}
    def comparable(c):return {k:v for k,v in c.items() if k not in ('method','CE_policy','text_loss_weight')}
    assert len({digest(comparable(c)) for c in old.values()})==1
    expected=[('A2-V','A2-V','none',0.),('A2-ordinaryCE','A2-CE','ordinary',.05),('A2-criticalCE','A2-WCE','critical',.05)]
    plan=rows(prepared/'shared_batch_plan.jsonl');assert len(plan)==500
    for i,p in enumerate(plan,1):
        assert p['update']==i and len(p['root_group_indices'])==4 and sorted(p['text_position_order'])==list(range(256)) and p['CE_positions_for_text_variants']==256
    shutil.copy2(prepared/'shared_batch_plan.jsonl',ctx.out/'shared_batch_plan.jsonl')
    data=Data(ctx);base_sequence=[];text_sequence=[];all_rows={};natural_groups=[];control_groups=[]
    for p in plan:
        rs=data.group_rows(p['source'],p['root_group_indices'])
        base_sequence.append({k:p[k] for k in ('update','source','root_group_indices')})
        text_sequence.append(dict(update=p['update'],keys=[(rs[i]['split'],rs[i]['sentence_index']) for i in p['text_position_order']]))
        for r in rs:all_rows[(r['split'],r['sentence_index'])]=r
        container=natural_groups if p['source']=='natural_train' else control_groups
        for g in p['root_group_indices']:
            if g not in container:container.append(g)
    metrics=data.metrics
    protocol=dict(train_natural_group_indices=natural_groups[:4],train_controlled_group_indices=control_groups[:2],valid_natural_groups=read(metrics/'valid_groups.json'),valid_controlled_groups=[0,1],checkpoints=[0,100,250,500],max_updates=500,CE_sentences_per_update=256,decoder_microbatch=8,decoder_generation_max_tokens=128,controlled_data_expanded=False,controlled_update_probability=.25,evaluation_scope='valid only; no test decode or selection',natural_relation_metric='NA: no human blind labels',metric_note='Natural entity/negation rules are candidates. Controlled parser conservative; full multiword names; all month names excluded from controlled name predictions. Unseen subject/relation/object tuples but same six relation families.')
    write(ctx.out/'protocol.json',protocol)
    for key,(source,ids) in data.monitors(protocol).items():
        rs=data.group_rows(source,ids);jsonl(ctx.out/f'{key}_rows.jsonl',rs)
        for r in rs:all_rows[(r['split'],r['sentence_index'])]=r
    train_c=data.controls['train'];valid_c=data.controls['valid']
    train_entities={e for r in train_c for e in r['entities']};valid_entities={e for r in valid_c for e in r['entities']}
    train_codes={r['facts']['value'] for r in train_c if r['facts']['relation']=='identifier'};valid_codes={r['facts']['value'] for r in valid_c if r['facts']['relation']=='identifier'}
    tuples=lambda rr:{json.dumps(r['facts'],sort_keys=True) for r in rr}
    assert not train_entities&valid_entities and not train_codes&valid_codes and not tuples(train_c)&tuples(valid_c)
    write(ctx.out/'heldout_boundary_audit.json',dict(train_controlled=512,valid_controlled=128,entity_overlap=len(train_entities&valid_entities),identifier_overlap=len(train_codes&valid_codes),fact_tuple_overlap=len(tuples(train_c)&tuples(valid_c)),surface_template_ids_train=sorted({r['template_id'] for r in train_c}),surface_template_ids_valid=sorted({r['template_id'] for r in valid_c}),families_train=sorted({r['facts']['relation'] for r in train_c}),families_valid=sorted({r['facts']['relation'] for r in valid_c}),test_unchanged_protocol_sha256=sha(metrics/'frozen_protocol.json'),test_contents_loaded=False,important='No claim of new relation-type or multi-hop-composition generalization. Existing controlled valid is unseen in entity/code/fact tuple/surface template; original natural valid has been used for previous design.'))
    # Tokenize the exact future supervision before running any model. No truncation/fallback.
    import fairseq2
    from fairseq2.data.text.tokenizers import get_text_tokenizer_hub
    fairseq2.setup_fairseq2();b=Bridge.__new__(Bridge);b.device=torch.device('cpu');b.tokenizer=get_text_tokenizer_hub().load('text_sonar_basic_encoder');b.encoder=b.tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=b.device);b.pad=b.tokenizer.vocab_info.pad_idx;b.cache={};b.inspections={};b.truncated=0;b.alignment_diffs=0;b.token_limit=65536
    lengths=[]
    for i,r in enumerate(all_rows.values()):
        ins=b.inspect(r);lengths.append(len(ins['token_ids']))
        if i and i%10000==0:print('pretokenized positions',i,flush=True)
    jsonl(ctx.out/'token_cache.jsonl',b.inspections.values())
    torch.manual_seed(0);m=build('A2-V',dict(width=256,layers=4,steps=1,context=True));init_hash=tensor_sha(m);assert init_hash==read(prepared/'shared_initialization.json')['tensor_sha256']
    torch.save(dict(model=m.state_dict(),constructor=dict(width=256,layers=4,steps=1,context=True),tensor_sha256=init_hash),ctx.out/'shared_initial.pt')
    base_hash=digest(base_sequence);text_hash=digest(text_sequence);hashes={}
    for original,name,policy,weight in expected:
        cfg=dict(method=name,source_prepared_config=str(prepared/f'{original}.json'),model=dict(width=256,layers=4,steps=1,context=True),seed=0,max_updates=500,early_stopping=False,checkpoints=[0,100,250,500],optimizer='AdamW',learning_rate=.0002,weight_decay=.01,betas=[.9,.999],epsilon=1e-8,gradient_clip=1.,gamma=1.,CE_policy=policy,text_loss_weight=weight,batch_roots=4,vector_sentences=256,CE_microbatch=8,CE_sentences=0 if policy=='none' else 256,controlled_update_probability=.25,base_plan=str(ctx.out/'shared_batch_plan.jsonl'),text_rng_independent=True,base_batch_sequence_sha256=base_hash,planned_text_sequence_sha256=text_hash,actual_text_sequence_sha256=digest([]) if policy=='none' else text_hash,initial_tensor_sha256=init_hash,token_cache_sha256=sha(ctx.out/'token_cache.jsonl'),resource_guard_gpu_training_seconds=1800,no_silent_CE_subsampling=True,on_resource_guard='INCOMPLETE; do not compare unequal updates as matched')
        write(ctx.out/f'{name}.json',cfg);hashes[name]={k:cfg[k] for k in ('initial_tensor_sha256','base_batch_sequence_sha256','planned_text_sequence_sha256','actual_text_sequence_sha256')}
    write(ctx.out/'matched_hashes.json',hashes)
    sources=collections.Counter(p['source'] for p in plan)
    ndraw=sources['natural_train']*256;cdraw=sources['controlled_train']*256
    write(ctx.out/'mixture_audit.json',dict(strategy='unchanged original shared plan; do not expand controlled train or search ratios',updates=dict(sources),controlled_fraction=sources['controlled_train']/500,natural_sentence_draws=ndraw,controlled_sentence_draws=cdraw,controlled_available_positions=512,natural_eligible_positions=len(data.train.groups)*64,average_controlled_draws_per_available_position=cdraw/512,average_natural_draws_per_eligible_position=ndraw/(len(data.train.groups)*64),relative_sampling_intensity=(cdraw/512)/(ndraw/(len(data.train.groups)*64)),draws_include_replacement_and_possible_duplicate_roots_within_batch=True))
    write(ctx.out/'tokenization_audit.json',dict(unique_position_rows=len(all_rows),unique_cache_entries=len(b.inspections),max_tokens=max(lengths),min_tokens=min(lengths),length_quantiles=np.quantile(lengths,[.5,.9,.99,1]).tolist(),truncated=0,CE_sentences_reduced=False))
    # Exact consumed inputs/version manifests. Existing sources are snapshotted before first write.
    protected={str(p):sha(p) for p in [ctx.data/'ops/pca.npz',ctx.data/'mu.npy',ctx.data/'sigma.npy',ctx.data/'train_meta.npy',ctx.data/'valid_meta.npy',ctx.data/'train_sents.json',ctx.data/'valid_sents.json',metrics/'controlled_train.jsonl',metrics/'controlled_valid.jsonl',metrics/'controlled_train_emb.npy',metrics/'controlled_valid_emb.npy',prepared/'shared_batch_plan.jsonl']}
    write(ctx.out/'input_manifest.json',protected)
    return dict(configurations=3,updates=500,CE_sentences=256,CE_microbatch=8,base_hash=base_hash,text_hash=text_hash,initial_hash=init_hash,mixture_updates=dict(sources),maximum_tokens=max(lengths))
