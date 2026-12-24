import collections,shutil,platform
import numpy as np
import torch
from .common import *
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.data import Corpus
from .frozen_diagnosis.frozen_previous.bridge import Bridge
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.models import build


def execute(ctx):
    cfg=read(PREPARED/'next_round_only_priority_config.json');baseline=Path(cfg['reference_baseline']);oldcfg=read(baseline/'config.json');oldprep=latest(previous(ctx),'prepare');oldplan=rows(oldprep/'shared_batch_plan.jsonl');plan=rows(Path(cfg['base_plan']));control=rows(Path(cfg['controlled_rows']))
    assert len(plan)==500 and sha(Path(cfg['base_plan']))==cfg['base_plan_sha256'] and len(control)==4096 and len({r['ref'] for r in control})==3977 and sha(Path(cfg['controlled_rows']))==cfg['controlled_rows_sha256']
    unchanged=['model','seed','max_updates','optimizer','learning_rate','weight_decay','betas','epsilon','gradient_clip','gamma','CE_policy','text_loss_weight','batch_roots','vector_sentences','CE_microbatch','CE_sentences','initial_tensor_sha256']
    assert all(cfg[k]==oldcfg[k] for k in unchanged) and cfg['CE_policy']=='ordinary' and cfg['CE_sentences']==256
    assert all(p['update']==q['update'] and p['source']==q['source'] and p['text_position_order']==q['text_position_order'] and (p['source']!='natural_train' or p['root_group_indices']==q['root_group_indices']) for p,q in zip(oldplan,plan))
    assert collections.Counter(p['source'] for p in plan)=={'natural_train':377,'controlled_train':123}
    shutil.copy2(cfg['controlled_rows'],ctx.out/'controlled_train_4096.jsonl');shutil.copy2(cfg['base_plan'],ctx.out/'shared_batch_plan.jsonl');shutil.copy2(cfg['initialization_path'],ctx.out/'shared_initial.pt')
    shutil.copy2(PREPARED/'controlled_input_changes.jsonl',ctx.out/'controlled_input_changes.jsonl');shutil.copy2(PREPARED/'candidate_distribution_and_intersections.json',ctx.out/'candidate_distribution_and_intersections.json')
    train=Corpus(ctx.data,'train');all_rows={};base_seq=[];text_seq=[];natural_seq=[]
    for p in plan:
        rs=train.rows(train.groups[p['root_group_indices']]) if p['source']=='natural_train' else [dict(r) for g in p['root_group_indices'] for r in control[g*64:g*64+64]]
        assert len(rs)==256
        base_seq.append({k:p[k] for k in ['update','source','root_group_indices']});text_seq.append(dict(update=p['update'],keys=[(rs[i]['split'],rs[i]['sentence_index']) for i in p['text_position_order']]))
        if p['source']=='natural_train':natural_seq.append((p['update'],p['root_group_indices']))
        for r in rs:all_rows[(r['split'],r['sentence_index'])]=r
    assert digest(base_seq)==cfg['base_batch_sequence_sha256'] and digest(text_seq)==cfg['planned_text_sequence_sha256']
    oldprotocol=read(oldprep/'protocol.json');added=[]
    for p in plan:
        if p['source']=='controlled_train':
            for g in p['root_group_indices']:
                if g>=8 and g not in added:added.append(g)
    protocol=dict(cohorts={
      'train_natural':dict(source='natural_train',groups=oldprotocol['train_natural_group_indices'],scope='shared training monitor'),
      'train_original':dict(source='controlled_train',groups=oldprotocol['train_controlled_group_indices'],scope='first512 seen by both'),
      'train_added':dict(source='controlled_train',groups=added[:2],scope='added data train for new, unseen for old'),
      'valid_natural':dict(source='natural_valid',groups=oldprotocol['valid_natural_groups'],scope='original natural valid fixed256'),
      'valid_controlled':dict(source='controlled_valid',groups=[0,1],scope='original controlled valid128'),
      **{'diag_'+g:dict(source='diagnostic',groups=[i],scope='frozen descriptive diagnostic one root, not independent replication') for i,g in enumerate(GROUPS)}},checkpoints=[0,100,250,500],generation=dict(target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5,dtype='torch.float32'),all_old_and_new_outputs_regenerated_on_same_device=True,natural_relations='PENDING: no factual gold',no_test=True)
    write(ctx.out/'evaluation_protocol.json',protocol)
    rule=ctx.root/'improvements/a2_instance_diversity_20261201/frozen_diagnosis/semantics.py';expected=read(diagnosis(ctx)/'metric_policy_frozen.json')['sha256'];assert sha(rule)==expected
    write(ctx.out/'metric_policy_frozen.json',dict(semantics_sha256=sha(rule),source='unchanged closed-grammar-v2 from previous diagnostic',natural_legacy_rule_sha256=sha(ctx.root/'improvements/a2_instance_diversity_20261201/frozen_diagnosis/frozen_previous/metrics.py'),training_updates_so_far=0,semantic_statuses=['supported_correct','supported_wrong','pending_review'],not_human_reviewed=True,intrusions='Literal casefold training entities absent from row gold; both original512 pool and new4096 pool. June12/July18 pair only when differing from reference. Parse failures pending, not semantic failures.'))
    # Reuse unchanged natural tokenization and append every added controlled text. No silent truncation.
    import fairseq2
    from fairseq2.data.text.tokenizers import get_text_tokenizer_hub
    fairseq2.setup_fairseq2();b=Bridge.__new__(Bridge);b.device=torch.device('cpu');b.tokenizer=get_text_tokenizer_hub().load('text_sonar_basic_encoder');b.encoder=b.tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=b.device);b.pad=b.tokenizer.vocab_info.pad_idx;b.cache={};b.inspections={};b.truncated=0;b.alignment_diffs=0;b.token_limit=65536
    cached={r['ref']:r for r in rows(oldprep/'token_cache.jsonl')}
    for r in control:
        if r['ref'] not in cached:cached[r['ref']]=b.inspect(r)
    for r in rows(latest(diagnosis(ctx),'prepare')/'diagnostic_rows.jsonl'):
        if r['ref'] not in cached:cached[r['ref']]=b.inspect(r)
    assert all(r['ref'] in cached for r in all_rows.values());maxlen=max(len(r['token_ids']) for r in cached.values());assert maxlen<=512
    jsonl(ctx.out/'token_cache.jsonl',cached.values());write(ctx.out/'tokenization_audit.json',dict(cache_entries=len(cached),max_tokens=maxlen,truncated=0,all256_CE=True))
    initial=torch.load(ctx.out/'shared_initial.pt',map_location='cpu',weights_only=False);model=build('A2-V',cfg['model']);model.load_state_dict(initial['model']);assert tensor_sha(model)==cfg['initial_tensor_sha256']
    cfg.update(controlled_rows=str(ctx.out/'controlled_train_4096.jsonl'),base_plan=str(ctx.out/'shared_batch_plan.jsonl'),initialization_path=str(ctx.out/'shared_initial.pt'),token_cache_sha256=sha(ctx.out/'token_cache.jsonl'),controlled_positions=4096,controlled_unique_texts=3977,status='AWAIT_ENCODING',training_started=False,resource_guard_gpu_training_seconds=1800)
    write(ctx.out/'prepared_config.json',cfg)
    protected=[PREPARED/'next_round_only_priority_config.json',Path(read(PREPARED/'next_round_only_priority_config.json')['controlled_rows']),Path(read(PREPARED/'next_round_only_priority_config.json')['base_plan']),ctx.data/'mu.npy',ctx.data/'sigma.npy',ctx.data/'ops/pca.npz',oldprep/'shared_initial.pt',oldprep/'shared_batch_plan.jsonl',latest(diagnosis(ctx),'prepare')/'diagnostic_rows.jsonl',latest(diagnosis(ctx),'encode')/'SONAR_raw.npy']
    protected += [baseline/f'step_{i:04}/checkpoint.pt' for i in [100,250,500]]
    protected += list((ctx.root/'improvements/a2_generalization_20261130').rglob('*.py'))+list((ctx.root/'improvements/a2_failure_diagnosis_20261201').rglob('*.py'))
    write(ctx.out/'protected_inputs.json',{str(p):sha(p) for p in protected})
    write(ctx.out/'engineering_preparation.json',dict(dataset_positions=4096,unique_literals=3977,initial_tensor_sha256=tensor_sha(model),same_hyperparameters=unchanged,source_schedule=dict(collections.Counter(p['source'] for p in plan)),natural_root_sequence_sha256=digest(natural_seq),natural_root_sequence_identical=True,controlled_changes=123,base_hash=digest(base_seq),text_sequence_hash=digest(text_seq),PCA_refit=False,new_training_updates=0))
    return dict(positions=4096,unique_texts=3977,source_schedule_preserved=True,natural_roots_identical=True,ordinary_CE_all256=True,training_updates=0)
