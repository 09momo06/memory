import collections,time
import numpy as np
import torch
from .common import *
from .slots import rewrite_root
from .frozen.frozen_diagnosis.frozen_previous.evaluate import load_token_cache

@torch.no_grad()
def execute(ctx):
    decision=latest(ctx.run,'section6_slot_roundtrip')/'decision.json';assert read(decision)['compress_slot_training_allowed'],'Upstream fullSONAR slot check failed; no compressed-slot training'
    inv=inventory(ctx);base=read(Path(inv['new_fit'])/'actual_config.json');original=rows(Path(base['controlled_rows']));encoded=[];audit=[]
    for g in range(64):
        rr,chosen,dropped,info=rewrite_root(original[g*64:(g+1)*64]);assert info['qualified'];encoded.extend(rr);audit.append(dict(group=g,selected=len(chosen),dropped=len(dropped),**info))
    assert len(encoded)==4096 and all(r['source_reference']==s['ref'] and factkey(r['source_facts_from_actual_parser'])==factkey(s['facts']) for r,s in zip(encoded,original));jsonl(ctx.out/'encoded_train4096.jsonl',encoded);jsonl(ctx.out/'write_audit.jsonl',audit)
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);encoder.model.requires_grad_(False);unique=list(dict.fromkeys(r['ref'] for r in encoded));start=time.perf_counter();parts=[]
    for i in range(0,len(unique),128):parts.append(encoder.predict(unique[i:i+128],source_lang='eng_Latn',batch_size=16).float().cpu().numpy())
    values=np.concatenate(parts);table={s:values[i] for i,s in enumerate(unique)};emb=np.stack([table[r['ref']] for r in encoded]);assert emb.shape==(4096,1024) and np.isfinite(emb).all();np.save(ctx.out/'encoded_train_embeddings.npy',emb);del encoder
    # Ordinary CE token cache includes the unchanged natural texts and exact transformed targets.
    import fairseq2
    from fairseq2.data.text.tokenizers import get_text_tokenizer_hub
    fairseq2.setup_fairseq2();b=Bridge.__new__(Bridge);b.device=torch.device('cpu');b.tokenizer=get_text_tokenizer_hub().load('text_sonar_basic_encoder');b.encoder=b.tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=b.device);b.pad=b.tokenizer.vocab_info.pad_idx;b.cache={};b.inspections={};b.truncated=0;b.alignment_diffs=0;b.token_limit=65536
    cached={r['ref']:r for r in rows(latest(ORIGINAL,'prepare')/'token_cache.jsonl')}
    for r in encoded:
        if r['ref'] not in cached:cached[r['ref']]=b.inspect(r)
    assert max(len(r['token_ids']) for r in cached.values())<=512;jsonl(ctx.out/'token_cache.jsonl',cached.values())
    base.update(status='PREPARED_MATCHED_SLOT_MASK',training_started=False,method='SLOTS28',slot_writer_sha256=sha(Path(__file__).with_name('slots.py')),field_codec_sha256=sha(Path(__file__).with_name('sidecar.py')),widths=[96,96,224,480],semantic_bytes=28672,field_cap=4096,total_root_byte_cap=32768,controlled_rows=str(ctx.out/'encoded_train4096.jsonl'),controlled_rows_sha256=sha(ctx.out/'encoded_train4096.jsonl'),controlled_embeddings=str(ctx.out/'encoded_train_embeddings.npy'),controlled_embeddings_sha256=sha(ctx.out/'encoded_train_embeddings.npy'),encoded_unique_texts=len(unique),source_unique_facts=3977,source_rows=str(Path(inv['controlled4096_path'])),source_rows_sha256=inv['controlled4096_sha256'],token_cache=str(ctx.out/'token_cache.jsonl'),token_cache_sha256=sha(ctx.out/'token_cache.jsonl'),upstream_acceptance_path=str(decision),upstream_acceptance_sha256=sha(decision),max_updates=500,max_gpu_training_seconds=1800,CE_sentences=256,CE_microbatch=8,only_intervention='Protected field slots in semantic write representation; original values remain in billed role records. Natural roots unchanged. SameA2/init/order/loss/updates')
    write(ctx.out/'actual_config.json',base);write(ctx.out/'encoding_manifest.json',dict(positions=4096,encoded_unique_texts=len(unique),logical_original_unique_facts=3977,original_fact_list_unchanged=True,decoder_targets='encoded semantic skeletons, not original critical values',original_values_accessed_only_at_write=True,source_PCA_refit=False,statistics_refit=False,seconds=time.perf_counter()-start,training_updates=0))
    return dict(positions=4096,encoded_unique_texts=len(unique),source_facts=3977,training_updates=0)
