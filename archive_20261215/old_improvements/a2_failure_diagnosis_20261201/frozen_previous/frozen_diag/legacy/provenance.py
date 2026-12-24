"""CPU reconstruction of training sample IDs and tokenizer span maps; no model inference."""
import json
from pathlib import Path
import numpy as np
import torch
from .data import Corpus
from .io import read,write,lines
from .metrics import key_spans

def export(ctx,validation,metrics,out):
    import fairseq2
    from fairseq2.data.text.tokenizers import get_text_tokenizer_hub
    from .sonar_bridge import Bridge
    fairseq2.setup_fairseq2()
    tokenizer=get_text_tokenizer_hub().load('text_sonar_basic_encoder')
    bridge=Bridge.__new__(Bridge);bridge.device=torch.device('cpu');bridge.tokenizer=tokenizer
    bridge.encoder=tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=bridge.device)
    bridge.pad=tokenizer.vocab_info.pad_idx;bridge.cache={};bridge.truncated=0;bridge.alignment_diffs=0
    corpus=Corpus(ctx.data,'train');controls=[json.loads(l) for l in open(metrics/'controlled_train.jsonl')]
    corpus_tokens={};plans=[]
    for method,result in validation.items():
        if not result.get('checkpoint'):continue
        parent=Path(result['checkpoint']).parent;c=read(parent.parent/'resolved_config.json')['config']
        log=[json.loads(l) for l in open(parent/'training.jsonl')]
        rng=np.random.RandomState(c['seed']);batches=[]
        for step,item in enumerate(log,1):
            use_control=rng.random_sample()<c['controlled_train_fraction'];source='controlled_train' if use_control else 'natural_train'
            assert item['source']==source, f'{method}: RNG/provenance divergence at {step}'
            n=len(controls)//64 if use_control else len(corpus.groups)
            ids=rng.randint(n,size=c['batch_groups'])
            rows=[r for j in ids for r in controls[j*64:(j+1)*64]] if use_control else corpus.rows(corpus.groups[ids])
            chosen=rng.choice(len(rows),size=min(c['microbatch'],len(rows)),replace=False) if method.endswith('-T') else []
            batches.append(dict(step=step,source=source,group_indices=ids.tolist(),text_positions=list(map(int,chosen)),sentence_indices=[rows[i]['sentence_index'] for i in chosen]))
            for i in chosen:
                row=rows[i];text=row['ref'];spans=row.get('spans',key_spans(text));seq,w=bridge.tokenize(text,row.get('spans'),span_policy=c.get('span_policy','explicit_gold_only'))
                key=(row['split'],row['sentence_index'])
                corpus_tokens[key]=dict(split=row['split'],sentence_index=row['sentence_index'],ref=text,char_spans=spans,span_source='synthetic gold plus explicit fact positions' if 'spans' in row else 'frozen heuristic full-name/number/unit/negation/modification rules',token_ids=seq.tolist(),tokens=[tokenizer._model.index_to_token(int(j)) for j in seq],token_weights=w.tolist(),max_tokens=128,span_policy=c.get('span_policy','explicit_gold_only'))
        lines(out/f'{method}_training_sample_plan.jsonl',batches)
        plans.append(dict(method=method,steps=len(batches),provenance_source='deterministic reconstruction of frozen sampler; control/natural source checked against every actual training log entry'))
    lines(out/'training_token_span_maps.jsonl',corpus_tokens.values())
    write(out/'training_provenance.json',dict(plans=plans,unique_texts=len(corpus_tokens),truncated_samples=bridge.truncated,alignment_differences=bridge.alignment_diffs))
    # Blind annotation package uses the fixed valid sentence IDs for all methods and strips method labels.
    refs=[json.loads(l) for l in open(metrics/'valid_reference.jsonl')]
    all_predictions={m:[json.loads(l) for l in open(Path(v['source'])/f'{m}_valid_predictions.jsonl')] for m,v in validation.items()}
    rng=np.random.default_rng(902);queue=[];key=[]
    for i,ref in enumerate(refs):
        methods=list(validation);rng.shuffle(methods)
        for j,m in enumerate(methods):
            r=all_predictions[m][i];assert ref['sentence_index']==r['sentence_index'] and ref['ref']==r['ref']
            blind_id=f'V{i:04d}_{j:02d}'
            queue.append(dict(blind_id=blind_id,split='valid',sentence_index=ref['sentence_index'],conversation_id=ref['conversation_id'],ref=ref['ref'],hyp=r['hyp'],relation_correct=None,critical_facts_correct=None,added_facts=None,semantic_error=None,status='PENDING_HUMAN_BLIND_ANNOTATION'))
            key.append(dict(blind_id=blind_id,method=m))
    lines(out/'natural_relation_blind_queue.jsonl',queue);lines(out/'natural_relation_blind_key.jsonl',key)
    return dict(tokenized_training_texts=len(corpus_tokens),blind_annotation_rows=len(queue))
