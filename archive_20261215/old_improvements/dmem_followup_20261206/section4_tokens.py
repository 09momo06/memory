import torch
from .common import *

def execute(ctx):
    import fairseq2
    from fairseq2.data.text.tokenizers import get_text_tokenizer_hub
    fairseq2.setup_fairseq2();b=Bridge.__new__(Bridge);b.device=torch.device('cpu')
    b.tokenizer=get_text_tokenizer_hub().load('text_sonar_basic_encoder');b.encoder=b.tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=b.device)
    b.pad=b.tokenizer.vocab_info.pad_idx;b.cache={};b.inspections={};b.truncated=0;b.alignment_diffs=0;b.token_limit=65536
    old=latest(ORIGINAL,'prepare')/'token_cache.jsonl';cached={r['ref']:r for r in rows(old)}
    prep=latest(ctx.run,'section4_prepare');added=rows(prep/'expression_train4096.jsonl')+[x['negative'] for x in rows(prep/'negative_catalog.jsonl')]
    before=len(cached)
    for r in added:
        if r['ref'] not in cached:cached[r['ref']]=b.inspect(r)
    assert max(len(r['token_ids']) for r in cached.values())<=512 and all(r['ref'] in cached for r in added)
    jsonl(ctx.out/'token_cache.jsonl',cached.values())
    result=dict(entries=len(cached),new_entries=len(cached)-before,all_training_positive_negative_texts_present=True,max_tokens=max(len(r['token_ids']) for r in cached.values()),truncated=0,original_cache=str(old),original_sha256=sha(old),training_updates=0)
    write(ctx.out/'audit.json',result);return result
