import collections,hashlib
from .common import *
from .section4_data import Data,config

def execute(ctx):
    cfg=config(ctx,'CE8');data=Data(ctx,cfg);plan=rows(Path(cfg['base_plan']));previous={r['update']:r['roots_sha256'] for r in rows(Path(inventory(ctx)['new_fit'])/'input_root_digests.jsonl')};checks=[]
    for source in ['natural_train','controlled_train']:
        p=next(p for p in plan if p['source']==source);rs,t,r,g,b=data.tensors(source,p['root_group_indices']);assert len(rs)==256 and len(b)==4*32768
        actual=hashlib.sha256(b).hexdigest()
        checks.append(dict(source=source,update=p['update'],rows=256,root_bytes=4*32768,CPU_roots_sha256=actual,historical_GPU_roots_sha256=previous[p['update']],CPU_equals_GPU=actual==previous[p['update']],required_GPU_identity='Still enforced perupdate during actual matched-device training; CPU PCA arithmetic cannot certify GPU FP16 byte identity'))
    prep=latest(ctx.run,'section4_prepare');catalog=rows(prep/'negative_catalog.jsonl');protected_ids={r['facts']['value'] for p in inventory(ctx)['old_diagnostic_paths'] for r in rows(Path(p)) if r['facts']['relation']=='identifier'}
    assert not {x['negative']['facts']['value'] for x in catalog if x['category']=='identifier'}&protected_ids,'Negative ID overlaps historical valid/diagnostic'
    tokens={x['ref']:x for x in rows(latest(ctx.run,'section4_tokens')/'token_cache.jsonl')}
    count=collections.Counter(p['source'] for p in plan);assert count==dict(natural_train=377,controlled_train=123)
    for p in plan:assert len(p['text_position_order'][:8])==len(set(p['text_position_order'][:8]))==8
    for x in catalog:
        pos=data.controls['train'][x['positive_index']];neg=x['negative'];assert pos['ref']!=neg['ref'] and factkey(pos['facts'])!=factkey(neg['facts']) and neg['ref'] in tokens
        if x['category']=='identifier':assert sum(a!=b for a,b in zip(pos['facts']['value'],neg['facts']['value']))==1 and len(pos['facts']['value'])==len(neg['facts']['value'])
        if x['category']=='role':assert set(pos['entities'])==set(neg['entities'])
    result=dict(input_checks=checks,training_positions=len(data.controls['train']),unique_training_texts=len({r['ref'] for r in data.controls['train']}),historical_heldout_ID_negative_overlap=0,source_updates=dict(count),valid_negative_pairs=len(catalog),training_updates=0)
    write(ctx.out/'audit.json',result);return result
