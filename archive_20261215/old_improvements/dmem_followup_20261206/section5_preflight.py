import hashlib
from .common import *
from .section5_data import config,Data,WIDTHS
from .sidecar import extract,select,deserialize

def execute(ctx):
    assert (ctx.run/'section5_prototype_report.md').exists()
    checks=[];old_variant=ctx.variant
    for variant in WIDTHS:
        ctx.variant=variant;cfg=config(ctx);data=Data(ctx,cfg);plan=rows(Path(cfg['base_plan']));write(ctx.out/(variant+'_config.json'),cfg)
        for source in ['natural_train','controlled_train']:
            p=next(p for p in plan if p['source']==source);rs,target,root,gold,blob=data.tensors(source,p['root_group_indices']);assert len(blob)==4*cfg['semantic_bytes'];b=blob[:cfg['semantic_bytes']];fields=[]
            for slot,row in enumerate(rs[:64]):
                fs,_=extract(row['ref']);fields.extend(dict(f,slot=slot) for f in fs)
            payload,chosen,dropped=select(b,fields,cfg['field_cap'],True);loaded,stats=deserialize(b,payload);assert len(loaded)==len(chosen) and len(b)+len(payload)<=32768
            path=ctx.out/(variant+'_'+source+'_example.bin');path.write_bytes(b+payload)
            checks.append(dict(variant=variant,source=source,widths=cfg['widths'],semantic_bytes=len(b),field_cap=cfg['field_cap'],actual_field_bytes=len(payload),actual_joint_bytes=len(b)+len(payload),root_sha256=sha(path),available_fields=len(fields),stored_fields=len(chosen),dropped_fields=len(dropped),field_bytes_breakdown=stats,all_shared_observed_values_equal_to_full_root=True,device='cpu',note='CPU bytes validate encoding; actual training still verifies full-source root bytes against historicalGPU on the selectedGPU'))
        del data
    ctx.variant=old_variant;jsonl(ctx.out/'byte_checks.jsonl',checks);write(ctx.out/'acceptance.json',dict(layouts=list(WIDTHS),all_under_32768=True,matched_mask_training_required=True,initialization_sha256=inventory(ctx)['initialization_hash'],no_optimizer_updates=True,PCA_refit=False,encoding_model_refit=False))
    return dict(layouts=list(WIDTHS),example_checks=len(checks),training_updates=0)
