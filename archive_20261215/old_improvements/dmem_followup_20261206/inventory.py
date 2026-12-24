import json,collections,platform
import torch,numpy as np
from .common import *

def execute(ctx):
    previous=latest(ORIGINAL,'fit');cfg=read(previous/'actual_config.json');result=read(previous/'result.json');assert result['updates']==500 and result['stop_reason']=='completed_500'
    old=Path(cfg['reference_baseline']);assert read(old/'result.json')['updates']==500
    checkpoints={};records={}
    for label,folder,pattern in [('old512',old,'step_{step:04}/checkpoint.pt'),('new4096',previous,'checkpoint_{step:04}.pt')]:
        for step in [250,500]:
            path=folder/pattern.format(step=step);ck=torch.load(path,map_location='cpu',weights_only=False);c=ck['config'];assert c['CE_policy']=='ordinary' and c['model']==dict(width=256,layers=4,steps=1,context=True)
            assert ck.get('update')==step and ck['initial_tensor_sha256']==cfg['initial_tensor_sha256'];assert c['text_loss_weight']==.05 and c['learning_rate']==.0002
            m=build('A2-V',c['model']);m.load_state_dict(ck['model'],strict=True);assert all(torch.isfinite(p).all() for p in m.parameters());assert all(int(s['step'])==step for s in ck['optimizer']['state'].values())
            checkpoints[f'{label}_{step}']=dict(path=str(path),sha256=sha(path),tensor_sha256=tensor_sha(m),update=step,constructor=c['model'],initial_tensor_sha256=ck['initial_tensor_sha256'],parameter_count=sum(p.numel() for p in m.parameters()))
            print('verified_checkpoint',label,step,flush=True)
    # Verify historical checkpoint hashes saved before the4096 training.
    expected=read(latest(ORIGINAL,'prepare')/'protected_inputs.json')
    for label in ['old512_250','old512_500']:
        item=checkpoints[label];assert expected[item['path']]==item['sha256']
    control=rows(Path(cfg['controlled_rows']));plan=rows(Path(cfg['base_plan']));seen_indices={g*64+i for p in plan if p['source']=='controlled_train' for g in p['root_group_indices'] for i in range(64)}
    oldplan=rows(Path(read(old/'config.json')['base_plan']));old_indices={g*64+i for p in oldplan if p['source']=='controlled_train' for g in p['root_group_indices'] for i in range(64)}
    old_seen=[control[i] for i in sorted(old_indices)];new_seen=[control[i] for i in sorted(seen_indices)]
    ent=lambda rr:{e for r in rr for e in r['entities']};people=lambda rr:{r['facts'][k] for r in rr for k in ['subject','object'] if r['facts'][k]};places=lambda rr:{r['facts']['place'] for r in rr if r['facts']['place']}
    shared_people=sorted(people(old_seen)&people(new_seen));shared_places=sorted(places(old_seen)&places(new_seen));assert len(shared_people)==52 and len(shared_places)==2
    meta=sorted((HISTORY/'metrics').glob('*/controlled_train.jsonl'))[-1].parent
    old_diag_paths=[latest(DIAGNOSTIC,'prepare')/'diagnostic_rows.jsonl',meta/'controlled_valid.jsonl']
    priorrows=[r for path in old_diag_paths for r in rows(path)];forbidden=control+priorrows
    negused={(r['facts']['subject'],r['facts']['place']) for r in forbidden if r['facts']['relation']=='negated_visit'};remaining=sorted({(a,b) for a in shared_people for b in shared_places}-negused);assert len(remaining)>=22
    pca=[ctx.data/'mu.npy',ctx.data/'sigma.npy',ctx.data/'ops/pca.npz'];assert all(sha(p)==expected[str(p)] for p in pca)
    inventory=dict(checkpoints=checkpoints,controlled4096_path=cfg['controlled_rows'],controlled4096_sha256=sha(Path(cfg['controlled_rows'])),controlled_embeddings=cfg['controlled_embeddings'],old512_seen_indices=sorted(old_indices),new4096_seen_indices=sorted(seen_indices),common_seen_people=shared_people,common_seen_places=shared_places,union_training_entities=sorted(ent(control)),common_entities=sorted(ent(old_seen)&ent(new_seen)),old_diagnostic_paths=list(map(str,old_diag_paths)),remaining_unique_seen_negation_pairs=remaining,natural_old_protocol=str(latest(ORIGINAL,'prepare')/'evaluation_protocol.json'),original_run=str(ORIGINAL),old_run=str(old),new_fit=str(previous),initialization_hash=cfg['initial_tensor_sha256'])
    write(ctx.out/'inventory.json',inventory)
    inputs=[Path(x['path']) for x in checkpoints.values()]+pca+[Path(cfg['controlled_rows']),Path(cfg['controlled_embeddings']),Path(cfg['base_plan']),ctx.root/'AGENT_DMEM_后续实验执行书_2026-12-06.md']+old_diag_paths
    inputs+=list((ctx.root/'improvements/a2_instance_diversity_20261201').rglob('*.py'))
    write(ctx.out/'protected_inputs.json',{str(p):sha(p) for p in inputs})
    write(ctx.out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,CUDA_build=torch.version.cuda,training_updates=0))
    return dict(checkpoints_verified=4,training_updates=0,common_seen_people=52,novel_seen_negation_pairs=len(remaining))
