import time,re,collections
import numpy as np
import torch
from .common import *
from .frozen_diagnosis.frozen_previous.bridge import Bridge
from .frozen_diagnosis.frozen_previous.evaluate import load_token_cache,losses
from .frozen_diagnosis.frozen_previous.metrics import extended
from .frozen_diagnosis.semantics import aggregate,DATE,norm_date
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.transforms import Transform
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.models import build
from .frozen_diagnosis.frozen_previous.frozen_diag.legacy.codecs import mask


def intrusions(rs,hs,oldpool,newpool):
    a=b=pair=den=0
    for r,h in zip(rs,hs):
        if 'facts' not in r:continue
        tokens={m.group().casefold() for m in re.finditer(r'\b[A-Za-z]+\b',h)};gold={x.casefold() for x in r['entities']};a+=int(bool((tokens&oldpool)-gold));b+=int(bool((tokens&newpool)-gold))
        if r['facts']['relation']=='date_revision':
            den+=1;ds=[norm_date(m.group()) for m in re.finditer(DATE,h,re.I)];pair+=int('06-12' in ds and '07-18' in ds and [norm_date(r['facts']['old_date']),norm_date(r['facts']['new_date'])]!=['06-12','07-18'])
    return dict(unexpected_original512_entity_sentences=a,unexpected_any4096_entity_sentences=b,wrong_training_June12_July18_pair_sentences=pair,date_reference_sentences=den)

def score(rs,hs,oldpool,newpool):
    leg,p=extended(rs,hs);out=dict(legacy=leg,intrusions=intrusions(rs,hs,oldpool,newpool),human_review_status='PENDING_HUMAN_REVIEW')
    if all('facts' in r for r in rs):sem,evidence=aggregate(rs,hs);out['semantic']=sem
    else:evidence=[dict(ref=r['ref'],hyp=h,semantic=dict(status='PENDING_REVIEW_NO_NATURAL_FACT_GOLD'),human_review_status='PENDING_HUMAN_REVIEW') for r,h in zip(rs,hs)]
    return out,evidence

@torch.no_grad()
def execute(ctx):
    fit=latest(ctx.run,'fit');result=read(fit/'result.json');prep=latest(ctx.run,'prepare');val=latest(ctx.run,'validate');assert read(val/'engineering_acceptance.json')['GPU_validated']
    frozen=read(prep/'metric_policy_frozen.json');assert frozen['semantics_sha256']==sha(Path(__file__).parent/'frozen_diagnosis/semantics.py')
    bridge=Bridge(ctx.device);load_token_cache(bridge,prep/'token_cache.jsonl');tf=Transform.load(ctx.data,ctx.device);obs=mask(device=ctx.device);inputs=val/'evaluation_inputs';manifest=read(inputs/'manifest.json');cfg=read(fit/'actual_config.json');base=Path(cfg['reference_baseline']);train=rows(Path(cfg['controlled_rows']));oldpool={e.casefold() for r in train[:512] for e in r['entities']};newpool={e.casefold() for r in train for e in r['entities']}
    versions=[p._version for p in bridge.model.parameters()];allmetrics=[];predictions=[];leaves=[];families=[];t=time.perf_counter();decoded=0
    datasets={}
    for name in cohorts(ctx):
        rs=rows(inputs/f'{name}_rows.jsonl');root=torch.tensor(np.load(inputs/f'{name}_root.npy'),device=ctx.device);gold=torch.tensor(np.load(inputs/f'{name}_gold.npy'),device=ctx.device);datasets[name]=(rs,root,gold)
    def run_one(modeltag,step,name,rs,raw,gold,reuse=None):
        nonlocal decoded
        hs=reuse if reuse is not None else bridge.generate(raw.reshape(-1,1024));decoded+=0 if reuse is not None else len(hs)
        s,ps=score(rs,hs,oldpool,newpool);s.update(losses(raw.reshape(-1,1024),rs,bridge),raw_cosine=float(torch.nn.functional.cosine_similarity(raw,gold,dim=-1).mean()))
        allmetrics.append(dict(model=modeltag,update=step,cohort=name,metrics=s))
        for i,(r,h,e) in enumerate(zip(rs,hs,ps)):predictions.append(dict(model=modeltag,update=step,cohort=name,row_id=r.get('row_id',f"{r['split']}:{r['sentence_index']}"),ref_row=r,hyp=h,evidence=e,human_review_status='PENDING_HUMAN_REVIEW'))
        for leaf in range(1,5):
            ix=[i for i,r in enumerate(rs) if r['leaf']==leaf];m,_=score([rs[i] for i in ix],[hs[i] for i in ix],oldpool,newpool);leaves.append(dict(model=modeltag,update=step,cohort=name,leaf=leaf,metrics=m))
        fs=sorted({r['facts']['relation'] for r in rs if 'facts' in r})
        for fam in fs:
            ix=[i for i,r in enumerate(rs) if r.get('facts',{}).get('relation')==fam];m,_=score([rs[i] for i in ix],[hs[i] for i in ix],oldpool,newpool);families.append(dict(model=modeltag,update=step,cohort=name,family=fam,metrics=m))
        print('eval',modeltag,step,name,'legacy_chrF',round(s['legacy']['chrF'],3),'facts',s.get('semantic',{}).get('supported_fact_correct'),'pending',s.get('semantic',{}).get('pending_review'),flush=True)
        with open(ctx.out/'metrics_incremental.jsonl','a') as f:f.write(json.dumps(dict(model=modeltag,update=step,cohort=name,metrics=s),ensure_ascii=False)+'\n')
        return hs
    # Shared references and step0 are regenerated on this same GPU/precision/settings.
    for name,(rs,root,gold) in datasets.items():
        run_one('SONAR_full',0,name,rs,gold,gold)
        hs=run_one('PCA_zero',0,name,rs,tf.from_u(root),gold)
        run_one('old512',0,name,rs,tf.from_u(root),gold,reuse=hs);run_one('new4096',0,name,rs,tf.from_u(root),gold,reuse=hs)
    common=[s for s in [100,250,500] if s in result['checkpoints']]
    for step in common:
        for tag,path in [('old512',base/f'step_{step:04}/checkpoint.pt'),('new4096',fit/f'checkpoint_{step:04}.pt')]:
            ck=torch.load(path,map_location=ctx.device,weights_only=False);model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False)
            for name,(rs,root,gold) in datasets.items():
                pred=model(root,obs);assert float((pred-root).masked_select(obs.expand_as(pred)).abs().max())==0;run_one(tag,step,name,rs,tf.from_u(pred),gold)
            del model,ck
    terminal=result['updates']
    if terminal not in [0,*common]:
        ck=torch.load(fit/f'checkpoint_{terminal:04}.pt',map_location=ctx.device,weights_only=False);model=build('A2-V',cfg['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False)
        for name,(rs,root,gold) in datasets.items():run_one('new4096_UNPAIRED_TERMINAL',terminal,name,rs,tf.from_u(model(root,obs)),gold)
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'metrics.jsonl',allmetrics);jsonl(ctx.out/'predictions.jsonl',predictions);jsonl(ctx.out/'per_leaf.jsonl',leaves);jsonl(ctx.out/'per_relation.jsonl',families)
    write(ctx.out/'evaluation_manifest.json',dict(device=ctx.device,dtype='float32',generation=read(prep/'evaluation_protocol.json')['generation'],paired_checkpoints=[0,*common],unpaired_terminal=terminal if terminal not in [0,*common] else None,generated_sentences=decoded,seconds=time.perf_counter()-t,old_checkpoints_redecoded=True,historical_CPU_outputs_not_reused=True,metric_policy=frozen,test_loaded=False,not_human_reviewed=True))
    return dict(common_checkpoints=[0,*common],generated_sentences=decoded,seconds=time.perf_counter()-t)
