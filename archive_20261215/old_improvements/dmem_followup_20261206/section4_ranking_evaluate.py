import collections,time
import numpy as np
import torch
from .common import *

@torch.no_grad()
def execute(ctx):
    assert read(latest(ctx.run,'evaluate')/'device_and_rules.json')['GPU_uuid']==ctx.gpu_uuid
    inputs=[x for x in rows(latest(ctx.run,'encode')/'input_manifest.jsonl') if x['source']=='controlled'];byroot=collections.defaultdict(list)
    for p in rows(latest(ctx.run,'section4_rank_validation_prepare')/'pairs.jsonl'):byroot[p['root_id']].append(p)
    root=torch.tensor(np.concatenate([unpack((Path(x['folder'])/'root.fp16').read_bytes(),1) for x in inputs]),device=ctx.device);gold=torch.tensor(np.concatenate([np.load(Path(x['folder'])/'gold.npy') for x in inputs]),device=ctx.device)
    bridge=Bridge(ctx.device);versions=[p._version for p in bridge.model.parameters()];tf=Transform.load(ctx.data,ctx.device);obs=mask(device=ctx.device);inv=inventory(ctx)
    registry={'SONAR_full':None,'PCA_zero':None,'new4096_250':inv['checkpoints']['new4096_250']['path'],'new4096_500':inv['checkpoints']['new4096_500']['path']}
    ranking=latest(ctx.run,'section4_train_RANKING')
    for step in [250,500]:
        cp=ranking/f'checkpoint_{step:04}.pt'
        if cp.exists():registry[f'RANKING_{step}']=str(cp)
    records=[];start=time.perf_counter()
    for label,cp in registry.items():
        if label=='SONAR_full':raws=gold
        elif label=='PCA_zero':raws=tf.from_u(root)
        else:
            ck=torch.load(cp,map_location=ctx.device,weights_only=False);model=build('A2-V',ck['config']['model']).to(ctx.device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);out=[]
            for i in range(0,len(root),4):
                p=model(root[i:i+4],obs);assert float((p-root[i:i+4]).masked_select(obs.expand_as(p)).abs().max())==0;out.append(tf.from_u(p))
            raws=torch.cat(out);del ck,model
        for i,x in enumerate(inputs):
            pairs=byroot[x['root_id']]
            for startpos in range(0,len(pairs),8):
                ps=pairs[startpos:startpos+8];ids=[p['slot'] for p in ps];pos=[p['positive'] for p in ps];neg=[p['negative'] for p in ps]
                lp,wp,_=bridge.token_loss(raws[i,ids],pos);ln,wn,_=bridge.token_loss(raws[i,ids],neg);ap=wp>0;an=wn>0
                sp=-(lp*ap).sum(1)/ap.sum(1);sn=-(ln*an).sum(1)/an.sum(1)
                for j,p in enumerate(ps):records.append(dict(model=label,root_id=p['root_id'],condition=p['condition'],slot=p['slot'],category=p['category'],positive=p['positive']['ref'],negative=p['negative']['ref'],change=p['change'],positive_mean_logp=float(sp[j]),negative_mean_logp=float(sn[j]),margin=float(sp[j]-sn[j]),positive_ranked_higher=bool(sp[j]>sn[j]),positive_tokens=int(ap[j].sum()),negative_tokens=int(an[j].sum())))
            print('rank_eval',label,i+1,len(inputs),flush=True)
    assert versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    jsonl(ctx.out/'per_pair.jsonl',records);summary=[]
    for label in registry:
        for condition in GROUPS:
            for category in ['name','identifier','unit','negation','date','role']:
                rs=[r for r in records if r['model']==label and r['condition']==condition and r['category']==category]
                summary.append(dict(model=label,condition=condition,category=category,n=len(rs),correct=sum(r['positive_ranked_higher'] for r in rs),accuracy=sum(r['positive_ranked_higher'] for r in rs)/len(rs),mean_margin=float(np.mean([r['margin'] for r in rs]))))
    csvwrite(ctx.out/'summary.csv',summary);write(ctx.out/'completion.json',dict(models=registry,pairs_per_model=len(records)//len(registry),seconds=time.perf_counter()-start,device_UUID=ctx.gpu_uuid,note='Teacher-prefix ranking only; independent free generation in section4_evaluate is required',decoder_unchanged=True))
    return dict(pairs=len(records),models=list(registry))
