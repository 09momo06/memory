"""Exploratory valid-only minimal pairs and memory permutation; no new training or test selection."""
import copy,json,re
import numpy as np
import torch
from .io import read,write,lines
from .models import build
from .sonar_bridge import Bridge
from .transforms import Transform
from .codecs import CHAIN,BALANCED,pack,unpack,mask
from .evaluate import legacy_chain
from .metrics import score,key_spans

@torch.no_grad()
def execute(ctx):
    test=ctx.prereq('test-matrix');metrics=ctx.prereq('metrics')
    decision=read(test/'matrix_decision.json');base=[json.loads(l) for l in open(metrics/'controlled_valid.jsonl')]
    pairs=[]
    for j in range(6):
        a=copy.deepcopy(base[j]);b=copy.deepcopy(a);f=b['facts'];kind=f['relation'];text=b['ref']
        if kind in ('payment','debt'):
            value=f['value'];new=str(int(value)+1);b['ref']=text.replace(value,new,1);f['value']=new;contrast='numeric_value'
        elif kind=='negated_visit':b['ref']=text.replace('never ','',1);f['negated']=False;contrast='negation'
        elif kind=='identifier':
            value=f['value'];new=value[:-1]+('Z' if value[-1]!='Z' else 'Y');b['ref']=text.replace(value,new,1);f['value']=new;contrast='alphanumeric_identifier'
        elif kind=='rice_transfer':
            x,y=f['subject'],f['object'];b['ref']=text.replace(x,'__TEMP__').replace(y,x).replace('__TEMP__',y);f['subject'],f['object']=y,x;contrast='subject_object_swap'
        else:
            x,y=f['old_date'],f['new_date'];b['ref']=text.replace(x,'__TEMP__').replace(y,x).replace('__TEMP__',y);f['old_date'],f['new_date']=y,x;contrast='date_revision_direction'
        for variant,row in enumerate((a,b)):
            row.update(pair_id=j,variant=variant,contrast=contrast,target_position=j,sentence_index=len(pairs),hyp='')
            pairs.append(row)
    a=copy.deepcopy(base[0]);b=copy.deepcopy(a);b['ref']=b['ref'].replace('dollars','euros');a.pop('facts');b.pop('facts')
    for variant,row in enumerate((a,b)):
        row.update(pair_id=6,variant=variant,contrast='currency_unit',target_position=0,sentence_index=len(pairs),hyp='');pairs.append(row)
    for row in pairs:
        row['spans']=key_spans(row['ref']);row['span_source']='frozen diagnostic rules; semantic slots separately provided'
    lines(ctx.out/'minimal_pair_gold.jsonl',pairs)
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device))
    E=encoder.predict([r['ref'] for r in pairs],source_lang='eng_Latn',batch_size=16).float()
    del encoder;torch.cuda.empty_cache()
    root_inputs=torch.tensor(np.load(metrics/'controlled_valid_emb.npy')[:64],device=ctx.device)[None].repeat(len(pairs),1,1)
    target_pos=torch.tensor([r['target_position'] for r in pairs],device=ctx.device)
    root_inputs[torch.arange(len(pairs),device=ctx.device),target_pos]=E
    tf=Transform.load(ctx.data,ctx.device);u=tf.to_u(root_inputs);bridge=Bridge(ctx.device);summary={}
    from pca_model import load_model_pca
    for method,row in decision['validation'].items():
        if method=='H1':model=load_model_pca(str(ctx.root/'ckpt/pca/multi.pt'))
        elif method in ('H0','A0'):model=None
        else:
            ck=torch.load(row['checkpoint'],map_location=ctx.device,weights_only=False);model=build(method,ck['config']).to(ctx.device);model.load_state_dict(ck['model'],strict=True);model.eval()
        widths=BALANCED if method=='A0' else CHAIN;obs=mask(widths,ctx.device)
        if method.startswith('B2'):
            blob=model.encode(u).cpu().numpy().astype('<f2').tobytes()
        else:
            encoded=model.encode(u) if method.startswith('B1') else u
            blob=pack(encoded.reshape(-1,4,16,1024).cpu().numpy(),widths)
        path=ctx.out/f'{method}_diagnostic_roots.fp16';path.write_bytes(blob);reloaded=path.read_bytes();assert len(reloaded)==len(pairs)*32768
        if method.startswith('B2'):
            z=torch.tensor(np.frombuffer(reloaded,dtype='<f2').copy().reshape(-1,32,512),device=ctx.device).float();restored=model.decode(z)
        else:
            z=torch.tensor(unpack(reloaded,len(pairs),widths),device=ctx.device)
            if method in ('H0','A0'):restored=z
            elif method=='H1':restored=legacy_chain(z,model,ctx.device)
            elif method.startswith('B1'):restored=model.decode(z,obs)
            else:restored=model(z,obs)
        raw=tf.from_u(restored)[torch.arange(len(pairs),device=ctx.device),target_pos]
        hyps=bridge.generate(raw);rows=[dict(r,hyp=h,method_id=method) for r,h in zip(pairs,hyps)]
        lines(ctx.out/f'{method}_minimal_pair_predictions.jsonl',rows)
        sc,_=score(rows)
        texts=[r['ref'] for r in pairs];matched=bridge.ce(raw,texts)
        # Swap only the memory for each semantic contrast; reference and speaker stay fixed.
        permutation=torch.arange(len(pairs),device=ctx.device).reshape(-1,2).flip(1).reshape(-1)
        swapped=bridge.ce(raw[permutation],texts)
        changed=sum(hyps[i]!=hyps[i+1] for i in range(0,len(hyps),2))
        encoder_gradient=None
        if method.startswith('B'):
            before=[p._version for p in model.parameters()]
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                prediction=model(u[:1],obs)
                text_only=bridge.ce(tf.from_u(prediction[0,:2]),[r['ref'] for r in base[:2]],[r['spans'] for r in base[:2]],span_policy='full_critical_spans')
                text_only.backward()
                encoder_parameter=model.encoder.weight if method.startswith('B1') else model.inp.weight
                encoder_gradient=float(encoder_parameter.grad.norm())
                assert np.isfinite(encoder_gradient) and encoder_gradient>0
                assert all(p.grad is None for p in bridge.model.parameters())
            assert before==[p._version for p in model.parameters()]
        summary[method]=dict(text_only_encoder_gradient_norm=encoder_gradient,parameter_updates=0,n_pairs=len(pairs)//2,output_changed_pairs=changed,weighted_teacher_forced_CE=float(matched),memory_exchanged_CE=float(swapped),memory_exchange_delta=float(swapped-matched),numbers_strict=sc['numbers_strict'],relations=sc['relations'],note='exploratory valid-only diagnostics after selection; same root inputs except target fact. CE uses corrected critical-span evaluation weights. Input-memory permutation is equivalent to restored-vector permutation for these deterministic per-group models.')
        del model;torch.cuda.empty_cache()
    write(ctx.out/'diagnostic_summary.json',summary)
    return dict(methods=list(summary),pairs=len(pairs)//2,training_updates=0,selection_changed=False)
