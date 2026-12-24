import copy,json
import numpy as np
import torch
from .util import write,jsonl,rows,latest,tensor_sha,norm,finite_grad
from .bridge import DiagnosticBridge
from .spans import CATEGORIES,typed_spans
from .legacy.models import build
from .dataset import load


def execute(ctx):
    audit=latest(ctx.run,'audit');selected,tf,gold,target,root,obs,blob=load(ctx)
    bridge=DiagnosticBridge(ctx.device)
    # Export what actually enters weighted CE for every sentence in the fixed training set.
    inspected=[dict(split=r['split'],sentence_index=r['sentence_index'],diagnostic_root=r['diagnostic_root'],**bridge.inspect(r)) for r in selected]
    jsonl(ctx.out/'fixed_training_token_weights.jsonl',inspected)
    examples=[]
    for category in CATEGORIES:
        candidates=[(i,r) for i,r in enumerate(selected) if any(s['category']==category for s in typed_spans(r))]
        control=[(i,r) for i,r in candidates if r['split']=='controlled_train']
        i,r=(control or candidates)[0];examples.append(dict(example_category=category,flat_index=i,**inspected[i]))
    jsonl(ctx.out/'actual_training_examples.jsonl',examples)
    corrected=[]
    for r in rows(audit/'alignment_21_classified.jsonl'):
        row=dict(ref=r['ref'],split='train',sentence_index=r['sentence_index']);ins=bridge.inspect(row)
        for j,cats in enumerate(ins['categories']):
            if 'negation' in cats:assert ins['actual_weights'][j]==5
        corrected.append(dict(classification=r['classification'],sentence_index=r['sentence_index'],**ins))
    jsonl(ctx.out/'alignment_21_actual_weights.jsonl',corrected)
    covered={c:sum(c in cats for r in inspected for cats in r['categories']) for c in CATEGORIES};assert all(covered.values())
    # Probe actual path: original full_critical_spans CE vs new inspected CE on ASCII synthetic training samples.
    probe_rows=selected[128:134];torch.manual_seed(0)
    c=dict(width=256,layers=4,steps=1,context=True);model=build('A2-T',c).to(ctx.device)
    initial_hash=tensor_sha(model);pred=model(root,obs);raw=tf.from_u(pred).reshape(-1,1024)[128:134]
    original=bridge.ce(raw,[r['ref'] for r in probe_rows],[r['spans'] for r in probe_rows],span_policy='full_critical_spans')
    actual=bridge.weighted_ce(raw,probe_rows)
    torch.testing.assert_close(actual,original,atol=2e-5,rtol=1e-5)
    decoder_versions=[p._version for p in bridge.model.parameters()]
    actual.backward();zero_norms={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.grad is not None}
    assert zero_norms['out.weight']>0 and finite_grad(model)
    assert all(p.grad is None for p in bridge.model.parameters())
    # Diagnostic nonzero output projection (no optimizer update) checks backbone gradient connectivity.
    model.zero_grad(set_to_none=True)
    with torch.no_grad():model.out.weight.normal_(0,.001)
    pred=model(root,obs);raw=tf.from_u(pred).reshape(-1,1024)[128:134]
    ce,nll,w,masks=bridge.weighted_ce(raw,probe_rows,return_details=True);params=list(model.parameters());denom=w.sum()
    stats={}
    masks['ordinary']=(w==1);masks['legacy_uncategorized_critical']=(w==5)&~torch.stack(list(masks.values())).any(0)
    for category,mask in masks.items():
        count=int(mask.sum());contribution=(nll*w*mask).sum()/denom
        grad=torch.autograd.grad(contribution,params,retain_graph=True,allow_unused=True)
        stats[category]=dict(tokens=count,mean_NLL=float(nll[mask].mean()) if count else None,weighted_contribution=float(contribution),restorer_gradient_norm=norm(grad),categories_overlap=True)
        if category in CATEGORIES:assert count>0 and np.isfinite(norm(grad)) and norm(grad)>0
    weighted_grad=torch.autograd.grad(ce,params,retain_graph=True,allow_unused=True)
    ordinary=bridge.weighted_ce(raw,probe_rows,policy='ordinary');ordinary_grad=torch.autograd.grad(ordinary,params,retain_graph=True,allow_unused=True)
    delta=norm([a-b for a,b in zip(weighted_grad,ordinary_grad) if a is not None and b is not None]);assert delta>0
    ce.backward();connected={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.grad is not None}
    assert connected['inp.weight']>0 and connected['core.layers.0.self_attn.in_proj_weight']>0 and finite_grad(model)
    assert decoder_versions==[p._version for p in bridge.model.parameters()] and all(p.grad is None for p in bridge.model.parameters())
    write(ctx.out/'loss_gradient_acceptance.json',dict(original_repaired_full_span_CE=float(original),actual_CE_same_ASCII_examples=float(actual),initial_tensor_sha256=initial_hash,zero_initialized_output_gradient_norms=zero_norms,nonzero_projection_probe_gradient_norms=connected,class_loss_and_gradient=stats,critical_vs_ordinary_gradient_difference_norm=delta,decoder_unchanged=True,decoder_gradients_none=True,optimizer_updates=0,note='First zero-initialized output gives zero backbone gradient by design. Nonzero projection probe is discarded and never initializes memorization training.'))
    write(ctx.out/'token_weight_summary.json',dict(sentences=len(inspected),tokens=sum(len(r['token_ids']) for r in inspected),category_token_counts=covered,changed_tokens_vs_previous_full_repair=sum(a!=b for r in inspected for a,b in zip(r['actual_weights'],r['legacy_repaired_weights'])),alignment_records=21,whole_critical_tokens_weight=5,prefix_controls_weight=0,EOS_weight=1,padding_weight=0,no_truncation=True))
    return dict(actual_loss_equals_existing_repair_on_ASCII=True,all_six_categories_have_finite_nonzero_gradients=True,decoder_unchanged=True,alignment_records_checked=21)
