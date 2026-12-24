import time
from pathlib import Path
import numpy as np
import torch
from .util import write,jsonl,rows,sha
from .metrics import extended
from .frozen_diag.legacy.losses import vector_loss
from .frozen_diag.spans import CATEGORIES


def load_token_cache(bridge,path):
    cached=rows(path)
    for r in cached:bridge.inspections[(r['ref'],tuple(s['text'] for s in r['char_spans'] if s['category']=='name' and s['source']=='synthetic_gold'))]=r
    # Gold names are ordered from reference annotations. Correct cache keys are installed by exact text+name tuple below.
    bridge._precomputed_by_text={r['ref']:r for r in cached}
    if max(len(r['token_ids']) for r in cached)>bridge.token_limit:raise ValueError('Precomputed text exceeds actual decoder length')


def losses(raw,rs,bridge,micro=8):
    weighted=0.;ordinary=0.;wden=0.;oden=0.;categories={c:dict(NLL_sum=0.,tokens=0) for c in CATEGORIES}
    for i in range(0,len(rs),micro):
        nll,w,m=bridge.token_loss(raw[i:i+micro],rs[i:i+micro]);weighted+=float((nll*w).sum());wden+=float(w.sum());active=w>0;ordinary+=float(nll[active].sum());oden+=int(active.sum())
        for c,mask in m.items():categories[c]['NLL_sum']+=float(nll[mask].sum());categories[c]['tokens']+=int(mask.sum())
    return dict(weighted_CE=weighted/wden,ordinary_CE=ordinary/oden,weighted_denominator=wden,effective_tokens=oden,category_token_NLL={c:dict(mean_NLL=v['NLL_sum']/v['tokens'] if v['tokens'] else None,tokens=v['tokens']) for c,v in categories.items()})

@torch.no_grad()
def evaluate_set(ctx,out,name,data,source,indices,model,bridge,override=None):
    rs,target,root,gold,blob=data.tensors(source,indices)
    if override=='full_SONAR':raw=gold;pred=data.tf.to_u(raw);prefix=None
    elif override=='PCA_zero':pred=root;raw=data.tf.from_u(root);prefix=0.
    else:
        model.eval();pred=model(root,data.obs);prefix=float((pred-root).masked_select(data.obs.expand_as(pred)).abs().max());assert prefix==0.;raw=data.tf.from_u(pred)
    start=time.perf_counter();hyps=bridge.generate(raw.reshape(-1,1024));text_seconds=time.perf_counter()-start
    result,preds=extended(rs,hyps);l=losses(raw.reshape(-1,1024),rs,bridge)
    vl,parts=vector_loss(pred,target,data.obs,data.tf)
    result.update(l,vector_loss=float(vl),vector_components={k:float(v) for k,v in parts.items()},raw_cosine=float(torch.nn.functional.cosine_similarity(raw,gold,dim=-1).mean()),raw_MSE=float((raw-gold).square().mean()),true_prefix_max_error=prefix,text_decode_seconds=text_seconds,root_payload_bytes_per_group=len(blob)//len(indices),sentence_id_sha256=sha_rows(rs),scope='train monitor' if name.startswith('train') else 'fixed valid')
    write(out/f'{name}_metrics.json',result);jsonl(out/f'{name}_predictions.jsonl',preds);np.save(out/f'{name}_restored_raw.npy',raw.cpu().numpy())
    jsonl(out/f'{name}_reference_rows.jsonl',rs)
    print('eval',name,'number F1',result['numbers']['f1'],'extra',result['numbers']['extra'],'identifier',result['identifier_exact'],'relations',result['controlled_relations'],flush=True)
    return result

def sha_rows(rs):
    import hashlib,json
    return hashlib.sha256(json.dumps([(r['split'],r['sentence_index']) for r in rs],separators=(',',':')).encode()).hexdigest()

@torch.no_grad()
def full_vector_valid(data,model):
    sums=dict(n=0,cosine=0.,MSE=0.)
    model.eval()
    for i in range(0,len(data.valid.groups),8):
        group=data.valid.groups[i:i+8];rs,target,root,gold,blob=data.tensors('natural_valid',group.tolist());raw=data.tf.from_u(model(root,data.obs));n=len(rs)
        sums['n']+=n;sums['cosine']+=float(torch.nn.functional.cosine_similarity(raw,gold,dim=-1).sum());sums['MSE']+=float((raw-gold).square().mean())*n
    return dict(n_sentences=sums['n'],n_groups=len(data.valid.groups),raw_cosine=sums['cosine']/sums['n'],raw_MSE=sums['MSE']/sums['n'],text_generated=False)

@torch.no_grad()
def benchmark(data,model,source,ids):
    rs,target,root,gold,blob=data.tensors(source,ids[:1]);model.eval()
    from .frozen_diag.legacy.codecs import unpack
    def restore():
        reloaded=torch.tensor(unpack(blob,1),device=data.ctx.device)
        return data.tf.from_u(model(reloaded,data.obs))
    for _ in range(3):restore()
    times=[]
    for _ in range(20):
        torch.cuda.synchronize();s=time.perf_counter();restore();torch.cuda.synchronize();times.append(time.perf_counter()-s)
    return dict(batch_groups=1,repeats=20,warmups=3,p50_ms=float(np.median(times))*1000,p95_ms=float(np.quantile(times,.95))*1000,parameter_count=sum(p.numel() for p in model.parameters()),shared_parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),root_bytes=32768,note='FP16 root bytes parsing, host-to-device transfer, A2 recovery and inverse PCA; SONAR generation excluded')
