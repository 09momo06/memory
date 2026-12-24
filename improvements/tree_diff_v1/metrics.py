"""Scoring starts only after blind expansion. No alignment input to the generator."""
import re
import numpy as np
import torch
from torch.nn.functional import normalize,cosine_similarity
from scipy.optimize import linear_sum_assignment
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer

NUM=re.compile(r'\b\d+(?:[:./-]\d+)*(?:st|nd|rd|th|am|pm)?\b',re.I)
NAME=re.compile(r"\b[A-Z][A-Za-z'’-]+\b")


def entities(s):
    return {m.group() for m in NAME.finditer(s) if
            s[:m.start()].rstrip()[-1:] not in ('','.','?','!',':') or s[m.end():].startswith(':')}


def split_count(y,pad):
    pred=cosine_similarity(y,pad,dim=-1)<.8
    # A block has at least one slot. Use its least pad-like slot if all look empty.
    empty=~pred.any(1)
    pred[empty,cosine_similarity(y[empty],pad,dim=-1).argmin(1)]=True
    return pred


def align(x,y,m):
    sim=torch.einsum('bisd,bjsd->bijs',normalize(x,dim=-1),normalize(y,dim=-1))
    scores=((sim*m[:,:,None]).sum(-1)/m.sum(-1)[:,:,None]).cpu().numpy()
    return np.stack([linear_sum_assignment(-a)[1] for a in scores])


def vector_metrics(data,ids,generated,dev,pool):
    x=data.vectors(ids).to(dev)
    mask=data.valid[ids].to(dev)
    y=generated.to(dev).float()
    assert torch.isfinite(y).all() and x.shape==y.shape
    # Query the full split before using gold masks or the Hungarian assignment.
    flat=y.flatten(0,1)
    top=torch.cat([(normalize(a.flatten(1),dim=1)@pool.T).topk(5).indices for a in flat.split(512)])
    counts=split_count(flat,data.pad.to(dev)).sum(1)
    p=align(x,y,mask)
    idx=(np.arange(len(ids))[:,None],p)
    yy=y[idx]
    hit=top.view(*ids.shape,5)[idx]==torch.as_tensor(ids,device=dev)[...,None]
    delta=counts.view(*ids.shape)[idx]-mask.sum(2)
    mu=data.mu.to(dev)
    def active(v):
        return float(v[mask].mean())
    a,b=x*data.sigma+mu,yy*data.sigma+mu
    return dict(centered_slot_cos=active(cosine_similarity(x,yy,dim=-1)),
                raw_sonar_cos=active(cosine_similarity(a,b,dim=-1)),
                norm_mse=active((x-yy).square().mean(-1)),
                all_slot_mse=float((x-yy).square().mean()),
                pool_top1_acc=float(hit[...,0].float().mean()),
                pool_top5_acc=float(hit.any(-1).float().mean()),
                slot_count_acc=float((delta==0).float().mean()),
                slot_count_mae=float(delta.abs().float().mean())),yy.flatten(0,1)


def sample(data,ids):
    # First two leaves of the first stream are present at every depth.
    rng=np.random.default_rng(123)
    n=ids.size
    assert n>=200
    return np.r_[0,1,rng.choice(np.arange(2,n),198,replace=False)]


def decode_blocks(codec,data,z):
    m=split_count(z,data.pad.to(z.device))
    raw=z[m]*data.sigma+data.mu.to(z.device)
    decoded=[]
    for part in raw.split(32):
        decoded.extend(codec(part))
    it=iter(decoded)
    return [' '.join(next(it) for _ in range(k)) for k in m.sum(1).tolist()]


def text_metrics(ref,hyp):
    assert len(ref)==len(hyp)==200
    scorer=RougeScorer(['rougeL'])
    scores=[scorer.score(a,b)['rougeL'].fmeasure for a,b in zip(ref,hyp)]
    result=dict(sonar_rougeL=float(np.mean(scores)),sonar_bleu4=BLEU().corpus_score(hyp,[ref]).score)
    for key,extract in [('number',lambda x:set(NUM.findall(x))),('entity',entities)]:
        hits=total=0
        for source,out in zip(ref,hyp):
            gold=extract(source)
            total+=len(gold)
            actual=set(NUM.findall(out)) if key=='number' else set(NAME.findall(out))
            hits+=len(gold&actual)
        result.update({key+'_recall':hits/total if total else None,key+'_total':total,key+'_hits':hits})
    return result
