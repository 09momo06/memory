import collections
import numpy as np
import torch
from .frozen.frozen_diagnosis.frozen_previous.frozen_diag.overfit import accumulate_ce_gradient

def ce_gradient(raw,rs,bridge,order,count):
    order=np.asarray(order,dtype=np.int64);assert sorted(order.tolist())==list(range(256)) and len(rs)==256
    if count==256:return accumulate_ce_gradient(raw,rs,bridge,order,8,'ordinary')
    assert count==8
    ids=order[:8];ce,nll,w,masks=bridge.weighted_ce(raw[ids],[rs[i] for i in ids],'ordinary',True)
    g=torch.autograd.grad(ce,raw)[0]
    classes={k:dict(weighted_CE_contribution=float((nll.detach()*w*m).sum()/w.sum()),tokens=int(m.sum()),categories_overlap=True) for k,m in masks.items()}
    assert torch.count_nonzero(g[order[8:]])==0
    return float(ce.detach()),g,classes

def ranking_gradient(raw,rs,bridge,pairs,catalog,tau=1.):
    g=torch.zeros_like(raw);value=0.;stats=collections.defaultdict(lambda:dict(n=0,correct=0,margin_sum=0.,loss_sum=0.))
    assert len(pairs)==48 and tau>0
    for start in range(0,len(pairs),8):
        ps=pairs[start:start+8];ids=np.asarray([p['position'] for p in ps]);positive=[rs[i] for i in ids];negative=[]
        for p,pos in zip(ps,positive):
            entry=catalog[p['negative_id']];assert pos['sentence_index']==entry['positive_index'] and p['category']==entry['category'];negative.append(entry['negative'])
        lp,wp,_=bridge.token_loss(raw[ids],positive);ln,wn,_=bridge.token_loss(raw[ids],negative)
        ap=wp>0;an=wn>0;sp=-(lp*ap).sum(1)/ap.sum(1);sn=-(ln*an).sum(1)/an.sum(1)
        losses=torch.nn.functional.softplus((sn-sp)/tau);loss=losses.sum()/len(pairs)
        g.add_(torch.autograd.grad(loss,raw)[0]);value+=float(loss.detach())
        for i,p in enumerate(ps):
            s=stats[p['category']];s['n']+=1;s['correct']+=int(sp[i]>sn[i]);s['margin_sum']+=float((sp[i]-sn[i]).detach());s['loss_sum']+=float(losses[i].detach())
    return value,g,dict(stats)
