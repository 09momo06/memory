"""Exact capacity-four DP and independent mechanical baseline. Pad=-1 in index arrays."""
import re
from collections import Counter
import numpy as np
from common import RUN, COUNTS, read, write, load

WHITELIST = set('''hi|hello|hey|hey there|hello there|hi there|how are you|how are you doing|how are you today|hey how are you|hi how are you|hi how are you today|hey how are you today|hello how are you|hello how are you today|how is it going|hows it going|whats up|nice to meet you|nice meeting you|nice to meet you too|good morning|good afternoon|good evening|good night|goodbye|bye|see you|see you later|talk to you later|take care|you too|thanks|thank you|thanks a lot|thank you so much|thanks so much|youre welcome|you are welcome|no problem|good thanks|fine thanks|im fine thanks|doing great|im doing great|im doing well|good how are you|im good how are you|good and you|good thanks and you|fine and you|great and you|not bad|im good|thats nice|that is nice|oh nice|nice|cool|oh cool|thats cool|that is cool|very cool|wow|oh wow|awesome|thats awesome|that is awesome|thats great|that is great|sounds good|sounds great|thats good|good to hear|glad to hear that|yeah i agree|i agree|agreed|yes i agree|yeah|yes|yep|ok|okay|i see|haha|lol'''.split('|'))
TIME = re.compile(r'\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|today|tomorrow|yesterday|later|morning|afternoon|evening|night|noon|now|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',re.I)


def greeting(t):
    body=t.split(':',1)[-1].strip()
    words=re.findall(r"[\w’']+",body)
    if not 1<=len(words)<=5 or TIME.search(body) or any(w[0].isupper() for w in words[1:]):
        return False
    return ' '.join(re.sub(r"[’']",'',w.lower()) for w in words) in WHITELIST


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def partition(u):
    n=len(u)
    cost=float(np.quantile((u[1:]*u[:-1]).sum(1),.25)) if n>1 else 0.
    # Sum of cosines to the normalized sum equals the norm of the sum.
    c=np.zeros((n,4))
    for k in range(1,min(n,4)+1):
        total=sum(u[i:i+n-k+1] for i in range(k))
        c[k-1:,k-1]=np.linalg.norm(total,axis=1)-cost
    dp=[0.]
    prev=[0]
    for j in range(1,n+1):
        score,i=max((dp[j-k]+c[j-1,k-1],j-k) for k in range(1,min(j,4)+1))
        dp.append(score)
        prev.append(i)
    lengths=[]
    while n:
        lengths.append(n-prev[n])
        n=prev[n]
    return lengths[::-1],cost


def stats(split):
    x,s,bounds=load(split)
    if split=='train':
        mu=x.mean(0,dtype=np.float64)
        sigma=np.sqrt(sum(np.square(a-mu).sum() for a in np.array_split(x,64))/x.size)
        pad=(np.load(RUN/'empty.npy')-mu)/sigma
        np.savez(RUN/'sonar_norm_stats.npz',mu=mu.astype('f'),sigma=np.float32(sigma),pad=pad.astype('f'))
    mu=np.load(RUN/'sonar_norm_stats.npz')['mu']
    methods=['dp','fixed']
    groups={k:[] for k in methods}
    spans={k:[0] for k in methods}
    within={k:[] for k in methods}
    across={k:[] for k in methods}
    extra=[]
    costs=[]
    removed=0
    for a,b in zip(bounds,bounds[1:]):
        keep=[i for i in range(a,b) if not greeting(s[i])]
        if len(keep)<2:
            keep=list(range(a,b))
        removed+=b-a-len(keep)
        u=unit(x[keep]-mu)
        lengths,lam=partition(u)
        costs.append(lam)
        extra.extend(keep[j:j+4] for j in range(1,len(keep)-3,4))
        for k in methods:
            i=0
            for m in lengths if k=='dp' else [min(4,len(keep)-j) for j in range(0,len(keep),4)]:
                ids=keep[i:i+m]
                groups[k].append(ids+[-1]*(4-m))
                if i:
                    across[k].append(float(u[i-1]@u[i]))
                if m>1:
                    within[k].extend(float(u[j]@u[j+1]) for j in range(i,i+m-1))
                i+=m
            assert i==len(keep)
            spans[k].append(len(groups[k]))
    out=dict(removed=int(removed),removed_rate=float(removed/len(s)),lambda_mean=float(np.mean(costs)))
    for k in methods:
        ids=np.array(groups[k],dtype='i')
        pool=ids
        # Fixed-4 yields <4001 non-overlapping leaves. Add same-split offset windows
        # as retrieval distractors only. Never expand the evaluation trees with them.
        if len(ids)<=4000:
            pool=np.concatenate([ids,np.array(extra,dtype='i')])
        assert len(pool)>4000
        np.savez(RUN/f'{split}_{k}.npz',ids=pool,offset=spans[k])
        sizes=np.bincount((ids>=0).sum(1),minlength=5)[1:]
        out[k]=dict(n=len(ids),pool=len(pool),sizes=sizes.tolist(),fraction=(sizes/len(ids)).tolist(),
                    within=float(np.mean(within[k])) if within[k] else None,
                    across=float(np.mean(across[k])) if across[k] else None)
    return out


if __name__=='__main__':
    check=read('step0_sonar_check.json')
    assert check['aligned'] and check['rougeL']>0
    summary={}
    for split in COUNTS:
        summary[split]=stats(split)
        print(split,summary[split],flush=True)
    write('chunk_stats.json',summary)
