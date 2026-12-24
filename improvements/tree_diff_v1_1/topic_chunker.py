"""Exact capacity-four DP and independent mechanical baseline. Pad=-1 in index arrays."""
import re
from collections import Counter
import numpy as np
from common import RUN, COUNTS, read, write, load

WHITELIST = set('''hi|hello|hey|hey there|hello there|hi there|how are you|how are you doing|how are you today|hey how are you|hi how are you|hi how are you today|hey how are you today|hello how are you|hello how are you today|how is it going|hows it going|whats up|nice to meet you|nice meeting you|nice to meet you too|good morning|good afternoon|good evening|good night|goodbye|bye|see you|see you later|talk to you later|take care|you too|thanks|thank you|thanks a lot|thank you so much|thanks so much|youre welcome|you are welcome|no problem|good thanks|fine thanks|im fine thanks|doing great|im doing great|im doing well|good how are you|im good how are you|good and you|good thanks and you|fine and you|great and you|not bad|im good|thats nice|that is nice|oh nice|nice|cool|oh cool|thats cool|that is cool|very cool|wow|oh wow|awesome|thats awesome|that is awesome|thats great|that is great|sounds good|sounds great|thats good|good to hear|glad to hear that|yeah i agree|i agree|agreed|yes i agree|yeah|yes|yep|ok|okay|i see|haha|lol'''.split('|'))
WHITELIST.update("""dear|good to see you|good to see you too|great to see you|great to see you too|nice to see you|nice to see you too|great to meet you|great to meet you too|long time no see|how have you been|howve you been|whats new|whats new with you|whats up with you|what have you been up to|whatve you been up to|anything new|anything new happening|anything fun going on|how are things|how are things going|how is everything|how are you doing today|how are you tonight|how are you doing tonight|how do you do|and you|how about you|what about you|doing well|im well|i am good|im fine|fine|good|great|thanks for your support|thanks for the support|appreciate it|i appreciate it|i really appreciate it|thank you very much|talk to you soon|see you soon|no worries|thats great to hear|great to hear|happy to hear that|thats good to hear|that sounds great|that sounds awesome|that sounds good|thats amazing|amazing|so cool|so awesome|i get it|absolutely|right|totally|congrats|congratulations|way to go|sorry to hear that|im sorry to hear that|i am sorry to hear that|that would be great|that would be nice|that sounds like fun|sounds like fun|thats a good idea|thats a great idea|keep up the good work|keep up the great work|have a great day|have a good day""".split('|'))
WHITELIST.update(h+' '+q for h in ['hi','hello','hey','hi there','hey there','hello there']
                 for q in ['how are you','how are you today','how are you doing','how are you doing today','how are you tonight','whats up','how have you been'])
LOCK=re.compile(r'\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|yesterday|tomorrow|(?:last|this|next) (?:day|week|month|year)|ago|years|months|weeks|days|hours|minutes|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',re.I)
LEADS=set('hi|hey|hello|dear|thanks|thank you|bye|goodbye|good morning|good afternoon|good evening|cool|awesome|yeah'.split('|'))
BREAK=re.compile(r'[.!?,\-]+')
def greeting(text,names):
    body=text.partition(':')[2].strip()
    if len(body.split())>12 or LOCK.search(body): return False
    body=body.lower().replace("'","").replace("’","")
    words=re.findall(r'\w+',body)
    if not 1<=len(words)<=12: return False
    last=''
    for part in BREAK.split(body):
        clause=' '.join(re.findall(r'\w+',part))
        if not clause: continue
        start,_,end=clause.rpartition(' ')
        if end in names and (start in LEADS or (not start and last in LEADS)):
            clause=start
        elif clause not in WHITELIST: return False
        last=clause
    return True

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def features(x,s,bounds,mu):
    for a,b in zip(bounds,bounds[1:]):
        names={t.partition(':')[0].lower() for t in s[a:b]}
        if 'melanie' in names: names.add('mel')
        keep=np.array([i for i in range(a,b) if not greeting(s[i],names)],dtype='i')
        u=unit(x[keep]-mu)
        v=u*.5
        if len(u):
            v[1:]+=u[:-1]*.25
            v[:-1]+=u[1:]*.25
            v[0]+=u[0]*.25
            v[-1]+=u[-1]*.25
        v=unit(v)
        yield keep,(u[:-1]*u[1:]).sum(1),[(v[:-d]*v[d:]).sum(1) for d in (1,2,3)]

def partition(n,lags,q,global_tau):
    # Add all edges incident to the rightmost sentence, then reuse shorter interval scores.
    score=np.zeros((n,4))
    edge=np.zeros(n)
    for d,lag in enumerate(lags,1):
        if not len(lag): continue
        tau=np.quantile(lag,q)
        if len(lag)<12: tau=(tau+global_tau[d-1])/2
        edge[d:]+=lag-tau
        score[d:,d]=score[d-1:-1,d-1]+edge[d:]
    dp=[0.]
    prev=[0]
    for j,row in enumerate(score.tolist(),1):
        val,i=max((dp[j-k]+row[k-1],j-k) for k in range(1,min(4,j)+1))
        dp.append(val)
        prev.append(i)
    lengths=[]
    while n:
        lengths.append(n-prev[n])
        n=prev[n]
    return lengths[::-1]

def choose(rows,q):
    tau=[float(np.quantile(np.concatenate([z[d] for _,_,z in rows]),q)) for d in range(3)]
    sizes=[m for k,_,lag in rows for m in partition(len(k),lag,q,tau)]
    return float(np.mean(sizes)),tau,sizes.count(1)/len(sizes)

def stats(split,rows,q,tau,s):
    removed=len(s)-sum(len(k) for k,_,_ in rows)
    out=dict(removed=removed,removed_rate=removed/len(s),q=q,train_tau=tau)
    for method in ('dp','fixed'):
        groups,spans,within,across=[],[0],[],[]
        for keep,raw,lags in rows:
            m=len(keep)
            lengths=partition(m,lags,q,tau) if method=='dp' else [min(4,m-i) for i in range(0,m,4)]
            cut=np.zeros(len(raw),bool)
            cut[np.cumsum(lengths,dtype=int)[:-1]-1]=True
            within.append(raw[~cut])
            across.append(raw[cut])
            i=0
            for size in lengths:
                groups.append(keep[i:i+size].tolist()+[-1]*(4-size))
                i+=size
            assert i==m
            spans.append(len(groups))
        ids=np.array(groups,dtype='i')
        assert np.array_equal(ids[ids>=0],np.concatenate([k for k,_,_ in rows]))
        pool=ids
        if len(ids)<=4000:
            seen=set(map(tuple,groups))
            extra=[k[j:j+4] for k,_,_ in rows for j in range(1,len(k)-3,4) if tuple(k[j:j+4]) not in seen]
            pool=np.concatenate([ids,np.array(extra,dtype='i')])
        assert len(pool)>4000
        np.savez(RUN/f'{split}_{method}.npz',ids=pool,offset=spans)
        sizes=np.bincount((ids>=0).sum(1),minlength=5)[1:]
        w=float(np.concatenate(within).mean(dtype='d'))
        a=float(np.concatenate(across).mean(dtype='d'))
        mean=(len(s)-removed)/len(ids)
        out[method]=dict(n=len(ids),pool=len(pool),sizes=sizes.tolist(),fraction=(sizes/len(ids)).tolist(),
                         mean=mean,utilization=mean/4,singleton=float(sizes[0]/len(ids)),
                         within_raw_cos=w,across_raw_cos=a,contrast=w-a)
        if method=='dp':
            for length in (2,3,4):
                i=np.flatnonzero((ids>=0).sum(1)==length)[0]
                print(split,i,[s[j] for j in ids[i,:length]])
    return out

def gate(summary):
    assert set(summary)==set(COUNTS)
    for split,z in summary.items():
        d=z['dp']
        assert .012<=z['removed_rate']<=.09,(split,z['removed_rate'])
        assert 2.5<=d['mean']<=3.7 and .625<=d['utilization']<=.925 and d['singleton']<.25,(split,d)
        assert d['within_raw_cos']>d['across_raw_cos'] and d['contrast']>z['fixed']['contrast'],(split,z)

if __name__=='__main__':
    assert greeting('Caroline: Hey Mel! Good to see you!',{'mel'})
    assert not greeting('Andrew: Hey Audrey! So, I started a new job as a Financial Analyst last week...',{'audrey'})
    summary={}
    prior=RUN.parent/'20261223_201857'
    assert read(prior/'step0_sonar_check.json')['aligned']
    for split in COUNTS:
        x,s,bounds=load(split)
        if split=='train':
            mu=x.mean(0,dtype='d')
            sigma=np.sqrt(sum(np.square(a-mu).sum() for a in np.array_split(x,64))/x.size)
            pad=(np.load(prior/'empty.npy')-mu)/sigma
            np.savez(RUN/'sonar_norm_stats.npz',mu=mu.astype('f'),sigma=np.float32(sigma),pad=pad.astype('f'))
            mu=mu.astype('f')
        rows=list(features(x,s,bounds,mu))
        if split=='train':
            q=.30
            trials={q:choose(rows,q)}
            # User-approved extension to §2.2: train singleton failure also triggers search.
            if not 2.5<=trials[q][0]<=3.6 or trials[q][2]>=.25:
                trials.update({r:choose(rows,r) for r in (.20,.25,.35)})
                q=min(trials,key=lambda r:abs(trials[r][0]-3.1))
            print('train q trials',trials)
            tau=trials[q][1]
            write('selection.json',dict(trigger='train mean outside [2.5,3.6] OR train singleton >= .25 (user approved)',selected=q,
                  trials={str(r):dict(mean=v[0],tau=v[1],singleton=v[2]) for r,v in trials.items()}))
        summary[split]=stats(split,rows,q,tau,s)
        print(split,summary[split])
    write('chunk_stats.json',summary)
    gate(summary)
    print('CPU GATE PASS')
