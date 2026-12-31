"""Independent English syllable generator. No vocabulary from held-out splits."""
from common import RUN,DATA,PRIOR,CACHE,OLD,read,write,select_gpu
import numpy as np
import re,ast,itertools,random

def names():
    stems='Av Brin Cor Del El Far Gal Har Iv Jan Kel Lor Mar Nor Or Per Quin Ren Syl Tor Ul Val Wil Xav Yor Zel'.split()
    mid='a e i o an en in al el ar er is'.split()
    ends='na ly ra son lin elle wyn don ton ia ette an'.split()
    traditional='Edmund Rupert Imogen Maeve Cora Nancy Fiona Ivy Tobias Miriam Isaac Lawrence Rowena Jasper Hugh Adelaide Edith Giles Vivian Gideon Harriet Basil Helena Moira Felicity Sebastian'.split()
    return sorted({''.join(p) for p in itertools.product(stems,mid,ends)}|set(traditional))

def sample(rng,convs):
    idx=rng.sample(range(len(convs)),1200)
    # Condition on length only. Every selected conversation stays intact.
    total=sum(len(convs[i]) for i in idx)
    lengths=np.array(list(map(len,convs)))
    while total!=64000:
        j=rng.randrange(len(idx))
        old=idx[j]
        step=np.sign(64000-total)*min(48,abs(64000-total))
        choices=np.where(lengths==lengths[old]+step)[0].tolist()
        if choices:
            new=rng.choice(choices)
            if new not in idx:
                idx[j]=new
                total+=int(step)
    assert len(set(idx))==1200
    return idx

def build():
    tree=ast.parse(open(__file__).read())
    blocked=('te'+'st_', 'loco'+'mo','val'+'id_')
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str):
            assert all(x not in node.value.lower() for x in blocked),node.value
    rng=random.Random(20261228)
    with (DATA/'train_convs.jsonl').open() as f: convs=[__import__('json').loads(row) for row in f]
    assert len(convs)==8870
    old={s.partition(':')[0] for conv in convs for s in conv}
    pool=sorted(set(names())-old)
    assert len(pool)>=2000 and not old.intersection(pool)
    selected=sample(rng,convs)
    a=np.load(PRIOR/'train_dp.npz')
    off=a['offset']; dp=a['ids']
    start=np.cumsum([0]+list(map(len,convs)))
    texts=[]; leaves=[]; used=set()
    schedule=rng.sample(pool,len(pool))
    for i in selected:
        conv=convs[i]
        speakers=sorted({s.partition(':')[0] for s in conv})
        mapping={s.lower():schedule.pop() for s in speakers}
        used.update(mapping.values())
        pat=re.compile(r'\b(?:'+'|'.join(map(re.escape,speakers))+r')\b',re.I)
        nums={}
        def number(m):
            val=m[0]
            if val not in nums:
                lo,hi=(1950,2035) if len(val)==4 else (10,99)
                nums[val]=str(rng.randint(lo,hi))
            return nums[val]
        rows=dp[off[i]:off[i+1]]
        local=np.where(rows>=0,rows-start[i]+len(texts),-1)
        assert ((local==-1)|((local>=len(texts))&(local<len(texts)+len(conv)))).all()
        leaves.extend(local)
        for s in conv:
            out=pat.sub(lambda m:mapping[m[0].lower()],s)
            out=re.sub(r'\b(?:19\d\d|20\d\d|\d\d)\b',number,out)
            assert out.split(':')[0]==mapping[s.split(':')[0].lower()]
            texts.append(out)
    assert len(texts)==64000 and len(used)>=2000
    write('aug_sents.json',texts)
    np.save(RUN/'aug_dp.npy',np.asarray(leaves,dtype='int32'))
    stats=dict(seed=20261228,convs=len(selected),sentences=len(texts),leaves=len(leaves),pool=len(pool),used=len(used),train_overlap=len(old&used),source='MSC train',ast=True)
    write('augmentation.json',stats)
    print(stats,texts[:3])

def encode():
    import torch
    from transformers import AutoTokenizer
    from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
    s=read(PRIOR/'step0_sonar_check.json')
    assert s['aligned'] and s['scale']==1.
    path=CACHE/s['encoder']
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    tok.src_lang='eng_Latn'
    texts=read('aug_sents.json')
    idx=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    stats=np.load(PRIOR/'sonar_norm_stats.npz')
    dev=select_gpu('probe')
    model=M2M100Encoder.from_pretrained(path,local_files_only=True,use_safetensors=True).eval().requires_grad_(False).to(dev)
    e=torch.empty(len(texts),1024,device=dev)
    for i in range(0,len(idx),256):
        batch=idx[i:i+256]
        t=tok([texts[j] for j in batch],padding=True,return_tensors='pt').to(dev)
        m=t.attention_mask[...,None]
        e[batch]=(model(**t).last_hidden_state*m).sum(1)/m.sum(1)*s['scale']
    z=(e.cpu()-torch.from_numpy(stats['mu']))/float(stats['sigma'])
    u=torch.load(OLD/'pca.pt',weights_only=True,map_location='cpu')[0]
    w=torch.cat((z,torch.tensor(stats['pad'])[None])).double()@u
    assert torch.isfinite(w).all()
    np.save(RUN/'aug_w_train.npy',w.float().numpy())
    print('MSC augmented W',w.shape)

if __name__=='__main__':
    import sys
    if 'encode' in sys.argv: encode()
    else: build()
