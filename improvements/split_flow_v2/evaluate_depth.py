"""Same-window depth experiment and strictly MSC-only tuning."""
from assets import *
from benchmark import Benchmark
from metrics import *
from semantic_tree import path
import sys

def prefix(s):
    m=re.match(r"^\s*([A-Za-z][A-Za-z' -]*):",s)
    return m[1] if m else None

def speaker_counts(gold,out):
    total=hit=0
    for i,s in enumerate(gold):
        speaker=prefix(s)
        if speaker:
            total+=1
            hit+=int(i<len(out) and speaker==prefix(out[i]))
    return hit,total

def enrich(file):
    obj=read(file)
    s=obj['metrics']
    hit=total=0
    for gold,decoded in zip(obj['original_slots'],obj['decoded_slots']):
        a,b=speaker_counts(gold,decoded)
        hit+=a;total+=b
    s.update(speaker_hit=hit,speaker_total=total,speaker_em=hit/total if total else None)
    return s,obj['ids']

@torch.no_grad()
def noise_levels(model,scales,dev):
    # No noise EMA is trained for l>=4. Estimate those on all original MSC train windows.
    ids=np.load(PRIOR/'train_dp.npz')['ids']
    order=np.load(OLD/'trees/train_dp_D8_semantic.npz')['order']
    w=torch.from_numpy(np.load(OLD/'w_train.npy',mmap_mode='c')).to(dev)
    moments=torch.zeros(8,3,device=dev,dtype=torch.float64)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in np.array_split(order,74):
            x=w[ids[batch]]
            for l in range(8):
                a,b=x.reshape(-1,2,4,1024).unbind(1)
                x,z=model.compress_pair(a,b,l)
                moments[l,0]+=z.sum(dtype=torch.float64)
                moments[l,1]+=z.square().sum(dtype=torch.float64)
                moments[l,2]+=z.numel()
    m,q,n=moments.T
    std=(q/n-(m/n).square()).sqrt().tolist()
    assert np.all(np.isfinite(std))
    write('noise.json',dict(split='MSC train',trees=len(order),mean=(m/n).tolist(),empirical=std,scales=scales[:4]+std[4:]))

def objective(row):
    return .25*(row['pool_top1_acc']+row['centered_slot_cos'])+.5*row['sonar_rougeL']

class Depth:
    def __init__(self,dev):
        self.dev=dev
        self.net,scales=frozen(dev)
        if not (RUN/'noise.json').exists():noise_levels(self.net,scales,dev)
        self.scales=read('noise.json')['scales']
        self.b=Benchmark(dev)

    def roots(self,split,d,limit=None):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.b.roots(split,d,self.net.compress_tree,limit=limit)

    def reverse(self,r,d,tau,k):
        rng=torch.Generator(device=self.dev).manual_seed(42)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return torch.cat([self.net.restore_tree(z,d,tau,self.scales,k,rng) for z in r.split(512>>d)])

    def correction(self,y,root,d,eta,M):
        if not eta:return y
        return torch.cat([self.net.dps(a,b,d,eta,M) for a,b in zip(y.split(256>>d),root.split(256>>d))])

    def calibrate(self):
        name='grid.json'
        scores=read(name) if (RUN/name).exists() else []
        # The secondary diagnostics from section 2 are not candidates for section 5.
        for d in [3,4]:
            root=self.roots('valid',d,12)
            for tau in (0.,.10,.25):
                y=self.reverse(root,d,tau,4)
                grid=[(0.,0)]+[(e,m) for e in (.15,.30) for m in (3,5)]
                if not tau:grid.extend((e,m) for e in (.10,.25,.40) for m in (3,5))
                for eta,M in grid:
                    if any((x['depth'],x['tau'],x['eta'],x['M'])==(d,tau,eta,M) for x in scores): continue
                    z=self.correction(y,root,d,eta,M)
                    row=self.b.score('valid',d,'grid',z,self.net.predict_slots(z),limit=12,tau=tau,eta=eta,M=M)
                    scores.append(row)
                    write(name,scores)
        assert len(scores)==42
        candidates=[]
        for tau in (0.,.10,.25):
            for eta,M in [(0.,0)]+[(e,m) for e in (.15,.30) for m in (3,5)]:
                pair=[x for x in scores if (x['tau'],x['eta'],x['M'])==(tau,eta,M)]
                assert len(pair)==2 and all(p['split']=='valid' and p['trees']==12 for p in pair)
                candidates.append(dict(tau=tau,eta=eta,M=M,score=float(np.mean(list(map(objective,pair))))))
        best=max(candidates,key=lambda r:r['score'])
        write('calibration.json',dict(split='MSC valid',best=best,grid=candidates))
        print('MSC locked',best)

    def run(self):
        assert (RUN/'locked.json').exists()
        p=locked()
        rows=[]
        for d in range(8,0,-1):
            for split in ['test','valid']:
                ids=None
                for variant,prior in [('linear',OLD),('base',FLOW),('full',FLOW)]:
                    stats,selected=enrich(prior/f'samples/{split}_D{d}_{variant}.json')
                    if ids is not None: assert ids==selected
                    ids=selected
                    rows.append(stats)
                root=self.roots(split,d)
                for k in (4,1,2,8,12):
                    variant='inverse' if k==4 else f'k{k}'
                    target=RUN/f'samples/{split}_D{d}_{variant}.json'
                    y=None
                    if not target.exists():
                        y=self.reverse(root,d,p['tau'],k)
                        self.b.score(split,d,variant,y,self.net.predict_slots(y),tau=p['tau'],eta=0.,M=0,steps=k)
                    stats,selected=enrich(target)
                    assert ids==selected
                    rows.append(stats)
                    if k!=4:continue
                    dest=RUN/f'samples/{split}_D{d}_dps.json'
                    if not dest.exists():
                        if p['eta']==0:
                            obj=read(target)
                            obj['metrics'].update(id=dest.stem,variant='dps')
                            write(dest,obj)
                        else:
                            if y is None:y=self.reverse(root,d,p['tau'],k)
                            z=self.correction(y,root,d,p['eta'],p['M'])
                            self.b.score(split,d,'dps',z,self.net.predict_slots(z),tau=p['tau'],eta=p['eta'],M=p['M'],steps=k)
                    stats,selected=enrich(dest)
                    assert ids==selected
                    rows.append(stats)
        assert len(rows)==144
        write('depth.json',rows)

if __name__=='__main__':
    with torch.no_grad():
        app=Depth(select_gpu(sys.argv[1]))
        if sys.argv[1]=='calibration': app.calibrate()
        else: app.run()
