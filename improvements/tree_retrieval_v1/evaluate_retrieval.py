"""Development-only calibration and locked, single-pass evaluation."""
import sys,hashlib
from common import *
from protocol import Evaluator
from assets import *
from bge_cache import Encoder
from selective_decode import RetrieverDecoder,slots
from forest_builder import encode
from model_router import CrossSpaceMultiFacetRouter
from torch.nn import functional as F
from haar_basis import compress,linear_index
from sonar_codec import Decoder,AutoTokenizer,M2M100Encoder

def write_rows(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for row in rows: print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=f)
    tmp.replace(path)

@torch.no_grad()
def query_vectors(data,device):
    texts=[q['question'] for q in data.questions]
    if data.dev:
        a=Encoder(device)(texts)
        np.save(RUN/'bge_dev_queries.npy',a)
        return F.normalize(torch.from_numpy(a).float().to(device)),None
    saved=np.load(RUN/'bge_dev_queries.npy')
    assert all(q['conv']<5 for q in data.questions[:len(saved)])
    path=RUN/'bge_locomo_queries.npy'
    if not path.exists():
        q=np.concatenate((saved,Encoder(device)(texts[len(saved):])))
        assert q.shape==(1986,1024)
        np.save(path,q)
    config=read(PRIOR/'step0_sonar_check.json')
    p=CACHE/config['encoder']
    tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
    tok.src_lang='eng_Latn'
    model=M2M100Encoder.from_pretrained(p,local_files_only=True,use_safetensors=True).eval().to(device)
    out=[]
    for i in range(0,len(texts),128):
        batch=tok(texts[i:i+128],padding=True,return_tensors='pt').to(device)
        mask=batch.attention_mask[...,None]
        vec=(model(**batch).last_hidden_state*mask).sum(1)/mask.sum(1)
        out.append(F.normalize(vec/config['scale']-data.mu.to(device)))
    return F.normalize(torch.from_numpy(np.load(path)).float().to(device)),torch.cat(out)

def router(kind,device):
    model=CrossSpaceMultiFacetRouter()
    ck=weights(RUN/'checkpoints'/f'best_{kind}.pt')
    assert ck['score']==read(kind+'.json')['best']
    model.load_state_dict(ck['ema'])
    return model.to(device).eval().requires_grad_(False)

class Experiment:
    def __init__(self,data,device):
        self.data=data
        self.device=device
        self.q,self.qs=query_vectors(data,device)
        self.base=frozen('best_haar_tree',device)
        self.flow=frozen('flow12',device)
        self.router=router('router',device)
        if not data.dev:
            self.det=frozen('det12',device)
            self.sonar=router('sonar',device)
        self.sig=scales()
        self.U=basis().to(device)
        self.mu=data.mu.to(device)
        self.w=data.z.to(device)@self.U
        check=read(PRIOR/'step0_sonar_check.json')
        assert check['aligned']
        self.decoder=Decoder(check['decoder'],device,check['scale'])
        self.decoder.model.half()

    def tree(self,key,linear=False):
        layout=self.data.eval_leaf_ids[key]
        d=key[1]
        if linear:
            root=compress(self.w[layout],d,linear_index().to(self.device)).bfloat16()
        else:
            root=encode(self.base,self.w,layout,d)
        assert root.element_size()==2 and root.numel()==len(layout)*4096
        if not self.data.dev:
            out=RUN/'roots'
            out.mkdir(exist_ok=True)
            file=out/('c%d_d%d_%s'%(key)+('_linear' if linear else '')+'.pt')
            # No parent maps or other node data. Session dictionary is shared metadata.
            torch.save((root.cpu().contiguous(),torch.from_numpy(self.data.headers[key].copy())),file)
            stored,header=weights(file)
            assert torch.equal(root.cpu(),stored) and header.element_size()==2
            root=stored.to(self.device)
        return RetrieverDecoder(root,d)

    def blind(self,vals,active):
        # Deduplicate only exactly identical predicted vectors within the generation batch.
        active=active.cpu().numpy()
        e=(vals[torch.from_numpy(active).to(self.device)]@self.U.T)*self.data.sigma+self.mu
        arr=e.float().cpu().numpy()
        keys={}
        indices=[keys.setdefault(row.tobytes(),i) for i,row in enumerate(arr)]
        unique=list(keys.values())
        predicted={}
        for j in range(0,len(unique),384):
            ids=unique[j:j+384]
            predicted.update(zip(ids,self.decoder(arr[ids])))
        out=np.full(active.shape,'',dtype=object)
        out[active]=[predicted[i] for i in indices]
        return [[' '.join(t for t in row if t) for row in q] for q in out]

    def tier_a(self,key,query_ids,state,B):
        coords=state['coords'].tolist()
        size=self.data.eval_leaf_ids[key].shape
        for i,qi in enumerate(query_ids):
            metrics,_=self.data.retrieval(key,qi,coords[i])
            yield dict(qi=qi,conv=key[0],d=key[1],topology=key[2],B=B,**metrics,
                       num_down_splits=state['splits'],full_splits=size[0]*(size[1]-1),available=len(coords[i]))

    def routed(self,tree,query_ids,lam,B=8,kind='cross'):
        model={'native':None,'sonar':getattr(self,'sonar',None)}.get(kind,self.router)
        q=(self.qs if kind in ('native','sonar') else self.q)[query_ids]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return tree.route(self.base,model,q,lam,B,linear=kind=='linear')

    def decode_group(self,key,tree,query_ids,states,method,k,eta,name):
        start=0
        rows=[]
        preds=[]; costs=[]; coords=[]; traces=[]; active=[]
        for st in states:
            torch.cuda.synchronize()
            t=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                x,nf=tree.refine(self.base,self.det if method=='det' else self.flow,st,method,k,eta,self.sig)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            preds.append(x)
            active.append(slots(self.base,x.flatten(0,1)).reshape(len(x),k,4))
            costs.extend((a,elapsed/len(x)) for a in nf)
            coords.extend(st['coords'].tolist())
            traces.extend(list(zip(*(level.tolist() for level in st['trace']))))
        vals=torch.cat(preds)
        mask=torch.cat(active)
        decoded=self.blind(vals,mask)
        # Join only after blind outputs are final.
        layout=self.data.eval_leaf_ids[key]
        truth=layout.reshape(-1,4)[np.asarray(coords)[:,:k]]
        ok=torch.from_numpy(truth>=0).to(self.device)
        cos=((F.cosine_similarity(vals,self.w[truth],dim=-1)*mask*ok).sum(-1)/ok.sum(-1).clamp_min(1)).tolist()
        for i,qi in enumerate(query_ids):
            metrics,hits=self.data.retrieval(key,qi,coords[i])
            fid=self.data.fidelity(key,qi,coords[i],decoded[i],hits,cos[i])
            row=dict(qi=qi,group=name,conv=key[0],d=key[1],topology=key[2],B=8,K=k,method=method,
                     coords=coords[i],trace=traces[i],num_down_splits=states[0]['splits'],
                     full_splits=len(layout)*(2**key[1]-1),num_flow_leaves=costs[i][0],
                     full_leaves=len(layout)*(2**key[1]),seconds=costs[i][1],
                     decoded=decoded[i],**metrics,**fid)
            if not self.data.dev:
                row['memory']=self.data.memory(key,coords[i][:k],decoded[i])
            rows.append(row)
        print(time.ctime(),key,name,len(rows),sum(a[0] for a in costs),round(sum(a[1] for a in costs),2))
        return rows

    def batches(self,tree,ids,lam,kind='cross'):
        return [self.routed(tree,ids[i:i+64],lam,kind=kind) for i in range(0,len(ids),64)]

    def calibrate(self):
        assert self.data.dev
        trees={c:self.tree((c,3,'semantic')) for c in self.data.convs}
        grid={}
        for lam in (0.,.5,.7,1.):
            values=[]
            for c,tree in trees.items():
                ids=self.data.qids[c]
                for i in range(0,len(ids),64):
                    batch=ids[i:i+64]
                    state=self.routed(tree,batch,lam)
                    values.extend(r['r5'] for r in self.tier_a((c,3,'semantic'),batch,state,8))
            assert len(values)==995
            grid[lam]=float(np.mean(values))
        lam=max(grid,key=grid.get)
        print('lambda',grid,lam)
        scores={e:[] for e in (0.,.15,.30,.50)}
        for c,tree in trees.items():
            ids=self.data.qids[c]
            states=self.batches(tree,ids,lam)
            for eta in scores:
                preds=self.decode_group((c,3,'semantic'),tree,ids,states,'steiner',5,eta,'dev')
                scores[eta].extend((cos,rouge) for p in preds for cos,rouge in zip(p['cos'],p['rouge']))
        result={e:dict(hits=len(x),cos=float(np.mean(x,0)[0]),rouge=float(np.mean(x,0)[1]),score=float(np.mean(x))) for e,x in scores.items()}
        eta=max(result,key=lambda e:result[e]['score'])
        assert not (RUN/'locked.json').exists()
        write('locked.json',dict(split='dev 0..4',queries=995,lambda_grid=grid,eta_grid=result,lam=lam,eta=eta,time=time.ctime()))
        print(read('locked.json'))

    def formal(self):
        assert not self.data.dev
        lock=read('locked.json')
        lam,eta=lock['lam'],lock['eta']
        folder=RUN/'evaluation'
        folder.mkdir(exist_ok=True)
        for key in self.data.eval_leaf_ids:
            c,d,topo=key
            ids=self.data.qids[c]
            prefix=folder/('c%d_d%d_%s'%key)
            curve=prefix.with_suffix('.curve')
            done=prefix.with_suffix('.jsonl')
            if done.exists() and curve.exists(): continue
            tree=self.tree(key)
            states=self.batches(tree,ids,lam)
            if not curve.exists():
                rows=[]
                for B in (2,4,8,12,16,'Full'):
                    for i in range(0,len(ids),64):
                        batch=ids[i:i+64]
                        state=states[i//64] if B==8 else self.routed(tree,batch,lam,B)
                        rows.extend(self.tier_a(key,batch,state,B))
                write_rows(curve,rows)
            rows=[]
            if topo=='semantic':
                linear=self.tree(key,True)
                rows.extend(self.decode_group(key,linear,ids,self.batches(linear,ids,lam,'linear'),'linear',5,0.,'linear'))
                for m in ('base','det','flow','steiner')+(('parent','oracle') if d>2 else ()):
                    rows.extend(self.decode_group(key,tree,ids,states,m,5,eta if m in ('parent','oracle','steiner') else 0.,m))
                if d==3:
                    for kind in ('native','sonar','centroid'):
                        st=self.batches(tree,ids,0. if kind=='centroid' else lam,kind)
                        rows.extend(self.decode_group(key,tree,ids,st,'steiner',5,eta,kind))
                    for k in (3,8):
                        rows.extend(self.decode_group(key,tree,ids,states,'steiner',k,eta,f'k{k}'))
            elif d>=3:
                rows.extend(self.decode_group(key,tree,ids,states,'steiner',5,eta,topo))
            write_rows(done,rows)
        # Flat retrieval is intentionally isolated and performed last.
        del self.router,self.sonar,self.base,self.flow,self.det
        torch.cuda.empty_cache()
        self.flat(folder)
        write('retrieval_done.json',dict(curves=len(list(folder.glob('*.curve'))),files=len(list(folder.glob('*.jsonl'))),lock=lock))

    def flat(self,folder):
        enc=Encoder(self.device)
        for c in self.data.convs:
            file=folder/f'c{c}_flat.jsonl'
            if file.exists(): continue
            a,b=self.data.offset[c:c+2]
            ids=self.data.ids[a:b]
            key=c,0,'flat'
            self.data.eval_leaf_ids[key]=ids[:,None,:]
            self.data.header(key,ids[:,None,:])
            texts=self.data.refs(c)
            vec=F.normalize(torch.from_numpy(enc(texts)).float().to(self.device))
            qi=self.data.qids[c]
            coord=(self.q[qi]@vec.T).topk(10).indices.tolist()
            # D=0 uses exact uncompressed sentence embeddings.
            active=torch.as_tensor(ids[:,None]>=0,device=self.device)
            decoded=[t[0] for t in self.blind(self.w[ids][:,None],active)]
            rows=[]
            for i,j in enumerate(qi):
                metrics,hits=self.data.retrieval(key,j,coord[i])
                for name,source in [('raw',texts),('sonar0',decoded)]:
                    parts=[source[h] for h in coord[i][:5]]
                    fid=self.data.fidelity(key,j,coord[i],parts,hits,[1.]*5)
                    rows.append(dict(qi=j,group=name,conv=c,d=0,topology='flat',B=0,K=5,method=name,
                                     coords=coord[i],trace=[],num_down_splits=0,full_splits=0,
                                     num_flow_leaves=0,full_leaves=len(ids),seconds=0.,decoded=parts,
                                     memory=self.data.memory(key,coord[i][:5],parts),**metrics,**fid))
            write_rows(file,rows)
            print(time.ctime(),c,'flat',len(rows))

if __name__=='__main__':
    assert sys.argv[1] in ('dev','eval')
    dev=sys.argv[1]=='dev'
    data=Evaluator(dev)
    data.build()
    with torch.no_grad():
        experiment=Experiment(data,select_gpu('dev' if dev else 'retrieval'))
        if dev: experiment.calibrate()
        else: experiment.formal()
