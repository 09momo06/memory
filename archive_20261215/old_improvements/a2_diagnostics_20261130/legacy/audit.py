import json,os,platform,subprocess,time
from collections import Counter
import numpy as np
import torch
from .io import read,write,lines,sha
from .data import Corpus
from .transforms import Transform
from .codecs import pack,unpack,CHAIN,BALANCED,mask

def cpu_audit(ctx):
    out={}; tf=Transform.load(ctx.data)
    assert torch.allclose(tf.mu,tf.pca_mu,atol=2e-7,rtol=0),'Historical means differ: generic transform supports this but legacy does not'
    hashes={}
    for split in ('train','valid','test'):
        c=Corpus(ctx.data,split)
        assert c.x.shape[1:]==(16,1024) and len(c.groups)>0
        convs=[json.loads(s) for s in open(ctx.data/f'{split}_convs.jsonl')]
        assert [s for conv in convs for s in conv]==c.sents
        expected=np.array([(ci,bi) for ci,conv in enumerate(convs) for bi in range(len(conv)//16)])
        assert np.array_equal(c.meta,expected),'metadata/reference alignment'
        write(ctx.out/f'{split}_groups.json',c.groups.tolist())
        rows=c.rows(c.groups[:4])
        lines(ctx.out/f'{split}_reference_examples.jsonl',rows)
        normhash={__import__('hashlib').sha256(s.strip().casefold().encode()).hexdigest() for s in c.sents}
        out[split]=dict(blocks=len(c.x),sentences=len(c.sents),conversations=len(convs),groups=len(c.groups),unique_texts=len(normhash),duplicate_occurrences=len(c.sents)-len(normhash))
        out[split]['_hashes']=normhash
        lines(ctx.out/f'{split}_text_provenance.jsonl',(dict(split=split,conversation_id=int(c.meta[i//16,0]),block=i//16,position=i%16,sentence_index=i,text_sha256=__import__('hashlib').sha256(s.encode()).hexdigest()) for i,s in enumerate(c.sents)))
        for suffix in ('x.npy','emb.npy','meta.npy','sents.json','convs.jsonl'):
            path=ctx.data/f'{split}_{suffix}';hashes[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
    out['text_overlap']={f'{a}/{b}':len(out[a]['_hashes']&out[b]['_hashes']) for a,b in [('train','valid'),('train','test'),('valid','test')]}
    for split in ('train','valid','test'):del out[split]['_hashes']
    for path in [ctx.data/'mu.npy',ctx.data/'sigma.npy',ctx.data/'ops/pca.npz',ctx.root/'ckpt/pca/multi.pt',ctx.root/'ckpt/pca/single.pt']:
        hashes[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
    rng=np.random.default_rng(111);raw=torch.tensor(rng.normal(size=(2,4,16,1024)),dtype=torch.float32)
    u=tf.to_u(raw);z=tf.to_z(raw)
    err=float((tf.from_u(u)-raw).abs().max());zerr=float((tf.from_z(z)-raw).abs().max())
    assert err<2e-4 and zerr<2e-4
    from pca_mem import run_trees_none,to_u
    legacy=to_u((raw.numpy()-tf.mu.numpy())/tf.sigma.numpy(),dict(U=tf.U.numpy(),lam=tf.scale.numpy()**2,mu=tf.pca_mu.numpy()),tf.sigma.numpy())
    assert np.allclose(legacy,u.numpy(),atol=.02,rtol=.001)
    trees=run_trees_none(u.numpy());equivalence={}
    for name,widths in [('chain',CHAIN),('balanced',BALANCED)]:
        expected=u.reshape(2,64,1024)*mask(widths)
        actual=np.stack(trees[name],axis=1).reshape(2,64,1024)
        assert np.array_equal(actual,expected.numpy())
        blob=pack(u.numpy(),widths);reloaded=unpack(blob,2,widths)
        assert len(blob)//2==32768
        assert np.max(np.abs(reloaded-expected.numpy()))<4
        (ctx.out/f'{name}_example_roots.fp16').write_bytes(blob)
        equivalence[name]=dict(max_error=float(np.max(np.abs(actual-expected.numpy()))),raw_bytes_per_root=len(blob)//2,payload=32768,per_root_metadata=0,layout_shared=list(widths))
    out.update(coordinate_roundtrip_max=err,z_roundtrip_max=zerr,means_max_difference=float((tf.mu-tf.pca_mu).abs().max()),budgets=equivalence,uncompressed_fp16_bytes=131072,single_reference_bytes=65536,new_natural_holdout='NONE: existing train/valid exposed to historical training/PCA; controlled unseen test is separate')
    provenance_audit(ctx,out)
    write(ctx.out/'input_manifest.json',hashes)
    write(ctx.out/'audit_cpu.json',out)
    return out

def provenance_audit(ctx,out):
    from datasets import Dataset
    from prep_data import conv_to_sents,NAMES
    import random
    from collections import defaultdict
    sessions=defaultdict(list)
    files=sorted((ctx.root/'.cache/huggingface/datasets/nayohan___multi_session_chat').rglob('*.arrow'))
    if not files:
        out['msc_provenance']={'status':'UNRESOLVED','reason':'No cached source arrows'};return
    for f in files:
        ds=Dataset.from_file(str(f));sp=f.stem
        if not ds.column_names:continue
        did='dialoug_id' if 'dialoug_id' in ds.column_names else 'dialogue_id'
        if did not in ds.column_names:continue
        for row in ds:sessions[(sp,row[did])].append((row.get('session_id',0),row))
    # Match original split names, not cache filenames, before reproducing seed order.
    def source_split(s):
        for v in ('train','validation','test'):
            if s.endswith('-'+v) or s==v:return v
        return s
    sessions={ (source_split(k[0]),k[1]):v for k,v in sessions.items() }
    rng=random.Random(0); rebuilt=[];identity_changes=[]
    for key in sorted(sessions,key=str):
        a,b=rng.sample(NAMES,2);turns=[];firsts=[]
        for sid,row in sorted(sessions[key],key=lambda x:x[0]):
            utts=row['dialogue'];spks=row.get('speaker') or [None]*len(utts);first=spks[0] if spks else None;firsts.append(first)
            for i,(s,who) in enumerate(zip(utts,spks)):
                turns.append((a if ((who==first) if who is not None else i%2==0) else b,s))
        if len({str(x) for x in firsts if x is not None})>1:identity_changes.append(dict(source_split=key[0],dialogue_id=str(key[1]),session_first_speakers=firsts))
        rebuilt.append((key,conv_to_sents(turns)))
    random.Random(1).shuffle(rebuilt)
    actual={}; matched=[]
    for split,items in [('valid',rebuilt[:300]),('train',rebuilt[300:])]:
        kept=[(k,c[:len(c)//16*16]) for k,c in items if len(c)>=16]
        saved=[json.loads(s) for s in open(ctx.data/f'{split}_convs.jsonl')]
        ok=[c for _,c in kept]==saved
        actual[split]=dict(exact_reconstruction=ok,conversations=len(kept))
        if ok:
            matched.extend(dict(split=split,conversation_id=i,source_split=k[0],source_dialogue_id=str(k[1]),n_sentences=len(c)) for i,(k,c) in enumerate(kept))
    lines(ctx.out/'msc_provenance.jsonl',matched);lines(ctx.out/'speaker_identity_risks.jsonl',identity_changes)
    mapped={s:{(r['source_split'],r['source_dialogue_id']) for r in matched if r['split']==s} for s in ('train','valid')}
    cross_id={s:{r['source_dialogue_id'] for r in matched if r['split']==s} for s in ('train','valid')}
    out['msc_provenance']=dict(reconstruction=actual,original_split_dialogue_intersection=len(mapped['train']&mapped['valid']),dialogue_id_intersection_ignoring_original_split=len(cross_id['train']&cross_id['valid']),source_group_count=len(sessions),speaker_session_first_id_change_count=len(identity_changes),speaker_note='Historical preprocessing maps first speaker of each session to the same assigned name. Changing source IDs are potential swaps; IDs may themselves be session-local. No silent correction or refit.')

def gpu_regression(ctx):
    from common import Evaluator
    from pca_mem import load,to_u,to_y,run_trees,unpack_node
    from pca_model import load_model_pca,restore_pca
    c=Corpus(ctx.data,'test'); g=c.groups
    ev=Evaluator('test',str(ctx.data));p=load(str(ctx.data/'ops/pca.npz'));sg=np.load(ctx.data/'sigma.npy')
    model=load_model_pca(str(ctx.root/'ckpt/pca/multi.pt'))
    stats={};max_diff=0.
    for mode in ('none','cold'):
        saved={s:[[] for _ in range(4)] for s in ('single','balanced','chain')}
        cons=0.
        def rest(z,layout,lv):
            nonlocal cons
            x=unpack_node(z,layout)
            if mode=='none':return x
            y=restore_pca(model,torch.tensor(x,device=ctx.device),layout,lv).cpu().numpy()
            from pca_mem import compress_node
            cons=max(cons,float(np.max(np.abs(compress_node(y,layout)-z))))
            return y
        for start in range(0,len(g),8):
            b=g[start:start+8]; u=to_u(np.asarray(c.x[b],np.float32),p,sg)
            trees=run_trees(u,rest)
            for structure,leaves in trees.items():
                for k in range(4):saved[structure][k].append(to_y(leaves[k],p,sg))
        result={'n_groups':len(g),'consistency_err':cons}
        historical=read(ctx.root/f'results/pca/e3_pca_{mode}.json')
        for structure,leaves in saved.items():
            result[structure]={}
            for k,parts in enumerate(leaves):
                restored=np.concatenate(parts)
                scores=ev.score(torch.tensor(restored,device=ctx.device),g[:,k])
                result[structure][f'm{k+1}']=dict(cosine=scores[0],reconstruction_retrieval_top1=scores[1])
                max_diff=max(max_diff,abs(scores[0]-historical[structure][f'm{k+1}'][0]))
        assert cons<1e-3
        stats[mode]=result
        print('regression',mode,json.dumps(result),flush=True)
    assert max_diff<=5e-4,f'Historical regression deviation {max_diff}'
    stats['max_cosine_delta']=max_diff;stats['historical_reference_only']=False
    write(ctx.out/'historical_regression.json',stats)
    return stats

def execute(ctx):
    result=cpu_audit(ctx)
    if ctx.device=='cpu':raise RuntimeError('CPU audit saved; GPU historical regression requires confirmed CUDA device')
    result['gpu_regression']=gpu_regression(ctx)
    write(ctx.out/'audit.json',result)
    return dict(groups_test=result['test']['groups'],max_regression_delta=result['gpu_regression']['max_cosine_delta'])
