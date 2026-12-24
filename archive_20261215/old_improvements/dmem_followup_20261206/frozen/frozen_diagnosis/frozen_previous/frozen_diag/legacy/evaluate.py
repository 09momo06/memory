"""Aligned natural validation/controlled evaluation, using actual serialized roots."""
import json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .io import read,write,lines,sha
from .data import Corpus,controlled
from .transforms import Transform
from .codecs import pack,unpack,mask,CHAIN,BALANCED
from .metrics import score

def metrics_stage(ctx):
    audit=ctx.prereq('audit')
    c=Corpus(ctx.data,'valid');indices=c.groups[np.random.RandomState(719).permutation(len(c.groups))[:4]]
    write(ctx.out/'valid_groups.json',indices.tolist())
    lines(ctx.out/'valid_reference.jsonl',c.rows(indices))
    lines(ctx.out/'natural_blind_annotation_queue.jsonl',(dict(r,hyp=None,relation_gold=None,status='PENDING_HUMAN_BLIND_ANNOTATION') for r in c.rows(indices)))
    for split,n in [('train',512),('valid',128),('test',128)]:lines(ctx.out/f'controlled_{split}.jsonl',controlled(split,n))
    frozen={'rules':sha(Path(__file__).with_name('metrics.py')),'valid_groups':sha(ctx.out/'valid_groups.json'),'controlled':{s:sha(ctx.out/f'controlled_{s}.jsonl') for s in ('train','valid','test')},'selection':'valid only; no new natural holdout; unseen controlled test retained for final matrix','milestones':[200,1000,2000]}
    write(ctx.out/'frozen_protocol.json',frozen)
    rescored=[]
    for f in sorted((ctx.root/'results/pca').glob('predictions_*.jsonl')):
        rows=[];test=Corpus(ctx.data,'test')
        for line in open(f):
            r=json.loads(line);idx=r['sentence_index'];assert r['ref']==test.sents[idx]
            r.update(split='test_exposed_historical',speaker_set=sorted(test.speakers[int(test.meta[idx//16,0])]))
            rows.append(r)
        result,per=score(rows);write(ctx.out/(f.stem+'_rescored.json'),result)
        rescored.append(dict(path=str(f),n=len(rows),numbers_strict=result['numbers_strict'],legacy=result['legacy']))
    write(ctx.out/'historical_rescoring.json',rescored)
    # A ceiling decoded below is newly measured, not copied from historical test.
    bridge=None
    if ctx.device.startswith('cuda'):
        from .sonar_bridge import Bridge
        bridge=Bridge(ctx.device)
        rows=c.rows(indices);E=np.asarray(c.emb[indices.reshape(-1,1)*16+np.arange(16)[None,:]]).reshape(-1,1024)
        decode_score(ctx.out,'ceiling_valid',rows,torch.tensor(E,device=ctx.device),bridge)
        from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
        encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device))
        for split in ('train','valid','test'):
            rows=[json.loads(l) for l in open(ctx.out/f'controlled_{split}.jsonl')]
            E=encoder.predict([r['ref'] for r in rows],source_lang='eng_Latn',batch_size=16).float().cpu().numpy()
            np.save(ctx.out/f'controlled_{split}_emb.npy',E)
            if split=='valid':decode_score(ctx.out,'ceiling_controlled_valid',rows,torch.tensor(E,device=ctx.device),bridge)
        del encoder
    else:raise RuntimeError('Frozen indices and rescoring ready; missing same-subset GPU ceiling')
    return dict(valid_sentences=256,controlled_valid=128,rescored_files=len(rescored),natural_holdout=False)

def decode_score(out,name,rows,raw,bridge):
    start=time.perf_counter();hyps=bridge.generate(raw)
    assert len(rows)==len(hyps)
    pred=[dict(r,hyp=h,method_id=name) for r,h in zip(rows,hyps)]
    result,per=score(pred);result['text_decode_seconds']=time.perf_counter()-start
    result['leaf_text_metrics']={f'm{k}':score([r for r in pred if r['leaf']==k])[0] for k in range(1,5)}
    lines(out/f'{name}_predictions.jsonl',pred);lines(out/f'{name}_per_sentence.jsonl',per)
    write(out/f'{name}_text_metrics.json',result)
    print('text',name,'number F1',result['numbers_strict']['f1'],'relations',result['relations'],flush=True)
    return result

def vector_scores(pred,gold,pool=None,ids=None):
    a=F.normalize(pred.reshape(-1,1024),dim=-1);b=F.normalize(gold.reshape(-1,1024),dim=-1)
    out=dict(cosine=float((a*b).sum(-1).mean()),MSE=float(F.mse_loss(pred,gold)))
    if pool is not None:
        hits=[]
        for i in range(0,len(a),256):hits.append((a[i:i+256]@pool.T).argmax(-1)==ids[i:i+256])
        out['reconstruction_retrieval_top1']=float(torch.cat(hits).float().mean())
    return out

@torch.no_grad()
def legacy_chain(u,model,device,structure='chain'):
    from pca_mem import LAY,LEAF,unpack_node
    from pca_model import restore_pca
    a=u.detach().cpu().numpy().reshape(-1,4,16,1024)
    zc2=np.concatenate([a[:,0,:,:128],a[:,1,:,:128],a[:,2,:,:256]],-1)
    z4=a[:,3,:,:512]
    def rest(z,layout,lv):return restore_pca(model,torch.tensor(unpack_node(z,layout),device=device),layout,lv).cpu().numpy()
    c2=rest(zc2,LAY['c2'],2);c1=rest(c2[...,:512],LAY['c1'],1)
    leaves=[rest(c1[...,:512],LEAF,0),rest(c1[...,512:],LEAF,0),rest(c2[...,512:],LEAF,0),rest(z4,LEAF,0)]
    return torch.tensor(np.stack(leaves,axis=1).reshape(-1,64,1024),device=device)

@torch.no_grad()
def evaluate_method(ctx,out,method,model,bridge,split='valid'):
    metrics=ctx.prereq('metrics');tf=Transform.load(ctx.data,ctx.device)
    corpus=Corpus(ctx.data,split)
    groups=np.array(read(metrics/'valid_groups.json')) if split=='valid' else corpus.groups
    # Text pilot fixed subset; exposed historical test only once in finalize.
    rows=corpus.rows(groups)
    gold=tf.raw(corpus.raw_groups(groups,ctx.device)); u=tf.to_u(gold)
    stats={};outputs={};cost={}
    def recover(ug,tag,widths):
        blob=pack(ug.cpu().numpy().reshape(-1,4,16,1024),widths); (out/f'{method}_{tag}_roots.fp16').write_bytes(blob)
        root=torch.tensor(unpack(blob,len(ug),widths),device=ctx.device)
        obs=mask(widths,ctx.device)
        if method=='H1':return legacy_chain(root,None if model is None else model,ctx.device)
        if method in ('H0','A0'):return root
        if method.startswith('B1'):
            z=model.encode(ug).reshape(-1,4,16,1024)
            blob=pack(z.cpu().numpy(),widths);(out/f'{method}_{tag}_roots.fp16').write_bytes(blob)
            return model.decode(torch.tensor(unpack(blob,len(ug),widths),device=ctx.device),obs)
        if method.startswith('B2'):
            z=model.encode(ug);blob=z.cpu().numpy().astype('<f2').tobytes();(out/f'{method}_{tag}_roots.fp16').write_bytes(blob)
            z=torch.tensor(np.frombuffer(blob,dtype='<f2').copy().reshape(-1,32,512),device=ctx.device).float()
            return model.decode(z)
        return model(root,obs)
    widths=BALANCED if method=='A0' else CHAIN
    if model is not None:model.eval()
    for tag,ug,gg,rr in [(split,u,gold,rows),('controlled_'+split,tf.to_u(torch.tensor(np.load(metrics/f'controlled_{split}_emb.npy'),device=ctx.device)).reshape(-1,64,1024),torch.tensor(np.load(metrics/f'controlled_{split}_emb.npy'),device=ctx.device).reshape(-1,64,1024),[json.loads(l) for l in open(metrics/f'controlled_{split}.jsonl')])]:
        if ctx.device.startswith('cuda'):torch.cuda.synchronize()
        start=time.perf_counter();pred_u=recover(ug,tag,widths)
        if ctx.device.startswith('cuda'):torch.cuda.synchronize()
        cost[tag]=time.perf_counter()-start
        raw=tf.from_u(pred_u);outputs[tag]=raw
        np.save(out/f'{method}_{tag}_restored_raw.npy',raw.cpu().numpy())
        pool=F.normalize(tf.raw(torch.tensor(np.asarray(corpus.x,dtype=np.float32).reshape(-1,1024),device=ctx.device)),dim=-1) if tag==split else F.normalize(gg.reshape(-1,1024),dim=-1)
        sentence_ids=torch.tensor(groups.reshape(-1,1)*16+np.arange(16)[None,:],device=ctx.device).reshape(-1) if tag==split else torch.arange(gg.numel()//1024,device=ctx.device)
        actual_bytes=(out/f'{method}_{tag}_roots.fp16').stat().st_size
        assert actual_bytes==len(ug)*32768,'Actual root storage budget mismatch'
        stats[tag]=dict(vector=vector_scores(raw,gg,pool,sentence_ids),leaves=[vector_scores(raw.reshape(-1,4,16,1024)[:,k],gg.reshape(-1,4,16,1024)[:,k],pool,sentence_ids.reshape(-1,4,16)[:,k].reshape(-1)) for k in range(4)],text=decode_score(out,f'{method}_{tag}',rr,raw.reshape(-1,1024),bridge),root_total_bytes=actual_bytes//len(ug),root_metadata_bytes=0,restore_write_read_seconds=cost[tag])
    write(out/f'{method}_evaluation.json',stats)
    return stats

def baselines_stage(ctx):
    ctx.prereq('metrics')
    from .sonar_bridge import Bridge
    from pca_model import load_model_pca
    bridge=Bridge(ctx.device)
    results={}
    for method in ('H0','H1','A0'):
        model=load_model_pca(str(ctx.root/'ckpt/pca/multi.pt')) if method=='H1' else None
        results[method]=evaluate_method(ctx,ctx.out,method,model,bridge)
    return dict(methods=list(results))

@torch.no_grad()
def benchmark(ctx,out,method,model,groups=1):
    """Warm, synchronized batch-one deployment timings; raw byte I/O reported separately."""
    tf=Transform.load(ctx.data,ctx.device);c=Corpus(ctx.data,'valid');raw_input=tf.raw(c.raw_groups(c.groups[:1],ctx.device));u=tf.to_u(raw_input)
    widths=BALANCED if method=='A0' else CHAIN;obs=mask(widths,ctx.device)
    if model is not None:model.eval()
    def encode():
        u=tf.to_u(raw_input)
        if method.startswith('B1'):z=model.encode(u);return pack(z.reshape(-1,4,16,1024).cpu().numpy(),widths)
        if method.startswith('B2'):return model.encode(u).cpu().numpy().astype('<f2').tobytes()
        return pack(u.reshape(-1,4,16,1024).cpu().numpy(),widths)
    blob=encode()
    def restore_u():
        if method.startswith('B2'):
            z=torch.tensor(np.frombuffer(blob,dtype='<f2').copy().reshape(1,32,512),device=ctx.device).float();return model.decode(z)
        root=torch.tensor(unpack(blob,1,widths),device=ctx.device)
        if method in ('H0','A0'):return root
        if method=='H1':return legacy_chain(root,model,ctx.device)
        if method.startswith('B1'):return model.decode(root,obs)
        return model(root,obs)
    def restore():return tf.from_u(restore_u())
    for _ in range(3):encode();restore()
    enc=[];dec=[];disk=[]
    for _ in range(20):
        if ctx.device.startswith('cuda'):torch.cuda.synchronize()
        s=time.perf_counter();b=encode()
        if ctx.device.startswith('cuda'):torch.cuda.synchronize()
        enc.append(time.perf_counter()-s)
        s=time.perf_counter();restore()
        if ctx.device.startswith('cuda'):torch.cuda.synchronize()
        dec.append(time.perf_counter()-s)
        path=out/f'{method}_latency_root.tmp';s=time.perf_counter();path.write_bytes(b);assert path.read_bytes()==b;disk.append(time.perf_counter()-s)
    path.unlink()
    params=sum(p.numel() for p in model.parameters()) if model is not None else 0
    result=dict(restoration_network_forwards=48 if method=='H1' else (model.steps if method.startswith('A3') else model.decoder.steps if method.startswith('B1') else 1 if model is not None else 0),batch_groups=1,device=ctx.device,warmups=3,repeats=20,root_bytes=len(blob),parameters=params,shared_parameter_bytes=params*4,encoding_p50_seconds=float(np.median(enc)),encoding_p95_seconds=float(np.quantile(enc,.95)),restore_p50_seconds=float(np.median(dec)),restore_p95_seconds=float(np.quantile(dec,.95)),raw_write_read_p50_seconds=float(np.median(disk)),raw_write_read_p95_seconds=float(np.quantile(disk,.95)),note='encoding includes raw SONAR to PCA, learned encoder when applicable, serialization; restoration includes parsing, device transfer, learned recovery and inverse PCA to raw SONAR; excludes SONAR text decoding. Wall-clock disk writes use OS cache')
    write(out/f'{method}_benchmark.json',result);return result
