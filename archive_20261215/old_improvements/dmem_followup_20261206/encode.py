import time,collections
import numpy as np
import torch
from .common import *

@torch.no_grad()
def execute(ctx):
    inv=inventory(ctx);prepared=latest(ctx.run,'prepare');roots=rows(prepared/'stage1_roots.jsonl');tf=Transform.load(ctx.data,ctx.device)
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);encoder.model.requires_grad_(False)
    corpus=Corpus(ctx.data,'valid');start=time.perf_counter();cache=ctx.run/'input_cache';cache.mkdir(exist_ok=True);manifest=[];lengths=[]
    tokenizer=encoder.tokenizer.create_encoder(lang='eng_Latn',device=torch.device('cpu'))
    pca_fp=digest({str(p):sha(p) for p in [ctx.data/'ops/pca.npz',ctx.data/'mu.npy',ctx.data/'sigma.npy']})
    for root in roots:
        fingerprint=digest(dict(root=root,transform=pca_fp,write_device=ctx.device,model='text_sonar_basic_encoder',dtype='float32'))
        folder=cache/fingerprint;folder.mkdir(exist_ok=True);info=folder/'complete.json'
        if info.exists():
            record=read(info);assert record['fingerprint']==fingerprint and all(sha(folder/k)==h for k,h in record['files'].items());manifest.append(record);continue
        rs=root['rows'];lens=[len(tokenizer(r['ref'])) for r in rs];assert max(lens)<512;lengths.append(dict(root_id=root['root_id'],min_tokens=min(lens),max_tokens=max(lens),mean_tokens=float(np.mean(lens))))
        if root['source']=='controlled':gold=encoder.predict([r['ref'] for r in rs],source_lang='eng_Latn',batch_size=16).float().reshape(1,64,1024);target=tf.to_u(gold)
        else:
            gold=torch.tensor(np.asarray(corpus.emb[[r['sentence_index'] for r in rs]]).copy(),device=ctx.device).reshape(1,64,1024)
            legacy=tf.raw(corpus.raw_groups(np.array([root['blocks']]),ctx.device));target=tf.to_u(legacy)
        blob=pack(target.cpu().numpy().reshape(1,4,16,1024));assert len(blob)==32768;restored=torch.tensor(unpack(blob,1),device=ctx.device)
        (folder/'root.fp16').write_bytes(blob);np.save(folder/'gold.npy',gold.cpu().numpy());np.save(folder/'target.npy',target.cpu().numpy());np.save(folder/'root.npy',restored.cpu().numpy());jsonl(folder/'rows.jsonl',rs)
        assert float((tf.from_u(tf.to_u(gold))-gold).abs().max())<1e-5
        record=dict(root_id=root['root_id'],source=root['source'],condition=root['condition'],split=root['split'],conversation_id=root.get('conversation_id',root['root_id']),replicate=root['replicate'],fingerprint=fingerprint,folder=str(folder),bytes=32768,n=64,files={k:sha(folder/k) for k in ['root.fp16','gold.npy','target.npy','root.npy','rows.jsonl']})
        write(info,record);manifest.append(record);print('encoded_root',len(manifest),len(roots),root['root_id'],flush=True)
    jsonl(ctx.out/'input_manifest.jsonl',manifest);jsonl(ctx.out/'token_lengths.jsonl',lengths);write(ctx.out/'encoding.json',dict(roots=len(roots),sentences=len(roots)*64,write_device=ctx.device,seconds=time.perf_counter()-start,PCA_refit=False,training_updates=0,locked_or_selection_roots_encoded=False))
    return dict(roots=len(roots),sentences=len(roots)*64,seconds=time.perf_counter()-start,training_updates=0)
