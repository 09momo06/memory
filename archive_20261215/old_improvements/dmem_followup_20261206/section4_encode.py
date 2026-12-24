import time
import numpy as np
import torch
from .common import *

@torch.no_grad()
def execute(ctx):
    prep=latest(ctx.run,'section4_prepare');rs=rows(prep/'expression_train4096.jsonl');original=rows(Path(inventory(ctx)['controlled4096_path']))
    assert len(rs)==4096 and all(a['facts']==b['facts'] for a,b in zip(rs,original))
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);encoder.model.requires_grad_(False)
    start=time.perf_counter();parts=[]
    for i in range(0,len(rs),256):
        parts.append(encoder.predict([r['ref'] for r in rs[i:i+256]],source_lang='eng_Latn',batch_size=16).float().cpu().numpy())
        print('expression_encoded',i+256,flush=True)
    emb=np.concatenate(parts);assert emb.shape==(4096,1024) and np.isfinite(emb).all();np.save(ctx.out/'expression_embeddings.npy',emb)
    result=dict(positions=4096,seconds=time.perf_counter()-start,same_facts=True,rows_sha256=sha(prep/'expression_train4096.jsonl'),embeddings_sha256=sha(ctx.out/'expression_embeddings.npy'),statistics_refit=False,PCA_refit=False,training_updates=0)
    write(ctx.out/'audit.json',result);return result
