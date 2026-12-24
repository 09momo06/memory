import time,inspect,collections
import numpy as np
import torch
from .common import *

@torch.inference_mode()
def execute(ctx):
    prep=latest(ctx.run,'prepare');rs=rows(prep/'diagnostic_rows.jsonl')
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    model=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);model.model.requires_grad_(False)
    tok=model.tokenizer.create_encoder(lang='eng_Latn',device=torch.device('cpu'));distribution={}
    for g in GROUPS:
        lengths=[len(tok(r['ref'])) for r in rs if r['group']==g];distribution[g]=dict(token_min=min(lengths),token_max=max(lengths),token_mean=float(np.mean(lengths)),token_histogram=dict(collections.Counter(lengths)))
    assert max(v['token_max'] for v in distribution.values())<512
    t=time.perf_counter();pieces=[]
    for i in range(0,len(rs),64):
        part=model.predict([r['ref'] for r in rs[i:i+64]],source_lang='eng_Latn',batch_size=16).float().cpu();pieces.append(part);print('encoded',i+len(part),'elapsed_seconds',time.perf_counter()-t,flush=True)
    e=torch.cat(pieces);assert e.shape==(256,1024) and torch.isfinite(e).all()
    np.save(ctx.out/'SONAR_raw.npy',e.numpy());write(ctx.out/'token_lengths.json',distribution)
    write(ctx.out/'encoder.json',dict(device=ctx.device,dtype=str(next(model.model.parameters()).dtype),seconds=time.perf_counter()-t,rows_sha256=sha(prep/'diagnostic_rows.jsonl'),truncated=0,model_source_sha256=sha(Path(inspect.getfile(TextToEmbeddingModelPipeline)))))
    return dict(sentences=256,device=ctx.device,seconds=time.perf_counter()-t,encoder_trainable=False)
