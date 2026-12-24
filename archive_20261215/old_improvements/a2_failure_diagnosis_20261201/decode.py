import time,inspect
import numpy as np
import torch
from .common import *

@torch.inference_mode()
def execute(ctx):
    prep=latest(ctx.run,'prepare');rec=latest(ctx.run,'recover');rs=rows(prep/'diagnostic_rows.jsonl');protocol=read(prep/'protocol.json')
    from sonar.inference_pipelines.text import EmbeddingToTextModelPipeline
    from fairseq2.generation import BeamSearchSeq2SeqGenerator
    decoder=EmbeddingToTextModelPipeline('text_sonar_basic_decoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);decoder.model.requires_grad_(False)
    write(ctx.out/'decoding_config.json',dict(protocol['decoder'],device=ctx.device,threads=ctx.threads,rows_sha256=sha(prep/'diagnostic_rows.jsonl'),inputs={v:sha(rec/f'{v}.npy') for v in VARIANTS},generation_signature=str(inspect.signature(BeamSearchSeq2SeqGenerator))))
    cached={}
    if ctx.reuse_decoded_from:
        old=Path(ctx.reuse_decoded_from);cfg=read(old/'decoding_config.json');assert cfg==read(ctx.out/'decoding_config.json')
        for v in VARIANTS:
            path=old/f'{v}_predictions.jsonl';cached[v]={r['row_id']:r for r in rows(path)} if path.exists() else {}
    times=[];start=time.perf_counter()
    for v in VARIANTS:
        e=torch.tensor(np.load(rec/f'{v}.npy'),device=ctx.device);loaded=cached.get(v,{})
        with open(ctx.out/f'{v}_predictions.jsonl','x') as f:
            for i in range(0,256,16):
                batch=rs[i:i+16]
                if all(r['row_id'] in loaded for r in batch):
                    preds=[loaded[r['row_id']] for r in batch];elapsed=0.
                else:
                    t=time.perf_counter();hyps=decoder.predict(e[i:i+16],target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);elapsed=time.perf_counter()-t
                    assert len(hyps)==len(batch);preds=[dict(row_id=r['row_id'],group=r['group'],sentence_index=r['sentence_index'],variant=v,ref=r['ref'],hyp=h) for r,h in zip(batch,hyps)]
                for p in preds:f.write(json.dumps(p,ensure_ascii=False)+'\n')
                f.flush();times.append(dict(variant=v,start=i,n=16,seconds=elapsed,reused=elapsed==0.));print('decoded',v,i+16,'batch_seconds',round(elapsed,3),'total_seconds',round(time.perf_counter()-start,3),flush=True)
    jsonl(ctx.out/'decode_timings.jsonl',times);write(ctx.out/'completion.json',dict(sentences=256,variants=8,predictions=2048,device=ctx.device,dtype='torch.float32',seconds=time.perf_counter()-start,decoder_unchanged=True,no_gradients=all(p.grad is None for p in decoder.model.parameters()),training_updates=0))
    return dict(predictions=2048,seconds=time.perf_counter()-start,training_updates=0)
