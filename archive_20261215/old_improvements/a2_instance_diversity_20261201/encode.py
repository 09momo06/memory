import time,inspect
import numpy as np
import torch
from .common import *

@torch.inference_mode()
def execute(ctx):
    prep=latest(ctx.run,'prepare');cfg=read(prep/'prepared_config.json');control=rows(Path(cfg['controlled_rows']));metric=sorted((ctx.history/'metrics').glob('*/controlled_train_emb.npy'))[-1].parent
    original=np.load(metric/'controlled_train_emb.npy');assert original.shape==(512,1024)
    from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
    encoder=TextToEmbeddingModelPipeline('text_sonar_basic_encoder','text_sonar_basic_encoder',device=torch.device(ctx.device),dtype=torch.float32);encoder.model.requires_grad_(False)
    t=time.perf_counter();added=[]
    for i in range(512,4096,256):
        added.append(encoder.predict([r['ref'] for r in control[i:i+256]],source_lang='eng_Latn',batch_size=16).float().cpu().numpy());print('encoded_added_through_position',min(i+256,4096),'seconds',round(time.perf_counter()-t,2),flush=True)
    all_emb=np.concatenate([original,*added]);assert all_emb.shape==(4096,1024) and np.isfinite(all_emb).all() and np.array_equal(all_emb[:512],original)
    probe=encoder.predict([r['ref'] for r in control[:16]],source_lang='eng_Latn',batch_size=16).float().cpu();gold=torch.tensor(original[:16]);cos=torch.nn.functional.cosine_similarity(probe,gold,dim=-1);assert float(cos.min())>.99999
    repeat=encoder.predict([r['ref'] for r in control[512:528]],source_lang='eng_Latn',batch_size=16).float().cpu().numpy();assert np.max(np.abs(repeat-all_emb[512:528]))<1e-5
    np.save(ctx.out/'controlled_train_4096_embeddings.npy',all_emb)
    cfg.update(status='ENCODED_PENDING_ENGINEERING_ACCEPTANCE',controlled_embeddings=str(ctx.out/'controlled_train_4096_embeddings.npy'),controlled_embeddings_sha256=sha(ctx.out/'controlled_train_4096_embeddings.npy'),training_started=False)
    write(ctx.out/'actual_config.json',cfg);write(ctx.out/'encoding_manifest.json',dict(positions=4096,original512_reused_exactly=True,newly_encoded=3584,rows_sha256=sha(Path(cfg['controlled_rows'])),embeddings_sha256=cfg['controlled_embeddings_sha256'],source_lang='eng_Latn',model='text_sonar_basic_encoder',dtype='float32',device=ctx.device,batch_size=16,elapsed_seconds=time.perf_counter()-t,original_probe_max_abs_difference=float((probe-gold).abs().max()),original_probe_min_cosine=float(cos.min()),new_probe_repeat_max_abs_difference=float(np.abs(repeat-all_emb[512:528]).max()),statistics_refit=False,PCA_refit=False,encoder_source_sha256=sha(Path(inspect.getfile(TextToEmbeddingModelPipeline)))))
    return dict(positions=4096,newly_encoded=3584,original512_exact=True,seconds=time.perf_counter()-t,training_updates=0)
