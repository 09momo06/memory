import os
from common import CACHE, RUN, load, COUNTS, select_gpu, write, read
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, NllbTokenizer, M2M100ForConditionalGeneration
from transformers.models.m2m_100.modeling_m2m_100 import M2M100Encoder
from transformers.modeling_outputs import BaseModelOutput
from rouge_score.rouge_scorer import RougeScorer


class Decoder:
    def __init__(self, repo, device, scale):
        self.tok = NllbTokenizer.from_pretrained(CACHE/repo,local_files_only=True)
        self.model = M2M100ForConditionalGeneration.from_pretrained(
            CACHE/repo, local_files_only=True, use_safetensors=True).eval().to(device)
        self.scale = scale
        self.lang = self.tok.convert_tokens_to_ids('eng_Latn')
        assert self.lang != self.tok.unk_token_id

    @torch.inference_mode()
    def __call__(self,x):
        x = torch.as_tensor(x,device=self.model.device,dtype=self.model.dtype)*self.scale
        out = self.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=x[:,None]),
                 forced_bos_token_id=self.lang,num_beams=2,max_new_tokens=64,do_sample=False)
        return self.tok.batch_decode(out,skip_special_tokens=True)


@torch.inference_mode()
def check():
    for split in COUNTS:
        load(split)
    x, s, _ = load('valid')
    enc='cointegrated/SONAR_200_text_encoder'
    dec=os.environ.get('DECODER_REPO','raxtemur/SONAR_200_text_decoder')
    dev=select_gpu('step0')
    tok=AutoTokenizer.from_pretrained(CACHE/enc,local_files_only=True)
    tok.src_lang='eng_Latn'
    model=M2M100Encoder.from_pretrained(CACHE/enc,local_files_only=True,use_safetensors=True).eval().to(dev)
    batch=tok(s[:32]+[''],padding=True,return_tensors='pt').to(dev)
    mask=batch.attention_mask[...,None]
    y=(model(**batch).last_hidden_state*mask).sum(1)/mask.sum(1)
    del model
    torch.cuda.empty_cache()
    old=torch.tensor(x[:32],device=dev)
    new=y[:32]
    cos=F.cosine_similarity(new,old)
    ratio=new.norm(dim=-1)/old.norm(dim=-1)
    err=(new-old).norm(dim=-1)
    scale=1. if err.max()<1e-3 else float((new*old).sum()/old.square().sum())
    residual=(new-scale*old).norm(dim=-1)
    ok=bool(cos.min()>.999 and residual.max()<1e-3 and scale>0)
    result=dict(encoder=enc,decoder=dec,cos=cos.tolist(),norm_ratio=ratio.tolist(),l2=err.tolist(),
                scale=scale,aligned_error=residual.tolist(),aligned=ok)
    write('step0_sonar_check.json',result)
    print('alignment',cos.min().item(),err.max().item(),scale,residual.max().item(),flush=True)
    if not ok:
        raise ValueError('No verified coordinate mapping')
    np.save(RUN/'empty.npy',y[-1].cpu().numpy()/scale)
    decoded=Decoder(dec,dev,scale)(old)
    scorer=RougeScorer(['rougeL'])
    score=[scorer.score(t,p)['rougeL'].fmeasure for t,p in zip(s[:32],decoded)]
    result.update(rougeL=float(np.mean(score)),scores=score,original=s[:32],decoded=decoded)
    write('step0_sonar_check.json',result)
    print('rougeL',result['rougeL'],decoded[:3])


if __name__=='__main__':
    check()
