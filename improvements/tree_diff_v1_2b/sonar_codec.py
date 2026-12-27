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


