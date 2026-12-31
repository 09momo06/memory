from common import *
import torch
from torch import nn
from torch.nn import functional as F
from transformers import M2M100ForConditionalGeneration,NllbTokenizer
from transformers.modeling_outputs import BaseModelOutput

class FrozenSonarTokenLoss(nn.Module):
    def __init__(self,dev):
        super().__init__()
        s=read(PRIOR/'step0_sonar_check.json')
        self.scale=s['scale']
        self.path=CACHE/s['decoder']
        model=M2M100ForConditionalGeneration.from_pretrained(self.path,torch_dtype=torch.bfloat16,local_files_only=True,use_safetensors=True)
        # Encoder is bypassed, so only transfer the decoder and tied language head.
        model.model.encoder=None
        self.model=model.to(dev).eval().requires_grad_(False)
        self.register_buffer('weight',torch.from_numpy(np.load(RUN/'token_weight.npy')).to(dev))
        counts=torch.tensor(np.load(RUN/'token_count.npy'),device=dev)
        info=(-(counts.clamp_min(1)/counts.sum()).log()).clamp(1.5,12.)
        self.register_buffer('info',info)
        tok=NllbTokenizer.from_pretrained(self.path,src_lang='eng_Latn',local_files_only=True)
        self.colon=tok.convert_tokens_to_ids(':')
    def weights(self,ids):
        # No capital bonus on the speaker at sentence start. Numeric pieces keep the bonus.
        w=self.weight[ids]
        prefix=(ids==self.colon).cumsum(1)==0
        full=torch.where(prefix & (w>0),self.info[ids],w)
        return full/full.sum(1,keepdim=True).clamp_min(1.)
    def forward(self,e,ids):
        h=BaseModelOutput(last_hidden_state=(e*self.scale).to(torch.bfloat16)[:,None])
        inp=F.pad(ids[:,:-1],(1,0),value=2)
        out=self.model.model(encoder_outputs=h,decoder_input_ids=inp,use_cache=False).last_hidden_state
        mask=(ids!=1)&(ids!=256047)
        z=out[mask]
        labels=ids[mask].long()
        w=self.weights(ids)[mask]
        total=0.
        for t,y,wt in zip(z.split(256),labels.split(256),w.split(256)):
            logits=self.model.lm_head(t)
            total=total+(F.cross_entropy(logits.float(),y,reduction='none')*wt).sum()
        return total/len(ids)
    def gradient(self,e,ids):
        # Exact VJP in microbatches, to release vocabulary logits before flow backward.
        weights=self.weights(ids).sum(1)
        grad=[]; loss=0.
        for x,y,w in zip(e.detach().split(16),ids.split(16),weights.split(16)):
            x=x.requires_grad_(True)
            a=self(x,y)*w.sum()/weights.sum()
            grad.append(torch.autograd.grad(a,x)[0])
            loss=loss+a.detach()
        return loss,torch.cat(grad)

def probe():
    dev=select_gpu('probe')
    loss=FrozenSonarTokenLoss(dev)
    tok=NllbTokenizer.from_pretrained(loss.path,src_lang='eng_Latn',local_files_only=True)
    sentences=read(DATA/'valid_sents.json')[:32]
    ids=tok(sentences,padding=True,return_tensors='pt').input_ids.to(dev)
    x=torch.tensor(np.load(DATA/'valid_emb.npy',mmap_mode='r')[:32],device=dev,requires_grad=True)
    l=loss(x,ids)
    g,=torch.autograd.grad(l,x)
    stats=dict(n=len(x),ce=l.item(),grad=g.norm().item(),finite=torch.isfinite(g).all().item(),frozen=all(not p.requires_grad for p in loss.parameters()))
    print(stats)
    stats.update(reduction='mean of sentence-normalized weighted CE',prefix='base surprisal',sample='valid[:32]')
    write('probe.json',stats)
    assert l<.45 and g.norm()>0 and stats['finite'] and stats['frozen']
if __name__=='__main__':probe()
