"""Teacher-forced SONAR decoder with frozen parameters, differentiable memory input."""
import difflib,re,unicodedata
import numpy as np
import torch
import torch.nn.functional as F
from .io import write,lines
from .metrics import key_spans,NUMBER,IDENTIFIER

class Bridge:
    def __init__(self,device):
        from sonar.inference_pipelines.text import EmbeddingToTextModelPipeline
        self.device=torch.device(device)
        self.pipeline=EmbeddingToTextModelPipeline('text_sonar_basic_decoder','text_sonar_basic_encoder',device=self.device)
        self.model=self.pipeline.model.eval()
        self.model.requires_grad_(False)
        self.tokenizer=self.pipeline.tokenizer
        self.encoder=self.tokenizer.create_encoder(task='translation',lang='eng_Latn',mode='target',device=self.device)
        self.pad=self.tokenizer.vocab_info.pad_idx
        self.cache={};self.truncated=0;self.alignment_diffs=0
    def tokenize(self,text,spans=None,max_tokens=128,span_policy="full_critical_spans"):
        key=(text,tuple(map(tuple,spans or [])),max_tokens,span_policy)
        if key in self.cache:return self.cache[key]
        seq=self.encoder(text)
        pref=len(self.encoder.prefix_indices);suffix=len(self.encoder.suffix_indices)
        pieces=[self.tokenizer._model.index_to_token(int(i)) for i in seq[pref:len(seq)-suffix]]
        # Map SentencePiece's NFKC/whitespace-normalized characters back to original offsets.
        normalized=[];mapping=[];space=False
        for i,ch in enumerate(text):
            for c in unicodedata.normalize('NFKC',ch):
                if c.isspace():
                    if space or not normalized:continue
                    c=' ';space=True
                else:space=False
                normalized.append(c);mapping.append(i)
        norm=''.join(normalized).rstrip();mapping=mapping[:len(norm)]
        piece_text=''.join(pieces).replace('▁',' ').lstrip()
        if spans is None:spans=key_spans(text)
        elif span_policy=='full_critical_spans':
            spans=list(spans)
            for pattern in (NUMBER,IDENTIFIER,re.compile(r"\b(?:not|never|no|from|to|changed|moved|rescheduled|kg|kilograms?|dollars?|euros?)\b|n't",re.I)):
                spans.extend(m.span() for m in pattern.finditer(text))
        elif span_policy!='explicit_gold_only':raise ValueError('Unknown span policy')
        alignment={}
        for block in difflib.SequenceMatcher(None,piece_text,norm,autojunk=False).get_matching_blocks():
            for j in range(block.size):alignment[block.a+j]=mapping[block.b+j]
        if piece_text!=norm:self.alignment_diffs+=1
        weights=torch.ones(len(seq),device=self.device)
        weights[:pref]=0 # EOS-start and forced language token are controls, not predicted content.
        cursor=0
        for j,piece in enumerate(pieces):
            surface=piece.replace('▁',' ')
            if j==0:surface=surface.lstrip()
            idx=[alignment[k] for k in range(cursor,cursor+len(surface)) if k in alignment]
            if any(any(a<=k<b for k in idx) for a,b in spans):weights[pref+j]=5.
            cursor+=len(surface)
        if len(seq)>max_tokens:
            self.truncated+=1;seq=torch.cat([seq[:max_tokens-1],seq[-1:]]);weights=torch.cat([weights[:max_tokens-1],weights[-1:]])
        assert int(seq[-1])==self.tokenizer.vocab_info.eos_idx
        assert weights[-1]==1
        self.cache[key]=(seq,weights)
        return seq,weights
    def ce(self,raw,texts,spans=None,span_policy="full_critical_spans"):
        from fairseq2.nn.padding import PaddingMask
        encoded=[self.tokenize(s,None if spans is None else spans[i],span_policy=span_policy) for i,s in enumerate(texts)]
        lengths=torch.tensor([len(t[0]) for t in encoded],device=self.device)
        n=int(lengths.max());tokens=torch.full((len(texts),n),self.pad,device=self.device,dtype=torch.long);weights=torch.zeros((len(texts),n),device=self.device)
        for i,(seq,w) in enumerate(encoded):tokens[i,:len(seq)]=seq;weights[i,:len(seq)]=w
        x,y=tokens[:,:-1],tokens[:,1:];w=weights[:,1:]
        h,padding=self.model.decode(x,PaddingMask(lengths-1,n-1),raw[:,None,:],None)
        h=h.reshape(-1,h.shape[-1]);y=y.reshape(-1);w=w.reshape(-1)
        numerator=raw.sum()*0;denominator=w.sum()
        for start in range(0,len(h),32):
            logits=self.model.project(h[start:start+32][None],None).logits[0]
            loss=F.cross_entropy(logits,y[start:start+32],reduction='none',ignore_index=self.pad)
            numerator=numerator+(loss*w[start:start+32]).sum()
        return numerator/denominator.clamp_min(1)
    def generate(self,raw):
        return self.pipeline.predict(raw.float().detach(),target_lang='eng_Latn',batch_size=16,max_seq_len=128)

def bridge_stage(ctx):
    metrics=ctx.prereq('metrics');ctx.prereq('baselines');ctx.prereq('vector-pilot')
    from .transforms import Transform
    from .models import build
    from .codecs import mask
    import json
    bridge=Bridge(ctx.device);tf=Transform.load(ctx.data,ctx.device)
    rows=[json.loads(s) for s in open(metrics/'valid_reference.jsonl')][:8]
    raw=torch.tensor(np.load(ctx.data/'valid_emb.npy',mmap_mode='r')[[r['sentence_index'] for r in rows]].copy(),device=ctx.device)
    frozen_before=[p._version for p in bridge.model.parameters()]
    ce_raw=bridge.ce(raw,[r['ref'] for r in rows]);assert torch.isfinite(ce_raw)
    torch.manual_seed(0);m=build('A2-T',dict(width=256,layers=4,steps=1,context=True)).to(ctx.device)
    u=tf.to_u(raw);target=torch.zeros((1,64,1024),device=ctx.device);target[0,:8]=u
    root=target*mask(device=ctx.device);rest=m(root,mask(device=ctx.device))
    ce=bridge.ce(tf.from_u(rest[0,:8]),[r['ref'] for r in rows]);ce.backward()
    grads={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None}
    assert sum(grads.values())>0 and all(np.isfinite(list(grads.values())))
    assert all(p.grad is None for p in bridge.model.parameters())
    assert frozen_before==[p._version for p in bridge.model.parameters()]
    # Sensitivity is measured, with no artificial threshold selected on test.
    swapped=bridge.ce(raw.flip(0),[r['ref'] for r in rows])
    token_rows=[]
    for text in ['Narrator: John paid 4 dollars, not 14 dollars.','Narrator: The code is AB123Q; it changed from June 12 to July 18.']:
        seq,w=bridge.tokenize(text)
        assert w[:2].sum()==0 and w[-1]==1
        pieces=[bridge.tokenizer._model.index_to_token(int(i)) for i in seq]
        if 'AB123Q' in text:
            start=text.index('AB123Q'); ids2,w2=bridge.tokenize(text,[[start,start+6]])
            assert int((w2==5).sum())>=2,'Identifier must cover every subword'
        token_rows.append(dict(text=text,tokens=[bridge.tokenizer._model.index_to_token(int(i)) for i in seq],weights=w.tolist(),ids=seq.tolist()))
    lines(ctx.out/'token_weight_examples.jsonl',token_rows)
    result=dict(raw_CE=float(ce_raw),restored_CE=float(ce),memory_swapped_CE=float(swapped),restorer_gradient_norms=grads,decoder_unchanged=True,decoder_gradients_none=True,eval_mode=not bridge.model.training,truncations=bridge.truncated,alignment_diffs=bridge.alignment_diffs)
    write(ctx.out/'gradient_acceptance.json',result)
    return result
