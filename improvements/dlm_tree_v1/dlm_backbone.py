"""Frozen bidirectional model with projection restricted to masked positions."""
import hashlib
import math
import re
from contextlib import contextmanager
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from .config import read, save


PRE = '<|startoftext|><|start_header_id|>user<|end_header_id|>\n\nMemory: '
HEADER = '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
PROMPT = '\nDialogue transcript:\n' + HEADER
MACRO = '\nOne-sentence topic summary of the dialogue:\n' + HEADER
PAD, EOT, MASK = 126081, 126348, 126336


class EncLoRA(nn.Module):
    """The base projection can be a BF16 Linear or a quantized Linear4bit."""
    def __init__(self, base, switch, r=64, alpha=128):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.adapter = nn.Sequential(nn.Linear(base.in_features,r,bias=False),
                                     nn.Linear(r,base.out_features,bias=False)).to(base.weight.device)
        nn.init.kaiming_uniform_(self.adapter[0].weight,a=math.sqrt(5))
        nn.init.zeros_(self.adapter[1].weight)
        self.factor = alpha/r
        self.switch = switch

    def forward(self,x):
        y = self.base(x)
        if self.switch[0]:
            a,b = self.adapter
            delta = F.linear(F.linear(x,a.weight.to(x.dtype)),b.weight.to(x.dtype))
            y = y + self.factor*delta.to(y.dtype)
        return y



def salience_weights(info, pad, mask, boundary=None):
    # Zero is reserved for SOCIAL, function tokens and nonlexical pieces.
    low = info.masked_fill(pad, torch.inf).amin(1, keepdim=True)
    high = info.masked_fill(pad, -torch.inf).amax(1, keepdim=True)
    level = ((info-low)/(high-low).clamp_min(1e-6)).clamp(0., 1.)
    level = level.masked_fill(pad | (info <= 0), 0.)
    raw = .05 + 1.95 * level.pow(1.5)
    if boundary is not None:
        raw = raw.masked_fill(boundary, .5)
    selected = mask & ~pad
    mean = (raw * selected).sum(1, keepdim=True) / selected.sum(1, keepdim=True).clamp_min(1)
    return level, raw, raw / (mean + 1e-6)


class Backbone(nn.Module):
    def __init__(self, model, tok, mask_id, pad_id=PAD, eot=EOT):
        super().__init__()
        self.body = model
        self.tok = tok
        self.mask = mask_id
        self.emb = model.get_input_embeddings()
        self.head = model.get_output_embeddings()
        if self.head is None or self.head is self.emb:
            raise RuntimeError('Expected an untied LLaDA output projection')
        # Replace the projection so the remote LM returns final hidden vectors.
        model.set_output_embeddings(nn.Identity())
        self.requires_grad_(False).eval()
        self.device = self.emb.weight.device
        self.dim = self.emb.weight.shape[-1]
        self.norm = torch.cat([a.float().norm(dim=1) for a in self.emb.weight.split(2048)]).mean().item()
        self.pre_ids = torch.tensor(tok.encode(PRE,add_special_tokens=False),device=self.device)
        self.post_ids = {p:torch.tensor(tok.encode(p,add_special_tokens=False),device=self.device)
                         for p in (PROMPT,MACRO)}
        self.newlines = tuple(tok.encode('\n',add_special_tokens=False))

        self.pad_id, self.eot = pad_id, eot
        vocab = self.head.out_features
        banned = set(tok.all_special_ids) | {pad_id, mask_id} | set(range(len(tok), vocab))
        first = []
        for i in range(min(len(tok), vocab)):
            piece = tok.decode([i], skip_special_tokens=False)
            if (not piece or any(ord(c)>127 and c not in '’‘“”—–' for c in piece)
                    or '<|' in piece or '|>' in piece):
                banned.add(i)
            elif any(root in piece.lower() for root in ('sorry','apolog','cannot',"can't",'unable')):
                first.append(i)
        banned.discard(eot)
        self.register_buffer('banned_recall_ids',torch.tensor(
            sorted(i for i in banned if 0<=i<vocab),dtype=torch.long,device=self.device))
        self.register_buffer('first_block_ids',torch.tensor(first,dtype=torch.long,device=self.device))
        self.enc_lora = nn.ModuleList()
        self.projections = []
        self._switch = [False]

    @property
    def enc_enabled(self):
        return self._switch[0]

    def attach_lora(self, blocks):
        for block in blocks:
            for name in ('q_proj','k_proj','v_proj','attn_out','ff_proj','up_proj'):
                layer = EncLoRA(getattr(block,name),self._switch)
                setattr(block,name,layer)
                self.projections.append(layer)
                self.enc_lora.append(layer.adapter)
        self.enc_lora.requires_grad_(False).eval()

    def set_enc(self, enabled):
        self._switch[0] = bool(enabled)

    @contextmanager
    def encoding(self, enabled):
        previous = self.enc_enabled
        self.set_enc(enabled)
        try:
            yield
        finally:
            self.set_enc(previous)

    def digest(self):
        h = hashlib.sha256()
        adapters = {id(p) for p in self.enc_lora.parameters()}
        for name, p in self.named_parameters():
            if id(p) in adapters:
                continue
            if p.requires_grad:
                raise RuntimeError('Unfrozen '+name)
            h.update(name.encode())
            for chunk in p.detach().reshape(-1).split(2**23):
                h.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
        return h.hexdigest()

    def hidden(self, x, pad):
        def run(t):
            return self.body(inputs_embeds=t, attention_mask=(~pad).long(),
                             use_cache=False, return_dict=True).logits
        return run(x)

    def batch(self, texts, length=192):
        pack = self.tok(texts, add_special_tokens=False, padding=True, truncation=True,
                        max_length=length, return_tensors='pt')
        return pack.input_ids.to(self.device), ~pack.attention_mask.to(self.device).bool()

    def batch_targets(self, texts, length=96):
        sequences = self.tok(texts,add_special_tokens=False,padding=False,truncation=True,
                             max_length=length-1).input_ids
        clean = [[i for i in seq if i not in (self.eot,self.pad_id,self.mask)][:length-1]+[self.eot]
                 for seq in sequences]
        ids = nn.utils.rnn.pad_sequence([torch.tensor(seq,dtype=torch.long) for seq in clean],
                                        batch_first=True,padding_value=self.pad_id).to(self.device)
        return ids, ids.eq(self.pad_id)

    @torch.no_grad()
    def features(self, texts):
        self.set_enc(False)
        texts = [t if t.strip() else ' ' for t in texts]
        ids, pad = self.batch(texts)
        return self.hidden(self.emb(ids), pad), pad

    @torch.no_grad()
    def semantic(self, texts):
        h, pad = self.features(texts)
        return F.normalize((h.float() * (~pad).unsqueeze(-1)).sum(1), dim=-1)

    def conditioned(self, z, ids, pad, mask, prompt=PROMPT):
        self.set_enc(False)
        pre = self.emb(self.pre_ids).expand(len(z),-1,-1)
        post = self.emb(self.post_ids[prompt]).expand(len(z),-1,-1)
        x = torch.cat((pre,z.to(pre.dtype),post,self.emb(ids)),dim=1)
        padding = F.pad(pad,(x.size(1)-ids.size(1),0))
        h = self.hidden(x,padding)
        return h[:,-ids.size(1):][mask]

    def corruption(self, pad):
        u = torch.rand((len(pad),1),device=pad.device)
        t = torch.where(u<.45,1.,.25+.75*torch.rand_like(u))
        draw = torch.rand(pad.shape, device=pad.device).masked_fill(pad, 2.)
        mask = draw < t
        mask.scatter_(1, draw.argmin(1, keepdim=True), True)
        return mask, t

    def loss(self, z, ids, pad, info, corruption=None, nll=False, prompt=PROMPT):
        self.set_enc(False)
        mask, t = corruption if corruption is not None else self.corruption(pad)
        h = self.conditioned(z, ids.masked_fill(mask, self.mask), pad, mask, prompt)
        gold = ids[mask]
        def ce(x, y):
            return F.cross_entropy(self.head(x).float(), y, reduction='none')
        losses = torch.cat([checkpoint(ce, x, y, use_reentrant=False) if x.requires_grad
                            else ce(x, y) for x,y in zip(h.split(64), gold.split(64))])
        level, _, weight = salience_weights(info, pad, mask, ids.eq(self.eot))
        if nll == 'stats':
            salient = level[mask] >= .75
            return torch.stack((losses.sum(), mask.sum(), (losses * salient).sum(), salient.sum()))
        if nll:
            return losses.mean()
        weight = weight / (t.clamp_min(.25) * mask.sum(1, keepdim=True))
        return (losses * weight[mask]).sum()/len(z)

    def render(self,row):
        if self.eot in row:
            row = row[:row.index(self.eot)]
        # Keep placeholders for unfinished slots without decoding any control tokens.
        spans = [[]]
        for token in row:
            if token == self.mask:
                spans.append([])
            else:
                spans[-1].append(token)
        text = '_'.join(self.tok.decode(span,skip_special_tokens=True) if span else '' for span in spans)
        return re.sub(r'<\|[^|]*\|>|\[(?:CLS|g?MASK)\]|</?role>', '', text).strip()

    def predict_block(self,h,left,right,steps,step,begin=0,forbid_eot=None):
        values,guesses = [],[]
        for start in range(0,len(h),128):
            logits = self.head(h[start:start+128]).float()
            logits[:,self.banned_recall_ids] = -torch.inf
            if begin==0:
                logits[:,self.first_block_ids] = -torch.inf
            if forbid_eot is not None:
                logits[forbid_eot[start:start+len(logits)],self.eot] = -torch.inf
            if steps>1:
                if step < steps//2:
                    logits[:,self.eot] = -torch.inf
                for neighbor in (left,right):
                    v = neighbor[start:start+len(logits)]
                    penalize = v.ne(self.mask)
                    for newline in self.newlines:
                        penalize &= v.ne(newline)
                    logits.scatter_add_(1,v[:,None],-3.5*penalize.float()[:,None])
            v,i = logits.softmax(-1).max(-1)
            values.append(v)
            guesses.append(i)
        return torch.cat(values),torch.cat(guesses)

    def suppress_collisions(self,conf,pred,missing):
        same = (pred[:,:-1]==pred[:,1:]) & missing[:,:-1] & missing[:,1:]
        for newline in self.newlines:
            same &= pred[:,:-1].ne(newline)
        left_wins = conf[:,:-1]>=conf[:,1:]
        lower = F.pad(same & left_wins,(1,0)) | F.pad(same & ~left_wins,(0,1))
        # Still fill the scheduled quota when only tied predictions remain.
        return torch.where(lower,conf-2.,conf)

    @torch.no_grad()
    def recall(self,z,steps=8,length=96,prompt=PROMPT,block_size=16,target_lengths=None):
        self.set_enc(False)
        if steps not in (1,2,4,8) or block_size!=16 or length%block_size or length<16:
            raise ValueError('Expected 16-token blocks and 1/2/4/8 steps')
        guided = target_lengths is not None and prompt!=MACRO
        if target_lengths is None:
            lengths = torch.full((len(z),),length,device=z.device,dtype=torch.long)
        else:
            lengths = torch.as_tensor(target_lengths,device=z.device).round().long().clamp(12,length)
            if lengths.shape!=(len(z),):
                raise ValueError('Expected one target length per sample')
        positions = torch.arange(length,device=z.device)
        canvas_pad = positions[None,:]>=lengths[:,None]
        ids = torch.full_like(canvas_pad,self.mask,dtype=torch.long).masked_fill_(canvas_pad,self.pad_id)
        snapshots = ids[:,None,:].expand(-1,steps,-1).clone()
        minimum = torch.minimum((.80*lengths).long().clamp_min(8),lengths-1)
        active = torch.arange(len(z),device=z.device)
        for begin in range(0,length,block_size):
            if not len(active):
                break
            end = begin+block_size
            canvas = ids[active]
            padding = canvas_pad[active]
            block = canvas[:,begin:end]
            valid = (lengths[active]-begin).clamp_max(block_size)
            protected = positions[None,begin:end]<minimum[active,None]
            for step in range(steps):
                missing = block.eq(self.mask)
                select = F.pad(missing,(begin,length-end))
                h = self.conditioned(z[active],canvas,padding,select,prompt)
                neighbors = F.pad(canvas,(1,1),value=self.mask)
                left = neighbors[:,begin:end][missing]
                right = neighbors[:,begin+2:end+2][missing]
                values,guesses = self.predict_block(h,left,right,steps,step,begin,
                                                   protected[missing] if guided else None)
                conf = torch.full_like(block,-torch.inf,dtype=torch.float)
                pred = torch.zeros_like(block)
                conf[missing],pred[missing] = values,guesses
                if steps>1:
                    conf = self.suppress_collisions(conf,pred,missing)
                # Cumulative floor quotas sum to exactly valid, including 1-token tails.
                count = (step+1)*valid//steps - step*valid//steps
                unlock = conf.topk(block_size//steps).indices
                take = positions[None,:unlock.size(1)]<count[:,None]
                chosen = torch.where(take,pred.gather(1,unlock),block.gather(1,unlock))
                block.scatter_(1,unlock,chosen)
                snapshots[active,step,begin:end] = block
            ids[active,begin:end] = block
            active = active[(lengths[active]>end) & ~block.eq(self.eot).any(1)]
        result = []
        for row,states,n in zip(ids.tolist(),snapshots.tolist(),lengths.tolist()):
            stop = row.index(self.eot)+1 if self.eot in row else n
            used = min(n,((stop+block_size-1)//block_size)*block_size)
            result.append([self.render(state[:used]) for state in states])
        return result


def configure_checkpointing(dlm,inner,strategy):
    inner.set_activation_checkpointing(None)
    inner.activation_checkpointing_strategy = strategy.whole_layer

    def checkpoint_layer(block,*args,**kwargs):
        if not torch.is_grad_enabled():
            return block(*args,**kwargs)
        enabled = dlm.enc_enabled
        def replay(*xs,**kw):
            with dlm.encoding(enabled):
                return block(*xs,**kw)
        return checkpoint(replay,*args,use_reentrant=False,**kwargs)
    inner._activation_checkpoint_fn = checkpoint_layer


def load(run, nf4):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    path = read(run/'models.json')['base']
    opts = dict(local_files_only=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(path, **opts)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if nf4:
        opts['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=['model.transformer.ff_out','lm_head'])
    model = AutoModelForCausalLM.from_pretrained(path, **opts, torch_dtype=torch.bfloat16,
                                                device_map={'': 0})
    ids = {v for v in (tok.mask_token_id, getattr(model.config,'mask_token_id',None),
                       getattr(model.config,'mask_id',None)) if v is not None}
    ids.update(v for k,v in tok.get_added_vocab().items() if k.lower() in
               ('<|mdm_mask|>', '<|mask|>', '[mask]', '<mask>'))
    if len(ids) != 1:
        raise RuntimeError(f'Cannot verify unique mask: {ids}')
    dlm = Backbone(model, tok, ids.pop())
    if (dlm.mask,tok.convert_tokens_to_ids('<|endoftext|>'),tok.convert_tokens_to_ids('<|eot_id|>')) != (MASK,PAD,EOT):
        raise ValueError('Unexpected public LLaDA tokenizer IDs')
    blocks = model.model.transformer.blocks
    if len(blocks)!=32:
        raise ValueError('Expected 32 transformer blocks')
    dlm.attach_lora(blocks)
    import importlib
    strategy = importlib.import_module(type(model).__module__).ActivationCheckpointingStrategy
    configure_checkpointing(dlm,model.model,strategy)
    if any(block._activation_checkpoint_fn is not None for block in blocks):
        raise RuntimeError('Unexpected nested activation checkpoint')
    if tok.bos_token_id!=126080 or dlm.pre_ids[0].item()!=126080 or any(
            126080 in ids.tolist() for ids in dlm.post_ids.values()):
        raise ValueError('Invalid BOS placement')
    return dlm


@torch.no_grad()
def probe(run, dlm):
    prompt = 'The capital city of France is Paris.'
    z = dlm.emb(dlm.batch([prompt])[0])
    tokens = dlm.recall(z,steps=2,length=16)[0]
    ids, pad = dlm.batch(['A sentence ends here.', 'A sentence ends there.'])
    ids[:,0] = dlm.mask
    a,b = dlm.hidden(dlm.emb(ids), pad)[:,0].float()
    delta = (a-b).norm().item()
    out = dict(lora_projections=len(dlm.projections),lora_params=sum(p.numel() for p in dlm.enc_lora.parameters()),mask_id=dlm.mask, mask_token=dlm.tok.decode([dlm.mask]), embedding_norm=dlm.norm,
               right_context_l2=delta, block_trace=tokens, prompt=prompt,
               banned_count=dlm.banned_recall_ids.numel(),first_block_count=dlm.first_block_ids.numel(),
               post=PROMPT,macro_post=MACRO,
               checkpointing="whole_layer_non_reentrant",enc_enabled=dlm.enc_enabled, hidden_size=dlm.dim)
    save(run/'backbone_check.json', out)
    if not (math.isfinite(delta) and delta>0 and dlm.norm>0 and tokens[-1].strip()
            and out['mask_token'] not in tokens[-1]):
        raise RuntimeError('LLaDA mask or bidirectionality check failed')
