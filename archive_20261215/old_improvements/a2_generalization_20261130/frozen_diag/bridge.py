import torch
import torch.nn.functional as F
from .legacy.sonar_bridge import Bridge as OriginalBridge
from .spans import typed_spans,token_offsets,CATEGORIES

class DiagnosticBridge(OriginalBridge):
    """Same decoder/token IDs; inspect actual loss weights and extend Unicode negation/UNK alignment."""
    def __init__(self,device):
        super().__init__(device);self.inspections={}
    def inspect(self,row):
        text=row['ref'];key=(text,tuple(row.get('entities',[])))
        if key in self.inspections:return self.inspections[key]
        seq=self.encoder(text);prefix=len(self.encoder.prefix_indices);suffix=len(self.encoder.suffix_indices)
        allpieces=[self.tokenizer._model.index_to_token(int(i)) for i in seq]
        pieces=allpieces[prefix:len(seq)-suffix]
        offsets,diffs=token_offsets(pieces,text);spans=typed_spans(row)
        # The existing full_critical_spans weights really enter CE; extend missed curly negations conservatively.
        _,base=self.tokenize(text,row.get('spans'),max_tokens=512,span_policy='full_critical_spans')
        assert len(base)==len(seq),'No silent tokenizer truncation allowed in this diagnostic'
        weights=base.clone();categories=[[] for _ in seq];char_offsets=[[] for _ in seq]
        for j,positions in enumerate(offsets,prefix):
            cats=sorted({s['category'] for s in spans if any(s['start']<=p<s['end'] for p in positions)})
            categories[j]=cats;char_offsets[j]=positions
            if cats:weights[j]=5.
        weights[:prefix]=0;weights[-suffix:]=1
        if len(seq)>512:raise ValueError('Diagnostic sentence exceeds 512 tokens; no silent truncation')
        result=dict(ref=text,char_spans=spans,token_ids=seq.tolist(),tokens=allpieces,legacy_repaired_weights=base.tolist(),actual_weights=weights.tolist(),categories=categories,char_offsets=char_offsets,alignment_differences=diffs,prefix_tokens=prefix,suffix_tokens=suffix)
        self.inspections[key]=result
        return result
    def batch(self,rows,device=None):
        device=device or self.device;items=[self.inspect(r) for r in rows]
        lengths=torch.tensor([len(r['token_ids']) for r in items],device=device)
        n=int(lengths.max());tokens=torch.full((len(items),n),self.pad,device=device,dtype=torch.long);weights=torch.zeros((len(items),n),device=device)
        masks={c:torch.zeros((len(items),n),device=device,dtype=torch.bool) for c in CATEGORIES}
        for i,r in enumerate(items):
            k=len(r['token_ids']);tokens[i,:k]=torch.tensor(r['token_ids'],device=device);weights[i,:k]=torch.tensor(r['actual_weights'],device=device)
            for j,cats in enumerate(r['categories']):
                for c in cats:masks[c][i,j]=True
        return tokens,lengths,weights,masks
    def token_loss(self,raw,rows):
        from fairseq2.nn.padding import PaddingMask
        tok,lens,w,masks=self.batch(rows)
        h,_=self.model.decode(tok[:,:-1],PaddingMask(lens-1,tok.shape[1]-1),raw[:,None,:],None)
        flat=h.reshape(-1,h.shape[-1]);target=tok[:,1:].reshape(-1);loss=[]
        for i in range(0,len(flat),32):
            logits=self.model.project(flat[i:i+32][None],None).logits[0]
            loss.append(F.cross_entropy(logits,target[i:i+32],reduction='none',ignore_index=self.pad))
        return torch.cat(loss).reshape(tok.shape[0],-1),w[:,1:],{c:m[:,1:] for c,m in masks.items()}
    def weighted_ce(self,raw,rows,policy='critical',return_details=False):
        nll,w,cat=self.token_loss(raw,rows)
        if policy=='ordinary':w=(w>0).float()
        elif policy!='critical':raise ValueError('Unknown CE policy')
        ce=(nll*w).sum()/w.sum().clamp_min(1)
        return (ce,nll,w,cat) if return_details else ce
