"""Frozen diagnostic span policy; no truncation, vectorized microbatch padding."""
import numpy as np
import torch
from .frozen_diag.bridge import DiagnosticBridge
from .frozen_diag.spans import CATEGORIES

class Bridge(DiagnosticBridge):
    def __init__(self,device):
        super().__init__(device)
        self.token_limit=int(self.model.max_target_seq_len)+1
    def inspect(self,row):
        # The inherited implementation capped at 512. Pre-audit checks lengths; allow the decoder's actual range.
        text=row['ref']
        if hasattr(self,'_precomputed_by_text') and text in self._precomputed_by_text:return self._precomputed_by_text[text]
        key=(text,tuple(row.get('entities',[])))
        if key in self.inspections:return self.inspections[key]
        from .frozen_diag.spans import typed_spans,token_offsets
        seq=self.encoder(text);prefix=len(self.encoder.prefix_indices);suffix=len(self.encoder.suffix_indices)
        if len(seq)>self.token_limit:raise ValueError(f'Unsupported exact token length {len(seq)}; no silent truncation')
        tokens=[self.tokenizer._model.index_to_token(int(i)) for i in seq]
        offsets,diffs=token_offsets(tokens[prefix:len(seq)-suffix],text);spans=typed_spans(row)
        _,base=self.tokenize(text,row.get('spans'),max_tokens=self.token_limit,span_policy='full_critical_spans')
        assert len(base)==len(seq)
        weights=base.clone();categories=[[] for _ in seq];char_offsets=[[] for _ in seq]
        for j,positions in enumerate(offsets,prefix):
            cats=sorted({s['category'] for s in spans if any(s['start']<=p<s['end'] for p in positions)})
            categories[j]=cats;char_offsets[j]=positions
            if cats:weights[j]=5.
        weights[:prefix]=0;weights[-suffix:]=1
        result=dict(ref=text,char_spans=spans,token_ids=seq.tolist(),tokens=tokens,legacy_repaired_weights=base.tolist(),actual_weights=weights.tolist(),categories=categories,char_offsets=char_offsets,alignment_differences=diffs,prefix_tokens=prefix,suffix_tokens=suffix)
        self.inspections[key]=result
        return result
    def batch(self,rows,device=None):
        device=device or self.device;items=[self.inspect(r) for r in rows];lengths=np.array([len(r['token_ids']) for r in items],dtype=np.int64);n=int(lengths.max())
        tokens=np.full((len(items),n),self.pad,np.int64);weights=np.zeros((len(items),n),np.float32);masks={c:np.zeros((len(items),n),bool) for c in CATEGORIES}
        for i,r in enumerate(items):
            k=len(r['token_ids']);tokens[i,:k]=r['token_ids'];weights[i,:k]=r['actual_weights']
            for j,cats in enumerate(r['categories']):
                for c in cats:masks[c][i,j]=True
        return torch.as_tensor(tokens,device=device),torch.as_tensor(lengths,device=device),torch.as_tensor(weights,device=device),{c:torch.as_tensor(m,device=device) for c,m in masks.items()}
