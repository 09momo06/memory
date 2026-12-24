"""A write/read boundary shared by reserved-root and query evaluation.
Only serialized bytes, shared configuration and model weights cross into the reader.
"""
import hashlib,collections
import numpy as np
import torch
from .common import *
from . import layout_codec
from .sidecar import extract,select,serialize,deserialize,repair
from .slots import rewrite_root

def configuration(spec,device='cpu'):
    if spec.get('global_layout_path'):
        assert sha(Path(spec['global_layout_path']))==spec['global_layout_sha256'];idx=layout_codec.load(Path(spec['global_layout_path']).read_bytes());return idx,layout_codec.mask(idx,device)
    widths=tuple(spec['widths']);return widths,mask(widths,device=device)

def unpack_semantic(blob,spec):
    n=spec['semantic_bytes'];conf,_=configuration(spec)
    return layout_codec.unpack(blob[:n],1,conf) if spec.get('global_layout_path') else unpack(blob[:n],1,conf)

@torch.no_grad()
def write_memory(spec,source_rows,original_u,tf,encoder=None):
    assert len(source_rows)==64;cap=spec.get('field_cap',0);selected=[];dropped=[];qualified=False;u=original_u
    if spec.get('write_encoding')=='protected_slots':
        encoded,selected,dropped,info=rewrite_root(source_rows,spec['semantic_bytes'],cap);qualified=info['qualified']
        if qualified:
            assert encoder is not None;unique=list(dict.fromkeys(r['ref'] for r in encoded));raw=encoder.predict(unique,source_lang='eng_Latn',batch_size=16).float();table={s:raw[i] for i,s in enumerate(unique)};raw=torch.stack([table[r['ref']] for r in encoded]);u=tf.to_u(raw).reshape(1,64,1024)
    elif cap:
        fields=[]
        for slot,row in enumerate(source_rows):
            fs,_=extract(row['ref']);fields.extend(dict(f,slot=slot) for f in fs)
        # Selection depends on actual encoded length; the SHA binding has fixed8byte length.
        _,selected,dropped=select(bytes(spec['semantic_bytes']),fields,cap,spec['field_mode']=='roles')
    conf,_=configuration(spec);a=u.detach().cpu().numpy().reshape(1,4,16,1024);semantic=layout_codec.pack(a,conf) if spec.get('global_layout_path') else pack(a,conf);assert len(semantic)==spec['semantic_bytes']
    fields=serialize(semantic,selected,spec['field_mode']=='roles') if cap else b'';blob=semantic+fields;assert len(fields)<=cap and len(blob)<=32768
    # A deployed reader receives the bytes below, never source_rows or the selected list.
    return blob,dict(actual_bytes=len(blob),semantic_bytes=len(semantic),field_bytes=len(fields),fields_selected=len(selected),fields_dropped=len(dropped),slots_qualified=qualified,sha256=hashlib.sha256(blob).hexdigest())

def load_model(spec,device):
    assert sha(Path(spec['checkpoint']))==spec['checkpoint_sha256'];ck=torch.load(spec['checkpoint'],map_location=device,weights_only=False);model=build('A2-V',ck['config']['model']).to(device).eval();model.load_state_dict(ck['model']);model.requires_grad_(False);return model

class Memory:
    def __init__(self,blob,spec,device,tf):
        self.blob=blob;self.spec=spec;self.semantic=blob[:spec['semantic_bytes']];self.payload=blob[spec['semantic_bytes']:];assert len(blob)<=32768
        self.root=torch.tensor(unpack_semantic(blob,spec),device=device);_,self.obs=configuration(spec,device);self.tf=tf
        self.fields,self.field_stats=deserialize(self.semantic,self.payload) if self.payload else ([],{})
    @torch.no_grad()
    def restore(self,model):
        p=model(self.root,self.obs);assert float((p-self.root).masked_select(self.obs.expand_as(p)).abs().max())==0.;return self.tf.from_u(p)[0]
    @torch.no_grad()
    def decode(self,bridge,raw,leaves):
        texts=['']*64
        for leaf in leaves:
            assert 1<=leaf<=4;start=(leaf-1)*16;hs=bridge.pipeline.predict(raw[start:start+16].float(),target_lang='eng_Latn',batch_size=16,max_seq_len=128,beam_size=5);texts[start:start+16]=hs
        corrected=repair(self.semantic,self.payload,texts)[0] if self.payload else texts
        # Empty unvisited sentences remain empty: records do not synthesize their text.
        assert all(not corrected[i] for i in range(64) if i//16+1 not in leaves)
        return corrected,texts

def node_count(leaves):
    nodes={0}
    for leaf in leaves:nodes|={1 if leaf<=2 else 2,leaf+2}
    return len(nodes)
