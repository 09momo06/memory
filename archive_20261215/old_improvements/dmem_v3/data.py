import hashlib, json
from pathlib import Path
import numpy as np
import torch
from .io import read,write,lines,latest

def groups(meta,shuffle=False):
    out=[]
    for i,(ci,bi) in enumerate(meta):
        if bi%4 or i+3>=len(meta):continue
        part=meta[i:i+4]
        if np.all(part[:,0]==ci) and np.array_equal(part[:,1],np.arange(bi,bi+4)):out.append([i,i+1,i+2,i+3])
    out=np.asarray(out,dtype=np.int64)
    if len(out) and shuffle:out=out[np.random.RandomState(0).permutation(len(out))]
    return out.reshape(-1,4)

class Corpus:
    def __init__(self,data,split):
        self.data,self.split=data,split
        self.x=np.load(data/f'{split}_x.npy',mmap_mode='r')
        self.emb=np.load(data/f'{split}_emb.npy',mmap_mode='r')
        self.meta=np.load(data/f'{split}_meta.npy')
        self.sents=read(data/f'{split}_sents.json')
        self.groups=groups(self.meta,split=='test')
        assert len(self.sents)==len(self.x)*16==len(self.emb)
        self.speakers={}
        for b,(ci,_) in enumerate(self.meta):
            self.speakers.setdefault(int(ci),set()).update(s.split(': ',1)[0] for s in self.sents[b*16:(b+1)*16] if ': ' in s)
    def raw_groups(self,g,device):
        y=torch.tensor(np.array(self.x[g],dtype=np.float32),device=device)
        return y.reshape(-1,64,1024)
    def rows(self,g):
        return [dict(split=self.split,group_id=int(self.meta[blocks[0],0])*100000+int(self.meta[blocks[0],1]),conversation_id=int(self.meta[b,0]),block=int(b),position=i,sentence_index=int(b*16+i),leaf=k+1,ref=self.sents[b*16+i],speaker_set=sorted(self.speakers[int(self.meta[b,0])])) for blocks in g for k,b in enumerate(blocks) for i in range(16)]

WORDS=['Alden','Brina','Cevin','Doria','Elnor','Faron','Gavri','Helvi','Ivara','Joren','Kelvi','Lunor']
PLACES=['Veldora','Mirelia','Torvane','Quenora','Braxley','Yarven']

def controlled(split,n,seed=731):
    # Disjoint surface templates AND entity pools; related fact families across splits.
    offsets={'train':0,'valid':1,'test':2}; off=offsets[split]
    rng=np.random.default_rng(seed+off)
    rows=[]
    for i in range(n):
        a=WORDS[off*4+i%4]+chr(65+i%26); b=WORDS[off*4+(i+1)%4]+chr(65+(i+3)%26)
        p=PLACES[off*2+i%2]; value=str(int(rng.integers(21,900)))
        code=f'{chr(65+off)}{rng.integers(1000,9999)}Q{chr(65+i%26)}'
        kind=i%6
        templates=[
          [f'{a} paid {b} {value} dollars in {p}.',f'{a} sent {value} dollars to {b} in {p}.',f'{a} transferred {value} dollars to {b} while in {p}.'],
          [f'{a} did not visit {p}.',f'{a} never traveled to {p}.',f'{a} has not been to {p}.'],
          [f'The booking code for {a} is {code}.',f'{a} has reservation identifier {code}.',f'{a} uses confirmation number {code}.'],
          [f'{a} gave {b} {value} kg of rice.',f'{a} delivered {value} kg of rice to {b}.',f'{b} received {value} kg of rice from {a}.'],
          [f'{a} moved the meeting from June 12 to July 18.',f'{a} changed the appointment from August 11 to September 19.',f'{a} rescheduled the visit from October 13 to November 21.'],
          [f'{b} borrowed {value} euros from {a}.',f'{a} lent {b} {value} euros.',f'{b} owes {a} {value} euros.']]
        text='Narrator: '+templates[kind][off]
        facts=dict(subject=a,object=b if kind in (0,3,5) else None,relation=['payment','negated_visit','identifier','rice_transfer','date_revision','debt'][kind],value=value if kind in (0,3,5) else code if kind==2 else None,place=p if kind in(0,1) else None,negated=kind==1,old_date=['June 12','August 11','October 13'][off] if kind==4 else None,new_date=['July 18','September 19','November 21'][off] if kind==4 else None)
        entities=[a]+([b] if kind in(0,3,5) else [])+([p] if kind in(0,1) else [])
        spans=[]
        import re
        for token in entities+[facts['value'],facts['old_date'],facts['new_date']]:
            if token:
                spans.extend([list(m.span()) for m in re.finditer(re.escape(token),text)])
        rows.append(dict(split='controlled_'+split,group_id=i//64,conversation_id=i//64,sentence_index=i,leaf=i%64//16+1,position=i%16,ref=text,facts=facts,entities=entities,spans=spans,template_id=f'{split}_{kind}',generation_seed=seed+off,speaker_set=['Narrator']))
    return rows
