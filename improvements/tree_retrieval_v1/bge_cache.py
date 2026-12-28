from common import *
import torch
from torch.nn import functional as F

class Encoder:
    def __init__(self,device):
        from transformers import AutoTokenizer,AutoModel
        path='/mnt/disk1/hf_models/bge-m3'
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float16).eval().requires_grad_(False).to(device)
        self.device=device
    @torch.no_grad()
    def __call__(self,text):
        order=sorted(range(len(text)),key=lambda i:len(text[i]))
        out=np.empty((len(text),1024),np.float16)
        for i in range(0,len(text),512):
            ids=order[i:i+512]
            x=self.tok([text[j] for j in ids],padding=True,truncation=True,max_length=8192,return_tensors='pt')
            batch=min(512,max(1,48000//x.input_ids.size(1)))
            for k in range(0,len(ids),batch):
                y=self.model(**{key:t[k:k+batch].to(self.device) for key,t in x.items()}).last_hidden_state[:,0].float()
                out[ids[k:k+batch]]=F.normalize(y).cpu().numpy()
            if i%51200==0: print(time.ctime(),i,len(text))
        assert np.isfinite(out).all() and np.allclose(np.linalg.norm(out.astype('f'),axis=1),1,atol=.001)
        return out

if __name__=='__main__':
    encode=Encoder(select_gpu('bge'))
    for split in ['train','valid']:
        fname=RUN/f'bge_{split}.npy'
        if not fname.exists():
            vec=encode(json.loads((DATA/f'{split}_sents.json').read_text()))
            assert len(vec)==COUNTS[split][1]
            np.save(fname,vec)
            print(split,vec.shape,time.ctime())
