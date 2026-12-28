"""Run the identical fp16 teacher on CPU while all H800s are busy."""
from bge_cache import *
def main():
    e=Encoder('cpu')
    for split in ('valid','train'):
        file=RUN/f'bge_{split}.npy'
        if file.exists(): continue
        text=json.loads((DATA/f'{split}_sents.json').read_text())
        ids=sorted(range(len(text)),key=lambda i:len(text[i]))
        array=np.empty((len(text),1024),np.float16)
        for i in range(0,len(ids),512):
            if (RUN/'bge_gpu.json').exists() or file.exists(): return
            b=ids[i:i+512]
            array[b]=e([text[j] for j in b])
            if i%5120==0: print('cpu',split,i,time.ctime())
        tmp=file.with_suffix('.cpu.npy')
        np.save(tmp,array)
        if not (RUN/'bge_gpu.json').exists(): tmp.replace(file)
if __name__=='__main__': main()
