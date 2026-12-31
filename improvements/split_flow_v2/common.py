import os
import json
import csv
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data'
RUN = Path(os.environ['R']).resolve()
assert RUN.parent == ROOT/'runs/split_flow_v2'
PRIOR=ROOT/'runs/tree_diff/20261224_112747'
OLD=ROOT/'runs/tree_diff/20261224_230542'
FLOW=ROOT/'runs/tree_diff/20261226_221603'
PREV=ROOT/'runs/tree_retrieval/20261227_190712'
assert RUN.name > OLD.name and __debug__
CACHE = ROOT/'.cache/models/sonar_hf'
COUNTS = {'train': (8870,454144), 'valid': (253,12896), 'test': (10,13536)}


def write(path, obj):
    path = RUN/path
    assert path.parent.resolve().is_relative_to(RUN) and not path.is_symlink()
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def read(path):
    return json.loads((RUN/path).read_text())


def load(split):
    assert (DATA/'BACKEND').read_text().strip()=='sonar'
    with (DATA/f'{split}_convs.jsonl').open() as f:
        convs = [json.loads(line) for line in f]
    sentences = json.loads((DATA/f'{split}_sents.json').read_text())
    x = np.load(DATA/f'{split}_emb.npy', mmap_mode='r')
    assert (len(convs),len(sentences)) == COUNTS[split]
    assert x.dtype==np.float32 and x.shape==(len(sentences),1024)
    assert [t for conv in convs for t in conv]==sentences
    return x, sentences, np.cumsum([0]+list(map(len,convs)))


def select_gpu(task):
    min_mib={'activation_test':35840,'probe':13000,'train':24000,'router':30000,'qa':36000}.get(task,24000)
    while True:
        raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'],text=True)
        free,idx=max((int(m),int(i)) for i,m in csv.reader(raw.splitlines()))
        if free>=min_mib:
            break
        print(time.ctime(),task,"waiting without CUDA",free,"MiB free",flush=True)
        time.sleep(90)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(idx),CUDA_DEVICE_ORDER='PCI_BUS_ID')
    import torch
    assert torch.cuda.device_count()==1 and 'H800' in torch.cuda.get_device_name()
    write(task+'_gpu.json',dict(snapshot=raw,selected=idx,free_mib=free))
    print(task,idx,free,flush=True)
    return 'cuda:0'
