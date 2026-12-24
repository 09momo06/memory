import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
CACHE = ROOT / '.cache/models'
PUBLIC_MODELS = Path('/mnt/disk1/hf_models')
MODEL_PATHS = {'base': PUBLIC_MODELS/'LLaDA-8B-Instruct',
               'reader': PUBLIC_MODELS/'Qwen2.5-7B-Instruct'}
BASE = 'GSAI-ML/LLaDA-8B-Instruct'
READER = 'Qwen/Qwen2.5-7B-Instruct'
SEED = 42
K, WIDTH, DEPTH, BEAM = 24, 1024, 3, 2
FILES = ['test_sents.json', 'locomo_qa_blocks.jsonl', 'locomo_block_time.json',
         'train_convs.jsonl', 'valid_convs.jsonl']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def hashes():
    return {'data/' + name: sha(DATA / name) for name in FILES}


def save(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def dump(path, records):
    with path.open('w') as f:
        for row in records:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def table(path, records):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def environment(run):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HOME=str(CACHE/'hf'), MODELSCOPE_CACHE=str(CACHE),
                      XDG_CACHE_HOME=str(CACHE/'xdg'), MPLCONFIGDIR=str(run/'mpl'),
                      TMPDIR=str(run), TOKENIZERS_PARALLELISM='false',
                      PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
                      TRITON_CACHE_DIR=str(CACHE/'triton'), CUDA_CACHE_PATH=str(CACHE/'cuda'))


def device(run, task):
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    available = {int(i):int(m) for i,m in csv.reader(raw.splitlines())}
    free,idx = max((m,i) for i,m in available.items())
    preference = {}
    # This run's operator requested an idle GPU 1 for subsequent evaluation workers.
    if run.name=='20261217_164150' and task in ('reader','stream','stream_reader') and 1 in available:
        usage = subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used,utilization.gpu',
                                         '--format=csv,noheader,nounits'],text=True).strip()
        processes = subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid',
                                             '--format=csv,noheader,nounits'],text=True).strip()
        used,util = (x.strip() for x in usage.split(','))
        idle = (not processes and used.isdigit() and int(used)<1024 and util=='0'
                and available[1]>=16384)
        preference = dict(preferred_gpu=1,preferred_idle=idle,usage_mib_percent=usage,
                          compute_process_count=len(processes.splitlines()))
        if idle:
            free,idx = available[1],1
    mode = 'bf16' if free >= 32768 else 'nf4' if free >= 16384 else 'blocked'
    item = dict(task=task, at=time.time(), snapshot=raw, index=idx, free_mib=free,
                mode=mode, gradient_checkpointing=mode != 'blocked',**preference)
    path = run/'device_config.json'
    save(path, (read(path) if path.exists() else []) + [item])
    if mode == 'blocked':
        raise RuntimeError('BLOCKED_INSUFFICIENT_GPU_VRAM' if free < 15360
                           else 'GPU below specified NF4 minimum of 16 GiB')
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(idx))
    return mode == 'nf4'
