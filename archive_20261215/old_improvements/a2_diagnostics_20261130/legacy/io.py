import contextlib, hashlib, json, os, subprocess, sys, time, uuid
from pathlib import Path
import numpy as np

def read(path):
    with open(path) as f: return json.load(f)

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f: json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)

def lines(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda:f.read(8*1024*1024), b''): h.update(c)
    return h.hexdigest()

def latest(run, stage):
    paths = sorted((Path(run)/stage).glob('*/status.json'))
    if not paths: raise RuntimeError(f'Prerequisite missing: {stage}')
    last = paths[-1]
    if read(last)['status'] != 'PASS': raise RuntimeError(f'Prerequisite failed: {last}')
    return last.parent

class Tee:
    def __init__(self, stream, log): self.stream,self.log = stream,log
    def write(self, s): self.stream.write(s); self.log.write(s); self.log.flush()
    def flush(self):
        self.stream.flush()
        if not self.log.closed:self.log.flush()
    def close(self): self.flush()
    @property
    def closed(self): return self.log.closed
    def isatty(self): return False

class Context:
    def __init__(self,a):
        self.root,self.data,self.run = map(Path,(a.project_root,a.data_root,a.run_dir))
        self.device,self.stage = a.device,a.stage
        if not self.root.is_dir() or not self.data.is_dir(): raise ValueError('Missing project/data')
        if self.run.resolve() in [self.root.resolve(), self.data.resolve()]: raise ValueError('Unsafe output')
        if not self.run.resolve().is_relative_to((self.root/'runs/dmem_v3').resolve()): raise ValueError('run-dir must be under PROJECT/runs/dmem_v3')
        self.run.mkdir(parents=True,exist_ok=True)
        self.attempt = time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
        self.out = self.run/self.stage/self.attempt; self.out.mkdir(parents=True)
        self.started=time.time(); self.config_path=a.config
        write(self.out/'code_manifest.json',{str(p.relative_to(self.root)):sha(p) for p in (self.root/'improvements/dmem_v3').rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md')})
        self.config=read(a.config) if a.config else None
    def prereq(self,s): return latest(self.run,s)
    def finish(self,status,detail):
        result={'stage':self.stage,'attempt':self.attempt,'status':status,'detail':detail,'start_epoch':self.started,'end_epoch':time.time(),'command':sys.argv,'working_directory':str(Path.cwd()),'device':self.device,'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'config':self.config_path}
        write(self.out/'status.json',result)
        with open(self.run/'manifest.jsonl','a') as f:f.write(json.dumps(result)+'\n')
        with open(self.run/'RUNLOG_DMEM_V3.md','a') as f:
            f.write(f'\n## {self.stage} / {self.attempt}\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(result,ensure_ascii=False),flush=True)
