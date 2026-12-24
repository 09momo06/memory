"""Resumable stage coordinator, one active CUDA child at a time."""
import os
import sys
import time
from pathlib import Path
import subprocess
import fcntl
from common import ROOT,RUN,COUNTS,read,write
from train import KINDS

CODE=Path(__file__).parent.resolve()


def execute(stage,file,*args):
    write('status.json',dict(stage=stage,status='RUNNING',started=time.time(),pid=os.getpid()))
    with (RUN/(stage+'.log')).open('a') as f:
        print(time.ctime(),stage,flush=True)
        code=subprocess.call([sys.executable,'-Bu',str(CODE/file),*args],cwd=ROOT,
                stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    if code:
        write('status.json',dict(stage=stage,status='FAIL',exit=code))
        raise RuntimeError((RUN/(stage+'.log')).read_text()[-1500:])


def main():
    assert Path(sys.prefix).resolve()==ROOT/'.conda/envs/dmem_dlm'
    from topic_chunker import gate
    gate(read('chunk_stats.json'))
    assert 'CPU GATE PASS' in (RUN/'topic.log').read_text()
    if not (RUN/'step0_sonar_check.json').exists() or 'decoded' not in read('step0_sonar_check.json'):
        execute('step0','sonar_codec.py')
    ck=read('step0_sonar_check.json')
    assert ck['aligned'] and len(ck['decoded'])==32 and ck['rougeL']>0
    import numpy as np
    norm=np.load(RUN/'sonar_norm_stats.npz')
    assert np.allclose(norm['pad']*norm['sigma']+norm['mu'],np.load(RUN/'empty.npy'),atol=1e-5)
    for kind in KINDS:
        status=RUN/(kind+'_status.json')
        if not status.exists() or read(status)['step']<40000:
            execute(kind,'train.py',kind)
        assert read(status)['phase_b']==20000
    if not (RUN/'evaluation_done.json').exists():
        execute('evaluate','evaluate.py')
    execute('report','report.py')
    assert read('verified.json')['run']==RUN.name
    write('status.json',dict(stage='Step 1.1',status='PASS',finished=time.time()))


if __name__=='__main__':
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
