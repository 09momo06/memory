"""Single-card sequential runner. R must name a new Step 1.2b run."""
import fcntl,subprocess,sys,time,os
from pathlib import Path
from common import RUN,ROOT,write,read

def execute(name,script,*args):
    write('status.json',dict(stage=name,status='RUNNING',time=time.time()))
    with (RUN/(name+'.log')).open('a') as stream:
        code=subprocess.call([sys.executable,'-Bu',script,*args],stdout=stream,stderr=subprocess.STDOUT,
                             env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    if code:
        write('status.json',dict(stage=name,status='FAIL',code=code))
        raise RuntimeError((RUN/(name+'.log')).read_text()[-1000:])

def main():
    assert Path(sys.prefix).resolve()==ROOT/'.conda/envs/dmem_dlm'
    from assets import link_references
    link_references()
    if not (RUN/'cpu_tests.json').exists(): execute('cpu_tests','test_contracts.py')
    for kind in ('flow12','flow6'):
        if not (RUN/(kind+'.json')).exists() or read(kind+'.json')['step']<20000:
            execute(kind,'train_stage2.py',kind)
    if not (RUN/'evaluation.json').exists(): execute('evaluate','evaluate.py')
    execute('report','report.py')
    assert read('verified.json')['run']==RUN.name
    write('status.json',dict(stage='Step 1.2b',status='PASS',time=time.time()))

if __name__=='__main__':
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
