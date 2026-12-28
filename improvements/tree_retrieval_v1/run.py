"""Serial pipeline with strict stage boundaries. Child exit releases CUDA allocations."""
from common import *
import sys,fcntl

def checked(name,cmd):
    print(time.ctime(),name,cmd)
    with (RUN/(name+'.log')).open('a') as out:
        subprocess.run([sys.executable,'-Bu',*cmd.split()],stdout=out,stderr=subprocess.STDOUT,check=True)

def ready(f):
    return (RUN/f).is_file()

def main():
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not ready('contracts_cpu_full.json'): checked('tests','test_contracts.py')
        if not all(ready(f'bge_{s}.npy') for s in ('train','valid')): checked('bge','bge_cache.py')
        if not ready('contracts_cuda_full.json'): checked('tests','test_contracts.py cuda')
        for name in ('router','sonar'):
            file=name+'.json'
            if not ready(file) or len(read(file)['history'])!=6:
                checked(name,'train_router.py '+name)
            assert read(file)['pass'] and read(file)['history'][-1]['step']==12000
        if not ready('locked.json'): checked('dev','evaluate_retrieval.py dev')
        if not ready('retrieval_done.json'): checked('retrieval','evaluate_retrieval.py eval')
        if not ready('qa_done.json'): checked('qa','evaluate_qa.py')
        checked('report','report.py')
        print('verified',read('verified.json'))
if __name__=='__main__': main()
