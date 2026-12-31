"""Serial, fail-closed orchestration. A child exits after each real GPU job."""
from common import *
import fcntl,sys

def step(log,cmd):
    print(time.ctime(),cmd)
    with (RUN/f'{log}.log').open('a') as f:
        subprocess.run([sys.executable,'-Bu',*cmd.split()],stdout=f,stderr=subprocess.STDOUT,check=True)

def ready(path):
    return (RUN/path).exists()

def pipeline():
    if not ready('augmentation.json'): step('prep','augment_msc.py')
    if not ready('contracts.json'):step('tests','test_contracts.py')
    if not ready('aug_sal.json'):step('token','tokenize_msc.py')
    if not ready('aug_w_train.npy'):step('prep','augment_msc.py encode')
    if not ready('aug_order.npy'):step('prep','aug_tree.py')
    if not ready('probe.json') or read('probe.json')['ce']>=.45:step('probe','sonar_loss.py')
    if not ready('training.json') or read('training.json')['step']!=24000:step('train','train_split_flow.py')
    assert len(read('training.json')['history'])==12
    if not ready('calibration.json'):step('calibration','evaluate_depth.py calibration')
    if not ready('router.json') or len(read('router.json')['history'])<6:step('router','train_router.py')
    assert read('router.json')['pass']
    if not ready('locked.json'):step('dev','evaluate_retrieval.py dev')
    if not ready('depth.json'):step('depth','evaluate_depth.py depth')
    if not ready('v2_done.json'):step('retrieval','evaluate_retrieval.py eval')
    if not ready('retrieval_done.json'):step('legacy','legacy_reference.py')
    if not ready('qa_done.json'):step('qa','evaluate_qa.py')
    step('report','report.py')
    print(read('verified.json'))

if __name__=='__main__':
    with (RUN/'pipeline.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pipeline()
