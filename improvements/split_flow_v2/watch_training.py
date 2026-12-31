"""CPU-only completion check when an external process owns the training writer lock."""
from common import *
import fcntl
with (RUN/'train_writer.lock').open('r') as handle:
    fcntl.flock(handle,fcntl.LOCK_SH)
    info=read('training.json')
    print(info['step'],info['best_step'])
    assert info['step']==24000 and len(info['history'])==12
