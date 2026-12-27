"""Read-only reuse manifest. Never link a writable output name."""
import hashlib,os
from common import RUN,OLD,read,write

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<22),b''): h.update(chunk)
    return h.hexdigest()

def link_references():
    assert read(OLD/'status.json')['status']=='PASS'
    for folder in ('samples','checkpoints','figures'): (RUN/folder).mkdir(exist_ok=True)
    files=['pca.pt','kl.pt','trees','linear.json','w_train.npy','stage1.json','stage1_gate.json',
           'stage1_audit.json','step0_haar.json','det12.json','assets.json','basis.json','basis_crosscheck.json',
           'checkpoints/best_haar_tree.pt','checkpoints/det12.pt']
    for s in ('test','valid'):
        for d in range(8,0,-1):
            for v in ('linear','base','base_chrono','base_random','det'):
                files.append(f'samples/{s}_D{d}_{v}.json')
    for name in files:
        src,dst=OLD/name,RUN/name
        assert src.exists()
        if not dst.exists():
            dst.symlink_to(os.path.relpath(src,dst.parent))
        assert dst.is_symlink() and dst.resolve()==src.resolve()
    manifest={name:digest(OLD/name) for name in files if name!='trees'}
    for path in sorted((OLD/'trees').glob('*.npz')):
        manifest[str(path.relative_to(OLD))]=digest(path)
    if (RUN/'reuse.json').exists(): assert read('reuse.json')['sha256']==manifest
    write('reuse.json',dict(source=OLD.name,sha256=manifest))
if __name__=='__main__':link_references()
