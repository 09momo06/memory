import tarfile,platform
import torch
from .common import *

def execute(ctx):
    latest(ctx.run,'finalize');state=read(ctx.run/'current_state.json');archive=ctx.run/f'instance_diversity_review_{ctx.out.name}.tar.gz'
    allowed={'.py','.md','.sh','.json','.jsonl','.csv','.log','.png','.npy','.fp16'};files=[]
    for base in [ctx.root/'improvements/a2_instance_diversity_20261201',ctx.run]:
        for f in sorted(base.rglob('*')):
            if f.is_file() and f != ctx.run/'review_bundle.json' and f.suffix in allowed and not any(p in f.relative_to(base).parts for p in ['cache','tmp','__pycache__']):files.append(f)
    manifest={str(f.relative_to(ctx.root)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files};write(ctx.out/'file_manifest.json',manifest)
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for f in files+[ctx.out/'file_manifest.json']:tar.add(f,arcname=str(f.relative_to(ctx.root)),recursive=False)
    with tarfile.open(archive) as tar:
        members=tar.getmembers();assert len(members)==len(files)+1 and not any(Path(m.name).suffix in ['.pt','.pth','.bin','.safetensors'] for m in members)
    out=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(members),neural_weights_included=False,actual_training_updates=state['updates'],state=state['status'],python=platform.python_version(),torch=torch.__version__)
    (ctx.run/'review_bundle.json').write_text(json.dumps(out,indent=2));(ctx.run/(archive.name+'.sha256')).write_text(out['sha256']+'  '+archive.name+'\n');return out
