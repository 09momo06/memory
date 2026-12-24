import tarfile,json,platform,os
from pathlib import Path
import torch
from .common import *

def execute(ctx):
    summary=latest(ctx.run,'summarize');archive=ctx.run/'a2_failure_diagnosis_review.tar.gz'
    assert not archive.exists(),'Preserve existing archive'
    write(ctx.out/'runtime.json',dict(python=platform.python_version(),torch=torch.__version__,torch_cuda_build=torch.version.cuda,CUDAVISIBLE=os.environ.get('CUDA_VISIBLE_DEVICES'),actual_inference_device=read(latest(ctx.run,'decode')/'completion.json')['device'],actual_training_updates=0,all_stage_statuses=[read(p) for s in ['prepare','encode','recover','decode','summarize'] for p in (ctx.run/s).glob('*/status.json')],new_training_checkpoints=[str(p) for p in ctx.run.rglob('*.pt')]))
    assert not list(ctx.run.rglob('*.pt'))
    allowed={'.py','.sh','.md','.html','.json','.jsonl','.csv','.png','.log','.npy','.fp16'};files=[]
    for base in [ctx.root/'improvements/a2_failure_diagnosis_20261201',ctx.run]:
        for f in sorted(base.rglob('*')):
            if f.is_file() and f.suffix in allowed and not any(x in f.relative_to(base).parts for x in ['cache','tmp','__pycache__']):files.append(f)
    manifest={str(f.relative_to(ctx.root)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files};write(ctx.out/'file_manifest.json',manifest)
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for f in files+[ctx.out/'file_manifest.json']:tar.add(f,arcname=str(f.relative_to(ctx.root)),recursive=False)
    with tarfile.open(archive) as tar:
        members=tar.getmembers();assert len(members)==len(files)+1
        assert not any(Path(m.name).suffix in ['.pt','.pth','.safetensors','.bin'] for m in members)
        assert all(not m.name.startswith('/') and '..' not in Path(m.name).parts for m in members)
    info=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(members),neural_weights_included=False,report=str(summary/'report.md'),training_updates=0)
    write(ctx.run/'review_bundle.json',info);(ctx.run/(archive.name+'.sha256')).write_text(info['sha256']+'  '+archive.name+'\n');return info
