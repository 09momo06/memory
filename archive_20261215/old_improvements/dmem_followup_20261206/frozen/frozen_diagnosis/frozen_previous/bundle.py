"""Package saved results and code only. No model calls; no neural weights."""
import argparse,hashlib,json,tarfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);p.add_argument('--run-dir',required=True);a=p.parse_args()
    root=Path(a.project_root);run=Path(a.run_dir);archive=run/'a2_generalization_review.tar.gz'
    assert run.resolve().is_relative_to((root/'runs/a2_generalization').resolve())
    assert not archive.exists(),'Preserve existing review archive'
    allowed={'.py','.sh','.md','.json','.jsonl','.csv','.png','.log','.npy'}
    files=[]
    for base in [root/'improvements/a2_generalization_20261130',run]:
        for f in sorted(base.rglob('*')):
            if f.is_file() and f.suffix in allowed and not any(x in f.relative_to(base).parts for x in ['cache','tmp','__pycache__']):files.append(f)
    assert not any(f.suffix in ['.pt','.pth','.bin','.safetensors'] for f in files)
    manifest={str(f.relative_to(root)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in files}
    manifest_path=run/'review_file_manifest.json';manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for f in files+[manifest_path]:tar.add(f,arcname=str(f.relative_to(root)),recursive=False)
    with tarfile.open(archive) as tar:
        members=tar.getmembers();assert len(members)==len(files)+1
        assert not any(Path(x.name).suffix in ['.pt','.pth','.bin','.safetensors'] for x in members)
        assert all(not x.name.startswith('/') and '..' not in Path(x.name).parts for x in members)
    result=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(members),neural_weights_included=False,manifest=str(manifest_path),note='Includes all run stages, failed CPU summary attempt, all predictions and token weights; checkpoints remain local.')
    (run/'review_bundle.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));(run/'a2_generalization_review.tar.gz.sha256').write_text(result['sha256']+'  '+archive.name+'\n');print(json.dumps(result))
if __name__=='__main__':main()
