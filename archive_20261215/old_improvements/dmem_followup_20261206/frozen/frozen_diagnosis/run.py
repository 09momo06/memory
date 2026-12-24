import argparse,contextlib,sys,time,traceback,uuid
from pathlib import Path
from types import SimpleNamespace
from .common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','encode','recover','decode','summarize','bundle'],required=True);p.add_argument('--project-root',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');p.add_argument('--threads',type=int,default=16);p.add_argument('--reuse-decoded-from')
    a=p.parse_args();root=Path(a.project_root);run=Path(a.run_dir)
    assert run.resolve().is_relative_to((root/'runs/a2_failure_diagnosis').resolve())
    run.mkdir(parents=True,exist_ok=True);(run/'logs').mkdir(exist_ok=True)
    out=run/a.stage/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
    ctx=SimpleNamespace(root=root,data=root/'data',run=run,out=out,device=a.device,threads=a.threads,reuse_decoded_from=a.reuse_decoded_from)
    import torch;torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    write(out/'source_manifest.json',{str(f.relative_to(root)):sha(f) for f in (root/'improvements/a2_failure_diagnosis_20261201').rglob('*') if f.is_file() and f.suffix in ['.py','.md','.sh','.json']})
    start=time.time()
    with open(run/'logs'/f'{a.stage}_{out.name}.log','x') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            module=__import__(__package__+'.'+a.stage,fromlist=['execute']);detail=module.execute(ctx);status='PASS'
        except Exception as e:traceback.print_exc();detail=str(e);status='FAIL'
        info=dict(stage=a.stage,status=status,detail=detail,start_epoch=start,end_epoch=time.time(),command=sys.argv,device=a.device,threads=a.threads)
        write(out/'status.json',info)
        with open(run/'manifest.jsonl','a') as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
        print(json.dumps(info,ensure_ascii=False),flush=True)
    return 0 if status=='PASS' else 1
if __name__=='__main__':sys.exit(main())
