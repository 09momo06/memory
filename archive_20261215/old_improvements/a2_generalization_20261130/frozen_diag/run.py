import argparse,contextlib,sys,time,traceback,uuid
from pathlib import Path
from types import SimpleNamespace
from .util import write,sha,Tee

def main():
    p=argparse.ArgumentParser(description='Isolated A2 diagnosis: audits, real weighted loss, fixed train memorization, review bundle')
    p.add_argument('--stage',choices=['audit','tokens','overfit','postcheck','finalize'],required=True)
    p.add_argument('--project-root',required=True);p.add_argument('--data-root',required=True);p.add_argument('--history-run',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--device',choices=['cpu','cuda:0'],required=True);p.add_argument('--config')
    a=p.parse_args();root=Path(a.project_root);run=Path(a.run_dir)
    if not run.resolve().is_relative_to((root/'runs/a2_diagnostics').resolve()):raise ValueError('Independent diagnostic run directory required')
    run.mkdir(parents=True,exist_ok=True);(run/'logs').mkdir(exist_ok=True)
    attempt=time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6];out=run/a.stage/attempt;out.mkdir(parents=True)
    ctx=SimpleNamespace(root=root,data=Path(a.data_root),history=Path(a.history_run),run=run,out=out,device=a.device,config_path=a.config)
    start=time.time();write(out/'source_manifest.json',{str(f.relative_to(root)):sha(f) for f in (root/'improvements/a2_diagnostics_20261130').rglob('*') if f.is_file() and f.suffix in ('.py','.json','.md')})
    with open(run/'logs'/f'{a.stage}_{attempt}.log','x') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            if a.stage in ('tokens','overfit','postcheck') and a.device!='cuda:0':raise ValueError('Confirmed single GPU required')
            if a.stage=='audit':from .audit import execute
            elif a.stage=='tokens':from .token_audit import execute
            elif a.stage=='overfit':from .overfit import execute
            elif a.stage=='postcheck':from .postcheck import execute
            else:from .finalize import execute
            detail=execute(ctx);status='PASS'
        except Exception as e:traceback.print_exc();detail=str(e);status='FAIL'
        result=dict(stage=a.stage,status=status,start_epoch=start,end_epoch=time.time(),detail=detail,command=sys.argv,device=a.device)
        write(out/'status.json',result)
        with open(run/'manifest.jsonl','a') as f:f.write(__import__('json').dumps(result,ensure_ascii=False)+'\n')
        print(__import__('json').dumps(result,ensure_ascii=False),flush=True)
    return 0 if status=='PASS' else 1
if __name__=='__main__':sys.exit(main())
