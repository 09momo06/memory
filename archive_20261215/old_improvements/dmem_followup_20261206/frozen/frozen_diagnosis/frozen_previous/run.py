import argparse,contextlib,sys,time,traceback,uuid,json
from pathlib import Path
from types import SimpleNamespace
from .util import write,sha,Tee


def main():
    p=argparse.ArgumentParser(description='500-update A2 matched generalization comparison; valid only')
    p.add_argument('--stage',choices=['prepare','preflight','fit','finalize'],required=True);p.add_argument('--method',choices=['A2-V','A2-CE','A2-WCE'])
    p.add_argument('--project-root',required=True);p.add_argument('--data-root',required=True);p.add_argument('--history-run',required=True);p.add_argument('--diagnostic-run',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    a=p.parse_args();root=Path(a.project_root);run=Path(a.run_dir)
    if not run.resolve().is_relative_to((root/'runs/a2_generalization').resolve()):raise ValueError('Independent output directory required')
    if a.stage in ('preflight','fit') and a.device!='cuda:0':raise ValueError('Confirmed CUDA device required')
    if a.stage=='fit' and not a.method:raise ValueError('--method required')
    stage=a.stage if a.stage!='fit' else a.method
    run.mkdir(parents=True,exist_ok=True);(run/'logs').mkdir(exist_ok=True)
    out=run/stage/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
    ctx=SimpleNamespace(root=root,data=Path(a.data_root),history=Path(a.history_run),diagnostic=Path(a.diagnostic_run),run=run,out=out,device=a.device,method=a.method)
    write(out/'code_manifest.json',{str(p.relative_to(root)):sha(p) for p in (root/'improvements/a2_generalization_20261130').rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md')})
    start=time.time()
    with open(run/'logs'/f'{stage}_{out.name}.log','x') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            if a.stage=='prepare':from .prepare import execute
            elif a.stage=='preflight':from .preflight import execute
            elif a.stage=='fit':from .train import execute
            else:from .finalize import execute
            detail=execute(ctx);status='PASS'
        except Exception as e:traceback.print_exc();detail=str(e);status='FAIL'
        info=dict(stage=stage,status=status,start_epoch=start,end_epoch=time.time(),detail=detail,command=sys.argv,device=a.device)
        write(out/'status.json',info)
        with open(run/'manifest.jsonl','a') as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
        print(json.dumps(info,ensure_ascii=False),flush=True)
    return 0 if status=='PASS' else 1
if __name__=='__main__':sys.exit(main())
