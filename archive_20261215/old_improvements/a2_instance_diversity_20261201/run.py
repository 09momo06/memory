import argparse,contextlib,sys,time,traceback,uuid
from types import SimpleNamespace
from .common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','encode','validate','fit','evaluate','finalize','bundle'],required=True);p.add_argument('--project-root',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');p.add_argument('--threads',type=int,default=16)
    a=p.parse_args();root=Path(a.project_root);run=Path(a.run_dir);assert run.resolve().is_relative_to((root/'runs/a2_instance_diversity').resolve())
    if a.stage in ['fit','evaluate'] and a.device!='cuda:0':raise ValueError('Authorized matched GPU experiment requires confirmed available GPU; no silent CPU training.')
    run.mkdir(parents=True,exist_ok=True);(run/'logs').mkdir(exist_ok=True);out=run/a.stage/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
    ctx=SimpleNamespace(root=root,data=root/'data',history=root/'runs/dmem_v3/20261127_151738_v3',run=run,out=out,device=a.device,threads=a.threads)
    import torch;torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    start=time.time();write(out/'source_manifest.json',{str(f.relative_to(root)):sha(f) for f in (root/'improvements/a2_instance_diversity_20261201').rglob('*') if f.is_file() and f.suffix in ['.py','.md','.sh','.json']})
    with open(run/'logs'/f'{a.stage}_{out.name}.log','x') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
        try:
            if a.device=='cuda:0':
                import subprocess,os
                snap=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout;write(out/'gpu_before.json',dict(snapshot=snap,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES')))
                visible=os.environ.get('CUDA_VISIBLE_DEVICES','');assert visible.isdigit(),'Choose one confirmed GPU explicitly'
                gpu=next(line.split(',') for line in snap.splitlines() if line.split(',')[0].strip()==visible);assert int(gpu[2].strip())>=8192,'Less than8GiB currently free; no compute or reservation attempted'
            module=__import__(__package__+'.'+a.stage,fromlist=['execute']);detail=module.execute(ctx);status='PASS'
        except Exception as e:traceback.print_exc();detail=str(e);status='FAIL'
        info=dict(stage=a.stage,status=status,detail=detail,start_epoch=start,end_epoch=time.time(),device=a.device,command=sys.argv);write(out/'status.json',info)
        with open(run/'manifest.jsonl','a') as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
        print(json.dumps(info,ensure_ascii=False),flush=True)
    return 0 if status=='PASS' else 1
if __name__=='__main__':sys.exit(main())
