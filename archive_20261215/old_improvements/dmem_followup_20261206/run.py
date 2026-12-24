import argparse,sys,time,traceback,contextlib,uuid,subprocess,os,zipfile,hashlib
from types import SimpleNamespace
from .common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);p.add_argument('--project-root',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');p.add_argument('--threads',type=int,default=16);p.add_argument('--variant');a=p.parse_args();root=Path(a.project_root);run=Path(a.run_dir)
    assert run.resolve().is_relative_to((root/'runs/dmem_followup').resolve())
    import torch;torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    run.mkdir(parents=True,exist_ok=True);(run/'logs').mkdir(exist_ok=True);label=a.stage+('_'+a.variant if a.variant else '');out=run/label/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
    ctx=SimpleNamespace(root=root,data=root/'data',run=run,out=out,device=a.device,threads=a.threads,variant=a.variant,history=HISTORY)
    assignment=run/'device_assignment.json'
    if a.device.startswith('cuda') and assignment.exists():
        requested=read(assignment);choice=requested.get('stages',{}).get(label,requested.get('default_cuda_physical_index'))
        if choice is not None:
            assert not torch.cuda.is_initialized(),'Select physical GPU before CUDA initialization';os.environ['CUDA_VISIBLE_DEVICES']=str(int(choice));write(out/'device_assignment.json',requested)
    source_manifest={}
    with zipfile.ZipFile(out/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for x in sorted((root/'improvements/dmem_followup_20261206').rglob('*')):
            if x.is_file() and x.suffix in ['.py','.md','.sh','.json']:
                rel=str(x.relative_to(root));data=x.read_bytes();source_manifest[rel]=hashlib.sha256(data).hexdigest();z.writestr(rel,data)
    write(out/'source_manifest.json',source_manifest)
    start=time.time();started_at=stamp()
    with open(run/'logs'/f'{label}_{out.name}.log','x') as f,contextlib.redirect_stdout(Tee(sys.stdout,f)),contextlib.redirect_stderr(Tee(sys.stderr,f)):
        try:
            if a.device.startswith('cuda'):
                visible=os.environ.get('CUDA_VISIBLE_DEVICES','');assert visible.isdigit(),'Specify exactly one confirmed physical GPU'
                g=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout
                row=next(x.split(',') for x in g.splitlines() if x.split(',')[0].strip()==visible);assert int(row[3])>=8192,'GPU free memory below8GiB; no model allocation attempted';ctx.gpu_uuid=row[1].strip();write(out/'gpu_before.json',dict(physical_index=int(visible),uuid=ctx.gpu_uuid,snapshot=g))
            from importlib import import_module
            if a.stage in ['section4_evaluate','section5_evaluate'] and a.device.startswith('cuda'):
                reference=read(latest(run,'evaluate')/'device_and_rules.json')
                if reference['GPU_uuid']!=ctx.gpu_uuid:
                    # Same-device protocol: regenerate known probes and every reference before new model outputs.
                    for child_stage in ['smoke','evaluate']:
                        subprocess.run([sys.executable,'-m',__package__+'.run','--stage',child_stage,'--project-root',str(root),'--run-dir',str(run),'--device',a.device,'--threads',str(a.threads)],check=True,cwd=root,env=os.environ.copy())
                    assert read(latest(run,'evaluate')/'device_and_rules.json')['GPU_uuid']==ctx.gpu_uuid
            module=import_module(__package__+'.'+a.stage);detail=module.execute(ctx);status='PASS'
        except Exception as e:traceback.print_exc();detail=str(e);status='FAIL'
        info=dict(stage=label,status=status,start=started_at,end=stamp(),start_epoch=start,end_epoch=time.time(),device=a.device,detail=detail,command=sys.argv);write(out/'status.json',info)
        with open(run/'manifest.jsonl','a') as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
        print(json.dumps(info,ensure_ascii=False),flush=True)
    return 0 if status=='PASS' else 1
if __name__=='__main__':sys.exit(main())
