"""Single-stage CLI. A stage cannot start until its predecessor passed."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback
from .config import ROOT, SEED, device, environment, hashes, read, save, sha

STAGES = ['stage0_preflight','stage1_chunk_audit','stage2_train_msc','stage3_recall_dump',
          'stage3_qa_eval','stage4_incremental','stage5_report']


def check_old(run, initial=False):
    old = ROOT/'.conda/envs/dmem'
    # A migrated project can have only dmem_dlm. Keep checking for changes
    # in either direction, and fail on inaccessible or dangling paths.
    try:
        old.lstat()
    except FileNotFoundError:
        actual = 'ABSENT\n'
    else:
        actual = subprocess.check_output(['bash','-o','pipefail','-c',
            'find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum'],cwd=old,text=True)
    if initial:
        with (run/'old_env_before.sha256').open('x') as f:
            f.write(actual)
        return
    (run/'old_env_after.sha256').write_text(actual)
    if actual != (run/'old_env_before.sha256').read_text():
        raise RuntimeError('Original environment changed')


def worker(run, task):
    selected = read(run/'device_config.json')[-1]
    if selected['task'] != task or os.environ.get('CUDA_VISIBLE_DEVICES') != str(selected['index']):
        raise RuntimeError('Worker GPU does not match dynamic selection')
    nf4 = selected['mode'] == 'nf4' 
    import torch
    import numpy as np
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected a single visible CUDA device')
    try:
        if 'reader' in task:
            from .qa_reader import evaluate
            from .recall_eval import STATIC, STREAM
            stream = task=='stream_reader'
            groups = list(STREAM) if stream else ['0','Oracle',*STATIC]
            evaluate(run,groups,read(run/'models.json')['reader'],nf4,
                     'stream.csv' if stream else 'per_query.csv')
            return
        if task=='env':
            import bitsandbytes, modelscope, transformers
            from packaging.version import Version
            packages = {name:importlib.metadata.version(name) for name in
                        ['torch','transformers','accelerate','safetensors','sentencepiece','modelscope',
                         'bitsandbytes','scipy','scikit-learn','rouge-score','sacrebleu']}
            save(run/'environment.json',dict(python=sys.version,cuda=True,packages=packages))
            if (torch.__version__!='2.6.0+cu124' or sys.version_info[:2]!=(3,10)
                or not Version('4.46')<=Version(transformers.__version__)<Version('4.50')):
                raise RuntimeError('Environment version mismatch')
            return
        from .dlm_backbone import load, probe
        dlm = load(run,nf4)
        if task=='probe':
            probe(run,dlm)
        elif task=='train':
            from .train import train
            train(run,dlm,nf4)
        elif task in ('static','stream'):
            from .recall_eval import recall
            recall(run,dlm,task=='stream')
        del dlm
    finally:
        save(run/f'{task}.peak.json',dict(peak_bytes=torch.cuda.max_memory_allocated()))
        torch.cuda.empty_cache()


def execute(run, stage):
    def child(task):
        # The parent never initializes CUDA. Reader starts only after the DLM exits.
        cmd = [sys.executable,'-m','improvements.dlm_tree_v1.run','--stage',stage,
               '--run-dir',str(run),'--worker',task]
        device(run, task)
        with (run/f'{task}.log').open('a') as logfile:
            result = subprocess.run(cmd,stdout=logfile,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(task+' failed\n'+(run/f'{task}.log').read_text()[-2200:])
    if stage==STAGES[0]:
        before = run/'protected_hashes_before.json'
        if not before.exists():
            save(before,hashes())
        if read(before)!=hashes():
            raise RuntimeError('Input hash mismatch before preflight')
        save(run/'protected_hashes.json',read(before))
        check_old(run, initial=True)
        child('env')
        if not (run/'models.json').exists() or len(read(run/'models.json'))!=2:
            from .fetch import fetch
            fetch(run)
        from .fetch import verify_snapshots
        verify_snapshots(run)
        with (run/'cpu_smoke.log').open('w') as f:
            subprocess.run([sys.executable,'-m','unittest','improvements.dlm_tree_v1.tests.test_smoke','-v'],
                           env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=f,stderr=subprocess.STDOUT,check=True)
        child('probe')
        check_old(run)
    elif stage==STAGES[1]:
        from .filter_chunk import audit
        audit(run)
    elif stage==STAGES[2]:
        child('train')
        gate = read(run/'training_gate.json')
        from .train import phase_a_pass,phase_b_pass
        if not (gate['passed'] and phase_a_pass(gate) and phase_b_pass(gate)
                and gate['phase_a']==2400 and gate['actual_phase_b_steps']==gate['one_step']==2000
                and gate['phase_b_freeze_verified'] and gate['phase_a_reused'] and gate['phase_a_local_steps']==0
                and gate['generated_blocks']==200 and gate['length_mae']<=10):
            raise RuntimeError('Training gate failed')
        for name in ['phaseA.pt','phaseB.pt','phaseA_reuse.json','validation_canvas.json','subspace.json','tree_validation.json','training.csv','validation.csv','chitchat_suppression_audit.json']:
            if not (run/name).stat().st_size:
                raise RuntimeError('Empty artifact: '+name)
    elif stage==STAGES[3]:
        child('static')
        audit = read(run/'chitchat_suppression_audit.json')
        if any(audit[key]['n'] != 200 for key in ('msc_valid','locomo')):
            raise RuntimeError('Incomplete salience audit')
    elif stage==STAGES[4]:
        from .report import summarize
        child('reader')
        summarize(run)
    elif stage==STAGES[5]:
        from .report import summarize
        child('stream')
        child('stream_reader')
        summarize(run,True)
    else:
        from .report import report
        after = hashes()
        save(run/'protected_hashes_after.json',after)
        if after!=read(run/'protected_hashes_before.json'):
            raise RuntimeError('Input files changed')
        check_old(run)
        before_models = read(run/'model_hashes.json')
        from .config import MODEL_PATHS
        after_models = {name:{f:sha(MODEL_PATHS[name]/f) for f in files}
                        for name,files in before_models.items()}
        save(run/'model_hashes_after.json',after_models)
        if before_models!=after_models:
            raise RuntimeError('Public model files changed')
        reuse = read(run/'phaseA_reuse.json')
        # Older manifests store an absolute path from the previous host.
        source = run.parent/reuse['source_run']/'phaseA.pt'
        if sha(source)!=reuse['sha256'] or sha(run/'phaseA.pt')!=reuse['sha256']:
            raise RuntimeError('Phase A snapshot changed')
        report(run)
        from .report import records
        if (len(list((run/'figures').glob('*.png'))) < 4 or not (run/'report.md').stat().st_size
                or len({r['qid'] for r in records(run/'cases.csv')})!=10):
            raise RuntimeError('Incomplete Stage 5 artifacts')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=STAGES,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--worker',choices=['env','probe','train','static','stream','reader','stream_reader'],
                        help=argparse.SUPPRESS)
    parser.add_argument('--retry-eval',action='store_true',help='Retry a failed evaluation, preserving attempt records')
    parser.add_argument('--refresh-report',action='store_true',help='Rebuild derived report only, keeping its prior version')
    args = parser.parse_args()
    run, stage = args.run_dir.resolve(), args.stage
    if run.name<='20261217_112202' or args.run_dir.is_symlink() or run.parent!=ROOT/'runs/dlm_tree' or not re.fullmatch(r'\d{8}_\d{6}',run.name):
        raise ValueError('Invalid run directory')
    if Path(sys.prefix).resolve()!=ROOT/'.conda/envs/dmem_dlm':
        raise RuntimeError('Use the isolated dmem_dlm environment')
    if not args.worker and stage == STAGES[0] and run.exists() and any(run.iterdir()):
        raise ValueError('Preflight requires a new, empty run')
    run.mkdir(exist_ok=True)
    environment(run)
    if not args.worker:
        os.environ['CUDA_VISIBLE_DEVICES']=''
    path = run/'status.json'
    state = read(path) if path.exists() else dict(run_id=run.name,version="1.5")
    if state.get("version")!="1.5":
        raise ValueError("Historical run is read-only")
    for prev in STAGES[:STAGES.index(stage)]:
        if state.get(prev,{}).get('status')!='PASS':
            raise RuntimeError('Missing PASS: '+prev)
    if args.worker:
        if state[stage]['status']!='RUNNING' or state[stage].get('pid')!=os.getppid():
            raise RuntimeError('Worker must be launched by the active stage')
        return worker(run,args.worker)
    prior = state.get(stage,{})
    if args.refresh_report:
        if stage!=STAGES[-1] or prior.get('status')!='PASS' or args.retry_eval:
            raise RuntimeError('Can only refresh a previously completed report')
        from shutil import copy2
        versions = state.setdefault('report_versions',[])
        folder = run/f'report_version_{len(versions)+1}'
        for prev in (STAGES[4],STAGES[5]):
            for name,digest in state[prev]['sha256'].items():
                if name.endswith(('.csv','.jsonl')) and sha(run/name)!=digest:
                    raise RuntimeError('Scoring input changed: '+name)
        for name in prior['sha256']:
            (folder/name).parent.mkdir(parents=True,exist_ok=True)
            copy2(run/name,folder/name)
        versions.append(dict(record=prior,directory=folder.name))
        prior = {}
    if args.retry_eval:
        if stage not in STAGES[4:] or prior.get('status')!='FAIL' or prior.get('pid'):
            raise RuntimeError('Expected an inactive, failed evaluation')
        # A retry cannot change or skip a passed training or recall gate.
        for prev in STAGES[:STAGES.index(stage)]:
            for name, digest in state[prev]['sha256'].items():
                if (name.startswith('recalled_memories/') or name in ('phaseB.pt','models.json',
                    'per_query.csv','stream.csv','training_gate.json')) and sha(run/name)!=digest:
                    raise RuntimeError('Evaluation input changed: '+name)
        history = state.setdefault('failed_attempts',[])
        folder = run/f'{stage}_attempt_{len(history)+1}'
        folder.mkdir()
        for name in prior['sha256']:
            if name.endswith('.log') or name in ('report.md','reader.peak.json','stream_reader.peak.json'):
                (run/name).rename(folder/name)
        history.append(dict(stage=stage,record=prior,logs=folder.name))
        prior = {}
    if prior.get('status') in ('PASS','FAIL','BLOCKED_INSUFFICIENT_GPU_VRAM') or prior.get('pid'):
        raise RuntimeError('Stage already attempted: '+stage)
    started = prior.get('started_at',time.time())
    rec = state[stage] = dict(status='RUNNING',started_at=started,pid=os.getpid())
    save(path,state)
    try:
        execute(run,stage)
        rec['status']='PASS'
    except BaseException as exc:
        rec['status']='BLOCKED_INSUFFICIENT_GPU_VRAM' if 'BLOCKED_INSUFFICIENT_GPU_VRAM' in str(exc) else 'FAIL'
        rec['reason']=str(exc)
        (run/(stage+'_error.log')).write_text(traceback.format_exc())
        evidence = (run/'cpu_smoke.log').read_text() if (run/'cpu_smoke.log').exists() else ''
        if (run/'device_config.json').exists():
            evidence += '\n'+str(read(run/'device_config.json')[-1])
        (run/'report.md').write_text('# 实验停止记录\n\n'+stage+'  '+rec['status']+
            '\n\n后续阶段未运行。\n\n~~~~text\n'+str(exc)+'\n'+evidence+'\n~~~~\n')
        if stage==STAGES[2] and (run/'training_gate.json').exists():
            from .report import stop_report
            stop_report(run,rec['reason'])
        raise
    finally:
        rec.pop('pid',None)
        rec['elapsed_s']=time.time()-started
        files = [p for folder in (run, run/'figures', run/'recalled_memories', run/'cases')
                 for p in folder.glob('*') if p.is_file() and p!=path and not p.is_symlink()
                 and (p.stat().st_mtime>=started or stage==STAGES[0])]
        rec['gpu_peak_bytes']=max((read(p)['peak_bytes'] for p in files
                                   if p.name.endswith('.peak.json')),default=0)
        rec['sha256']={str(p.relative_to(run)):sha(p) for p in sorted(files)}
        rec['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in
                              sorted(Path(__file__).parent.rglob('*.py'))}
        save(path,state)


if __name__=='__main__':
    main()
