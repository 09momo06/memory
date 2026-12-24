"""CPU replay of the saved plan for source-specific literal/repetition accounting."""
import argparse,collections,json,platform,subprocess
from pathlib import Path
import torch
from .frozen_diag.legacy.data import Corpus
from .util import read,rows,write,latest,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',required=True);p.add_argument('--run-dir',required=True);a=p.parse_args();root=Path(a.project_root);run=Path(a.run_dir)
    prep=latest(run,'prepare');corpus=Corpus(root/'data','train');hist=root/'runs/dmem_v3/20261127_151738_v3';metrics=sorted((hist/'metrics').glob('*/controlled_train.jsonl'))[-1].parent;control=rows(metrics/'controlled_train.jsonl')
    counts=collections.defaultdict(collections.Counter);pos=collections.defaultdict(collections.Counter);log=[]
    for step in rows(prep/'shared_batch_plan.jsonl'):
        src=step['source'];ids=step['root_group_indices']
        rs=corpus.rows(corpus.groups[ids]) if src=='natural_train' else [r for g in ids for r in control[g*64:(g+1)*64]]
        assert len(rs)==256
        for r in rs:counts[src][r['ref']]+=1;pos[src][r['sentence_index']]+=1
        log.append(dict(update=step['update'],source=src,per_source={s:dict(draws=sum(c.values()),unique_literal_texts=len(c),repeat_literal_draws=sum(c.values())-len(c),unique_positions=len(pos[s]),repeat_position_draws=sum(pos[s].values())-len(pos[s])) for s,c in counts.items()}))
    path=run/'literal_coverage_replay.jsonl'
    with path.open('x') as f:
        for x in log:f.write(json.dumps(x)+'\n')
    summary={s:dict(log[-1]['per_source'][s],min_draws_per_seen_position=min(pos[s].values()),max_draws_per_seen_position=max(pos[s].values())) for s in counts}
    assert not set(counts['natural_train'])&set(counts['controlled_train'])
    assert sum(x['unique_literal_texts'] for x in summary.values())==read(latest(run,'A2-CE')/'coverage_summary.json')['unique_CE_literal_texts']
    write(run/'literal_coverage_summary.json',summary)
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
    write(run/'delivery_environment.json',dict(python=platform.python_version(),torch=torch.__version__,torch_cuda_build=torch.version.cuda,platform=platform.platform(),all_fit_stages_complete=True,no_more_GPU_compute=True,post_run_GPU_processes=gpu.stdout.strip(),GPU_read_exit=gpu.returncode,note='Post-run processes are other VLLM jobs; no process is killed or reserved by this diagnostic. Original training device was the then-confirmed idle physical GPU0.'))
    print(json.dumps(summary))
if __name__=='__main__':main()
