#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'status=$?; printf "%s\n" "$status" > logs/svd_chain_v1_fast_w500.exit' EXIT
python - <<'PY'
import torch
ck=torch.load('results/svd_chain_v1/best.pt',map_location='cpu',weights_only=True)
assert ck['step']==500 and ck['selection_metric']=='valid_chain_mean_cos'
print('Warm start from saved update 500; optimizer/scheduler reset; run 29500 additional updates.',flush=True)
PY
python -m svd_chain.train --init results/svd_chain_v1/best.pt --steps 29500 --bs 16 --accum 1 --lr 1e-4 --no-checkpointing --eval-bs 16 --run-dir results/svd_chain_v1_fast_w500
python - <<'PY'
import hashlib,json,math
from pathlib import Path
import torch
R=Path('results/svd_chain_v1_fast_w500')
d=json.loads((R/'completed.json').read_text());config=json.loads((R/'config.json').read_text());logs=json.loads((R/'training_log.json').read_text())
assert d['completed_steps']==29500 and logs[-1]['step']==29500
assert config['groups']=={'train':4609,'valid':135} and not config['test_split_used']
ck=torch.load(R/'best.pt',map_location='cpu',weights_only=True)
best=max(logs,key=lambda r:(r['validation']['mean_cos'],-r['validation']['leaf_loss']))
assert ck['step']==best['step']==d['best_step'] and ck['validation']==best['validation']
assert ck['selection_metric']=='valid_chain_mean_cos'
assert all(torch.isfinite(v).all() for v in ck['model'].values())
assert hashlib.sha256(Path('results/svd_chain_v1/best.pt').read_bytes()).hexdigest()==config['init_sha256']
report={'passed':True,'warm_start_source_step':500,'additional_completed_updates':29500,'cumulative_updates_from_saved_source':30000,'optimizer_scheduler_reset':True,'best_additional_step':ck['step'],'best_cumulative_step':500+ck['step'],'initial_mean_cos':logs[0]['validation']['mean_cos'],'best_mean_cos':ck['validation']['mean_cos'],'oldest_pair_cos':ck['validation']['oldest_pair_cos'],'original_weights_unchanged':True,'test_split_used':False}
(R/'training_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False),flush=True)
PY
