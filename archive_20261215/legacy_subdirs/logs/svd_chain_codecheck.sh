#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$DMEM_ROOT"
R=results/svd_chain_codecheck
trap 'status=$?; printf "%s\n" "$status" > results/svd_chain_codecheck/exit_code.txt' EXIT
python -m svd_chain.test_training > "$R/unit.log" 2>&1
python test_ops.py > "$R/test_ops.log" 2>&1
python test_tree_ops.py > "$R/test_tree_ops.log" 2>&1
python -m svd_chain.train --init ckpt/ops_tree/svd.pt --steps 1 --bs 1 --accum 1 --eval-every 1 --eval-bs 1 --max-train-groups 2 --max-valid-groups 2 --run-dir "$R/gpu_smoke" > "$R/gpu_smoke.log" 2>&1
python - <<'PY'
import json, torch
from pathlib import Path
from ops_model import load_model_p
R=Path('results/svd_chain_codecheck')
d=json.load(open(R/'gpu_smoke/completed.json'))
assert d['completed_steps']==1 and not d['test_split_used']
ck=torch.load(R/'gpu_smoke/best.pt',map_location='cpu',weights_only=True)
model=load_model_p(R/'gpu_smoke/best.pt')
assert all(torch.isfinite(p).all() for p in model.parameters())
log=json.load(open(R/'gpu_smoke/training_log.json'))
assert len(log)==2 and log[-1]['gradient_norm_before_clip']>0
assert ck['validation']==json.load(open(R/'gpu_smoke/best_validation.json'))
report={'passed':True,'purpose':'pipeline test only; not an effectiveness experiment','steps':1,'train_groups':2,'valid_groups':2,'original_loader_compatible':True,'finite_weights':True,'gradient_norm':log[-1]['gradient_norm_before_clip'],'consistency_err':log[-1]['validation']['consistency_err']}
(R/'gpu_smoke_validation.json').write_text(json.dumps(report,indent=2)+'\n')
work=R/'legacy_smoke';work.mkdir()
for p in Path.cwd().glob('*.py'):(work/p.name).symlink_to(p)
PY
(cd "$R/legacy_smoke"; export PY="$DMEM_ROOT/.conda/envs/dmem/bin/python"; bash ../../../smoke_tree_ops.sh) > "$R/legacy_smoke.log" 2>&1
printf 'ALL CODE CHECKS PASSED\n'
