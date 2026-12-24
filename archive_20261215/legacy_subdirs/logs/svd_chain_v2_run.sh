#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
import hashlib,json
from pathlib import Path
report=json.loads(Path('results/svd_chain_cosine_codecheck/validation.json').read_text())
assert report['passed']
for name,digest in report['source_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
assert not Path('results/svd_chain_v2').exists()
print('preflight passed: verified semantic-selection implementation',flush=True)
PY
nohup python -m svd_chain.train --init ckpt/ops_tree/svd.pt --steps 30000 --bs 16 --accum 1 --lr 1e-4 --run-dir results/svd_chain_v2 > logs/svd_chain_v2.log 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > logs/svd_chain_v2.pid
python - "$pid" <<'PY'
import datetime,json,sys
from pathlib import Path
launch={
  'started_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
  'pid': int(sys.argv[1]),
  'gpu_index': 2,
  'gpu_pci': '0000:D8:00.0',
  'command': 'python -m svd_chain.train --init ckpt/ops_tree/svd.pt --steps 30000 --bs 16 --accum 1 --lr 1e-4 --run-dir results/svd_chain_v2',
  'selection': 'valid full-chain mean cosine in denormalized SONAR space',
  'effective_trees_per_update': 16,
  'speedup_note': 'same effective batch as v1 (bs*accum=16) via bs=16 accum=1',
  'gpu_idle_reservation': False,
}
Path('logs/svd_chain_v2_launch.json').write_text(json.dumps(launch, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(launch, ensure_ascii=False), flush=True)
PY
set +e
wait "$pid"
status=$?
set -e
printf '%s\n' "$status" > logs/svd_chain_v2.exit
if [ "$status" -ne 0 ]; then
  echo "Training exited with status $status; inspect logs/svd_chain_v2.log"
  exit "$status"
fi
python - <<'PY'
import datetime,hashlib,json,math
from pathlib import Path
import torch
R=Path('results/svd_chain_v2')
completed=json.loads((R/'completed.json').read_text())
logs=json.loads((R/'training_log.json').read_text())
config=json.loads((R/'config.json').read_text())
assert completed['completed_steps']==30000 and logs[-1]['step']==30000
assert config['groups']=={'train':4609,'valid':135}
assert config['bs']==16 and config['accum']==1
assert config['effective_trees_per_update']==16
assert not config['test_split_used']
assert all(math.isfinite(row['validation']['mean_cos']) for row in logs)
expected=max(logs,key=lambda r:(r['validation']['mean_cos'],-r['validation']['leaf_loss']))
ck=torch.load(R/'best.pt',map_location='cpu',weights_only=True)
assert ck['step']==expected['step']==completed['best_step']
assert ck['selection_metric']=='valid_chain_mean_cos'
assert ck['validation']==expected['validation']
assert all(torch.isfinite(v).all() for v in ck['model'].values())
assert hashlib.sha256(Path('ckpt/ops_tree/svd.pt').read_bytes()).hexdigest()==config['init_sha256']
report={
  'passed': True,
  'finished_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
  'completed_steps': 30000,
  'best_step': ck['step'],
  'initial_mean_cos': logs[0]['validation']['mean_cos'],
  'best_mean_cos': ck['validation']['mean_cos'],
  'oldest_pair_cos': ck['validation']['oldest_pair_cos'],
  'initial_checkpoint_unchanged': True,
  'test_split_used': False,
  'gpu_idle_reservation': False,
  'bs': 16,
  'accum': 1,
}
(R/'training_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(report, ensure_ascii=False), flush=True)
PY
