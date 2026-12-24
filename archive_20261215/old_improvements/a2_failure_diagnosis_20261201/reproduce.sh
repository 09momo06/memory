#!/usr/bin/env bash
set -euo pipefail
PROJECT=/home/lj/wtr/dmem
: "${RUN:?Choose a new absolute RUN under PROJECT/runs/a2_failure_diagnosis}"
if [ -e "$RUN" ]; then
    echo 'Choose a new RUN to preserve existing diagnostics.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=''
export HF_HOME="$PROJECT/.cache/huggingface" TORCH_HOME="$PROJECT/.cache/torch" XDG_CACHE_HOME="$PROJECT/.cache"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache" TMPDIR="$RUN/tmp"
mkdir -p "$TMPDIR"
cd "$PROJECT"
PYTHON_BIN="$PROJECT/.conda/envs/dmem/bin/python"
ARGS=(--project-root "$PROJECT" --run-dir "$RUN" --device cpu --threads 16)
for STAGE in prepare encode recover decode; do
    "$PYTHON_BIN" -m improvements.a2_failure_diagnosis_20261201.run --stage "$STAGE" "${ARGS[@]}"
done
"$PYTHON_BIN" - "$RUN" <<'PY'
from pathlib import Path
import datetime,json,hashlib,sys
r=Path(sys.argv[1]);p=Path('/home/lj/wtr/dmem/improvements/a2_failure_diagnosis_20261201/semantics.py')
(r/'metric_policy_frozen.json').write_text(json.dumps(dict(policy='closed-grammar-v2-exact-reproduction',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),calibration='reusing already frozen source rule, no retuning',training_updates=0)))
PY
"$PYTHON_BIN" -m improvements.a2_failure_diagnosis_20261201.run --stage summarize "${ARGS[@]}"
"$PYTHON_BIN" -m improvements.a2_failure_diagnosis_20261201.run --stage bundle "${ARGS[@]}"
