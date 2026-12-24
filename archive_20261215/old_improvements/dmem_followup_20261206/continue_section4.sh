#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
export DMEM_PROJECT=/home/lj/wtr/dmem
export RUN=/home/lj/wtr/dmem/runs/dmem_followup/20261206_232518
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache" TMPDIR="$RUN/tmp" HF_HOME="$DMEM_PROJECT/.cache/huggingface" TORCH_HOME="$DMEM_PROJECT/.cache/torch" XDG_CACHE_HOME="$DMEM_PROJECT/.cache"
export CUDA_VISIBLE_DEVICES=2 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
DMEM_PY="$DMEM_PROJECT/.conda/envs/dmem/bin/python"
has_pass() {
  "$DMEM_PY" - "$RUN" "$1" <<'PY'
import sys,json
from pathlib import Path
sys.exit(0 if any(json.loads(p.read_text())['status']=='PASS' for p in (Path(sys.argv[1])/sys.argv[2]).glob('*/status.json')) else 1)
PY
}
stage() {
  local name="$1" device="$2" variant="${3:-}" label="$1"
  if [[ -n "$variant" ]]; then label="${name}_${variant}"; fi
  if has_pass "$label"; then return; fi
  if [[ -n "$variant" ]]; then
    "$DMEM_PY" -m improvements.dmem_followup_20261206.run --stage "$name" --project-root "$DMEM_PROJECT" --run-dir "$RUN" --device "$device" --variant "$variant"
  else
    "$DMEM_PY" -m improvements.dmem_followup_20261206.run --stage "$name" --project-root "$DMEM_PROJECT" --run-dir "$RUN" --device "$device"
  fi
}
# Wait on the already running inference, without importing CUDA or allocating GPU memory.
DMEM_FIRST_EVAL="$RUN/evaluate/20261206_233718_51166e/status.json"
while [[ ! -f "$DMEM_FIRST_EVAL" ]]; do sleep 10; done
has_pass evaluate
stage first_report cpu
stage section4_encode cuda:0
stage section4_train cuda:0 CE8
stage section4_train cuda:0 EXPRESSION
stage section4_train cuda:0 RANKING
stage section4_evaluate cuda:0
stage section4_ranking_evaluate cuda:0
stage section4_monitors cuda:0
stage section4_report cpu
stage section5_prototype cpu
# Stop orchestration here for the actual evidence-based mask/layout choices; no blanket search.
