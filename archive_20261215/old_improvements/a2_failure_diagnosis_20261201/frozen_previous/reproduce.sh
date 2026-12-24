#!/usr/bin/env bash
set -euo pipefail
PROJECT=/home/lj/wtr/dmem
: "${RUN:?Set RUN to a new absolute directory under PROJECT/runs/a2_generalization}"
: "${CONFIRMED_IDLE_GPU:?Confirm an actually available GPU and set its physical index}"
if [ -e "$RUN" ]; then
    echo 'RUN already exists; choose a new directory to preserve historical artifacts.' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$CONFIRMED_IDLE_GPU"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HOME="$PROJECT/.cache/huggingface" TORCH_HOME="$PROJECT/.cache/torch"
export XDG_CACHE_HOME="$PROJECT/.cache" PYTHONPYCACHEPREFIX="$RUN/cache/pycache" TMPDIR="$RUN/tmp"
mkdir -p "$TMPDIR"
cd "$PROJECT"
PYTHON_BIN="$PROJECT/.conda/envs/dmem/bin/python"
ARGS=(--project-root "$PROJECT" --data-root "$PROJECT/data" --history-run "$PROJECT/runs/dmem_v3/20261127_151738_v3" --diagnostic-run "$PROJECT/runs/a2_diagnostics/20261130_102224" --run-dir "$RUN")
# Integrity snapshots used by CPU finalization. Exclude bytecode and model weights.
mkdir -p "$RUN/source_snapshot"
"$PYTHON_BIN" - "$RUN" <<'PY'
import shutil,sys
from pathlib import Path
root=Path('/home/lj/wtr/dmem');run=Path(sys.argv[1])
for name in ['a2_diagnostics_20261130','dmem_v3']:
    shutil.copytree(root/'improvements'/name,run/'source_snapshot'/name,ignore=shutil.ignore_patterns('__pycache__','*.pt','*.pth','*.bin','*.safetensors'))
for name in ['AGENTS.md','entity.py']:shutil.copy2(root/name,run/'source_snapshot'/name)
PY
"$PYTHON_BIN" -m improvements.a2_generalization_20261130.run --stage prepare --device cpu "${ARGS[@]}"
"$PYTHON_BIN" -m improvements.a2_generalization_20261130.run --stage preflight --device cuda:0 "${ARGS[@]}"
for METHOD in A2-V A2-CE A2-WCE; do
    "$PYTHON_BIN" -m improvements.a2_generalization_20261130.run --stage fit --method "$METHOD" --device cuda:0 "${ARGS[@]}"
done
"$PYTHON_BIN" -m improvements.a2_generalization_20261130.audit_saved --project-root "$PROJECT" --run-dir "$RUN"
"$PYTHON_BIN" -m improvements.a2_generalization_20261130.run --stage finalize --device cpu "${ARGS[@]}"
"$PYTHON_BIN" -m improvements.a2_generalization_20261130.bundle --project-root "$PROJECT" --run-dir "$RUN"
