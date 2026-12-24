#!/usr/bin/env bash
set -euo pipefail
PROJECT=/home/lj/wtr/dmem
RUN="${RUN:-$PROJECT/runs/a2_instance_diversity/20261201_114252}"
: "${GPU_INDEX:?Specify one currently available physical GPU index}"
mkdir -p "$RUN"
exec 9>"$RUN/pipeline.lock"
if ! flock -n 9; then
    echo 'The experiment pipeline is already running.' >&2
    exit 75
fi
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export HF_HOME="$PROJECT/.cache/huggingface" TORCH_HOME="$PROJECT/.cache/torch" XDG_CACHE_HOME="$PROJECT/.cache"
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache" TMPDIR="$RUN/tmp"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
cd "$PROJECT"
PYTHON_BIN="$PROJECT/.conda/envs/dmem/bin/python"
ARGS=(--project-root "$PROJECT" --run-dir "$RUN")
"$PYTHON_BIN" -m improvements.a2_instance_diversity_20261201.run --stage validate --device cuda:0 "${ARGS[@]}"
if ! compgen -G "$RUN/fit/*/result.json" > /dev/null; then
    "$PYTHON_BIN" -m improvements.a2_instance_diversity_20261201.run --stage fit --device cuda:0 "${ARGS[@]}"
fi
if ! compgen -G "$RUN/evaluate/*/evaluation_manifest.json" > /dev/null; then
    "$PYTHON_BIN" -m improvements.a2_instance_diversity_20261201.run --stage evaluate --device cuda:0 "${ARGS[@]}"
fi
"$PYTHON_BIN" -m improvements.a2_instance_diversity_20261201.run --stage finalize --device cpu "${ARGS[@]}"
"$PYTHON_BIN" -m improvements.a2_instance_diversity_20261201.run --stage bundle --device cpu "${ARGS[@]}"
