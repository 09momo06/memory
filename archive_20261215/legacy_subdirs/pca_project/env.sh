#!/usr/bin/env bash
# Source this file; no GPU is selected or reserved here.
export PCA_PACKAGE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${PCA_PYTHON:-}" ]]; then
  if [[ -x /home/lj/wtr/dmem/.conda/envs/dmem/bin/python ]]; then
    export PCA_PYTHON=/home/lj/wtr/dmem/.conda/envs/dmem/bin/python
  else
    export PCA_PYTHON="$(command -v python)"
  fi
fi
export PATH="$(dirname -- "$PCA_PYTHON"):$PATH"
if [[ -z "${PCA_SONAR_CACHE:-}" && -d /home/lj/wtr/dmem/.cache ]]; then
  export PCA_SONAR_CACHE=/home/lj/wtr/dmem/.cache
fi
export XDG_CACHE_HOME="${PCA_SONAR_CACHE:-$PCA_PACKAGE_ROOT/.cache}"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TMPDIR="$PCA_PACKAGE_ROOT/.tmp"
export PYTHONPYCACHEPREFIX="$PCA_PACKAGE_ROOT/.cache/pycache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$PYTHONPYCACHEPREFIX"
