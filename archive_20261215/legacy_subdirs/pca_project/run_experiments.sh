#!/usr/bin/env bash
# Usage: bash run_experiments.sh test | {single|multi|all} GPU_ID
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
stage=${1:-test}
case "$stage" in
  test) CUDA_VISIBLE_DEVICES='' "$PCA_PYTHON" test_pca.py; exit 0 ;;
  single|multi|all) ;;
  *) echo '用法: bash run_experiments.sh test | {single|multi|all} GPU_ID' >&2; exit 2 ;;
esac
[[ -n "${2:-}" ]] || { echo '请在第二个参数指定实际可用的 GPU 编号。' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$2"
run="runs/$(date +%Y%m%d_%H%M%S)_$stage"
mkdir "$run"
mkdir -p "$run/ckpt" "$run/results" "$run/logs"
exec > >(tee "$run/logs/run.log") 2>&1
echo "本次输出: $run"
CUDA_VISIBLE_DEVICES='' "$PCA_PYTHON" test_pca.py
if [[ ! -f data/ops/pca.npz ]]; then
  "$PCA_PYTHON" pca_mem.py data/train_emb.npy data/ops/pca.npz
fi
if [[ "$stage" == single || "$stage" == all ]]; then
  mkdir -p "$run/results/single"
  "$PCA_PYTHON" pca_baseline.py --results "$run/results/baseline"
  "$PCA_PYTHON" train_pca.py --steps 30000 --out "$run/ckpt/single.pt"
  "$PCA_PYTHON" eval_pca.py --mode none --results "$run/results/single"
  "$PCA_PYTHON" eval_pca.py --mode cold --ckpt "$run/ckpt/single.pt" --results "$run/results/single"
  for mode in none cold; do
    "$PCA_PYTHON" decode_eval.py --src "$run/results/single/restored_pca_$mode.pt" --name "pca_$mode" --results "$run/results/single"
  done
fi
if [[ "$stage" == multi || "$stage" == all ]]; then
  mkdir -p "$run/results/multi"
  if [[ ! -f data/ops/train_u_lv1.npy || ! -f data/ops/train_u_lv2.npy ]]; then
    "$PCA_PYTHON" make_tree_pca.py
  fi
  "$PCA_PYTHON" train_pca.py --multilevel --steps 30000 --out "$run/ckpt/multi.pt"
  "$PCA_PYTHON" eval_tree_pca.py --mode none --results "$run/results/multi"
  "$PCA_PYTHON" eval_tree_pca.py --mode cold --ckpt "$run/ckpt/multi.pt" --results "$run/results/multi"
  for leaf in m1 m4; do
    "$PCA_PYTHON" decode_eval.py --src "$run/results/multi/restored_pca_cold_chain_$leaf.pt" --name "pca_cold_chain_$leaf" --results "$run/results/multi"
  done
fi
echo '实验完成。'
