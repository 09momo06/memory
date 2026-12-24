#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$DMEM_ROOT"
step=prepare
trap 'status=$?; printf "%s\n" "$status" > logs/pca_run_all.exit; if [ "$status" -ne 0 ] && [ -f results/pca/RUNLOG_PCA.md ]; then printf "\n步骤%s中断，退出码%s；见logs/pca_run_all.log和对应步骤日志。\n" "$step" "$status" >> results/pca/RUNLOG_PCA.md; fi' EXIT
python logs/pca_validate.py prepare
step=tests
CUDA_VISIBLE_DEVICES='' python test_pca.py > logs/pca_test.log 2>&1
CUDA_VISIBLE_DEVICES='' python test_ops.py > logs/pca_test_ops.log 2>&1
CUDA_VISIBLE_DEVICES='' python test_tree_ops.py > logs/pca_test_tree.log 2>&1
printf '\n单测：CPU test_pca.py、test_ops.py、test_tree_ops.py均通过；源码未修改。\n' >> results/pca/RUNLOG_PCA.md
step=fit
nohup python pca_mem.py data/train_emb.npy data/ops/pca.npz > logs/pca_fit.log 2>&1 < /dev/null & wait "$!"
python logs/pca_validate.py fit
step=baseline
nohup python pca_baseline.py > logs/pca_baseline.log 2>&1 < /dev/null & wait "$!"
python logs/pca_validate.py baseline
step=train
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nohup python train_pca.py --steps 30000 --out ckpt/pca/single.pt > logs/pca_single.log 2>&1 < /dev/null &
pid=$!;printf '%s\n' "$pid" > logs/pca_single.pid
wait "$pid"
python logs/pca_validate.py training
step=eval
nohup python eval_pca.py --mode none > logs/pca_eval_none.log 2>&1 < /dev/null & wait "$!"
nohup python eval_pca.py --mode cold --ckpt ckpt/pca/single.pt > logs/pca_eval_cold.log 2>&1 < /dev/null & wait "$!"
python logs/pca_validate.py eval
step=decode_cold
nohup python decode_eval.py --src results/pca/restored_pca_cold.pt --name pca_cold --results results/pca > logs/pca_decode_cold.log 2>&1 < /dev/null & wait "$!"
step=decode_none
nohup python decode_eval.py --src results/pca/restored_pca_none.pt --name pca_none --results results/pca > logs/pca_decode_none.log 2>&1 < /dev/null & wait "$!"
step=summary
python logs/pca_validate.py finish
echo 'PCA ALL COMPLETE; no idle GPU reservation'
