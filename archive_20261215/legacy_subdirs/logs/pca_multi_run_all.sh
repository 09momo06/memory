#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$DMEM_ROOT"
step=prepare
trap 'status=$?; printf "%s\n" "$status" > logs/pca_multi_run_all.exit; if [ "$status" -ne 0 ] && [ -f results/pca/tree_multi/RUNLOG_MULTI.md ]; then printf "\n步骤%s退出，状态%s，后续未执行；见logs/pca_multi_run_all.log。\n" "$step" "$status" >> results/pca/tree_multi/RUNLOG_MULTI.md; fi' EXIT
python logs/pca_multi_validate.py prepare
step=test
CUDA_VISIBLE_DEVICES='' python test_pca.py > logs/pca_multi_test.log 2>&1
step=data
nohup python make_tree_pca.py > logs/pca_multi_data.log 2>&1 < /dev/null & wait "$!"
python logs/pca_multi_validate.py data
step=train
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nohup python train_pca.py --multilevel --steps 30000 --out ckpt/pca/multi.pt > logs/pca_multi.log 2>&1 < /dev/null &
pid=$!;printf '%s\n' "$pid" > logs/pca_multi.pid
wait "$pid"
python logs/pca_multi_validate.py training
step=eval_none
nohup python eval_tree_pca.py --mode none --results results/pca/tree_multi > logs/pca_multi_eval_none.log 2>&1 < /dev/null & wait "$!"
python logs/pca_multi_validate.py eval none
step=eval_cold
nohup python eval_tree_pca.py --mode cold --ckpt ckpt/pca/multi.pt --results results/pca/tree_multi > logs/pca_multi_eval_cold.log 2>&1 < /dev/null & wait "$!"
python logs/pca_multi_validate.py eval cold
step=decode_m1
nohup python decode_eval.py --src results/pca/restored_pca_cold_chain_m1.pt --name pca_cold_chain_m1 --results results/pca > logs/pca_multi_decode_m1.log 2>&1 < /dev/null & wait "$!"
step=decode_m4
nohup python decode_eval.py --src results/pca/restored_pca_cold_chain_m4.pt --name pca_cold_chain_m4 --results results/pca > logs/pca_multi_decode_m4.log 2>&1 < /dev/null & wait "$!"
step=summary
python logs/pca_multi_validate.py finish
echo 'PCA MULTI ALL COMPLETE; GPU released without idle reservation'
