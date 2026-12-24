#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$DMEM_ROOT"
OPS=(merge_adj merge_fixed merge_global dct random select_fl svd)
step=1
holder_pid=''
start_hold() {
  if [ -n "$holder_pid" ] && kill -0 "$holder_pid" 2>/dev/null; then return; fi
  rm -f logs/tree_hold.stop
  nohup python logs/tree_hold.py >> logs/tree_hold.log 2>&1 < /dev/null &
  holder_pid=$!
  printf '%s\n' "$holder_pid" > logs/tree_hold.pid
  for ((j=0;j<30;j++)); do
    if [ -f logs/tree_hold.ready ]; then return; fi
    if ! kill -0 "$holder_pid" 2>/dev/null; then echo 'GPU holder failed'; return 1; fi
    sleep 1
  done
  return 1
}
release_hold() {
  if [ -n "$holder_pid" ]; then
    touch logs/tree_hold.stop
    wait "$holder_pid"
    holder_pid=''
  fi
}
finish() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > logs/tree_run.exit
  if [ "$status" -ne 0 ]; then
    printf '\n步骤%s中断（退出码%s）；已停止后续步骤。查看logs/tree_run.log及当前步骤日志。\n' "$step" "$status" >> results/ops_tree/RUNLOG_TREE_OPS.md
  fi
  start_hold || true
  if [ -n "$holder_pid" ]; then wait "$holder_pid" || true; fi
  exit "$status"
}
trap finish EXIT
while [ ! -f logs/tree_step1.exit ]; do sleep 3; done
test "$(cat logs/tree_step1.exit)" = 0
# Re-run all required tests after adding the support scripts; no experimental code changes.
nohup python test_ops.py > logs/tree_test_ops.log 2>&1 < /dev/null &
wait "$!"
nohup python test_tree_ops.py > logs/tree_test_tree_ops.log 2>&1 < /dev/null &
wait "$!"
(cd results/ops_tree/smoke_work; export PY="$DMEM_ROOT/.conda/envs/dmem/bin/python"; nohup bash ../../../smoke_tree_ops.sh > ../../../logs/tree_smoke.log 2>&1 < /dev/null & wait "$!")
python logs/tree_validate.py 1
step=2
start_hold
for op in "${OPS[@]}"; do
  echo "Generating multilevel data: $op"
  nohup python make_tree_ops.py --op "$op" > "logs/tree_data_$op.log" 2>&1 < /dev/null &
  wait "$!"
done
python logs/tree_validate.py 2
step=3
release_hold
free_mb=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$free_mb" -ge 46080 ]; then width=7; else width=3; fi
printf '\n### [步骤3] 开始训练\n\nGPU2剩余显存%s MiB，每批%s个；统一steps=30000、bs=256、lr=0.0003。命令：nohup python train_ops.py --op OP --multilevel --steps 30000 --bs 256 --lr 0.0003 --out ckpt/ops_tree/OP.pt > logs/tree_OP.log 2>&1 &。\n' "$free_mb" "$width" >> results/ops_tree/RUNLOG_TREE_OPS.md
for ((start=0;start<7;start+=width)); do
  pids=()
  for ((j=start;j<start+width && j<7;j++)); do
    op=${OPS[j]}
    test ! -e "ckpt/ops_tree/$op.pt"
    nohup python train_ops.py --op "$op" --multilevel --steps 30000 --bs 256 --lr 0.0003 --out "ckpt/ops_tree/$op.pt" > "logs/tree_$op.log" 2>&1 < /dev/null &
    pid=$!; pids+=("$pid"); printf '%s\n' "$pid" > "logs/tree_train_$op.pid"
  done
  failed=0
  for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
  test "$failed" = 0
done
python logs/tree_validate.py 3
step=4
for op in "${OPS[@]}"; do
  for mode in none cold; do
    args=(--op "$op" --mode "$mode")
    if [ "$mode" = cold ]; then args+=(--ckpt "ckpt/ops_tree/$op.pt"); fi
    nohup python eval_tree_ops.py "${args[@]}" > "logs/tree_eval_${op}_${mode}.log" 2>&1 < /dev/null &
    wait "$!"
    python logs/tree_validate.py 4one "$op" "$mode"
  done
done
python logs/tree_validate.py 4
step=5
for op in "${OPS[@]}"; do
  echo "Decoding chain m1: $op"
  nohup python decode_eval.py --src "results/ops_tree/restored_${op}_cold_chain_m1.pt" --name "tree_${op}_cold_chain_m1" --results results/ops_tree > "logs/tree_decode_${op}_chain_m1.log" 2>&1 < /dev/null &
  pid=$!; printf '%s\n' "$pid" > "logs/tree_decode_${op}.pid"
  wait "$pid"
  python logs/tree_validate.py 5one "$op"
done
step=6
start_hold
nohup python summarize_tree_ops.py > logs/tree_summary.log 2>&1 < /dev/null &
wait "$!"
nohup python logs/tree_validate.py 6 > logs/tree_final_validation.log 2>&1 < /dev/null &
wait "$!"
echo 'TREE OPS COMPLETE; figure inspection pending'
