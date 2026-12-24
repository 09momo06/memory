#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OPS=(merge_adj merge_fixed merge_global dct random select_fl svd)
step=waiting_for_baseline
trap 'status=$?; printf "%s\n" "$status" > logs/ops_steps_4_7.exit; if [ "$status" -ne 0 ]; then printf "\n步骤 %s 中断，退出码 %s；后续步骤未执行，见 logs/ops_steps_4_7.log。\n" "$step" "$status" >> results/ops/RUNLOG_OPS.md; fi' EXIT
while [ ! -f logs/ops_steps_1_3.exit ]; do sleep 3; done
if [ "$(cat logs/ops_steps_1_3.exit)" != 0 ]; then
  echo 'Steps 1--3 did not pass; training is not authorized to proceed.'
  exit 1
fi
python - <<'PY'
import json
assert json.load(open('results/ops/merge_adj_baseline_check.json'))['passed']
assert json.load(open('results/ops/projection_validation.json'))['passed']
PY
step=4
free_mb=$(nvidia-smi -i 4 --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$free_mb" -ge 46080 ]; then width=7; else width=4; fi
printf '\n### [步骤4] 训练开始（%s）\n\n7个模型统一 steps=15000、bs=256、lr=0.0003。启动时GPU4剩余显存 %s MiB，按指南每批 %s 个；只使用GPU4。命令：nohup python train_ops.py --op OP --steps 15000 --bs 256 --lr 0.0003 --out ckpt/ops/OP.pt。\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" "$free_mb" "$width" >> results/ops/RUNLOG_OPS.md
for ((start=0;start<7;start+=width)); do
  pids=()
  for ((j=start;j<start+width && j<7;j++)); do
    op=${OPS[j]}
    test ! -e "ckpt/ops/$op.pt"
    nohup python train_ops.py --op "$op" --steps 15000 --bs 256 --lr 0.0003 --out "ckpt/ops/$op.pt" > "logs/ops_$op.log" 2>&1 < /dev/null &
    pid=$!
    pids+=("$pid")
    printf '%s\n' "$pid" > "logs/ops_train_$op.pid"
  done
  failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
  done
  [ "$failed" -eq 0 ] || { echo 'Training process failed; inspect logs before any retry.'; exit 1; }
done
python - <<'PY'
import json, math
from pathlib import Path
from ops import OPS
out={}
with open('results/ops/RUNLOG_OPS.md','a') as f:
    f.write('\n### [步骤4] 训练验收\n\n```text\n')
    for op in OPS:
        log=json.load(open(f'ckpt/ops/{op}_log.json'))
        assert len(log)==31 and log[-1]['step']==14999
        assert all(math.isfinite(r[k]) for r in log for k in ['val','train','val_base'])
        best=min(log,key=lambda r:r['val'])
        line=Path(f'logs/ops_{op}.log').read_text().strip().splitlines()[-1]
        assert line.startswith('saved best ckpt')
        f.write(line+'\n')
        out[op]={'best_step':best['step'],'best_val':best['val'],'no_restore_val':best['val_base'],'log_entries':len(log),'completed_steps':15000,'bs':256,'lr':0.0003,'final_line':line}
    f.write('```\n\n验收：7个模型训练完成。X>=Y的算子如实保留，不按失败处理。未修改训练超参数。\n')
json.dump({'passed':True,'operators':out},open('results/ops/training_validation.json','w'),indent=2)
PY
step=5
for op in "${OPS[@]}"; do
  nohup python eval_ops.py --op "$op" --mode cold --ckpt "ckpt/ops/$op.pt" > "logs/ops_eval_${op}_cold.log" 2>&1 < /dev/null &
  wait "$!"
  python - "$op" <<'PY'
import json, math, sys
op=sys.argv[1]
d=json.load(open(f'results/ops/e1_{op}_cold.json'))
assert math.isfinite(d['consistency_err']) and d['consistency_err']<1e-3, f'STOP: consistency_err for {op}: {d["consistency_err"]}'
assert len(d['traj'])==8 and d['n_blocks']==846
with open('results/ops/RUNLOG_OPS.md','a') as f: f.write(f'\n步骤5 {op}：'+json.dumps(d)+'\n')
PY
done
printf '\n### [步骤5] 验收通过：7个还原指标JSON及张量已生成，一致性误差均小于1e-3。\n' >> results/ops/RUNLOG_OPS.md
step=6
for op in "${OPS[@]}"; do
  echo "Decoding $op"
  nohup python decode_eval.py --src "results/ops/restored_${op}_cold.pt" --name "ops_${op}_cold" --results results/ops > "logs/ops_decode_${op}_cold.log" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "$pid" > "logs/ops_decode_${op}_cold.pid"
  wait "$pid"
  python - "$op" <<'PY'
import json, sys
op=sys.argv[1]
d=json.load(open(f'results/ops/dec_ops_{op}_cold.json'))
assert d['n_sent']==13536
with open('results/ops/RUNLOG_OPS.md','a') as f: f.write('\n步骤6 '+op+'：'+json.dumps(d)+'\n')
PY
done
printf '\n### [步骤6] 7组还原文本解码完成。可选的7组不还原文本解码未运行：优先完成指南规定的还原比较。\n' >> results/ops/RUNLOG_OPS.md
step=7
nohup python summarize_ops.py > logs/ops_summary.log 2>&1 < /dev/null &
wait "$!"
nohup python logs/ops_finalize.py > logs/ops_finalize.log 2>&1 < /dev/null &
wait "$!"
echo 'OPS experiment complete; final figure inspection pending.'
