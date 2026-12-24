#!/usr/bin/env bash
set -euo pipefail
cd /home/lj/wtr/dmem
source project_env.sh
eval "$(conda shell.bash hook)"
conda activate dmem
export CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
step=1
trap 'status=$?; printf "%s\n" "$status" > logs/ops_steps_1_3.exit; if [ "$status" -ne 0 ]; then printf "\n步骤 %s 失败，退出码 %s；后续步骤未执行，见 logs/ops_steps_1_3.log。\n" "$step" "$status" >> results/ops/RUNLOG_OPS.md; fi' EXIT
nohup python test_ops.py > logs/ops_test.log 2>&1 < /dev/null &
wait "$!"
grep -q 'all ops ok' logs/ops_test.log
nohup bash smoke_ops.sh > logs/ops_smoke.log 2>&1 < /dev/null &
wait "$!"
grep -q 'OPS SMOKE TEST PASSED' logs/ops_smoke.log
printf '\n### [步骤1] 测试完成（%s）\n\n命令：python test_ops.py；bash smoke_ops.sh。验收：all ops ok、OPS SMOKE TEST PASSED，均通过。日志：logs/ops_test.log、logs/ops_smoke.log。假数据结果不计入实验。\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" >> results/ops/RUNLOG_OPS.md
step=2
nohup python make_ops.py > logs/ops_make.log 2>&1 < /dev/null &
wait "$!"
python - <<'PY'
import json, numpy as np
from ops import OPS
report={}
for split in ('train','valid','test'):
    n=len(np.load(f'data/{split}_x.npy',mmap_mode='r'))
    if split=='test': assert n==846
    for op in OPS:
        path=f'data/ops/{split}_P_{op}.npy'
        a=np.load(path,mmap_mode='r')
        assert a.shape==(n,9,16,16) and a.dtype==np.float32
        assert np.isfinite(a).all()
        report[path]={'shape':list(a.shape),'dtype':str(a.dtype)}
json.dump({'passed':True,'files':report},open('results/ops/projection_validation.json','w'),indent=2)
PY
printf '\n### [步骤2] 投影预计算完成（%s）\n\n命令：python make_ops.py（单进程，workers=1）。验收：21个投影文件均通过形状、类型与有限性检查，test N=846，见 projection_validation.json；日志 logs/ops_make.log。\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" >> results/ops/RUNLOG_OPS.md
step=3
for op in merge_adj merge_fixed merge_global dct random select_fl svd; do
  nohup python eval_ops.py --op "$op" --mode none > "logs/ops_eval_${op}_none.log" 2>&1 < /dev/null &
  wait "$!"
  if [ "$op" = merge_adj ]; then
    python - <<'PY'
import json
op=json.load(open('results/ops/e1_merge_adj_none.json'))
main=json.load(open('results/e1_none_sim.json'))
report={'op_top1':op['top1'],'main_top1':main['top1'],'expected_top1':0.4834,'passed':op['top1']==main['top1']==0.4834}
json.dump(report,open('results/ops/merge_adj_baseline_check.json','w'),indent=2)
assert report['passed'],f'STOP: merge_adj baseline mismatch: {report}'
PY
  fi
done
printf '\n### [步骤3] 不还原基线完成（%s）\n\n命令：7个算子逐个运行 python eval_ops.py --op OP --mode none。验收：7个JSON已生成；merge_adj Top-1严格等于主实验0.4834，见 merge_adj_baseline_check.json。\n' "$(TZ=Asia/Shanghai date --iso-8601=seconds)" >> results/ops/RUNLOG_OPS.md
