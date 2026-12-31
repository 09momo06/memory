# Split-Flow v2

使用项目规定的 Python 环境，模型与数据全程离线。复现实验时从项目根目录运行以下命令。先创建独立的新目录，避免对历史结果写入。

```bash
export PY=/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python
export R="$PWD/runs/split_flow_v2/$(date +%Y%m%d_%H%M%S)"
mkdir "$R" && mkdir "$R/figures" "$R/checkpoints" "$R/samples" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$R/mpl" CUDA_CACHE_PATH="$R/cuda_cache" TRITON_CACHE_DIR="$R/triton"
export HF_HOME="$R/hf" TMPDIR="$R" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd improvements/split_flow_v2
"$PY" -Bu run.py > "$R/pipeline.log" 2>&1
```

完整运行时各 GPU 阶段串行、退出后释放。运行中断后可使用仍在工作的同一 R 环境变量从最近一次检查点继续。所有训练与验证只使用 MSC。先锁定 MSC 的恢复参数和路由头，再在 LoCoMo dev 锁定检索系数。正式 LoCoMo 深度和问答评测在锁定后执行。旧版只在独立进程补齐缺失对照配置。

- `test_contracts.py` 验证可逆小波、正逆积分、空槽权重与输入隔离。`sonar_loss.py` 运行冻结解码器梯度检查。
- `train_split_flow.py` 同时训练四个深度，默认对所有中点步启用 checkpoint。已有运行 20261228_225251 的训练在第 8000 步后被另一个续训进程切换到保留部分激活值。该运行的 activation_plan.json 和 resume_8000_8001.json 记录了重放检查结果。
- `train_router.py` 按 624 个根的全池检索选优，临时主机内存中的 MSC 训练样本随进程退出释放。
- `roots/` 只保存 bf16 连续张量。会话日期仅在阅读器文本拼装阶段使用。evaluation、samples 以及逐题记录均为评分输出。
- `report.py` 仅读取已完成的实验结果和同窗基线，生成表格、统计、样例与图表。最终交付检查见 verified.json。
