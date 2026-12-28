# Step 2　压缩潜树检索

从项目根目录运行。下面的命令创建新的实验目录。流水线串行启动各计算阶段，等待可用显存时只查询设备，各阶段结束时进程退出。只复用 Step 1 的冻结资产。完整复现包括两次 12,000 步训练与全量 QA。

```bash
export PY=/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python
export R="$PWD/runs/tree_retrieval/$(date +%Y%m%d_%H%M%S)"
mkdir "$R" && mkdir "$R/figures" "$R/checkpoints" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=5 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$R/mpl" CUDA_CACHE_PATH="$R/cuda_cache" TRITON_CACHE_DIR="$R/triton"
export HF_HOME="$R/hf" TMPDIR="$R" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd improvements/tree_retrieval_v1
OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 "$PY" -Bu prepare_cpu.py > "$R/teacher_cpu.log" 2>&1 &&
"$PY" -Bu run.py > "$R/pipeline.log" 2>&1
```

如 GPU 充足，可直接运行 run.py 使用同一 fp16 教师在 GPU 提取 MSC 特征。不要并发启动两条流水线。CPU 与 GPU 的半精度舍入可能产生差异。

- test_contracts.py 检查树形、接口隔离、局部路径、全叶梯度、20 步重建、回压节点计数与路由损失。
- train_router.py 按验证集在对话内的非平凡根检索任务选优，同时输出全量及 624 根混合候选诊断。
- protocol.py 负责数据边界和评分。开发集和测试集按 conv 0–4、5–9 分开，剔除空证据后实计 995、979 题。两个模型门禁通过后才读取开发集，锁定参数后读取全量。
- selective_decode.py 的检索构造函数只接收根与深度。roots 目录中每个文件对应独立实验配置，只有 bf16 根和 uint16 日期头。evaluation 和逐题记录只供离线计分与阅读器使用。
- evaluate_qa.py 复用原阅读器模板和计分协议。report.py 从完成的逐题结果计算表格、图表和配对统计，按实际展开量计入整树对照的额外分裂。最终检查见 verified.json。
