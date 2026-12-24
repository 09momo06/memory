# A2 一步恢复诊断

本模块与 `improvements/dmem_v3` 独立；`legacy/` 是开始诊断时的原代码副本。历史代码、模型和结果不修改。训练只用两个自然 train 完整根和一个 controlled_train 完整根，共192句。固定PCA、链式布局128/128/256/512、4层宽256的A2、一次恢复。

阶段：
- audit：历史逐更新监督覆盖、21例对齐分类、固定训练根选择。
- tokens：真实token权重、分类型损失与梯度、冻结Decoder验收。
- overfit：训练小集反复拟合，全部192句每次参加CE；最多原总预算2000更新或1800秒。
- postcheck：训练后实际A2的仅文本梯度及真实SONAR分批/直接反传一致性。
- finalize：配对预测、实测/推测报告和不含神经网络权重的审阅包。

环境依赖既有 `.conda/envs/dmem` 和本地 SONAR 缓存，包不含 SONAR 或 A2 权重。只用检查为空闲的GPU，不预留、不保活。

## 本轮实际路径

项目 `/home/lj/wtr/dmem`；历史 `runs/dmem_v3/20261127_151738_v3`；本轮 `runs/a2_diagnostics/20261130_102224`。

原始 full_critical_spans 在ASCII合成样本上的权重确实进入实际CE。本轮发现并扩展Unicode弯引号否定、cannot和部分时间单位。词表会把某些Unicode标点编码为UNK；新映射给替换片段分配原始字符区间，避免关键否定漏权重，不改变token ID或假装词表支持原字形。自然人名使用规则候选，不声称完美NER真值。

每次更新的CE包含所有192句。8句只是Decoder microbatch；每个microbatch对共享恢复向量求实际梯度，按全局权重分母累加，再一次回传A2。恢复向量没有detach，Decoder前向没有no_grad。CPU测试比较该链式法则与直接模型反传，梯度一致；GPU检查仅文本损失也给A2非零有限梯度，Decoder保持冻结。

## 复现

在原项目已有数据/缓存的条件下，选择新的RUN目录。先核对GPU实际空闲，再设置CUDA_VISIBLE_DEVICES。以下变量不替代GPU确认。

```bash
cd /home/lj/wtr/dmem
export DMEM_PROJECT=/home/lj/wtr/dmem
export DATA_ROOT="$DMEM_PROJECT/data"
export HISTORY="$DMEM_PROJECT/runs/dmem_v3/20261127_151738_v3"
export RUN="$DMEM_PROJECT/runs/a2_diagnostics/$(date +%Y%m%d_%H%M%S)_replay"
export PYTHON_BIN="$DMEM_PROJECT/.conda/envs/dmem/bin/python"
mkdir -p "$RUN/logs" "$RUN/cache" "$RUN/tmp"
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache"
export TMPDIR="$RUN/tmp"
export XDG_CACHE_HOME="$DMEM_PROJECT/.cache"
export HF_HOME="$DMEM_PROJECT/.cache/huggingface"
export TORCH_HOME="$DMEM_PROJECT/.cache/torch"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0 # 仅在实际检查0号卡可用后使用
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m unittest discover -s improvements/a2_diagnostics_20261130/tests -p 'test_*.py'
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m improvements.a2_diagnostics_20261130.run --stage audit --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --history-run "$HISTORY" --run-dir "$RUN" --device cpu
"$PYTHON_BIN" -m improvements.a2_diagnostics_20261130.run --stage tokens --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --history-run "$HISTORY" --run-dir "$RUN" --device cuda:0
"$PYTHON_BIN" -m improvements.a2_diagnostics_20261130.run --stage overfit --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --history-run "$HISTORY" --run-dir "$RUN" --device cuda:0 --config "$DMEM_PROJECT/improvements/a2_diagnostics_20261130/configs/overfit.json"
"$PYTHON_BIN" -m improvements.a2_diagnostics_20261130.run --stage postcheck --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --history-run "$HISTORY" --run-dir "$RUN" --device cuda:0
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m improvements.a2_diagnostics_20261130.run --stage finalize --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" --history-run "$HISTORY" --run-dir "$RUN" --device cpu
```

当前配置1964更新/1750秒是本轮中止36更新试跑后剩余预算；从零复现可原样用此配置。若单独完整2000/1800复现，显式复制配置并修改这两个上限，禁止借重跑绕过同一轮累计预算。实际36更新中止日志和资源账本保留。

`next_round/` 仅在小集有达到完整SONAR自由生成对照的信号时生成，包含三种目标的相同初始化哈希、相同基础批次和独立文本随机数计划；本轮不执行这些对照，不扩大B2或运行多seed。
