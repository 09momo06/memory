# 语义记忆树的向量恢复实验

本目录独立于 LLaDA 主线。用本地 MiniLM 在 CPU 上做小规模可复现实验。运行目录内的原始向量是离线评测缓存，解码接口只接收根张量、层数、模型和采样种子。检索返回句子 ID，问答另需原文库。

## 复现

从 dmem 根目录运行，使用新的运行目录。脚本会在指定目录中写入同名结果。

```bash
set -e
PY=.conda/envs/dmem_dlm/bin/python
RUN=runs/dlm_tree/$(date +%Y%m%d_%H%M%S)_capacity
M=improvements.dlm_tree_v1.embedding_capacity
"$PY" -B -m pytest -q -p no:cacheprovider improvements/dlm_tree_v1/embedding_capacity/test_capacity.py
"$PY" -B -m "$M.prepare" "$RUN"
"$PY" -B -m "$M.train" "$RUN"
"$PY" -B -m "$M.diagnostics" "$RUN"
"$PY" -B -m "$M.joint" "$RUN"
"$PY" -B -m "$M.prepare" "$RUN" --test
"$PY" -B -m "$M.retrieve" "$RUN"
"$PY" -B -m "$M.reader" "$RUN"
MPLCONFIGDIR="$RUN/mpl" "$PY" -B -m "$M.report" "$RUN"
```

问答默认从每段会话的第 1–4 类有映射问题中随机取 20 题。全量时给 reader 加 `--per-conv 0`，给 report 加 `--label all`。默认路径指向服务器的本地模型，prepare 和 reader 都接受 `--model`。图表使用 Noto Sans CJK。原始数据沿用项目的每块 16 句及全局句子 ID。

## 模型和测量

- **语义树**。一个窗口内反复贪心选余弦最高的未配对节点，父键为两个子树向量均值。每对中最早出现的节点放左边，不使用相似度阈值。全窗口离线建树，能利用后到的内容。时间基线分别是相邻平衡配对和逐个追加、后进先出的左折叠链。
- **编码**。训练集去均值并旋转到正交主成分坐标。每个 384 维父节点交织两个孩子的前 192 维。第 d 层根保存每个叶子的前 384 / 2^d 维。固定编码下配对只改变排列和条件信息，主成分补零结果应与排列无关。
- **扩散**。令 u 为两孩子被截断部分的拼接，s 为该层训练样本的均方根。训练时 t 均匀取 1 到 8，a=cos(πt/16)，b=sin(πt/16)，构造 x_t=a·u/s+b·ε。网络以父向量、层号、噪声系数及 x_t 预测 u/s，损失为标准化 MSE。推断从独立高斯噪声开始，用预测干净坐标的确定性 DDIM 更新逐步恢复，保留已知前缀。one_step 仅调用同一网络末端一次。direct 用同宽模型、无噪输入直接回归。loss.csv 的验证损失使用真实父节点和固定噪声，各层至多取 512 对。depth.csv 从根自由展开，MSE 按完整叶向量逐坐标平均。
- **可学习编码**。joint.py 在固定交织上加共享零初始化残差，用多层带噪重建损失联合训练编码端与解码端。仅用 MSC，测试检索协议仍采用锁定的固定编码。该消融同时改变了训练损失和梯度路径。
- **线性界限**。diagnostics.py 将同一棵树下的有序叶向量拼接，按列去均值。若样本矩阵有 N 行、p 列，奇异值为 σ，秩 384 仿射自编码器的样本内最小逐坐标 MSE 为 Σ(i>384)σᵢ²/(Np)。只适用于指定排序、样本和线性模型。另用固定模型的五个采样种子量化波动。
- **流式插入**。每页最多 2^d 条。只看已写入根中可直接读取的叶前缀，取与新句最相似的页。溢出时把与新句最接近的一半旧句移到新页，其余留在原页。满页按语义重排，不足时按时间放置并补零。这里只借鉴 B+ 树页面分裂，目录线性扫描，不保证对数复杂度。插入只重写受影响页，不回读原句或历史完整向量。
- **问答**。每个会话的压缩根批量展开一次，临时叶向量用于精确打分。按余弦取五句，按时间重排并附对应会话日期。全部方法使用相同原文库、问答模型、提示和解码预算，同题同上下文只计算一次。按会话配对重采样 10,000 次给出百分位区间。没有评估无原文库时的文本生成质量或实时查询延迟。

## 输出

`nets.pt` 保存 MSC 的均值、主基底、扩散及直接回归模型。`joint.pt` 复用同一均值和主基底。`depth.csv`、`loss.csv`、`diagnostics.csv`、`joint_depth.csv` 和 `capacity.png` 展示恢复质量。`writes.csv`、`storage.csv` 分别记录插入耗时和页面数量。`rankings.jsonl` 给出每题预测的全局句子 ID，`retrieval.csv` 汇总证据命中与召回，`answers_20.csv`、`qa_20.csv`、`paired_20.csv` 给出问答及配对差异。
