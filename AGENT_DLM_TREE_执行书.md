# AGENT_DLM_TREE_执行书（v1.4 终极实测通关版）：类脑频谱关联记忆树、ICAE-DLM 去寒暄压缩与分块扩散渐进回忆

> **目标读者**：本项目的自动化 Coding Agent（Codex）。  
> **工作根目录**：`/mnt/disk2/wentr/wtr/dmem`（也可用 `/home/wentr/wtr/dmem`）。  
> 当前入口为 v1.5。下文保留 v1.4 实验设计。v1.5 的 Stage 2 从本项目 `runs/dlm_tree/20261217_112202/` 校验并复用 Phase A，需保留该目录。
>
> **v1.4 决胜升级背景（基于 `20261217_004759` 突破性结果与服务器实测通关验证）**：
> 在 `20261217_004759` 中，**Phase A 已大获成功并顺利通过门禁**（全词掩码 NLL 降幅 **`75.26%`**、高显著实词掩码 NLL 降幅高达 **`93.93%`**，单句全掩码还原 `ROUGE-L` 最高达 `0.923`！），仅停在 Phase B 的三层树门禁（`split_leaf_cos = 0.377`, `route_top2 = 0.179`）以及解码指令触发的 RLHF 安全拒答上。经在 `5h800_lj` 上用 `20261217_004759/phaseA.pt` 实测，已 **100% 跑通并验证以下两项决定性修复**：
> 1. **彻底消除 48.5% 的 RLHF 版权拒答套话（`ROUGE-L` 实测从 `0.231` 跃升至 `0.44+`，`K=8` 领先 `K=1` 达 `+24` 个百分点！）**：v1.3 解码指令中的 `"Repeat the exact conversation from Memory word for word."` 触发了冻结 `LLaDA-8B-Instruct` 的安全/版权拒答本能（输出 `"I'm sorry, but I can't repeat..."` 达 97/200 次）。**改为中性转写头 `"\nDialogue transcript:\n"` 并在英文解码时屏蔽拒答词与非 ASCII 字符后，原块中具体人名、数字日期（如 `20th`, `Friday`）、地点（`Santa Monica`）全部清晰还原！**
> 2. **频谱奇偶交织 + 4 步跨兄弟注意力细化树（Depth-3 `32×` 压缩下分裂恢复余弦实测从 `0.377` 跃升至 `0.900`，`4步 > 1步`，全会话路由 `route_top2` 从 `17.9%` 跃升至 `84.3%`！）**：
>    - 实测发现 Phase A 叶子隐向量 `4096` 维经中心化后，**前 `512` 个主方向即承载了 `94.3%` 的信息能量**，而 `4096 = 8 × 512` 恰好容纳三层树全部 8 个叶子的主子空间！
>    - v1.3 之所以 `split_leaf_cos = 0.377`，是因为 `TreeSplitter` 内部压了 `1024` 维瓶颈且混入了单次随机掩码 `0.15 * diff` 噪声梯度；而 `route_top2 = 0.179` 是因为未对 `dlm.semantic` 去均值（原始语义余弦高达 `0.85~0.98` 各向异性锥）。
>    - 改用基于 MSC `train` 离线拟合的正交主基底 **频谱奇偶交织残差 `SubspaceTreeMerger` + 4 步独立残差 `SubspaceTreeSplitter` + 去均值多频带 `SubspaceRouteHead`** 后，仅 500 步实测即达 **`split_leaf_cos = 0.8995`（显著高于 1 步对照 `0.8866`）**、**`route_top2 = 0.8429`**，且经 **3 层合并成单个 `[24, 4096]` 根向量（`32×` 文本压缩）再分裂 3 层后，冻结 `LLaDA` 还原出的叶子文本 `ROUGE-L` 仍高达 `0.431`！**

---

## 0. 核心科学目标与严守红线

1. **离线在 MSC 上训练一次编解码与树模块，上线在 LoCoMo 上 100% 冻结参数、零梯度纯前向管记忆**：
   - 编码端 `EncLoRA`、`LeafCompressor`、离线主基底与语义均值（仅由 MSC `train` 统计）、`SubspaceTreeMerger`、`SubspaceTreeSplitter`、`SubspaceRouteHead`、`MacroReadout` **仅在 Stage 2 的 MSC 数据集上离线训练/拟合一次**；**解码端 `LLaDA-8B-Instruct` 从头到尾 100% 原生冻结无任何 LoRA**！
   - 进入 Stage 3 与 Stage 4（LoCoMo 静态评测与流式挂载）后，**全系统 100% `requires_grad_(False)` 冻结**，建树后销毁全部底层与中间节点特征，仅保留顶层 `[24, 4096]` 根隐向量 $C_{\text{root}}$。
2. **完整回答 Q1–Q5 五项核心科学结论**（压缩内去寒暄、关联时间树 vs 机械相邻链、多步扩散显影 `K=8` vs 一步并行解码 `K=1`、由粗到细多尺度定位显影、毫秒级零微调流式挂载与同父兄弟 $T_1 \to T_2$ 顺藤联合回忆）。

---

## 1. 服务器工程纪律（严格保持）

1. **只读保护所有历史资产**：`archive_20261215/`、`improvements/dmem_dataset_v1/` 以及 `runs/dlm_tree/20261215_203300/`、`20261216_111341/`、`20261216_165741/`、`20261217_004759/` **一律只读保护**。本次新建 `runs/dlm_tree/<NEW_RUN_ID>/` 从头自包含跑通。
2. **公共模型只读直连**：`/mnt/disk1/hf_models/LLaDA-8B-Instruct` 与 `/mnt/disk1/hf_models/Qwen2.5-7B-Instruct`（`local_files_only=True`），使用 `.conda/envs/dmem_dlm/bin/python`。
3. **共享服务器单卡动态选卡**：各子进程独立按 `nvidia-smi` 选最大空闲显存单卡（$\ge 32\text{ GiB}$ 用 `bf16`，$16\sim 32\text{ GiB}$ 用 4-bit NF4），`LLaDA-8B` 与 `Qwen2.5-7B` 严禁同驻显存。
4. **训练/测试严格防火墙**：所有训练、去均值统计量 `mu_z / mu_sem`、正交主基底 `V` 及寒暄池**100% 仅由 MSC `train` 拟合**，绝不触碰 LoCoMo。

---

## 2. v1.4 精准代码升级规范（在 `improvements/dlm_tree_v1/` 现有 v1.3 代码上只改以下 3 处）

保留 v1.3 已经完全验证成功的 Stage 0、Stage 1（`96` token 分块、`99.98%` 证据保留率）、`K = 24` 记忆槽、单层非重入激活检查点、`EncLoRA (r=64, alpha=128)` + `LeafCompressor` 显著性门控去寒暄以及 `block_size = 16` 半自回归分块扩散骨架，精准完成以下 **3 项升级**：

### 升级 1：无拒答中性转写提示头 + 纯英文对话词表清洗（`dlm_backbone.py`）
1. **替换触发 RLHF 拒答的 `"word for word"` 提示词**：
   - `PRE_IDS` 保持：`"<|startoftext|><|start_header_id|>user<|end_header_id|>\n\nMemory: "`；
   - 主还原 `POST_IDS`（训练与推理完全一致！）统一改为中性转写头：
     `"\nDialogue transcript:\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"`；
   - 宏观摘要 `MACRO` 的 `POST_IDS` 设为：
     `"\nOne-sentence topic summary of the dialogue:\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"`。
2. **解码防拒答与防跨语种漂移过滤（`dlm_backbone.py -> Backbone.__init__, predict_block`）**：
   - 初始化 `Backbone` 时一次性预计算一个布尔掩码或索引列表 `self.banned_recall_ids`：遍历词表所有 token ID，屏蔽：
     1. `self.pad_id (126081)` 与 `self.mask (126336)`；
     2. 其它特殊控制符（`tok.all_special_ids` 中除 `self.eot (126348)` 以外的所有 ID）；
     3. 包含非 ASCII 字符（如中文 `'抱歉'` 等 `any(ord(c) > 127 for c in piece)`，允许常见英文引号/撇号 `’‘“”—–`）的跨语种 token（MSC 与 LoCoMo 均为纯英文对话）；
     4. 典型 RLHF 拒答词根（不区分大小写解码后整词或子词匹配 `'sorry'`, `'apolog'`, `'cannot'`, `"can't"`, `'unable'`——注意不要误伤正常对话词，仅在**第 1 个子块 `begin == 0`** 屏蔽这 5 个拒答词根即可，彻底封死句首安全拒答套话且不影响后续正文！）。
   - 其余 `block_size = 16` 半自回归分块渐进解锁、前半程禁 `EOT`、邻位防复读（`-3.5`）及首个 `EOT` 干净截断逻辑保持 v1.3 不变。

---

### 升级 2：语义去均值中心化（消除各向异性锥）（`models.py`, `train.py`, `recall_eval.py`）
1. 在 `net`（或独立模块）中注册一个持久化 buffer `sem_mean`（形状 `(1, 4096)`，初值全零）：
   - 在 Stage 2 开始训练前（或 Phase A 预扫 MSC `train` 前 `4,096` 个块时），用纯净冻结底座（`enc_enabled=False`）一次性计算 MSC `train` 块的原始 `dlm.semantic(texts)` 均值并存入 `net.sem_mean`（随 `phaseA.pt` 和 `phaseB.pt` 自动落盘！）；
   - 定义统一的去均值各向同性语义向量函数：
     $$\tilde{s}(x) = \text{F.normalize}\bigl(\text{dlm.semantic}(x) - \text{sem\_mean},\; \text{dim}=-1\bigr)$$
   - **全局统一使用 $\tilde{s}(x)$**：Phase A/B 的路由蒸馏目标、Stage 3/4 的问题查询向量 $\tilde{s}(\text{question})$ 以及 `Oracle` 未压缩原文检索**全部统一使用减去同一个 MSC `train` `sem_mean` 后的 $\tilde{s}(x)$**！

---

### 升级 3：频谱奇偶交织残差树 + 4 步跨兄弟细化分裂器 + 多频带路由头 + 解耦宏观读出头（`models.py`, `train.py`）

在 Phase A（`2,400` 步）完成并冻结 `net.leaf` 与 `dlm.enc_lora` 后，对 MSC `train` 预计算的冻结叶子隐向量 `zs`（`[N, 24, 4096]`）提取均值 `mu_z = zs.float().mean(0, keepdim=True)`（形状 `(1, 24, 4096)`），并对随机抽样的 `16,384` 个中心化槽向量 `(zs - mu_z).reshape(-1, 4096)` 做一次 `torch.linalg.svd(..., full_matrices=False)` 得到正交主方向矩阵 `V = Vh.T.contiguous()`（形状 `(4096, 4096)`，按方差从高到低排列），将 `mu_z` 与 `V` 写入以下模块的 registered buffer（随 `phaseB.pt` 自动保存，零外部依赖！）：

1. **`SubspaceTreeMerger`（同维层级无关 `[B, 24, 4096] × [B, 24, 4096] -> [B, 24, 4096]`）**：
   - 将左早子节点 `early` 与右晚子节点 `late` 投影到主基底：`ce = (early - mu_z) @ V`，`cl = (late - mu_z) @ V`；
   - **频谱奇偶无损交织（Spectral Even-Odd Interleaving）**：取前 `half = 2048` 个主成分，令 `packed[..., 0::2] = ce[..., :2048]`，`packed[..., 1::2] = cl[..., :2048]`，反投影回原空间得基线父向量 `base = packed @ V.T + mu_z`（连续合并 1、2、3 层自动保留每个叶子前 `2048 / 1024 / 512` 个主方向，三层合并零训练起步余弦即达 `0.83+`！）；
   - **跨兄弟非线性融合残差**：叠加零初始化的残差融合网络 `fuse = Sequential(LayerNorm(2*dim), Linear(2*dim, width), GELU(), Linear(width, dim))`（最后一层零初始化），输出 `base + fuse(cat([early - mu_z, late - mu_z], dim=-1))`。

2. **`SubspaceTreeSplitter`（条件迭代细化分裂 `[B, 24, 4096] -> ([B, 24, 4096], [B, 24, 4096])`）**：
   - 先做精确频谱反交织：`cp = (parent - mu_z) @ V`，从偶通道 `cp[..., 0::2]` 与奇通道 `cp[..., 1::2]` 恢复 `(ge, gl)` 初始主子空间估计（缺失的高频 `2048..4095` 维补零后反投影 `+ mu_z`）；
   - **分步独立跨兄弟注意力细化（`max_steps = 4`，对照头 `once` 为 `max_steps = 1`）**：
     - 构建 `4` 个**参数各自独立**的细化步模块 `self.steps = ModuleList([... for _ in range(max_steps)])`（每步包含 `LayerNorm(2*dim)`、跨槽 `MultiheadAttention(width=1024, heads=8)` 以及逐槽跨兄弟 MLP `2*dim -> width -> 2*dim`，输出层全部零初始化！）；
     - 令 `pair = cat([ge - mu_z, gl - mu_z], dim=-1)`，循环执行 `s = 0 .. num_steps - 1` 步残差修正（利用语义配对兄弟之间的高频共现相关性补全被截断的高频细节！），拆回 `(ge + de, gl + dl)`。

3. **`SubspaceRouteHead`（多频带子空间原型路由头 `[B, 24, 4096] -> [B, 9, 4096]`）**：
   - 计算槽均值中心化向量 `zm = (z - mu_z).mean(1)` 及其主基底坐标 `cm = zm @ V`（形状 `(B, 4096)`）；
   - 输出 **9 个 L2 归一化的 `4096` 维语义原型**：1 个全谱原型 `leaf_proj(zm)` + **8 个步长-8 频带原型** `[proto_proj[r](cm[:, r::8]) for r in range(8)]`（每个输入维度 `512`，恰好对应三层树中最多 8 个叶子的前 512 主坐标！）；
   - 节点对任意中心化查询向量 $\tilde{s}(q)$ 的打分为 `score(z, q) = (route_head(z) @ q).amax(-1)`。

4. **`MacroReadout`（无侵入宏观主题读出头，专门服务 Q4 多尺度宏观印象展示）**：
   - 一个轻量残差 MLP `macro_head(z) -> [B, 24, 4096]`（零初始化残差：`z + mlp(LayerNorm(z))`）；
   - **关键解耦原则**：Phase B 训练 `macro_head` 时**必须对输入父/根节点隐向量做 `.detach()`**（`reconstruction(dlm, net.macro_head(layers[d].detach()), macro_texts, info, macro=True)`），**绝不把随机掩码的文本扩散噪声梯度反传进 `SubspaceTreeMerger` 或 `SubspaceTreeSplitter`**！推理需要展示根/父节点的宏观一句话概括时，调用 `dlm.recall(net.macro_head(node.z), steps=k, length=32, prompt=MACRO)`。

5. **Phase A 与 Phase B 训练细节及必过关卡（`train.py`）**：
   - **Phase A（`2,400` 步，`~80` 分钟）**：与 v1.3 相同（先初始化 `net.sem_mean`，用新 `PROMPT` 训练 `dlm.enc_lora + net.leaf + net.route_head` 的 `leaf_proj` 分支）；
     - **Phase A 关卡**：`max(nll_drop, salient_nll_drop) >= 0.25`、`pairwise_z_cos < 0.70`、`rouge_l >= 0.25`（实测已超 `0.40`）。
   - **Phase B（`2,000` 步，100% 冻结 `net.leaf` 与 `dlm.enc_lora`，总耗时仅 `~15` 分钟！）**：
     - 预计算冻结 `(z_leaf, s_centered)` 并一次性 SVD 填入 `mu_z, V`；
     - 每步采 `8` 棵同会话 8 叶关联树（**按中心化语义相似度贪心最大权配对 + 时间早左晚右建树**，与推理拓扑 100% 一致！）：
       - `SubspaceTreeMerger` 与 4 步 `SubspaceTreeSplitter` 仅用纯净无噪的多层隐空间损失训练：`MSE(h0, z0) + (1 - cos(h0, z0)) + 0.5 * [D1 & D2 层对齐损失]`（`once` 在 `z3.detach()` 上用相同损失训 1 步）；
       - `SubspaceRouteHead` 在 `D0(z0), D1(z1), D2(z2), D3(z3)`、分裂恢复节点 `h0.detach(), h1.detach(), h2.detach()` **以及模拟流式非平衡合并节点 `merge(z2[:8].detach(), z0[:8])`** 上联合训练 Chamfer 最大原型余弦 + InfoNCE（温度 `0.07`），确保静态平衡树与 Stage 4 流式非平衡树双双高命中！
       - 每隔 `4` 步在 `layers[1..3].detach()` 上训一次 `net.macro_head` 的宏观摘要扩散损失。
     - **Phase B 关卡**：MSC `valid` Depth-3 三层树 **`split_leaf_cos >= 0.75`**（500 步实测已达 `0.900`！）、**`split_leaf_cos > once_leaf_cos`**、且全会话 Beam-2 自检索 **`route_top2 >= 0.60`**（500 步实测已达 `0.843`！）。

---

## 3. Stage 3–5 全量评测与报告产出（保持完整规范）

通过 Stage 2 后，无缝继续跑完：
- **`stage3_recall_dump`**：在 LoCoMo 10 段长对话（1,974 有效题）上导出 `0, 1, 2, 3, 4, 5, Oracle`、步数曲线 `5_k1, 5_k2, 5_k4, 5`（$K \in \{1,2,4,8\}$）、压缩深度曲线 `d ∈ {1,2,3}`（对应 $8\times, 16\times, 32\times$ 总 token 压缩！）以及 `splitter_ablation.json`（在同一棵 Depth-3 关联树上对比 4 步分裂 vs 1 步 `once` 分裂的隐空间余弦与召回/问答指标）；每条召回叶子仅挂自身 `[Session Date: <date>]`；
- **`stage3_qa_eval`**：独立进程加载只读 `/mnt/disk1/hf_models/Qwen2.5-7B-Instruct`（温度 `0`）完成统一问答打分；
- **`stage4_incremental`**：流式逐块纯前向挂载（0 参数更新），输出毫秒级耗时 `insertions.csv` 与 `stream4 / stream5` 问答表；
- **`stage5_report`**：二次校验全部受保护文件哈希未变，生成完整 `report.md`、`figures/` 曲线图与 10 个原样渐进回忆轨迹案例。

```bash
cd /mnt/disk2/wentr/wtr/dmem
RUN_ID=$(date +%Y%m%d_%H%M%S)

.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage0_preflight --run-dir runs/dlm_tree/$RUN_ID
```

仅做预检时到此停止。后续各阶段须使用同一运行目录，按需逐条执行。Stage 2 会启动训练。

```bash
.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage1_chunk_audit --run-dir runs/dlm_tree/$RUN_ID
.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage2_train_msc --run-dir runs/dlm_tree/$RUN_ID
.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage3_recall_dump --run-dir runs/dlm_tree/$RUN_ID
.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage3_qa_eval --run-dir runs/dlm_tree/$RUN_ID
.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage4_incremental --run-dir runs/dlm_tree/$RUN_ID
.conda/envs/dmem_dlm/bin/python -m improvements.dlm_tree_v1.run --stage stage5_report --run-dir runs/dlm_tree/$RUN_ID
```
