# AGENT 执行书（Step 2）：基于压缩潜树的自顶向下 Query 路由与局部斯坦纳子树流扩散还原（Tree-Routed Selective Flow-DiffAE）

> **更新时间**：2026-12-27  
> **目标服务器与账户**：`5h800_wentr`（工作根目录：`/home/wentr/wtr/dmem`）  
> **Python 环境**：`/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`  
> **直接只读复用资产（零重训 Stage 1 潜树与 Stage 2 流扩散主干！）**：
> - `runs/tree_diff/20261224_112747/`：`sonar_norm_stats.npz`、`step0_sonar_check.json`、`train_dp.npz`、`valid_dp.npz`、`test_dp.npz`；
> - `runs/tree_diff/20261224_230542/`：`pca.pt`、`kl.pt`、`checkpoints/best_haar_tree.pt`（含 `HaarTree`、`SlotGate`、`TopicHead`）、`checkpoints/det12.pt`；
> - `runs/tree_diff/20261226_221603/`：`flow_residual_scales.json`、修复单维尺度后的最优流扩散模型 `checkpoints/flow12.pt`；
> - 本地共享离线模型：`/home/wentr/wtr/dmem/.cache/models/sonar_hf/`（`SONAR` 编解码器）、`/mnt/disk1/hf_models/bge-m3`（`1024` 维检索教师/查询编码器）、`/mnt/disk1/hf_models/Llama-3.1-8B-Instruct`（冻结本地 QA 阅读器）。  
> **本阶段代码与产物路径**：代码写入 `improvements/tree_retrieval_v1/`，运行产物写入 `runs/tree_retrieval/<NEW_RUN_ID>/`。

---

## 0. 路线图定位与 Step 2 核心科学问题

在老师制定的四步研究路线图中，**Step 1（`20261226_221603`）已完成理论压缩深度上限测试**：自训练 `HaarTree + 12L Flow-DiffAE + Full-Tree DPS` 在双数据集上打穿 `Dmax = 3`（`8×` 压缩，单根约 24 句，`Top-1 = 100%`，`ROUGE-L = 0.650 / 0.719`），并在 `D = 4`（`16×` 压缩，单根约 49 句）仍保持 `99.69% Top-1` 与 `ROUGE-L > 0.50`。同时，Step 1 实验 A 揭示了一个关键物理现象：若要求从单个根节点**一次性盲展开全部 $2^D$ 个叶子**，根节点承载的联合熵不变，因此 `Semantic-Causal Tree` 与 `Chronological Tree` 在整树全展开下得分接近。

**Step 2（本执行书）进入路线图「第二步：能检索、按需局部扩散还原」**，核心要攻克并验证三个科学命题：
1. **整段长对话级语义因果森林 vs 时间顺序森林的检索分水岭**：
   将每段跨会话长对话（`LoCoMo-10` 每段含 `832 ~ 1,616` 句、`259 ~ 537` 个同主题 DP 叶块）压缩为高度封顶在 $D_c \in \{2, 3, 4\}$（对应 **`4× / 8× / 16×` 向量存储压缩**）的压缩根森林，**内存中仅保存压缩根张量 $W_{\text{root}}^{(m)} \in \mathbb{R}^{4 \times 1024}$**（不存叶子向量、不存中间节点、不存原文）。证明在给定有限分支展开预算 $B$ 时，`Semantic-Causal` 树因同主题高度聚拢、跨会话因果链同树共址，在证据召回率（尤其跨轮多跳问题）与计算节省比上显著击败 `Chronological` 与 `Random` 树。
2. **零存储开销的跨空间多切面路由头（Zero-Storage Cross-Space Multi-Facet Router $\mathcal{R}_\vartheta$）**：
   先验诊断表明，`SONAR` 作为句子自编码空间，问句（`"When did X...?"`）与第一人称对话陈述句（`"X: I..."`）存在句法/人称正交偏移（`LoCoMo dev` 上 `D=0` 原始 `SONAR` 余弦 `R@10 = 0.3755`，而 `BGE-M3` 达 `R@10 = 0.5497`）。本阶段**严禁在任何树节点上额外存储 `BGE-M3` 向量（零字节额外存储！）**，而是仅在 `MSC train` 上自监督训练一个轻量级只读投影路由头 $\mathcal{R}_\vartheta(W, \ell)$，在检索遍历时直接从压缩 `SONAR`-Haar 节点张量 $W \in \mathbb{R}^{4 \times 1024}$ 实时解码出 **1 个子树中心向量 + 4 个二阶前瞻子分支切面向量（4-Grandchildren Lookahead Facets）**，与单次编码的用户查询向量做 `MaxSim` 路由。
3. **局部斯坦纳子树根一致性引导（`Steiner-Subtree / Spine Root DPS`）**：
   Step 1 的 `Full-Tree DPS` 需要对树内全部 $2^{D_c}$ 个叶子同时跑 20 步 `12L Flow` 才能重压回树根。本阶段提出**局部斯坦纳子树根一致性引导**：仅对 Beam Search 命中的 Top-$K$ 个目标叶子运行 `12L Flow`（扩散计算量节省 **`30× ~ 90×`**），在重压回根时沿检索展开的局部路径调用 `HaarTree.up`，其余未展开的旁支直接嫁接自顶向下遍历时已顺带算出的兄弟草稿节点 $\bar{W}_{\text{sib}}^{(\ell)}.\text{detach}()$，实现 $O(b \cdot D_c)$ 复杂度的精确根节点后验校正（且当 $b = 2^{D_c}$ 时数学上严格退化为 `Full-Tree DPS`）。

---

## 1. 硬性纪律与零泄露红线

1. **严禁任何空闲占卡程序**：动态选择当前空闲显存最大的单张 H800 GPU（复用 `select_gpu` 逻辑），训练与评测一结束立即退出释放显存；严禁干扰其他用户进程。
2. **只读保护**：严禁修改 `data/`、`improvements/tree_diff_v1*`、`improvements/dlm_tree_v1/` 及所有既有 `runs/` 目录。
3. **严格零额外存储契约（Zero Side-Vector Storage Contract）**：
   - 在检索与扩散还原全流程中，一段对话在压缩深度 $D_c$ 下允许持久化的记忆体**有且仅有 $M_c$ 个 `[4, 1024]` 压缩根张量 $\{W_{\text{root}}^{(m)}\}_{m=0}^{M_c-1}$**（严禁为树节点缓存外部 `BGE-M3` 向量、原文文本、中间节点向量或配对索引表！所有路由向量必须在查询时由 $\mathcal{R}_\vartheta(W, \ell)$ 从节点张量实时算出）。
   - **唯一允许的会话日期微头（仅用于 Tier-C 下游 QA 阅读器输入拼装）**：由于 `LoCoMo` 第 2 类时间问答（如原文说 `"yesterday"`，需结合会话发生日期推算具体年月日）即使在无压缩原文下也依赖会话时间戳，允许每个根附带 `2^{D_c}` 个 `uint16` 会话日期字典索引（例如 $D_c = 3$ 时每根仅 `16 Bytes`，占 `bf16` 根向量 `8,192 Bytes` 的 **`0.195%`**，必须在存储统计表中诚实单列计入总字节数），且**该日期索引严禁传入路由器 $\mathcal{R}_\vartheta$ 或扩散解码器**。
4. **严格数据集与验证集隔离（Zero Test Leakage）**：
   - 路由器 $\mathcal{R}_\vartheta$（及纯 `SONAR` 路由对照头）**仅允许在 `MSC train`（`train_sents.json` + `train_dp.npz`）上自监督训练**，在 **`MSC valid`** 上早停选优，**训练期严禁接触 `LoCoMo` 任何句子或任何问题**！
   - 检索路由权重 $\lambda$ 与局部引导步长 $\eta_{\text{steiner}}$ **仅允许在 `LoCoMo dev`（`conv 0..4`）上标定**；**`LoCoMo test`（`conv 5..9`）保持 100% 盲测**。主表同时分别汇报 `LoCoMo Test (conv 5..9)` 与 `LoCoMo All (conv 0..9)`。

---

## 2. 全对话级压缩记忆森林构建（`forest_builder.py`）

对任意一段包含 $N_c$ 个同主题 DP 叶块的对话（在 `MSC valid` 或 `LoCoMo-10` 中按 `offset[c] : offset[c+1]` 切分，绝不跨对话混拼）与给定胶囊高度 $D_c \in \{2, 3, 4\}$：

1. **尾部对齐与零污染虚拟空叶配对规则**：
   - 令 $M_c = \lceil N_c / 2^{D_c} \rceil$，总槽位叶数 $\tilde{N}_c = M_c \cdot 2^{D_c}$，需补齐 $P_c = \tilde{N}_c - N_c \in [0, 2^{D_c} - 1]$ 个全空虚拟叶（其 4 个句槽 `ids = [-1, -1, -1, -1]`，输入向量为 `[w_pad, w_pad, w_pad, w_pad]`，有效掩码 `is_real = False`）。
   - 在自底向上执行第 $\ell = 0, 1, \dots, D_c - 1$ 层两两配对（每层节点数减半：$\tilde{N}_c \to \tilde{N}_c / 2 \to \dots \to M_c$）时：
     - **`semantic`（全对话语义因果森林，主方法）**：在当前层全部存活节点间运行 `networkx.max_weight_matching(..., maxcardinality=True)`（Blossom 全局最大权完美匹配）。为防止末尾虚拟空节点抢占真实话题节点，构造边权矩阵时：
       - 若两节点均为真实非空子树（`real_i and real_j`）：边权基于纯净子树话题单位向量点积 $u_i^\top u_j \in [-1, 1]$ 映射为正整数 `int((2.0 + dot) * 2**50)`；
       - 若两节点均为全空虚拟子树（`not real_i and not real_j`）：赋高优先级同配边权 `int(4.0 * 2**50)`（确保多余虚拟空节点优先彼此合并成纯空子树）；
       - 若一真一空：赋保底极小正权 `int(0.05 * 2**50)`（仅当真实节点数为奇数时，由落单的 1 个真实节点吸收 1 个虚拟空节点）。
     - **`chrono`（时间顺序森林，基线 1）**：直接按原始时间顺序相邻两两配对 `(0,1), (2,3), ...`。
     - **`random`（随机配对森林，基线 2）**：在真实节点间按固定随机种子 `42 + conv_id * 10 + l` 随机完美匹配（虚拟空节点置于末尾优先自配）。
   - **严格因果定向（三种拓扑统一遵守）**：每次合并一对子节点 $(a, b)$ 时，按其子树最早真实句子时间戳 $\tau(a) < \tau(b)$ 严格定向为 **`Left = earlier, Right = later`**（保证展开叶序天然按时间因果递增！）。
2. **冻结编码器压缩落盘与盲测隔离**：
   - 将排好序的 $M_c$ 棵子树（每棵含 $2^{D_c}$ 个叶向量 $W_0 \in \mathbb{R}^{2^{D_c} \times 4 \times 1024}$，其中 $W_0 = Z_0 U$）通过冻结 `best_haar_tree.pt` 的 `base.compress(W_0, D_c)` 压成 **$M_c$ 个根张量 $W_{\text{root}} \in \mathbb{R}^{M_c \times 4 \times 1024}$**。
   - **盲测结构隔离**：检索与解码模块 `RetrieverDecoder` 初始化时**只允许接收 `(roots_W, D_c)`**；真值叶编号映射表 `eval_leaf_ids`（形状 `[M_c, 2^{D_c}, 4]`）单独保存在评测器字典中，**仅在模型输出预测分支坐标与盲解码文本之后用于核对命中率**，必须通过 `test_contracts.py` 静态与运行时断言验证零泄露！

---

## 3. 零存储跨空间多切面路由头训练（`bge_cache.py`, `model_router.py`, `train_router.py`）

### 3.1 预提取 `MSC train / valid` 与查询 `BGE-M3` 特征（`bge_cache.py`）
使用本地 `/mnt/disk1/hf_models/bge-m3`（`fp16`，取 `CLS` 即 `last_hidden_state[:, 0]` 后做 L2 归一化，得到 `1024` 维单位向量）：
1. 一次性编码 `MSC train`（`454,144` 句，`batch_size = 512` 约 2 分钟）与 `MSC valid`（`12,896` 句）落盘为 `RUN / 'bge_train.npy'`、`RUN / 'bge_valid.npy'`（`float16` 节省磁盘，读取时转 `float32` 再归一化）；
2. 编码 `LoCoMo-10` 的 `1,986` 条问题字符串 `question` 为 `RUN / 'bge_locomo_queries.npy'`；
3. *(仅用于单独计算 `D = 0 Uncompressed Flat BGE-M3` 理论无压缩上界表行)*：在评测脚本末尾单独计算未压缩 DP 叶文本的 `BGE-M3` 平面检索基准，严禁将 `LoCoMo` 句子的 `BGE-M3` 特征混入任何压缩树节点或路由器！

### 3.2 二阶前瞻多切面路由头架构（`CrossSpaceMultiFacetRouter`，`model_router.py`）
- **输入**：任意树节点张量 $W \in \mathbb{R}^{B \times 4 \times 1024}$（处于 `HaarTree` 的正交旋转标准化 `SONAR` 坐标系 `w` 中，无论来自正向压缩 $W_{\text{up}}^{(\ell)}$ 还是自顶向下展开草稿 $\bar{W}_{\text{down}}^{(\ell)}$）以及当前节点所处树层级 $\ell \in \{0, 1, 2, 3, 4\}$（其中 $\ell = 0$ 表示底层叶节点，$\ell = D_c$ 表示压缩树根）。
- **网络结构（轻量级 3 层 Pre-RMSNorm SwiGLU Transformer，`d_model = 1024, nhead = 8, ffn = 2816`，约 `22M` 参数）**：
  1. 将 4 个输入槽投影并加上 `SlotPos(4)`，拼接 **5 个可学习路由查询 Token**（第 0 个为全局子树中心查询 `q_cent`，第 1~4 个为有序二阶前瞻子分支切面查询 `q_facet[0..3]`），整体加上层级嵌入 `LevelEmb(l)`，共 `9` 个 Token；
  2. 经 3 层 Transformer 交互后，对后 5 个 Token 经 `RMSNorm + Linear(1024, 1024)` 并逐向量做 **L2 归一化**，输出：
     - 子树整体语义向量 $\hat{r}_P \in \mathbb{R}^{B \times 1024}$；
     - 4 个有序前瞻切面向量 $\hat{R}_P \in \mathbb{R}^{B \times 4 \times 1024}$。

### 3.3 零坍缩确定性前瞻监督与对比学习损失（`train_router.py`，仅在 `MSC train` 上训练 `12,000` 步）
复用 `20261224_230542` 中已预计算的 `MSC train` 语义树叶序（`trees/train_dp_D8_semantic.npz`）与 `w_train.npy`：
1. **正向节点 + 反向展开草稿双域联合采样（消除根节点与中间展开节点的分布偏移！）**：
   - 每步采样深度 $d = 4$ 的 `128` 棵 `MSC train` 完整 16 叶语义子树（共 `2,048` 个叶子），用冻结 `best_haar_tree.pt`（`torch.no_grad()`）：
     - 自底向上算出各层真实压缩节点 $W_{\text{up}}^{(\ell)}$（$\ell \in \{0, 1, 2, 3, 4\}$，其中 $W_{\text{up}}^{(0)} = W_0$）；
     - 同时分别从 $D_c \in \{2, 3, 4\}$ 的根节点调用 `base.down` 自顶向下算出各层真实推理时会遇到的展开草稿节点 $\bar{W}_{\text{down}}^{(\ell)}$（$\ell \in \{0 \dots D_c - 1\}$）！
   - 将 $W_{\text{up}}^{(\ell)}$ 与 $\bar{W}_{\text{down}}^{(\ell)}$ 一并送入 $\mathcal{R}_\vartheta(W, \ell)$ 训练，使路由器对**存储根节点**和**自顶向下展开的中间/草稿叶节点**同样精准！
2. **零坍缩 1-to-1 二阶前瞻切面真值构造（彻底杜绝多向量 `argmax` 坍缩）**：
   设子树 $P$ 覆盖的所有有效非空句子的 `BGE-M3` 向量归一化均值为 $\bar{r}_P$（作为 $\hat{r}_P$ 的目标）；4 个有序切面 $\hat{R}_{P, k}$（$k \in \{0, 1, 2, 3\}$）的目标 $T_{P, k} \in \mathbb{R}^{1024}$ 与有效掩码 $m_{P, k} \in \{0, 1\}$ 按层级确定性定义如下：
   - 当 $\ell = 0$（单叶 4 句槽）：$T_{P, k}$ 直接取该叶第 $k$ 个句槽的句子 `BGE-M3` 向量（若槽 $k$ 为空槽则 $m_{P, k} = 0$）；
   - 当 $\ell = 1$（合并左右 2 叶 $L, R$）：`k = 0, 1` 分别对应左叶 $L$ 的前半有效句（槽 `0,1`）与后半有效句（槽 `2,3`）的 `BGE-M3` 归一化均值（若某半为空则回退取左叶整体 $\bar{r}_L$），`k = 2, 3` 同理对应右叶 $R$ 的前半与后半有效句；
   - 当 $\ell \in \{2, 3, 4\}$（合并 $4, 8, 16$ 叶）：二叉树节点 $P$ 恰好拥有 **4 个有序孙辈子树（Level $\ell - 2$ Grandchildren：$G_{LL}, G_{LR}, G_{RL}, G_{RR}$）**！令 $T_{P, 0..3}$ 直接 1-to-1 对应这 **4 个孙辈子树的 `BGE-M3` 中心向量 $(\bar{r}_{G_{LL}}, \bar{r}_{G_{LR}}, \bar{r}_{G_{RL}}, \bar{r}_{G_{RR}})$**！
     *(物理意义：仅凭 1 个未展开的压缩根节点 $W_{\text{root}}$，其 4 个切面即可直接做 **2 层前瞻打分**——在 $D_c = 2$ 时甚至无需展开就能直接看到底下 4 个叶子的独立检索向量！)*
3. **联合训练目标（`AdamW lr = 3e-4, warmup = 800, cosine decay, 12,000 steps, EMA = 0.999`）**：
   - **确定性切面与中心余弦蒸馏损失**：
     $$\mathcal{L}_{\text{align}} = \mathbb{E}_P\big[1 - \langle \hat{r}_P, \bar{r}_P \rangle\big] + \mathbb{E}_{P, k : m_{P,k}=1}\big[1 - \langle \hat{R}_{P,k}, T_{P,k} \rangle\big]$$
   - **批内多切面 `MaxSim` InfoNCE 对比损失**（温度 $\tau_{\text{nce}} = 0.05$）：
     在每层 $\ell \in \{0..4\}$ 的当前批节点 $\{P_b\}_{b=1}^{N_\ell}$ 中，从每个非空节点 $P_b$ 随机抽取 1 条其内部真实包含的句子 `BGE-M3` 向量 $q_b$ 作为伪查询，定义节点匹配分：
     $$S(q, P; \lambda) = \lambda \max_{k=0..3} \langle q, \hat{R}_{P,k} \rangle + (1 - \lambda) \langle q, \hat{r}_P \rangle \quad (\text{训练固定 } \lambda = 0.7)$$
     最小化对称交叉熵 $\mathcal{L}_{\text{nce}} = \frac{1}{5}\sum_{\ell=0}^4 \text{CrossEntropy}\big(S(q_a, P_b) / \tau_{\text{nce}}, \; \text{target}=a\big)$；
   - 总损失：$\mathcal{L}_{\text{router}} = \mathcal{L}_{\text{align}} + 0.25 \, \mathcal{L}_{\text{nce}}$。
4. **纯 `SONAR` 空间路由对照模型（`SONAR-Only Multi-Facet Router`，供消融实验 3 使用）**：
   - 用完全相同的 3 层网络结构与 `12,000` 步训练流程，仅把教师目标从 `BGE-M3` 替换为 `SONAR` 中心化单位向量 `unit(emb - mu)`（查询端也用 `SONAR` 编码），外加零训练的 Step 1 原生 `base.topic(W)` 基线，用于严格量化「跨空间非对称查询对齐」相对「纯自编码空间余弦」的真实增益。
5. **`MSC valid` 门禁校验（未通过不得进入测试）**：
   - 每 `2,000` 步在 `MSC valid` 的 $D_c = 3$ 压缩树上（抽样真实句子作为查询检索所属根节点）评测根级 `Recall@5`，保存最优 EMA 为 `best_router.pt`，并断言 `MSC valid D3 Root Recall@5 > 0.75` 且显著高于未训练随机初始化与原生 `SONAR TopicHead`。

---

## 4. 自顶向下选择性 Beam 路由与局部斯坦纳子树根一致性流还原（`selective_decode.py`）

### 4.1 自顶向下按需树路由（Top-Down Selective Beam Traversal）
给定某对话仅有的压缩根集合 $W_{\text{root}} \in \mathbb{R}^{M_c \times 4 \times 1024}$、高度 $D_c \in \{2, 3, 4\}$、查询向量 $r_q \in \mathbb{R}^{1024}$、每层分支展开预算（Beam Width）$B$ 以及最终返回叶数 $K$（主设定 $K = 5$）：

1. **根层零展开初筛（Level $\ell = D_c$，消耗 `0` 次 `HaarTree.down`）**：
   - 实时计算所有 $M_c$ 个根的路由表征 $(\hat{r}^{(D_c)}, \hat{R}^{(D_c)}) = \mathcal{R}_\vartheta(W_{\text{root}}, D_c)$；
   - 计算根得分 $S(r_q, m) = \lambda \max_{k=0..3} \langle r_q, \hat{R}_{m,k}^{(D_c)} \rangle + (1 - \lambda) \langle r_q, \hat{r}_m^{(D_c)} \rangle$，选出得分最高的 $B_{\text{root}} = \min(B, M_c)$ 个候选根进入展开队列。
2. **逐层按需分裂与旁支缓存（Level $\ell = D_c - 1 \dots 0$）**：
   - 在第 $\ell$ 层（从 $D_c - 1$ 递减至 $0$），仅对当前存活队列中的 $n_\ell \le B$ 个父节点批量调用 **1 次 `base.down(W_parent, l)`**，分裂出 $2 n_\ell$ 个子节点（处于层 $\ell$）：
     - **关键记录**：在每个被展开的局部树结构中，记录该父节点分裂出的左右子节点张量；若稍后其中某个子节点未被选入下一层 Beam，它作为**未展开旁支锚点 $\bar{W}_{\text{sib}}^{(\ell)}.\text{detach}()$** 原地保留，**绝不继续向下分裂**！
     - 当 $\ell == 0$ 时，父节点即为每个候选草稿叶 $\bar{W}_0$ 的 `level-1 parent` $\hat{W}_P^{(1)}$，与所属树根 $W_{\text{root}}^{(m)}$ 共同组成 `12L Flow-DiffAE` 所需的精确 16-Token 路径条件 `paths = (draft, parent, root)`。
   - 若 $\ell \ge 1$：对新分裂出的 $2 n_\ell$ 个节点调用 $\mathcal{R}_\vartheta(\bar{W}^{(\ell)}, \ell)$ 打分，保留得分最高的 $\min(B, 2 n_\ell)$ 个节点进入下一层分裂。
   - 若 $\ell == 0$（到达草稿叶层，共 $2 n_1$ 个候选草稿叶）：
     - 调用 `active_mask = base.predict_slots(draft_leaves)`（`[2 n_1, 4]` 布尔掩码）盲判有效非空句槽；若某叶来自全空虚拟填充（或有效槽掩码全空），自动在对应空槽切面上屏蔽（将 `~active_mask` 对应的切面得分置为 $-\infty$）；
     - 选出最终得分最高的 **$K_{\text{final}} = \min(K, 2 n_1)$ 个目标草稿叶**送入局部流扩散精修器！（当测试不同 $K \in \{1, 3, 5, 10\}$ 的召回率时，保证 $B \ge \lceil K / 2 \rceil$ 或在全展开 `B = Full` 下对比）。
3. **精确计算开销统计（每个 Query 逐笔记录）**：
   - `num_down_splits`：实际执行的 `HaarTree.down` 节点分裂次数 vs 全森林盲展开总分裂次数 $M_c (2^{D_c} - 1)$；
   - `num_flow_leaves`：实际执行 `12L Flow-DiffAE` 20 步积分的叶子个数（即 $K$）vs 全森林总叶数 $M_c \cdot 2^{D_c}$（算出精确扩散加速比 `flow_speedup_x`！）。

### 4.2 局部斯坦纳子树根一致性引导（`Steiner-Subtree Root DPS`）
对某个包含 $b \in [1, 2^{D_c}]$ 个被选中目标叶子的激活压缩树 $m$（根为 $W_{\text{root}}^{(m)}$）：
1. **数学定义**：
   这 $b$ 个目标叶子到树根 $W_{\text{root}}^{(m)}$ 的路径并集构成一棵仅含 $s_m \le b \cdot D_c$ 个内部节点的**局部斯坦纳二叉子树（Partial Steiner Subtree）**。在二阶 Heun 流积分（$K_{\text{ode}} = 20$ 步，$\tau = 0.0$，沿用 Step 1.2b 验证锁定的无噪起点与末步直出干净端点协议）的第 $i$ 步得到这 $b$ 个目标叶子的当前干净估计 $X_{\text{sel}} \in \mathbb{R}^{b \times 4 \times 1024}$ 后：
   - 开启局部梯度追踪 `X_sel = clean_sel.detach().float().requires_grad_(True)`（禁用 autocast 使用 `fp32` 保证多层重压梯度精度）；
   - 自底向上（$\ell = 0 \to D_c - 1$）仅沿该斯坦纳子树的 $s_m$ 个已展开内部节点调用 `base.up([left_child, right_child], l)`：
     - 若某子分支属于已展开路径，填入其刚重压出的子节点张量（或在 $\ell = 0$ 填入 `X_sel` 中对应的目标叶）；
     - 若某子分支在 Beam Search 中已被剪枝未展开，直接填入自顶向下遍历时缓存的旁支草稿张量 $\bar{W}_{\text{sib}}^{(\ell)}.\text{detach}()$（零梯度、零向下展开开销！）；
   - 到达根层得到局部重压根估计 $\tilde{W}_{\text{root}}^{(m)}(X_{\text{sel}})$，计算根重压误差并仅对 $X_{\text{sel}}$ 求导：
     $$\mathcal{E}_m(X_{\text{sel}}) = \big\| \tilde{W}_{\text{root}}^{(m)}(X_{\text{sel}}) - W_{\text{root}}^{(m)} \big\|_2^2, \quad G_{\text{sel}} = \nabla_{X_{\text{sel}}} \mathcal{E}_m$$
   - 按该树被选中叶子的逐元素均方根归一化（与 Step 1.2b `root_gradient` 量纲 100% 一致）：
     $$\hat{G}_{\text{sel}} = \frac{G_{\text{sel}}}{\sqrt{\text{mean}(G_{\text{sel}}^2)} + 10^{-6}}, \quad X \leftarrow X - \frac{\eta_{\text{steiner}}}{K_{\text{ode}}} \hat{G}_{\text{sel}}$$
   *(工程批处理优化：可将同一 Query 或同一批 Query 中涉及的所有激活斯坦纳子树在同一层 $\ell$ 的 `base.up` 调用拼成单个 batch 张量并行执行，避免逐树串行小 kernel！)*
2. **必过数学一致性单测（`test_contracts.py`）**：
   - **单测 1（局部路径无偏性）**：任取 5 棵 $D_c = 4$ 的树，单分支自顶向下展开得到的 `(draft, parent, root)` 与整树 `base.draft(W_root, 4)` 对应叶子位置的 `max_abs_diff < 1e-6`；
   - **单测 2（全叶退化等价性）**：当一棵树内全部 $b = 2^{D_c}$ 个叶子均被选中时，`steiner_root_gradient` 与 Step 1.2b 原函数 `root_gradient` 输出的梯度张量 `max_abs_diff < 1e-5`，且最终 20 步 Heun 还原叶向量 `max_abs_diff < 1e-5`；
   - **单测 3（复杂度守卫）**：当 $D_c = 4, b = 1$ 时，断言该树的 `base.up` 调用节点总数严格等于 `4`（而非整树的 `15`）！

### 4.3 `LoCoMo dev` 超参标定（严禁碰 `test`！）
在 `LoCoMo dev`（`conv 0..4`）的 $D_c = 3, B = 8, K = 5$ 语义因果森林上：
1. 网格检查路由切面权重 $\lambda \in \{0.0, 0.5, 0.7, 1.0\}$（其中 $\lambda = 0.0$ 为纯单中心向量路由，$\lambda > 0$ 开启 4 切面二阶前瞻路由），选出 `Evidence Sent Recall@5` 最高的 $\lambda^*$；
2. 在固定 $\lambda^*$ 命中的 Top-5 分支上，标定局部斯坦纳引导强度 $\eta_{\text{steiner}} \in \{0.0, 0.15, 0.30, 0.50\}$（最大化命中证据叶的 `0.5 * centered_slot_cos + 0.5 * sonar_rougeL`），锁定 $(\lambda^*, \eta_{\text{steiner}}^*)$ 用于全部正式评测！

---

## 5. 全矩阵实验与端到端 QA 评测设计（`evaluate_retrieval.py` & `evaluate_qa.py`）

遵循 `data/locomo_qa_blocks.jsonl` 标准协议：共 `1,986` 题，剔除 `12` 条无映射 `sent_ids` 的条目后共 **`1,974` 条有效题**（其中 `conv 0..4` 为 `dev` 共 `993` 题，`conv 5..9` 为独立盲测 `test` 共 `981` 题；按题型分为事实类 `Category 1: Multi-hop`, `2: Temporal`, `3: Open-domain/Inference`, `4: Single-hop` 共 `1,528` 题，以及对抗拒答类 `Category 5: Adversarial` 共 `446` 题）。

### 5.1 三层核心评测指标体系
1. **Tier-A（树检索命中率与计算效率指标）**：
   - **句子级证据召回率 `Sent Recall@K`（主检索指标，$K \in \{1, 3, 5, 10\}$ 个返回叶块）**：返回的 Top-$K$ 个叶块所对应的原始真实句集合覆盖 `qa['sent_ids']` 的比例 $|\text{GoldSents} \cap \text{RetrievedSents}(K)| / |\text{GoldSents}|$；同时汇报叶块级 `Leaf Hit@1` 与 `Leaf Recall@5`；
   - **树展开与扩散计算节省率**：平均每题 `down` 分裂比例（`Splits %`）、实际运行流扩散的叶子比例（`Flow Leaves %`）及相对整林盲展开的**扩散加速倍数（`Flow Speedup ×`）**。
2. **Tier-B（检索命中分支的盲解码还原保真度）**：
   - 将选出的 Top-$K$ 叶向量由 `SlotGate` 过滤有效槽后映射回原始 `SONAR` 尺度（`e_hat = (w_hat @ U.T) * sigma + mu`），经冻结 `raxtemur/SONAR_200_text_decoder`（`num_beams = 2, max_new_tokens = 64`）盲解码为英文对话文本；
   - 对所有命中的真值证据叶，统计 **`SONAR ROUGE-L`**、**真值答案词召回率（`Answer Token Recall in Decoded Memory`：真值 `answer` 的去停用词 token 出现在 Top-$K$ 盲解码文本中的比例，不依赖任何外部阅读器！）** 以及**数字精确保真率（`Number Recall`）**。
3. **Tier-C（冻结本地大模型端到端问答评测 `QA F1 / EM / Abstention`）**：
   - 统一使用本地冻结阅读器 **`/mnt/disk1/hf_models/Llama-3.1-8B-Instruct`**（`bfloat16, temperature = 0, do_sample = False, max_new_tokens = 32`），复用 `improvements/dlm_tree_v1/qa_reader.py` 完全一致的 `SYSTEM_PROMPT`、`ABSTENTIONS` 与 SQuAD 风格 `token F1 / EM / ROUGE-L` 计分函数（`Category 1..4` 统计事实问答 `F1 / EM / ROUGE-L` 及四类子题型明细，`Category 5` 统计拒答准确率 `Abstention Acc`）；
   - 将检索还原出的 Top-$K$ 个记忆叶块**按时间先后顺序排列**（附上前述 `0.195%` 微头记录的 `[Session Date: <DATE>]` 会话日期行，所有压缩与未压缩对比组采用 `100%` 相同的日期行格式，公平对齐时间参照系！），拼成 `Conversation memories` 喂给阅读器。

### 5.2 四大核心对比实验（必须全部跑通并分别输出 `LoCoMo Test conv 5..9` 与 `LoCoMo All conv 0..9`！）

1. **主实验 1：压缩率–检索–还原–端到端 QA 阶梯主表（@ `Semantic-Causal Forest`, Beam $B = 8$, Top-$K = 5$ 叶）**
   在 **`D = 0`（`1×` 无压缩上界）** 与 **`D_c = 2 (4×)`、`D_c = 3 (8×)`、`D_c = 4 (16×)`** 上系统对比：
   - `Upper-1`: `Uncompressed Flat BGE-M3 + Raw Text`（`1×` 存储，存全部原始文本 + 外部 `BGE-M3` 向量，绝对天花板）
   - `Upper-2`: `Uncompressed Flat BGE-M3 + SONAR D=0 Decoded`（`1×` 存储，隔离 `SONAR` 解码器本身上限）
   - `Base-1`: `Compressed Tree + Linear Haar-PCA`（选择性树检索 + 零参数线性展开解码）
   - `Base-2`: `Compressed Tree + Haar-Tree Base`（选择性树检索 + Stage 1 确定性草稿解码）
   - `Base-3`: `Compressed Tree + 12L Det-Refiner`（选择性树检索 + 同参数 12 层确定性精修解码）
   - `Ours-NoDPS`: `Compressed Tree + 12L Flow-DiffAE (η = 0)`
   - **`Ours-Full`**: **`Semantic-Causal Compressed Tree + 12L Flow-DiffAE + Steiner-Subtree Root DPS`**（完整方法，同时汇报压缩字节数、`Sent Recall@1/3/5/10`、`Flow Speedup ×`、`Answer Token Recall`、`QA F1 / EM` 及 `Cat 1~4` 分项 F1！）

2. **主实验 2（决定性拓扑对决）：`Semantic-Causal` vs `Chronological` vs `Random` 随展开预算 $B$ 的帕累托曲线**
   - 在 $D_c \in \{2, 3, 4\}$（重点展示 $D_c = 3$ `8×` 与 $D_c = 4$ `16×`）下，扫描每层 Beam 展开宽度 **$B \in \{2, 4, 8, 12, 16, \text{Full}\}$**：
     - 对比三种树拓扑在相同展开预算 $B$ 下的 `Sent Recall@5`（总体及 **`Category 1 Multi-hop` 跨会话多跳题专项召回率**！）与实际节点分裂占比 `Splits %`；
     - 再固定 $B = 8, D_c = 3$ 与 $D_c = 4$，跑完三种拓扑经 `12L Flow + Steiner-DPS` 还原后的**端到端 `Llama-3.1-8B-Instruct` QA F1**，用硬数据证明语义因果建树在“按需检索还原”阶段不可替代的结构优势！

3. **消融实验 3A（局部引导方式对比 @ $D_c = 3, 4$, $B = 8, K = 5$）**：
   - 同在选中的 Top-5 叶子上对比：
     1. `No DPS (η = 0)`；
     2. `Local 1-Level Parent DPS`（仅向第 1 层草稿父节点 $\hat{W}_P^{(1)}$ 重压 1 层，不回溯到根）；
     3. **`Steiner-Subtree Root DPS`（本文局部斯坦纳子树回溯到真实根 $W_{\text{root}}$）**；
     4. `Oracle Full-Tree DPS`（把命中根底下的全部 $2^{D_c}$ 个叶子都跑一遍 `12L Flow + Full-Tree DPS`，对比精度差距与扩散计算耗时倍数！）。

4. **消融实验 3B（路由器与上下文容量 $K$ 消融 @ $D_c = 3$, $B = 8$）**：
   - **路由器消融（全部零节点额外存储！）**：
     1. `Step-1 Native SONAR TopicHead`（零新训，纯 `SONAR` 问句余弦）；
     2. `SONAR-Only Multi-Facet Router`（`MSC train` 训练，无 `BGE-M3`）；
     3. `Cross-Space Centroid-Only Router (λ = 0)`（关闭 4 切面二阶前瞻，仅用单中心向量 $\hat{r}_P$）；
     4. **`Cross-Space Multi-Facet Router (Ours, 1 Centroid + 4 Lookahead Facets)`**。
   - **上下文返回叶块数 $K$ 消融**：对比 $K \in \{3, 5, 8\}$（约 `9 / 15 / 24` 句还原上下文，对应 $B = \max(8, K)$）对 `Sent Recall@K` 与下游 `QA F1`（尤其是 `Multi-hop` 题型）的提升曲线。

---

## 6. 交付产物与图表规范（输出至 `runs/tree_retrieval/<NEW_RUN_ID>/`）

1. **`report.md`（中文完整实验报告，严禁空话，全部填真实实测数据）**：
   - 精确存储账本表（对比 `D = 0` vs `D_c = 2, 3, 4` 每段对话的向量字节数、微头字节数、总压缩比）；
   - `LoCoMo Test (conv 5..9)` 与 `LoCoMo All (conv 0..9)` 双口径主表（含 `Sent Recall@1/3/5/10`、`Flow Speedup ×`、`Answer Token Recall`、`Cat 1~4 QA F1 / EM / ROUGE-L`、`Cat 1/2/3/4` 分题型 QA F1、`Cat 5 Abstention`）；
   - 拓扑对决帕累托表（`Semantic-Causal` vs `Chronological` vs `Random` across $B \in \{2, 4, 8, 12, 16, \text{Full}\}$）；
   - `Steiner-Subtree Root DPS` 精度/加速比消融表、路由器消融表与上下文预算 $K \in \{3, 5, 8\}$ 消融表；
   - 诚实误差分析（如深层 $D_c = 4$ 下细粒度年份漂移或未命中多跳尾证据的真实案例剖析）。
2. **`retrieved_qa_samples.md`（端到端定性案例追踪）**：
   - 抽取至少 `10` 道代表性真实问答（覆盖跨会话多跳 `Cat 1`、时间推算 `Cat 2`、单跳细节 `Cat 4`），完整展示：
     `问题 & 标准答案` $\to$ `自顶向下树路由展开轨迹（命中了哪棵树、跳过了多少旁支）` $\to$ `Chronological Tree vs Semantic-Causal Tree 检索到的叶块对比` $\to$ `Linear PCA vs Det12 vs 12L Flow + Steiner-DPS 盲解码出的英文记忆段落` $\to$ `Llama-3.1-8B-Instruct 阅读器最终输出答案对比`。
3. **数据文件与 300 DPI 论文级高清图表（`figures/`）**：
   - `metrics.json`、`main_results.csv`、`topology_beam_curve.csv`、`ablations.csv`、`per_query_predictions.jsonl`；
   - `figures/fig1_topology_beam_pareto.png`：$D_c = 3 (8\times)$ 与 $D_c = 4 (16\times)$ 下，`Semantic-Causal` vs `Chronological` vs `Random` 的「树分裂计算量占比 `Splits %` $\to$ 总体及多跳 `Sent Recall@5`」帕累托曲线；
   - `figures/fig2_compression_qa_tradeoff.png`：存储压缩倍数（`1× -> 4× -> 8× -> 16×`）下的 `Sent Recall@5`、`Answer Token Recall` 与端到端 `QA F1` 对比曲线（含 `Linear PCA`、`Det12`、`Ours`）；
   - `figures/fig3_steiner_dps_and_category_f1.png`：左子图为 `No-DPS / Parent-DPS / Steiner-Root-DPS / Full-Tree-DPS` 的「扩散加速倍数 vs 解码保真度 & QA F1」，右子图为四类题型（`Multi-hop / Temporal / Inference / Single-hop`）的分组柱状对比图。
