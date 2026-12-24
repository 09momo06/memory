# AGENT 执行书（Step 1）：自训练连续向量树扩散（Tree Bridge-DiffAE）压缩深度上限测试

> **更新时间**：2026-12-23  
> **目标服务器与账户**：`5h800_wentr`（工作根目录：`/home/wentr/wtr/dmem`，实际挂载于 `/mnt/disk2/wentr/wtr/dmem`）  
> **当前阶段定位**：老师新定四步路线图中的 **Step 1 —— 理论压缩深度上限测试（Theoretical Compression Depth Limit Test）**  
> **核心科学问题**：先把长对话按**同主题不混装**原则切分为多个 `[4, 1024]` 段落级 `SONAR` 向量叶子，再用**零阈值全局语义匹配 + 配对内因果时序**构造成二叉语义树，**从头自训练 12 层连续条件扩散模型（Tree Bridge-DiffAE，纯 Embedding Diffusion Loss）** 实现父子节点向量双向压缩与逆向去噪分裂还原，系统测试树深度从 **`D = 8` 到 `D = 4`**（若 `D = 4` 仍未达高保真门槛则自动继续往下测 `D = 3 -> 2 -> 1`）的恢复极限拐点 $D_{\max}$。

---

## 0. 硬性环境纪律与红线（执行前必读）

1. **严禁任何空闲占卡或显存保活**：
   - 严格遵守根目录 `AGENTS.md` 规定：**禁止**运行 `gpu_hold.py`、`gpu_handoff.py`、`tree_hold.py` 或任何空闲占卡程序。
   - 仅在实际训练、推理与评测时动态选取当前**空闲显存最大**的单张 H800 GPU（通过 `nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits` 自动选择并设置 `CUDA_VISIBLE_DEVICES`），任务结束立即释放显存。
   - 严禁终止、干扰服务器上其他用户的任何进程。
2. **目录隔离与历史资产保护（只读保护）**：
   - 严禁修改或删除以下目录中的既有内容：
     - `/home/wentr/wtr/dmem/data/`（只读复用原始对话与预计算 `SONAR` 向量）
     - `/home/wentr/wtr/dmem/archive_20261215/`
     - `/home/wentr/wtr/dmem/improvements/dlm_tree_v1/`
     - `/home/wentr/wtr/dmem/runs/dlm_tree/`
   - **本阶段全部新增代码统一写入**：`/home/wentr/wtr/dmem/improvements/tree_diff_v1/`
   - **本阶段全部运行产物统一写入**：`/home/wentr/wtr/dmem/runs/tree_diff/<RUN_ID>/`（`<RUN_ID>` 取时间戳如 `20261223_XXXXXX`）
3. **Python 运行环境**：
   - 统一使用现成虚拟环境：`/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`（已验证安装有 `torch==2.6.0+cu124`、`transformers`、`networkx`、`scipy`、`rouge_score`、`sacrebleu`、`accelerate`，3 张 H800 可见）。
   - CPU DataLoader `num_workers` 控制在 `4` 以内，避免过多子进程开销。
4. **禁止凑数与伪造指标**：
   - 严禁硬编码阈值凑指标、严禁在评测逆向还原时泄露任何真实子节点向量或真实槽位掩码（从根节点往下还原时，**只能输入压缩根节点向量 $G_{\text{root}} \in \mathbb{R}^{4 \times 1024}$ 和目标树拓扑层级深度**！）。

---

## 1. 现成数据资产与 Step 0 坐标系对齐自检

### 1.1 `/home/wentr/wtr/dmem/data/` 现成资产清单
`data/BACKEND` 已确认是 `sonar`（`1024` 维 `float32`），句子文本与句向量严格 1:1 行对齐：

| 数据集 | 对话级文件（每行一段完整对话的 JSON 字符串列表） | 展平句子文件 | 预计算 `1024` 维 SONAR 向量 | 规模统计 |
| :--- | :--- | :--- | :--- | :--- |
| **MSC Train** | `data/train_convs.jsonl` | `data/train_sents.json` | `data/train_emb.npy` | `8,870` 段对话，共 `454,144` 句（单段 `16~192` 句，中位数 `48` 句），形状 `(454144, 1024)` |
| **MSC Valid** | `data/valid_convs.jsonl` | `data/valid_sents.json` | `data/valid_emb.npy` | `253` 段对话，共 `12,896` 句（单段 `16~144` 句，中位数 `48` 句），形状 `(12896, 1024)` |
| **LoCoMo-10 Test** | `data/test_convs.jsonl` | `data/test_sents.json` | `data/test_emb.npy` | `10` 段超长跨月对话，共 `13,536` 句（单段 `832~1,616` 句），形状 `(13536, 1024)` |

> **关键对齐核验**：读取 `*_convs.jsonl` 时，按顺序累计每段对话的句子数 `sum(len(c) for c in convs)` 严格等于 `*_sents.json` 的长度与 `*_emb.npy` 的第 0 维长度，启动时必须用 `assert` 校验前中后抽样句子文本一致。

### 1.2 Step 0：`SONAR` 文本解码器加载与 5 秒往返校验（`sonar_codec.py`）
为了把逆向扩散还原出的 `[4, 1024]` 向量直接解码成可读英文句子（直观检验人名、数字、事件细节保留度），无需折腾 C++ 版 `fairseq2`，直接使用纯 `transformers` 权重同构移植版：
- 编码器：`cointegrated/SONAR_200_text_encoder`
- 解码器：`cointegrated/SONAR_200_text_decoder`（`M2M100ForConditionalGeneration` + `NllbTokenizer`）
- 下载/缓存路径：通过环境变量 `HF_ENDPOINT=https://hf-mirror.com` 下载并固化到 `/home/wentr/wtr/dmem/.cache/models/sonar_hf/`。

**Step 0 必做坐标系对齐测试**：
1. 取 `valid_sents.json[:32]` 和 `valid_emb.npy[:32]`；
2. 用 `SONAR_200_text_encoder`（mean-pooling 方式，参照模型卡官方代码）编码这 32 句话，检查与 `valid_emb.npy[:32]` 的逐句余弦相似度及范数比例：
   - 若 `cos > 0.999` 且 `L2 误差 < 1e-3`，说明 `*_emb.npy` 与 `SONAR_200_text_decoder` 完全处于同一精确坐标系，直接复用全部 48 万句 `*_emb.npy`，并计算空字符串 `""` 的编码向量 $e_{\text{empty}} \in \mathbb{R}^{1024}$；
   - 若存在固定线性缩放系数（如 L2 归一化差异），记录精确缩放映射并在送入 `SONAR_200_text_decoder` 前对齐；验证未压缩原向量 `valid_emb.npy[:32]` 经 `SONAR_200_text_decoder`（目标语言 `eng_Latn`，`num_beams=2, max_new_tokens=64`）解码后的零压缩天花板 `ROUGE-L`（预期 `> 0.90`），写入日志 `step0_sonar_check.json`。

---

## 2. 同主题不混装的 `[4, 1024]` 叶子切块算法（`topic_chunker.py`）

用户明确要求：**把一段对话先变成多个 `[4, 1024]` 向量，切块时尽量把同一主题的句子放进同一个块，不同主题绝不混装在一个块里。** 严禁机械地每 4 句硬切（`[0:4], [4:8]...`）。

### 2.1 全局标准化与去各向异性中心化
1. 在 `train_emb.npy` 全集上统计全局均值 $\mu_{\text{global}} \in \mathbb{R}^{1024}$ 与全局标量标准差 $\sigma_{\text{global}} = \sqrt{\frac{1}{1024 \cdot N}\sum_{i,d}(e_{i,d} - \mu_{\text{global},d})^2}$（保存为 `sonar_norm_stats.npz`）。
2. **扩散模型工作空间标准化**：所有句向量映射为零均值、近似单位方差的标准化坐标：
   $$z_t = \frac{e_t - \mu_{\text{global}}}{\sigma_{\text{global}}} \in \mathbb{R}^{1024}$$
   还原解码前逆变换回原始 SONAR 空间：$\hat{e}_t = \hat{z}_t \cdot \sigma_{\text{global}} + \mu_{\text{global}}$。
3. **语义相似度专用去中心单位向量**：计算切块与建树余弦相似度时，统一使用消除公共锥体偏移后的单位向量 $\tilde{u}_t = \frac{z_t}{\|z_t\|_2}$。

### 2.2 入口轻度纯寒暄剥离（Conservative Pure-Greeting Filter）
在切块前，仅剔除**零事实信息的纯寒暄/纯附和短句**，防止寒暄占用 `[4, 1024]` 槽位或把前后两个不同话题粘连：
- 剥离条件（必须**同时满足**全部 4 条才剔除，宁可少剔绝不误删事实！）：
  1. 去掉 `"Speaker: "` 前缀后的正文词数 `<= 5`；
  2. 不含任何阿拉伯数字或英文数词/时间日期词；
  3. 除句首第一个词外不含大写专有名词；
  4. 小写去标点后命中纯打招呼/纯附和白名单模式（如 `hi`、`hello`、`hey how are you`、`hi how are you today`、`good thanks`、`doing great`、`that is nice`、`oh cool`、`yeah i agree`、`sounds good`、`thank you` 等）。
- **安全约束**：统计并在报告中记录寒暄剥离率（目标控制在 **`2% ~ 8%`** 之间；若单段对话剥离后不足 2 句则保留原句）。

### 2.3 受容量约束的同主题内聚动态规划切块（零人工全局阈值）
设一段对话过滤纯寒暄后剩余 $M$ 句，单位向量序列为 $\tilde{u}_1, \dots, \tilde{u}_M$：
1. **对话自适应开块代价 $\lambda_{\text{conv}}$（零超参阈值）**：
   - 计算该段对话内部所有相邻句余弦（或相邻 2 句滑窗均值余弦）序列 $c_t = \cos(\tilde{u}_{t-1}, \tilde{u}_t)$（$t=2\dots M$）；
   - 取该段对话自身相似度分布的 **25% 分位数** $\lambda_{\text{conv}} = \text{Quantile}_{0.25}(\{c_t\})$ 作为新开一个主题块的自适应基线成本。
2. **块内主题纯净度打分**：
   - 对任意连续候选片段 $B = [i..j]$（容量限制 $1 \le j - i + 1 \le 4$），定义块主题中心 $\bar{u}_{i:j} = \frac{\sum_{t=i}^j \tilde{u}_t}{\|\sum_{t=i}^j \tilde{u}_t\|_2}$；
   - 块内聚收益得分：
     $$S(i, j) = \sum_{t=i}^{j} \cos(\tilde{u}_t, \bar{u}_{i:j}) - \lambda_{\text{conv}}$$
3. **$O(4M)$ 精确动态规划求解最优切分**：
   - $\text{DP}[0] = 0$；对 $j = 1 \dots M$：
     $$\text{DP}[j] = \max_{1 \le L \le \min(4, j)} \Big( \text{DP}[j - L] + S(j - L + 1, j) \Big)$$
   - 回溯最优切分点得到主题纯净的块序列 $B_1, B_2, \dots, B_K$，每块包含 $k_r \in \{1, 2, 3, 4\}$ 句同主题句子。
   - **行为特性**：同一话题的连续问答（`<= 4` 句）内聚度高于 $\lambda_{\text{conv}}$，自动聚入同一块；一旦发生话题跳变，混装会拉偏 $\bar{u}_{i:j}$ 导致边际得分低于 $\lambda_{\text{conv}}$，DP 会**立即提前封块**（哪怕当前块只有 2 句或 3 句），另起新块装新话题！

### 2.4 标准 `[4, 1024]` 封装与 `<EMPTY_SLOT>` 空槽锚点
当某同主题块实际句数 $k \in \{1, 2, 3\}$ 不满 4 句时：
- 前 $k$ 个槽位填入标准化后的真实句向量 $z_1, \dots, z_k \in \mathbb{R}^{1024}$；
- 后 $4 - k$ 个槽位统一填入固定的**标准化空串锚点向量** $z_{\text{pad}} = \frac{e_{\text{empty}} - \mu_{\text{global}}}{\sigma_{\text{global}}} \in \mathbb{R}^{1024}$（与真实句向量处在同一 `SONAR` 流形尺度上，避免全零奇异点）；
- 同时记录该叶子的：
  - 真实有效槽位数 $k \in \{1, 2, 3, 4\}$（**仅用于训练监督与评测核对，严禁在评测推理时作为外部作弊输入传给解码器！**）；
  - 叶子主题代表向量 $\mu(E_r) = \frac{\sum_{s=1}^{k} \tilde{u}_{r,s}}{\|\sum_{s=1}^{k} \tilde{u}_{r,s}\|_2} \in \mathbb{R}^{1024}$（仅对非空真实槽位求均值并归一化，算语义相似度绝不掺水！）；
  - 叶子时间序号 $\tau_r = r$（在记忆流中的先后顺序）。

---

## 3. 零阈值全局语义匹配 + 因果二叉建树（`semantic_tree.py`）

老师核心要求：**叶子节点高度语义相关配对、因果树、尽量减少语义相关阈值等超参数。**

给定一段包含 $N = 2^D$ 个 `[4, 1024]` 叶子节点的记忆流 $\{E_1, \dots, E_{2^D}\}$（时间戳 $\tau_1 < \tau_2 < \dots < \tau_{2^D}$）：

### 3.1 自底向上递归建树规则（`Semantic-Causal Tree`，零阈值）
从第 $\ell = 0$ 层（$2^D$ 个叶子）逐层向上构建到第 $\ell = D - 1$ 层（最终合并为 `1` 个根节点 $G_{\text{root}} \in \mathbb{R}^{4 \times 1024}$）：
1. **节点主题向量 $\mu(v)$**：
   - 若 $v$ 是底层叶子，$\mu(v)$ 为非空槽位的中心化单位均值向量；
   - 若 $v$ 是由下一层压缩器生成的内部父节点 $G_P \in \mathbb{R}^{4 \times 1024}$，定义判定某槽位 $s \in \{1..4\}$ 为活跃槽位的自判准则 $\cos(G_{P,s}, z_{\text{pad}}) < 0.80$（若全部 `>= 0.80` 则取全部 4 槽均值），对活跃槽位求均值并 L2 归一化得到 $\mu(G_P)$。
2. **跨时间全局最大权语义完美匹配（Blossom 算法，零人工阈值）**：
   - 对当前层 $M_\ell = 2^{D-\ell}$ 个节点构造完全无向图，任意两点 $(a, b)$ 边权为语义余弦（平移到正值以保证最大基数匹配）：
     $$W_{ab} = 2.0 + \cos\big(\mu(v_a), \mu(v_b)\big) > 0$$
   - 调用图论精确 **Blossom 最大权完美匹配**：`networkx.max_weight_matching(G, maxcardinality=True)`，将 $2^{D-\ell}$ 个节点全局最优地两两配成 $2^{D-\ell-1}$ 对，使整层配对语义相关性总和严格最大！（注：对 $N=256$ 节点，单棵树 Blossom 耗时约 `0.05~0.1s`；评测集与验证集**必须 100% 使用精确 Blossom**；训练集大规模动态采样时若 `N >= 128` 耗时偏高，可对 `N <= 64` 用精确 Blossom，对 `N >= 128` 用向量化贪心最高相似度配对并验证边权差距 `< 2%`）。
3. **配对内因果时序定向（Causal Left-Right Ordering）**：
   - 对配好的一对节点 $\{v_a, v_b\}$，按各自子树最早发生时间 $\tau(v) = \min_{l \in \text{subtree}(v)} \tau_l$ 排序：
     - **左孩子 = 时间较早者**：$E_L = v_{\text{early}}$
     - **右孩子 = 时间较晚者**：$E_R = v_{\text{late}}$
   - 父节点时间戳继承 $\tau(G_P) = \min(\tau(E_L), \tau(E_R))$，送入正向压缩网络生成父节点向量 $G_P = \mathcal{C}_\phi(E_L, E_R, \ell) \in \mathbb{R}^{4 \times 1024}$。

### 3.2 必须同步实现的两种对照树拓扑（用于证明语义因果树的上限优势）
1. **`Chronological Tree`（纯时间顺序相邻合并基线）**：不跨时间找语义搭档，严格按时间相邻两两合并 `(1,2), (3,4), ..., (2^D-1, 2^D)`；
2. **`Random Tree`（随机配对下界基线）**：固定随机种子将当前层节点随机两两配对（配对内仍保持 `Left=early, Right=late`）。

---

## 4. 自训练压缩与 12 层连续扩散还原网络（`model_tree_diff.py`）

老师核心要求：**整个还原过程使用我们自己训练的扩散模型完成，在连续向量空间用 Embedding Diffusion Loss 训练自编码恢复能力。**

### 4.1 正向非线性瓶颈压缩器 $\mathcal{C}_\phi(E_L, E_R, \ell) \to G_P \in \mathbb{R}^{4 \times 1024}$
为什么不能用简单线性加权 $\alpha E_L + (1-\alpha)E_R$？因为当左右孩子都含有实质语义（甚至在树的高层都是浓缩语义）时，线性加权会导致向量均值坍缩，丢失差异细节。
- **结构设计（Cross-Attention Bottleneck + Residual Centroid Anchor，约 ~25M 参数）**：
  1. 输入拼接左右孩子共 8 个槽位 $[E_L; E_R] \in \mathbb{R}^{8 \times 1024}$，线性映射到 `d_model = 1536`，加上 8 个槽位位置编码（区分左 `0..3` 与右 `0..3`）及树层级嵌入 `LevelEmb(ell)`（$\ell \in \{0..7\}$）；
  2. 引入 **4 个可学习瓶颈聚合 Query Token** $Q_{1..4} \in \mathbb{R}^{4 \times 1536}$（同样加上 `LevelEmb(ell)`），与 8 个输入 Token 拼成长度 `12` 的序列，经过 **4 层双向 Transformer（`d_model=1536, nhead=12, ffn=4096, SwiGLU, Pre-RMSNorm`）** 充分提取左右孩子的共同背景与增量差异；
  3. 取出 4 个瓶颈 Token 输出，投影回 `1024` 维，并加上**等距语义中心残差锚点**（保证初始梯度能无损穿透 8 层递归树，且多层递归后仍在同一语义球面上）：
     $$\tilde{G}_P = \frac{1}{2}(E_L + E_R) + \text{ Gate}_\phi \odot \text{Proj}_{\text{out}}(H_{Q_{1..4}})$$
  4. **流形尺度稳定化（Isometric RMS Calibration）**：将 $\tilde{G}_P$ 的每槽均方根范数温和校准（或加流形矩约束正则），使任意第 $\ell$ 层输出的 $G_P$ 与底层叶子保持相同的零均值、单位方差分布尺度，防止递归压到第 6~8 层时范数爆炸或衰减。

### 4.2 逆向 12 层条件桥接扩散还原器 $\mathcal{D}_\theta(X_t, t, G_P, \ell)$（`Tree Bridge-DiffAE`）
每一次父节点分裂还原的目标是：仅给定父节点向量 $G_P \in \mathbb{R}^{4 \times 1024}$ 与所在层级 $\ell$，从带噪压缩态逐步去噪分裂还原出左右两个子节点 $X_0 = [E_L; E_R] \in \mathbb{R}^{8 \times 1024}$。

- **连续桥接扩散过程（Conditional Flow-Bridge Diffusion，连接压缩父节点与真实子节点）**：
  - 真实干净目标（$t = 0$）：$X_0 = [E_L; E_R] \in \mathbb{R}^{8 \times 1024}$；
  - 带噪压缩起点先验（$t = 1$）：以父节点复制展开 $[G_P; G_P] \in \mathbb{R}^{8 \times 1024}$ 为先验均值，叠加标准高斯噪声：
    $$X_1 = [G_P; G_P] + \sigma_{\text{bridge}} \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I), \quad \sigma_{\text{bridge}} = 1.0$$
  - 连续时间插值轨迹（$t \in [0, 1]$）：
    $$X_t = (1 - t) X_0 + t X_1$$
  - 速度场 / 去噪目标：$V_{\text{target}} = X_1 - X_0$（对应隐式干净预测 $\hat{X}_0(X_t, t) = X_t - t \cdot v_\theta(X_t, t, G_P, \ell)$）。

- **12 层 DiT 骨干网络（`12-Layer AdaLN-Zero Diffusion Transformer`，约 ~115M 参数）**：
  - 序列构造（总序列长度仅 **12 个 Token**，H800 单步极快！）：
    - 前 8 个 Token：当前时刻带噪状态 $X_t \in \mathbb{R}^{8 \times 1024}$ 投影到 `d_model = 1536` + 子槽位编码（`L0..L3, R0..R3`）；
    - 后 4 个 Token：干净条件父节点 $G_P \in \mathbb{R}^{4 \times 1024}$ 投影到 `d_model = 1536` + 父槽位编码（`P0..P3`）；
  - 时间步与层级调制：正弦时间步编码 `SinusoidalTimeEmb(t)` + 层级编码 `LevelEmb(ell)` 融合为条件向量 $c \in \mathbb{R}^{1536}$，通过 **AdaLN-Zero（Peebles & Xie, DiT ICCV 2023）** 调制每一层 Transformer 的 `scale / shift / gate`；
  - 骨干配置：**`12` 层**，`d_model = 1536`，`nhead = 12`，`ffn_dim = 4096`（SwiGLU），`bf16` 混合精度；
  - 输出头：取前 8 个子槽位输出经 AdaLN + Linear 投影回 `1024` 维，预测速度场 $v_\theta(X_t, t, G_P, \ell) \in \mathbb{R}^{8 \times 1024}$。

- **逆向采样求解器（Top-Down Multi-Step ODE Denoising）**：
  - 推理时对每个待分裂父节点 $\hat{G}_P$，初始化 $X_1 = [\hat{G}_P; \hat{G}_P] + \sigma_{\text{bridge}} \epsilon$（评测主表固定随机种子或提供确定性 ODE 模式 $\sigma_{\text{eval}} \in \{0.0, 0.5, 1.0\}$——注意：在 `Bridge Flow` 中必须验证采样噪声系数与训练一致，即标准随机桥 $\epsilon \sim \mathcal{N}(0, I)$ 结合 **Heun 二阶 ODE 求解器 / Euler 求解器** 从 $t = 1 \to 0$ 走 $K$ 步，默认主配置 **`K = 20` 步**，并评测 `K = 1, 5, 10, 20, 50` 步的去噪增益曲线，以及在 `K=20` 下对比 3 次采样的均值或单次固定种子采样）。

### 4.3 Embedding Diffusion 联合损失函数与两阶段递归抗漂移训练
为了防止“单层训得好、压到 4~8 层因误差累积而崩盘”，采用**两阶段递归课程训练**（总训练时长在单张 H800 上控制在 ~35–50 分钟内充分收敛）：

1. **核心 Embedding Diffusion Loss**：
   - **桥接速度扩散损失**：
     $$\mathcal{L}_{\text{diff}} = \mathbb{E}_{t \sim \mathcal{U}(0, 1), \epsilon} \Big[ \big\| (X_1 - X_0) - v_\theta(X_t, t, G_P, \ell) \big\|_2^2 \Big]$$
   - **隐式干净重构与方向余弦损失**（由 $\hat{X}_0 = X_t - t \cdot v_\theta$ 直接导出，对非空真实槽位赋予权重 `1.0`，空槽位权重 `0.3` 使其稳定收敛到 $z_{\text{pad}}$）：
     $$\mathcal{L}_{\text{geom}} = \frac{1}{8}\sum_{s=1}^{8} w_s \Big( 1 - \cos(\hat{X}_{0,s}, X_{0,s}) \Big)$$
   - **父节点语义与流形保真正则**：
     $$\mathcal{L}_{\text{iso}} = \big(\text{RMS}(G_P) - 1.0\big)^2 + 0.1 \cdot \Big(1 - \cos\big(\bar{G}_P, \tfrac{\bar{E}_L + \bar{E}_R}{2}\big)\Big)$$
   - 总损失：$\mathcal{L} = \mathcal{L}_{\text{diff}} + 0.5 \mathcal{L}_{\text{geom}} + 0.1 \mathcal{L}_{\text{iso}}$。

2. **两阶段训练日程（`AdamW, lr=2e-4, cosine decay, warmup=1000 steps, weight_decay=1e-2, grad_clip=1.0, EMA=0.999`）**：
   - **Phase A（全层级联合预训练，20,000 步，batch=256 个父子分裂对）**：
     - 在 MSC `train_convs` 切出的叶子流上构建深度达 `D = 8` 的树（每 `4,000` 步用最新 EMA $\mathcal{C}_\phi$ 刷新高层父向量并重算高层语义匹配树！），均匀采样 $\ell \in \{0..7\}$ 各层节点训练 $\mathcal{C}_\phi$ 与 $\mathcal{D}_\theta$。
   - **Phase B（多步端到端递归子树 Rollout + 顶层误差注入抗漂移微调，20,000 步）**：
     - 随机采样深度 $d \in \{2, 3, 4, 5\}$ 的完整子树（例如 16 或 32 个叶子）：
       1. 用 $\mathcal{C}_\phi$ **连续递归向上压 $d$ 层**直达子树根 $G_{\text{top}}$（保持计算图连通，让底层与各层重构梯度反向穿透多层 $\mathcal{C}_\phi$！）；
       2. **抗级联漂移训练（Scheduled Parent Denoising Rollout）**：以 50% 概率不用真值父节点 $G_P^{(\ell)}$，而是从上一层实际做 `4` 步快速逆向去噪还原出的带误差父节点 $\hat{G}_P^{(\ell)}$ 作为下一层 $\mathcal{D}_\theta$ 的输入条件，强迫 12 层扩散模型学会**在逐层向下分裂时主动修正上游累积误差**！

3. **必须同步训练的两个公平对照模型（保持相同训练步数与数据）**：
   - **`6-Layer Bridge-DiffAE`**：把 DiT 从 12 层减为 6 层（其余相同），验证模型容量对深层恢复上限的影响；
   - **`12-Layer Deterministic AE`（无扩散确定性自编码基线）**：保留完全相同的压缩器 $\mathcal{C}_\phi$ 和 12 层 Transformer 解码器骨干（参数量同为 ~140M），但去掉扩散加噪与时间步 $t$，直接由 `[G_P; G_P]` 一步回归预测 $[\hat{E}_L; \hat{E}_R]$（用 MSE + Cosine 损失训练，同样跑完 Phase A + Phase B），严格检验**多步扩散去噪相比单步确定性回归在深层树恢复上的本质优势**。

---

## 5. 深度上限测试协议：从 `D = 8` 测到 `D = 4`（不达标自动下探 `3 -> 2 -> 1`）

### 5.1 测试数据双基准构造（严禁混入训练集）
因为深度 `D` 的满二叉树需要 $2^D$ 个 `[4, 1024]` 叶子块（`D=8` 需 `256` 块，`D=7` 需 `128` 块，`D=6` 需 `64` 块，`D=5` 需 `32` 块，`D=4` 需 `16` 块）：
1. **基准 A —— LoCoMo-10 原生单人超长对话流（零跨人拼接，主基准）**：
   - `test_convs.jsonl` 每段原生对话约 `300 ~ 550` 个同主题 `[4, 1024]` 块，天然够测 `D = 8`！
   - 对每个测试深度 $D \in \{8, 7, 6, 5, 4\}$，从每段长对话中按固定步长切取不重叠（或最多 2 段/会话）的 $2^D$ 连续叶子窗口（保证每个深度至少评测 `10 ~ 20` 棵完整树，覆盖数千个真实叶子）。
2. **基准 B —— MSC Validation 多会话记忆流 + 单段原生 `D = 4`**：
   - 将 `valid_convs.jsonl`（共约 ~4,200 个同主题块）按顺序组成多段连续记忆流，对每个深度 $D \in \{8, 7, 6, 5, 4\}$ 切取完整 $2^D$ 叶子窗口（例如 `D=8` 测 16 棵 256 叶子树共 `4,096` 个叶子；`D=4` 测 100 棵 16 叶子树共 `1,600` 个叶子）；
   - 同时单独统计 **MSC 纯单段原生对话在 `D = 4`（16 块）** 上的不拼接指标。

### 5.2 严格盲测还原流程（Zero-Leakage Top-Down Tree Expansion）
评测任意一棵深度为 $D$ 的树时：
1. 正向建树并递归压缩 $2^D$ 个叶子，**只保留唯一的根节点向量 $G_{\text{root}} \in \mathbb{R}^{4 \times 1024}$**（丢弃所有中间层节点、所有叶子向量、所有配对索引和槽位掩码！）；
2. 逆向恢复时，仅从 $G_{\text{root}}$ 出发，递归调用 $D$ 层扩散去噪还原器 $\mathcal{D}_\theta$，最终吐出 $2^D$ 个还原叶子向量 $\{\hat{E}_1, \dots, \hat{E}_{2^D}\}$；
3. **叶子对齐评估方式（注意语义树顺序！）**：
   - 在 `Chronological Tree` 中，树展开的左右顺序天然就是时间顺序 $1 \dots 2^D$；
   - 在 `Semantic-Causal Tree` 中，由于建树时跨时间做了语义配对（仅保留了一个根向量 $G_{\text{root}}$，未额外存整棵树的配对指针表），树展开得到的 $2^D$ 个还原叶子集合 $\{\hat{E}_1, \dots, \hat{E}_{2^D}\}$ 是原始 $2^D$ 个叶子集合的**无序/局部有序恢复集**！因此必须同时汇报两种最公平、无懈可击的对齐指标：
     1. **树内匈牙利 1-to-1 最优双向匹配指标（Tree-Set 1-to-1 Matching）**：在还原出的 $2^D$ 个叶子与该树真实的 $2^D$ 个叶子之间做 `linear_sum_assignment` 严格一一对应（不允许两个还原叶子蹭同一个真叶子！），计算全部 $2^D$ 个叶子的平均余弦、MSE、解码文本 `ROUGE-L`；
     2. **全库数千候选池盲搜精确找回率（Global Pool `1-in-N` Exact Identification `Top-1 / Top-5`）**：对每一个真实叶子 $E_i$（或每一个还原叶子 $\hat{E}_j$），在整个验证集/测试集**全部 `> 4,000` 个 `[4, 1024]` 叶子总池**中检索最近邻，检查能否从几千个叶子里精确命中原叶子！（这一指标彻底消除了树内对齐方式的影响，是最硬核的审稿人级铁证！）

### 5.3 深度扫描顺序与自动下探触发规则
严格按用户指定顺序评测：
1. **第一轮必跑深度序列**：**`D = 8 -> D = 7 -> D = 6 -> D = 5 -> D = 4`**。
2. **自动下探判据（`D = 4` 质量门控）**：
   跑完 `D = 4` 后，检查主方法 `Ours (Semantic-Causal + 12L Bridge-DiffAE, K=20)` 在 LoCoMo 与 MSC Valid 上的表现。只要出现以下任一情况（即 `D = 4` 仍未进入高保真无损区）：
   - 全库候选池精确找回率 `Global Pool Top-1 < 0.85`，**或**
   - 树内 1-to-1 中心化有效槽位余弦 `Centered Active-Slot Cosine < 0.82`，**或**
   - `SONAR_200_text_decoder` 解码文本 `ROUGE-L < 0.50`（注：为完整绘出论文级“上限平台区 → 衰减拐点 → 崩溃区”全曲线，建议若 `D = 4` 的 `Top-1 < 0.95` 或 `ROUGE-L < 0.65`，均自动顺延跑完 **`D = 3 -> D = 2 -> D = 1`**，仅多花约 2 分钟推理时间，却能拿到完整的 `D = 1..8` 理论极限拐点图！）。

### 5.4 每个深度必须输出的 5 类核心指标与对照实验
1. **向量空间恢复指标**：
   - `centered_slot_cos`（**主向量指标**：去全局均值后的活跃槽位余弦，消除各向异性虚高）
   - `raw_sonar_cos`（原始 SONAR 空间余弦）
   - `norm_mse`（标准化空间均方误差）
2. **全库精确叶子找回率（`N > 4,000` 候选池）**：
   - `pool_top1_acc`、`pool_top5_acc`（树内每个叶子能否从全库数千个段落块中被精确唯一认出）
3. **有效句数/空槽判别准确率**：
   - `slot_count_acc`（通过 $\cos(\hat{z}_s, z_{\text{pad}}) \ge 0.80$ 盲判空槽，预测出的块内有效句数 $\hat{k} \in \{1..4\}$ 与真实句数 $k$ 的精确一致率及 MAE）
4. **`SONAR` 解码文本与细节保真度**（为节省解码耗时，每个深度固定抽样 `200` 个对齐叶子块经 `SONAR_200_text_decoder` 解码成英文段落）：
   - `sonar_rougeL`、`sonar_bleu4`（同时列出 `D = 0` 未压缩原向量直解的天花板值作为参照）
   - `number_recall`（原始块中包含阿拉伯数字/时间的样本，还原解码文本中数字精确命中率）
   - `entity_recall`（原始块中非句首大写专有名词/人名的精确命中率）
5. **四大必做消融对照矩阵**：
   - **实验 A（树拓扑对比 @ `D = 8..4` [及下探深度]）**：`Semantic-Causal Tree (Ours)` vs `Chronological Tree` vs `Random Tree`（固定 12L `Bridge-DiffAE`）
   - **实验 B（扩散 vs 非扩散 & 模型规模 @ `Semantic-Causal Tree`）**：`12L Bridge-DiffAE (K=20)` vs `6L Bridge-DiffAE (K=20)` vs `12L Deterministic AE`
   - **实验 C（扩散采样步数增益曲线 @ `D = 4, 6, 8`）**：`K = 1, 5, 10, 20, 50` 步
   - **实验 D（同主题 DP 切块 vs 机械固定 4 句硬切 @ `D = 4, 6`）**：验证“同主题放一起、不同主题不混装”对建树质量与压缩还原保真度的提升！

---

## 6. 交付产物与可视化规范（写入 `runs/tree_diff/<RUN_ID>/`）

运行结束后，`runs/tree_diff/<RUN_ID>/` 下必须齐全以下文件：
1. `report.md`：结构化中文实验报告，包含：
   - Step 0 `SONAR` 坐标系对齐与零压缩解码天花板结果；
   - 同主题 DP 切块统计（寒暄剥离率、`1/2/3/4` 句块占比、块内同主题余弦 vs 跨块余弦对比，以及 5 组真实切块样例）；
   - `D = 8 -> 4`（及自动下探 `3 -> 2 -> 1`）在 **LoCoMo-10** 与 **MSC Valid** 上的完整主表；
   - 实验 A/B/C/D 四组消融表格与明确科学结论（明确回答：**理论可恢复深度上限 $D_{\max}$ 是多少层？语义树比时间顺序树多撑了多少层？12 层扩散比确定性 AE 和 6 层扩散好多少？**）；
2. `reconstructed_samples.md`：展示同一段真实对话记忆在不同深度（如 `D = 8, 6, 5, 4` [及 `3, 2, 1`]）下，原始段落文本 vs `SONAR` 逆向扩散解码文本的逐字直观对比（重点挑含具体职业、地点、人名、数字的段落，真实展示哪一层清晰保留、哪一层开始模糊丢失，绝不报喜不报忧）；
3. `metrics.json` 与 `depth_curve.csv`：全部机器可读的原始评测数值；
4. `figures/`（高清科研论文配色图表，300 DPI PNG）：
   - `fig1_depth_limit_curve.png`：横轴深度 `D`（从浅到深或 `8 -> 4 -> ...`），纵轴 `Global Pool Top-1 Accuracy` 与 `SONAR ROUGE-L`，同图对比 `Semantic-Causal + 12L Diff`、`Chronological + 12L Diff`、`Random + 12L Diff`、`Semantic-Causal + 12L Det-AE`；
   - `fig2_diffusion_steps_and_scale.png`：不同去噪步数 `K = 1, 5, 10, 20, 50` 及 `12L vs 6L` 的恢复精度曲线；
   - `fig3_topic_chunking_coherence.png`：同主题 DP 切块 vs 固定 4 句硬切的块内语义内聚度与恢复增益对比；
5. `checkpoints/best_tree_diff_12L.pt`：保存最优 EMA 模型权重，供后续 **Step 2（顶层检索按需展开）** 与 **Step 3（B+ 树动态插入分裂）** 直接无缝复用！
