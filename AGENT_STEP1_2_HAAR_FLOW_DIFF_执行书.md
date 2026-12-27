# AGENT 执行书（Step 1.2 深度冲刺版）：小波正交子空间端到端潜树 + 12 层无偏流匹配扩散（Haar-Latent Tree Flow-DiffAE）

> **更新时间**：2026-12-24  
> **目标服务器与账户**：`5h800_wentr`（工作根目录：`/home/wentr/wtr/dmem`）  
> **对比基准（只读保留，同库同叶同窗口对齐）**：直接只读复用 `runs/tree_diff/20261224_112747/` 中已通过门禁的同主题 DP 切块与统计文件（`step0_sonar_check.json`、`empty.npy`、`sonar_norm_stats.npz`、`chunk_stats.json`、`*_dp.npz`、`*_fixed.npz`），确保候选库（LoCoMo `4,294` 块、MSC Valid `4,228` 块）与每棵测试树覆盖的原句 `100%` 一致！  
> **本版代码与产物路径**：代码写入 `improvements/tree_diff_v1_2/`，产物写入 `runs/tree_diff/<NEW_RUN_ID>/`。

---

## 0. 核心科学目标：突破 `D = 1 ~ 2` 假瓶颈，打穿 `[4, 1024]` 真实深层压缩上限（冲刺 `D = 3 ~ 4` / `8× ~ 16×` 压缩）

对 `SONAR` `1024` 维句向量的奇异值谱（SVD）实测表明：前 `512 / 256 / 128 / 64` 个正交主方向已保留单句 `92.0% / 76.2% / 58.6% / 42.7%` 的方差（对应理论线性余弦下界 **`D1 = 0.959`、`D2 = 0.873`、`D3 = 0.766`、`D4 = 0.653`**，若回收 ~25% 空槽位则可达 `0.984 / 0.911 / 0.809 / 0.696`）。然而 Step 1.1（`20261224_112747`）在 `D = 2, 3, 4` 仅测得 `0.52 / 0.38 / 0.17` 余弦，连最简单的无参线性子空间打包都没跑赢。

**前版三大方法级瓶颈与本版根治方案**：
1. **根治瓶颈 1（砍掉 `0.5*(E_L+E_R)` 逐槽算术平均枷锁与外层 `layer_norm` 畸变 $\to$ 改用小波正交子空间折叠残差 `Haar-Subspace Folding`）**：
   - 算术平均每层把差异细节按 $2^{-D}$ 指数湮灭，且保留了空槽浪费。
   - 本版将叶子无损正交旋转至训练集主成分正交基 $U$（$U^\top U = I_{1024}$，欧氏距离与余弦 `100%` 不变），在压缩/分裂残差跳连中采用**严格正交保距的 Haar 和差子空间折叠算子 $\mathcal{H}_{\text{fold}}^{(\ell)}$ 与伴随展开算子 $\mathcal{H}_{\text{unfold}}^{(\ell)}$**（零参数初始化时即在 `Step 0` 严格达到多尺度 Haar-PCA 理论基线，数学上绝不可能低于线性 PCA！），再叠加 **6 层交叉注意力非线性瓶颈网络**自动回收 ~25% 空槽带宽并利用同主题跨句冗余做非线性预测编码！
2. **根治瓶颈 2（砍掉层间 `.detach()` 近视单层训练 $\to$ `D = 1..5` 整树 100% 不断梯度端到端联合训练）**：
   - 前版每层独立拟合或用 `.detach()` 截断跨层梯度，树根压缩器从未收到过底层真实叶子的重构梯度。
   - 本版 Stage 1 在每个优化步同时累积 **$d \in \{1, 2, 3, 4, 5\}$ 五种深度的完整树**，从 $2^d$ 个底层叶子一路压到唯一根 $W_{\text{root}} \in \mathbb{R}^{4 \times 1024}$，再一路展开回 $2^d$ 个底层叶子，**全程不断梯度端到端反向传播**！
3. **根治瓶颈 3（解耦潜树压缩与扩散梯度干扰 $\to$ 冻结最优潜树 + 12 层 100% 无偏流匹配流形扩散 `Rectified-Flow DiffAE` + 整树根重压缩引导 `Full-Tree DPS`）**：
   - 前版联合训练时高方差随机时间步扩散梯度反过来震荡破坏了压缩器，且混合余弦损失导致速度场有偏。
   - 本版采用与 Latent Diffusion / DiffAE 一致的**两阶段解耦范式**：Stage 1 先训出高容量端到端潜树 $(\mathcal{C}_\phi^*, \mathcal{G}_\psi^*)$ 并冻结；Stage 2 在其确定性树展开初稿 $\bar{W}_0$ 之上，训练 **12 层 AdaLN-Zero 多尺度条件流匹配扩散模型 $\mathcal{D}_\theta$**（纯无偏 Rectified-Flow 速度损失 + 二阶 Heun ODE 求解器 + **整树 $D$ 层根重压缩后验引导 `Full-Tree DPS`**），专门恢复被平滑掉的高频专名、年份与数字，将偏离流形的初稿精准投射回锐利的 `SONAR` 自然语言句子流形！

---

## 1. 硬性纪律与零泄露红线

1. **严禁任何空闲占卡程序**：动态选择当前空闲显存最大的单张 H800 GPU（当前 GPU 0/1 均有 `>35 GB` 空闲显存），训练评测结束立即释放；严禁触碰其他用户进程。
2. **只读保护**：严禁修改 `data/`、`archive_20261215/`、`improvements/dlm_tree_v1/`、`improvements/tree_diff_v1/`、`improvements/tree_diff_v1_1/` 及既有 `runs/` 目录。
3. **严格零泄露盲测契约**：
   - 正交基 $U$、Haar 通道方差排序索引 $I_\ell$、残差尺度 $\sigma_{\text{res}}(d)$ **仅允许在 `train` 集上统计**；
   - 超参数（流采样温度 $\tau^*$ 与 `Full-Tree DPS` 步长 $\eta^*$）**仅允许在 `MSC valid` 子集上标定**，严禁碰 `LoCoMo test`；
   - 评测时，任何深度的树压缩完成后**只允许保留唯一的 `[4, 1024]` 根张量 $W_{\text{root}}$（共 `4,096` 个浮点数）**，向展开器传入的参数**仅限 `(W_root, depth)`**，严禁泄露任何中间节点、配对表或真值空槽掩码！

---

## 2. 正交主成分旋转、模型无关精确语义建树与 Haar 物理标尺（`haar_basis.py` & `semantic_tree.py`）

### 2.1 无损正交主成分坐标系 $U$（`haar_basis.py`）
1. 从 `20261224_112747` 复制/读取 `sonar_norm_stats.npz`（$\mu, \sigma, z_{\text{pad}}$）及 `train_dp.npz / valid_dp.npz / test_dp.npz / *_fixed.npz`。
2. 在 `train_emb.npy` 全部标准化向量 $Z_{\text{train}} = (E_{\text{train}} - \mu)/\sigma \in \mathbb{R}^{454144 \times 1024}$ 上用 `float64` 分块计算协方差矩阵 $\Sigma = \frac{1}{N} Z_{\text{train}}^\top Z_{\text{train}}$，做精确对称特征分解（`torch.linalg.eigh`），按特征值降序 $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_{1024}$ 排列得到严格正交矩阵 $U \in \mathbb{R}^{1024 \times 1024}$：
   - 必须通过断言校验：`assert torch.allclose(U.T @ U, torch.eye(1024, dtype=torch.float64), atol=1e-5)`；
   - 正变换：$w = z U$（其中 $w_{\text{pad}} = z_{\text{pad}} U$）；逆变换：$z = w U^\top$。因为 $U$ 严格正交，$\|w_a - w_b\|_2 \equiv \|z_a - z_b\|_2$，$\cos(w_a, w_b) \equiv \cos(z_a, z_b)$，**零信息损失**。

### 2.2 模型无关的静态精确语义因果建树（`semantic_tree.py`）
在正向自底向上压缩一棵树时，输入端本就拥有当前要压缩的 $2^D$ 个叶子（解码端盲还原时才丢弃配对表）：
- 底层叶子 $v$ 的纯净话题向量 $\mu(v) \in \mathbb{R}^{1024}$ 为其非空真实槽位中心化单位向量的归一化均值；
- 当任意两个子节点 $(a, b)$ 合并为父节点 $P$ 时，该子树的话题中心**直接由子树语义聚合确定**：
  $$\mu(P) = \text{normalize}\big(\mu(a) + \mu(b)\big), \quad \tau(P) = \min\big(\tau(a), \tau(b)\big)$$
- **巨大优势**：
  1. 高层语义配对**完全不受潜空间压缩编码变换的干扰**，第 $\ell = 1..7$ 层依然按 100% 纯净的子树话题相关性做全局 **Blossom 最大权完美匹配**（`Semantic-Causal Tree`，配对内严格 `Left = earlier, Right = later`）；
  2. 整套建树拓扑在训练期**完全静态确定**！无需每 4,000 步重算引发训练分布跳变——启动时一次性预计算好训练窗口（256 叶块流，高层 `width >= 128` 仍保持 `<2%` 误差校验或精确 Blossom）和 `valid / test` 各深度精确 Blossom 树叶排列顺序并落盘缓存！

### 2.3 两种正交 Haar 子空间折叠算子与「零参数线性 Haar-PCA 物理标尺」
对任意左右子节点对 $W_L, W_R \in \mathbb{R}^{4 \times 1024}$（均在正交基 $U$ 坐标下），定义正交 Haar 和差变换：
$$M = \frac{W_L + W_R}{\sqrt{2}} \in \mathbb{R}^{4 \times 1024}, \quad \Delta = \frac{W_L - W_R}{\sqrt{2}} \in \mathbb{R}^{4 \times 1024}$$
拼接得 `2048` 维正交向量 $H = [M, \Delta] \in \mathbb{R}^{4 \times 2048}$（满足 $\|H\|_2^2 \equiv \|W_L\|_2^2 + \|W_R\|_2^2$）：

1. **零参数物理标尺（`Linear Haar-PCA Yardstick`，必跑基线！）**：
   - 每层固定取 $M$ 的前 `512` 维与 $\Delta$ 的前 `512` 维奇偶交错：`W_P = stack([M[..., :512], Δ[..., :512]], dim=-1).flatten(-2)`；展开为其精确转置补零逆变换。
   - 该算子递归压 $D$ 层再展开 $D$ 层，在数学上**严格等价于保留全部 $2^D$ 个叶子各自前 $1024 / 2^D$ 个全局 PCA 主成分**（零学习参数！）。必须在 `LoCoMo-10` 与 `MSC Valid` 的 `D = 8 -> 1` 上完整评测其向量指标、全库 `Top-1` 与 `SONAR` 解码 `ROUGE-L`，作为论文图 1 的**刚性物理基准线**！
2. **Karhunen-Loève 方差最优正交 Haar 跳连算子 $\mathcal{H}_{\text{fold}}^{(\ell)} / \mathcal{H}_{\text{unfold}}^{(\ell)}$（供神经网络残差主干使用，仅按有效非空句统计能量！）**：
   - **关键修正（消除常数空槽 `w_pad` 的直流能量污染）**：统计 KL 通道能量时，**必须将底层输入中的空槽位（`ids < 0`）置为全零向量 `0`（仅统计真实非空句在语义树各层和差通道上的均方能量！）**，防止占 25% 比例的固定非零向量 `w_pad` 在特定尾部维度产生虚假高能量抢占真实句通道！
   - 在 `train` 集语义因果树的第 $\ell \in \{0..7\}$ 层上（空槽置零后递推），统计纯正交变换下 $H^{(\ell)} = [M^{(\ell)}, \Delta^{(\ell)}] \in \mathbb{R}^{4 \times 2048}$ 各维度的经验均方能量 $v_{\ell, j} = \mathbb{E}[(H_{\cdot, j}^{(\ell)})^2]$，选出**能量最高的前 `1024` 个通道索引** $I_\ell \subset \{0..2047\}$（若在 `train` 抽样校验中 `Active-KL` 的有效槽平均余弦低于固定平分 `linear_index()`，则直接采用 `linear_index()` 保底，确保有效槽起点绝不低于固定线性标尺！）：
     $$\mathcal{H}_{\text{fold}}^{(\ell)}(W_L, W_R) = H[\dots, I_\ell] \in \mathbb{R}^{4 \times 1024}$$
   - 伴随展开算子 $\mathcal{H}_{\text{unfold}}^{(\ell)}(W_P)$：创建全零张量 $\hat{H} \in \mathbb{R}^{4 \times 2048}$，将 $W_P$ 按索引散射回 $\hat{H}[\dots, I_\ell] = W_P$，取前 `1024` 维为 $\hat{M}$、后 `1024` 维为 $\hat{\Delta}$，还原 $\hat{W}_L = \frac{\hat{M} + \hat{\Delta}}{\sqrt{2}}, \; \hat{W}_R = \frac{\hat{M} - \hat{\Delta}}{\sqrt{2}}$。
   - **数学性质校验（必写单测！）**：对任意随机张量 $Y \in \mathbb{R}^{2 \times 4 \times 1024}$，必须满足 $\mathcal{H}_{\text{fold}}^{(\ell)}(*\mathcal{H}_{\text{unfold}}^{(\ell)}(Y)) \equiv Y$（精确右逆，算子范数严格为 `1.0`，8 层级联零梯度消失/爆炸！且在同主题配对下自动为共享背景 $M$ 分配更多高频维度！）。

---

## 3. Stage 1：100% 不断梯度端到端多深度潜树训练（`model_haar_tree.py` & `train_stage1.py`）

### 3.1 端到端潜树架构（`Haar-Tree Base`，`d_model = 1280, nhead = 16, ffn = 3584, SwiGLU`）
1. **6 层交叉注意力非线性压缩器 $\mathcal{C}_\phi(W_L, W_R, \ell) \to W_P \in \mathbb{R}^{4 \times 1024}$**：
   - 输入 8 个子槽位 `[W_L; W_R]` 投影到 `1280` 维 + 8 槽位置编码，拼接 `4` 个可学习聚合 Query Token + 层级编码 `LevelEmb(ell)`（总长 `12` Token），经 `6` 层 Pre-RMSNorm Transformer 交互；
   - 取 4 个 Query 输出经 `RMSNorm + Linear(1280, 1024)` 得到非线性编码增量，乘以**零初始化**的可学习通道门控 $\alpha_\ell \in \mathbb{R}^{1 \times 4 \times 1024}$（初始为 `0`！），叠加在精确正交 Haar 折叠跳连上：
     $$W_P = \mathcal{H}_{\text{fold}}^{(\ell)}(W_L, W_R) + \alpha_\ell \odot f_\phi(W_L, W_R, \ell)$$
   - **严禁在外层套 `F.layer_norm(W_P)`**（避免破坏正交跳连的精确幅值比例！）。
2. **6 层对称展开器 $\mathcal{G}_\psi(W_P, \ell) \to [\bar{W}_L; \bar{W}_R] \in \mathbb{R}^{8 \times 1024}$**：
   - 输入 4 个父槽位 `W_P` 投影到 `1280` 维 + 4 父位置编码，拼接 `8` 个可学习子槽 Query Token + `LevelEmb(ell)`（总长 `12` Token），经 `6` 层 Pre-RMSNorm Transformer 交互；
   - 取 8 个子槽输出经 `RMSNorm + Linear(1280, 1024)`，乘以**零初始化**门控 $\beta_\ell \in \mathbb{R}^{1 \times 8 \times 1024}$（初始为 `0`！），叠加在伴随 Haar 展开跳连上：
     $$[\bar{W}_L; \bar{W}_R] = \mathcal{H}_{\text{unfold}}^{(\ell)}(W_P) + \beta_\ell \odot g_\psi(W_P, \ell)$$
   - **Step 0 自检**：初始化完成后（未训练一步前），在 `MSC valid` 上评测 `D = 1..4` 有效槽余弦，验证此时零门控模型输出与 `KL-Haar` 逐元素相等，且在 `D = 1..4` 各深度的**有效槽余弦均不低于同集固定平分 `Linear Haar-PCA` 标尺（即 `cos_step0[d] >= cos_linear_fixed[d] - 1e-4`，实测约 `D1 >= 0.945, D2 >= 0.851, D3 >= 0.743, D4 >= 0.631`）**！
3. **两个零损耗辅助探针头（均不抢占压缩带宽，严禁泄露真值）**：
   - **`SlotGate`（盲空槽判别头）**：`nn.Sequential(nn.Linear(1024, 256), nn.SiLU(), nn.Linear(256, 1))`，**仅以还原出的底层叶子槽向量 $\bar{W}_{0,s}$ 为输入**，预测该槽是否为真实非空句（替代僵硬的 `cos < 0.80` 固定阈值，推理时取 `sigmoid(logit) > 0.5`，若 4 槽均 `<= 0.5` 则保留 `logit` 最大的一槽）；
   - **`TopicHead`（只读检索路由探针，为 Step 2 预备）**：以 **`W_P.detach()`**（截断梯度，零存储带宽损耗！）为输入，`4096 -> 1024 -> L2Normalize`，拟合该节点的真实子树话题向量 $\mu(P)$。

### 3.2 全深度同步端到端不断梯度训练（`25,000` 步，`AdamW lr=2e-4, warmup=1000, cosine decay, EMA=0.999`）
- **每个优化器 Step 同时覆盖 $d \in \{1, 2, 3, 4, 5\}$ 五种完整树深度**（每个深度采样完整树批大小：`{1: 64, 2: 32, 3: 16, 4: 12, 5: 8}` 棵树，按深度权重 `[0.15, 0.20, 0.25, 0.25, 0.15]` 累加梯度后做一次 `opt.step()`；`d >= 4` 开启梯度检查点，单卡 H800 显存占用 `< 18 GB`）：
  1. 将 $2^d$ 个底层叶子 $W_0$ 用 $\mathcal{C}_\phi$ 连续向上压 $d$ 层直达唯一树根 $W_{\text{root}} \in \mathbb{R}^{4 \times 1024}$（记录向上各层节点 $W_{\text{up}}^{(\ell)}$）；
  2. 从 $W_{\text{root}}$ 出发，用 $\mathcal{G}_\psi$ **全程不断梯度（严禁任何 `.detach()`！）** 连续向下分裂 $d$ 层直达底层预测叶子 $\bar{W}_0 \in \mathbb{R}^{2^d \times 4 \times 1024}$（记录向下各层节点 $\bar{W}_{\text{down}}^{(\ell)}$）；
  3. **端到端联合损失**：
     - 底层全槽重构 MSE：$\mathcal{L}_{\text{mse}} = \|\bar{W}_0 - W_0\|_2^2$；
     - 底层方向余弦（活跃槽权重 `1.0`，空槽权重 `0.5`）：$\mathcal{L}_{\text{cos}} = \text{mean}\big(w_{\text{slot}} \cdot (1 - \cos(\bar{W}_0, W_0))\big)$；
     - 中间层小波对齐（当 $d > 1$）：$\mathcal{L}_{\text{inter}} = \frac{1}{d-1}\sum_{\ell=1}^{d-1} \|\bar{W}_{\text{down}}^{(\ell)} - W_{\text{up}}^{(\ell)}\|_2^2$；
     - 空槽分类损失：$\mathcal{L}_{\text{gate}} = \text{BCEWithLogits}(\text{SlotGate}(\bar{W}_0), \text{active})$；
     - 只读路由头损失：$\mathcal{L}_{\text{topic}} = 1 - \cos(\text{TopicHead}(W_{\text{up}}.\text{detach}()), \mu_{\text{sub}})$；
     - 总损失：$\mathcal{L}_{\text{S1}} = \mathcal{L}_{\text{mse}} + 0.5\,\mathcal{L}_{\text{cos}} + 0.15\,\mathcal{L}_{\text{inter}} + 0.05\,\mathcal{L}_{\text{gate}} + 0.05\,\mathcal{L}_{\text{topic}}$。
- **全周期选优守卫**：每 `2,500` 步在 `MSC valid` 固定树上评测 `score = (cos_D2 + cos_D3 + cos_D4) / 3`，在 **`0 .. 25,000` 全程**保存最优 EMA 为 `best_haar_tree.pt`（必须通过断言：`best_score > step0_score + 0.03` 且深层 `cos_D3 > step0_D3 + 0.02`、`cos_D4 > step0_D4 + 0.07`，确保在中深层显著超越线性 PCA 下界！）。

---

## 4. Stage 2：12 层无偏条件流匹配流形扩散 + 整树根后验引导（`model_flow_diff.py` & `train_stage2.py`）

冻结 Stage 1 最优潜树 $(\mathcal{C}_\phi^*, \mathcal{G}_\psi^*, \text{SlotGate}^*)$，专门训练 **12 层连续流匹配扩散模型 $\mathcal{D}_\theta$** 将各深度树还原初稿 $\bar{W}_0$ 沿概率流 ODE 投射回锐利的 `SONAR` 自然语言句子流形，恢复高频专有名词、年份与数字！

### 4.1 深度自适应残差噪声尺度与多尺度路径条件构造
1. **统计真实残差半径（仅在 `train` 上统计一次）**：
   对每个树深度 $d \in \{1..8\}$，抽样 `train` 树经冻结 $(\mathcal{C}_\phi^*, \mathcal{G}_\psi^*)$ 压到根再展开得到初稿 $\bar{W}_0$，统计活跃槽均方根残差尺度 $\sigma_{\text{res}}(d) = \sqrt{\mathbb{E}[\|W_0 - \bar{W}_0\|_2^2]}$（保存至 `flow_residual_scales.json`）。
2. **零泄露多尺度树路径条件（共 `16` 个 Token 输入 12 层 DiT）**：
   注意：在盲还原一棵深度为 $d$ 的树时，从唯一输入 $W_{\text{root}}$ 向下展开到某叶子初稿 $\bar{W}_{0,i}$ 的过程中，我们天然拥有该叶子路径上的还原父节点 $\hat{W}_{P,i}^{(1)}$（当 $d=1$ 时即为 $W_{\text{root}}$）以及树根 $W_{\text{root}}$（**100% 来自 `W_root`，零外部泄露！**）。
   - 将 `[当前流状态 X_s (4槽) ; 初稿叶子 bar_W_0 (4槽) ; 还原父节点 hat_W_P (4槽) ; 树根 W_root (4槽)]` 共 **`16` 个 Token** 输入 **12 层 AdaLN-Zero Diffusion Transformer**（`12` 层，`d_model = 1280, nhead = 16, ffn = 3584`，由连续流时间 $s \in [0, 1]$ 与深度嵌入 `DepthEmb(d)` 经 AdaLN-Zero 调制），取前 4 个 Token 输出预测流速度场 $v_\theta \in \mathbb{R}^{4 \times 1024}$！

### 4.2 100% 数学无偏的条件流匹配训练（`20,000` 步，及同参数量确定性精修对照）
1. **`12L Flow-DiffAE`（主模型，`20,000` 步，`batch = 256` 个叶子块，均匀采样深度 $d \in \{1..6\}$）**：
   - 构造以初稿 $\bar{W}_0$ 为中心的自适应高斯源（$s = 0$）：
     $$X_{\text{src}} = \bar{W}_0 + \sigma_{\text{res}}(d) \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
   - 直线流插值轨迹（$s \sim \mathcal{U}(0, 1)$，从 $s = 0$ 流向 $s = 1$ 的真值干净叶子 $W_0$）：
     $$X_s = (1 - s) X_{\text{src}} + s W_0$$
   - **纯无偏 Rectified-Flow Embedding Diffusion Loss**（绝不混入改变速度场模长的有偏项！）：
     $$\mathcal{L}_{\text{RF}}(\theta) = \Big\| v_\theta\big(X_s, s \mid \bar{W}_0, \hat{W}_P^{(1)}, W_{\text{root}}, d\big) - (W_0 - X_{\text{src}}) \Big\|_2^2$$
2. **公平参数量对照模型**：
   - **`6L Flow-DiffAE`**：将 12 层 DiT 改为 6 层（其余相同），检验扩散模型层数规模效应；
   - **`12L Det-Refiner`（同参数量确定性精修基线）**：使用与 `12L Flow-DiffAE` **完全相同的 16-Token 12 层 Transformer 参数量**（无流时间 $s$ 和高斯噪声，直接以 $[\bar{W}_0; \bar{W}_0; \hat{W}_P^{(1)}; W_{\text{root}}]$ 一步确定性精修输出 $\bar{W}_0 + \Delta_{\text{det}}$，用 MSE + 0.5 Cosine 训练 20,000 步），确保“扩散 vs 确定性”在总参数量和总训练计算量上 `100%` 公平对决！

### 4.3 二阶 Heun ODE 流采样 + 整树 $D$ 层根重压缩后验引导（`+Full-Tree DPS`）
推理还原一棵深度 $d$ 的树（输入仅 `W_root` 和 `d`）：
1. 先由冻结 $\mathcal{G}_\psi^*$ 树展开得到全部 $2^d$ 个叶子的初稿 $\bar{W}_0$ 与父条件 $\hat{W}_P^{(1)}$（以及由 `SlotGate(bar_W_0)` 或最终 `SlotGate(hat_W_0)` 盲判活跃槽）；
2. 初始化流起点 $X_{s=0} = \bar{W}_0 + \tau \cdot \sigma_{\text{res}}(d) \cdot \epsilon$（固定随机种子 `42`），用 **二阶 Heun（改进欧拉 RK2）求解器** 从 $s = 0 \to 1$ 积分 $K$ 步（默认 `K = 20`）：
   - 在每步得到当前干净估计 $\hat{W}_1^{(k)} = X_{s_{k+1}} + (1 - s_{k+1}) v_2$ 后，若开启 **`+Full-Tree DPS`（整树根重压缩一致性引导）**：
     - 将当前整棵树的 $2^d$ 个估计叶子 $\hat{W}_1^{(k)}$ 重新通过冻结的 $d$ 层正向压缩树 $\mathcal{C}_\phi^*$ 压回估计树根 $\hat{W}_{\text{root}}$（注意：直接按树展开的天然二叉树位置重压即可，**无需任何外部配对表**！因为展开顺序就是压缩树的拓扑叶序！）；
     - 沿整树根重压缩误差 $\mathcal{E}_{\text{root}} = \|\hat{W}_{\text{root}} - W_{\text{root}}\|_2^2$ 对 $\hat{W}_1^{(k)}$ 的归一化梯度做一步精确逆问题纠偏！
3. **验证集超参标定（严禁碰 `test`！）**：在进入正式全量评测前，仅在 `MSC valid` 的 `D = 3, 4` 固定 12 棵树上网格标定最优流噪声温度 $\tau^* \in \{0.0, 0.25, 0.50, 0.75\}$ 与整树 DPS 步长 $\eta^* \in \{0.0, 0.03, 0.08, 0.15\}$（最大化 `0.5 * pool_top1 + 0.5 * sonar_rougeL`），锁定后用于全部正式评测！

---

## 5. 全深度 `D = 8 -> 1` 评测矩阵与交付要求（输出至 `runs/tree_diff/<NEW_RUN_ID>/`）

在同一套 `LoCoMo-10`（候选池 `4,294` 块）与 `MSC Valid`（候选池 `4,228` 块）上完整评测 `D = 8 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1`：

1. **核心方法五级阶梯对比（验证物理标尺与每层技术贡献 @ `Semantic-Causal Tree`）**：
   - `Tier 0`：前版 `Step 1.1 (20261224_112747)` 最优结果（直接导入同表对比提升幅度！）
   - `Tier 1`：**`Linear Haar-PCA Tree`（零参数线性子空间物理标尺）**
   - `Tier 2`：`Haar-Tree Base`（Stage 1 端到端潜树）
   - `Tier 3`：`Haar-Tree + 12L Det-Refiner`（同参数量确定性精修基线）
   - `Tier 4`：`Haar-Tree + 12L Flow-DiffAE (K=20)` 与 **`Haar-Tree + 12L Flow-DiffAE + Full-Tree DPS (K=20)`（本版完整方法）**
2. **三大消融实验**：
   - **实验 A（树拓扑对比 @ `D = 8..1`）**：在完整方法与 `Haar-Tree Base` 上同时对比 **`Semantic-Causal Tree` vs `Chronological Tree` vs `Random Tree`**（检验 KL-Haar 方差分配 + 端到端非线性预测编码在同主题配对树上的真实增益！）；
   - **实验 B（扩散采样步数与层数规模 @ `D = 1, 2, 3, 4, 5`）**：Heun 步数 `K = 1, 5, 10, 20, 50` 曲线，以及 `12L Flow-DiffAE` vs `6L Flow-DiffAE`；
   - **实验 C（同主题 DP 切块 vs 机械 Fixed-4 @ `D = 2, 3, 4`）**。
3. **必交文件清单**：
   - `report.md`：重点汇报新的达标深度上限 $D_{\max}$、相比 Step 1.1（`20261224_112747`）和 `Linear Haar-PCA` 物理标尺在 `D = 1..5` 各深度的 `Top-1 / Centered Cos / SONAR ROUGE-L / 数字与专名召回率` 跃升表；
   - `reconstructed_samples.md`：固定追踪与 `20261224_112747` 相同的多句段落叶子（如 `Pepper/Precious/Panda`、`2010 in Paris`、`Door Dash`），直观对比 `D = 4, 3, 2, 1` 下 **Linear PCA vs Det-Refiner vs 12L Flow-Diff + Full-Tree DPS** 的盲解码英文句子质量；
   - `metrics.json`、`depth_curve.csv`、`checkpoints/` 及 300 DPI 论文级高清图 `figures/fig1_depth_limit_with_pca_yardstick.png`、`fig2_flow_steps_and_dps.png`、`fig3_topology_gain_curve.png`。
