# AGENT 执行书（v2.0 治本重训版）：单模型可逆分流扩散记忆树（Single-Model Split-Flow Diffusion Tree）

> **更新时间**：2026-12-28  
> **目标服务器与账户**：`5h800_wentr`（工作根目录：`/home/wentr/wtr/dmem`）  
> **Python 环境**：`/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`  
> **只读复用基础数据资产**：
> - `data/`：原始 `MSC`（`train / valid`）与 `LoCoMo-10`（`test`）语料、`SONAR` 向量、`locomo_qa_blocks.jsonl`、`locomo_block_time.json`；
> - `runs/tree_diff/20261224_112747/`：已通过校验的 `sonar_norm_stats.npz`、`step0_sonar_check.json`、`train_dp.npz`、`valid_dp.npz`、`test_dp.npz`、`*_fixed.npz`；
> - `runs/tree_diff/20261224_230542/`：训练集正交主成分基 `pca.pt`、活跃槽 KL 通道排序 `kl.pt`、静态测试树叶序 `trees/`、零参数物理标尺 `linear.json`；
> - `runs/tree_diff/20261226_221603/` 与 `runs/tree_retrieval/20261227_190712/`：作为 `v1.2b`（两阶段旧版）与 `Step 2` 旧版的直接同窗对比基线；
> - 本地共享离线模型：`/home/wentr/wtr/dmem/.cache/models/sonar_hf/`（`SONAR` 编解码器）、`/mnt/disk1/hf_models/bge-m3`、`/mnt/disk1/hf_models/Llama-3.1-8B-Instruct`。  
> **本版代码与产物路径**：代码写入 `improvements/split_flow_v2/`，运行产物写入 `runs/split_flow_v2/<NEW_RUN_ID>/`。

---

## 0. 架构重构动机：彻底废除「小树自编码 + 叶子扩散修图」两阶段拼接，实现真正的「单扩散模型正向去噪压缩、逆过程加噪还原」

前版 `v1.2 / v1.2b` 虽然跑通了 `Dmax = 3`，但在架构本质上偏离了课题核心设计，且在 `D = 3 ~ 4`（`8× ~ 16×` 压缩）暴露出三大底层病根：
1. **架构偏离与两阶段割裂**：前版先用 6 层确定性 Transformer 小树按普通向量 MSE 训死并冻结（Stage 1），再用 12 层流扩散在底层叶子上事后修图（Stage 2）。这不仅退回了已被导师否决的“先拿小模型压树、再用扩散补救”的老路，更导致压缩器在不知道扩散先验存在的情况下，将 `60%+` 的根节点带宽浪费在还原 `25%` 空白占位槽和日常寒暄口水话上，在树根里提前抹平了年份（`2010 → 2007`）和专名（`Tupac → Tucky`）。
2. **固定 50/50 线性跳连枷锁**：前版 `W_P = fold(kids) + α * encoder(kids)` 将权重恒为 `1.0` 的固定线性小波跳连焊死在输出上，限制了模型跨句动态调配维度的变码率压缩能力。
3. **纯向量距离盲区与常见名记忆偏置**：纯向量 MSE 无法感知余弦高达 `0.95+` 的词边界反转（如 `2010 vs 2007`、`last vs first`），且 `MSC train` 仅含约 300 个高频人名，导致模型将 `LoCoMo` 中的陌生说话人 `Jolene / Calvin / Audrey` 吸附为 `Julie / Kevin / Ashley`，引发下游阅读器 `76.4%` 的误拒答。

### 本版 `v2.0` 四大治本革新（100% 纯连续向量，零外部明文词袋外挂！）
1. **全系统唯一扩散模型（Single-Model Split-Flow Diffusion Tree $v_\theta(X_t, t, \ell)$）**：
   彻底砍掉独立的 Stage 1 小树编码器/解码器！整棵树每一层的二合一压缩与一拆二还原，**100% 由同一个 12 层连续流扩散 Transformer $v_\theta(X_t, t, \ell)$ 完成**：
   - **正向压缩（扩散时间 $t: 0 \to 1$，多步积分 `+v_θ` 去噪提纯）**：输入左右子节点 $X_0 \in \mathbb{R}^{8 \times 1024}$，经 $K$ 步正向 ODE 积分演化至 $X_1 = [G_P, \; Z_{\text{noise}}]$，将核心事实、专名与数字浓缩进前 4 槽压缩记忆 $G_P \in \mathbb{R}^{4 \times 1024}$，将寒暄冗余与空槽剥离至后 4 槽噪声 $Z_{\text{noise}}$ 并**直接丢弃**；
   - **逆向还原（扩散时间 $t: 1 \to 0$，反向加噪 + 严格逆过程 `-v_θ`）**：对压缩节点 $G_P$ 补回高斯噪声拼成 $\tilde{X}_1 = [G_P, \; \tau \epsilon] \in \mathbb{R}^{8 \times 1024}$，送入**完全同一个扩散模型**按负速度场 **`-v_θ`** 从 $t = 1 \to 0$ 走逆向 ODE 积分，直接恢复左右子节点 $[\hat{E}_L, \hat{E}_R]$！
2. **零参数正交小波进出基底 + 无枷锁闭环变码率分流**：
   在进入/退出扩散流时采用 `8×1024 → 8×1024` **严格无损正交小波旋转 $\mathcal{W}_\ell / \mathcal{W}_\ell^\top$**（零学习参数！当第 0 步 $v_\theta \equiv 0$ 时天然等价于正交 KL-Haar 基线，冷启动零崩盘；训练启动后无锁死跳连，$v_\theta$ 可自由将第 4~7 槽中的高熵实体特征搬运进前 0~3 保留槽 $G_P$），同时**将空槽向量重构损失彻底置 `0`**，释放全部 `25%` 空槽容量！
3. **接入冻结 `SONAR` 文本解码器的「词级高信息熵焦点损失（Frozen-Decoder Surprisal Token CE）」**：
   在端到端训练末端直接串入**冻结的 `SONAR` 文本解码器**（Teacher-Forcing 单步前向，零自回归循环），按训练语料词频信息量（Surprisal）及数字/大写专名加成对每个英文 Token 赋权，用解码器的精确词级梯度卡住年份、专名与修饰词边界！
4. **`MSC` 训练集内部生僻姓名/年份多样化增强（零 `LoCoMo` 泄露）**：
   训练前仅在 `MSC train` 上用无重叠合成姓名表与随机年份池生成 `64,000` 句多样化 `SONAR` 句向量参与混训（加 `0.05` Dropout），逼模型习得通用的姓名音形保真映射而非死记 300 个 `MSC` 常见名；随后同时完成 **Step 1（`D = 8 → 1` 深度上限与细节评测）** 与 **Step 2（压缩树按需逆过程检索与 `Llama-3.1-8B-Instruct` 问答评测，修复 `MSC valid` 全池选模门禁）** 全套闭环验证！

---

## 1. 硬性纪律与零泄露红线

1. **严禁任何空闲占卡程序**：动态选择当前空闲显存最大的单张 H800 GPU，训练或评测结束立即释放；严禁触碰其他用户进程。
2. **只读保护**：严禁修改 `data/`、既有 `improvements/` 子目录及所有历史 `runs/` 目录。
3. **严格零泄露与零外挂契约**：
   - 任何压缩记忆节点在落盘或评测时**严格只允许包含 `[4, 1024]` 连续张量 $G_P$**（严禁附加任何离散词表 Token ID 包裹或说话人明文外挂；仅在最终送入 `Llama-3.1-8B-Instruct` 阅读器时沿用与 `20261227_190712` 完全一致的 `2-Byte` 会话日期微头对齐时间问答参照系）；
   - 姓名/年份数据增强词表**必须由独立固定规则或公共常见/罕见英文名表生成，严禁读取 `data/test_*` 或 `data/locomo_*` 提取任何姓名或词汇**（写入单测做集合与 AST 校验）；
   - 词频信息量（Surprisal）、正交基、残差噪声尺度与路由器**仅允许在 `MSC train` 上统计/训练**；扩散还原超参 $(\tau^*, \eta^*)$ 仅允许在 `MSC valid` 上标定；问答检索超参仅允许在 `LoCoMo dev (conv 0..4)` 上标定，`LoCoMo test (conv 5..9)` 保持 100% 盲测。

---

## 2. 数学架构实现规范：单模型可逆分流扩散树（`wavelet_ortho.py` & `model_split_flow.py`）

### 2.1 无损 8 槽正交小波旋转基底 $\mathcal{W}_\ell$ 与精确逆变换 $\mathcal{W}_\ell^{-1}$（`wavelet_ortho.py`）
复用 `20261224_230542` 的正交主成分矩阵 $U \in \mathbb{R}^{1024 \times 1024}$（$w = z U$）与各层活跃槽能量前 `1024` 通道索引 $I_{\text{keep}}^{(\ell)} \subset \{0..2047\}$（$\ell \in \{0..7\}$）：
1. 对每层 $\ell$，定义**互补丢弃通道索引** $I_{\text{drop}}^{(\ell)} = \text{sorted}\big(\{0..2047\} \setminus I_{\text{keep}}^{(\ell)}\big)$（满足 $|I_{\text{keep}}^{(\ell)}| = |I_{\text{drop}}^{(\ell)}| = 1024$，且并集覆盖全部 `2048` 维，零信息丢失！）。
2. **正交进流变换 $\mathcal{W}_\ell(W_L, W_R) \to X_0 \in \mathbb{R}^{B \times 8 \times 1024}$**：
   $$M = \frac{W_L + W_R}{\sqrt{2}}, \quad \Delta = \frac{W_L - W_R}{\sqrt{2}}, \quad H = [M, \Delta] \in \mathbb{R}^{B \times 4 \times 2048}$$
   $$X_0 = \text{concat}\Big(H[\dots, I_{\text{keep}}^{(\ell)}], \; H[\dots, I_{\text{drop}}^{(\ell)}]\Big)_{\text{dim}=1} \in \mathbb{R}^{B \times 8 \times 1024}$$
3. **正交出流逆变换 $\mathcal{W}_\ell^{-1}(\tilde{X}_0) \to (\hat{W}_L, \hat{W}_R) \in \mathbb{R}^{B \times 4 \times 1024} \times \mathbb{R}^{B \times 4 \times 1024}$**：
   取 $\tilde{X}_0[:, :4]$ 散射回 $\hat{H}[\dots, I_{\text{keep}}^{(\ell)}]$，取 $\tilde{X}_0[:, 4:]$ 散射回 $\hat{H}[\dots, I_{\text{drop}}^{(\ell)}]$，记 $\hat{M} = \hat{H}[\dots, :1024], \; \hat{\Delta} = \hat{H}[\dots, 1024:]$，还原：
   $$\hat{W}_L = \frac{\hat{M} + \hat{\Delta}}{\sqrt{2}}, \quad \hat{W}_R = \frac{\hat{M} - \hat{\Delta}}{\sqrt{2}}$$
4. **必过正交单测**：对任意随机张量 $(A, B) \in \mathbb{R}^{16 \times 4 \times 1024}$：
   - 严格保范数：`assert torch.allclose(W_l(A, B).square().sum(), A.square().sum() + B.square().sum(), rtol=1e-5)`；
   - 严格双射逆：`assert (W_l_inv(W_l(A, B)) - (A, B)).abs().max() < 1e-5`；
   - 零速度退化校验：当 $v_\theta \equiv 0, \tau = 0$ 时，`restore_pair(compress_pair(A, B, l), l)` 与 `v1.2` 的 `unfold(fold([A, B], I_keep), I_keep)` 逐元素误差 `< 1e-6`！

### 2.2 唯一扩散速度场网络 `SplitFlowNet` 与时间对称二阶中点正逆积分（`model_split_flow.py`）
全系统**严禁定义第二个编解码主干**，仅实例化唯一一个 `SplitFlowNet`（记为 $v_\theta(X_t, t, \ell)$）：
1. **网络配置（`12` 层 `AdaLN-Zero` Pre-LayerNorm SwiGLU Transformer，`d_model = 1280, nhead = 16, ffn = 3584, dropout = 0.05`）**：
   - 输入状态：$X_t \in \mathbb{R}^{B \times 8 \times 1024}$ 经 `Linear(1024, 1280)` + 可学习 8 槽角色位置编码 `SlotPos(1, 8, 1280)`（区分前 4 保留子带槽与后 4 剥离噪声槽）；
   - 条件调制 `c`：连续时间 $t \in [0, 1]$ 的 `1280` 维正余弦频率嵌入 `TimeEmb(t)` + 树层级嵌入 `LevelEmb(l)`（$\ell \in \{0..7\}$），经 `Linear(1280, 1280) -> SiLU -> Linear(1280, 1280)` 注入每层 6 路 `AdaLN-Zero` 调制（零初始化门控）；
   - 输出层：`AdaLN-Zero` 调制 + ` zero_init(Linear(1280, 1024))` 输出瞬时速度场 $v_\theta(X_t, t, \ell) \in \mathbb{R}^{B \times 8 \times 1024}$（确保 `Step 0` 时 $v_\theta \equiv 0$！）；
   - 只读判空探针 `slot_gate`：`nn.Sequential(nn.Linear(1024, 256), nn.SiLU(), nn.Linear(256, 1))`，仅在底层还原叶上盲判有效句槽。
2. **时间对称二阶中点（Symmetric Midpoint RK2）正向压缩与严格逆过程还原**：
   设每层合并/分裂的积分步数为 $K$（训练固定 **`K = 4`**，即每层 8 次 8-Token 网络评估；推理支持任意 $K \in \{1, 2, 4, 8, 12\}$，步长 $h = 1/K$，中点时刻 $t_{k+1/2} = \frac{k + 0.5}{K}$）：
   - **正向扩散去噪压缩 `compress_pair(W_L, W_R, l, K=4) -> (G_P, Z_noise)`（$t: 0 \to 1$，使用 `+v_θ`）**：
     1. $X \leftarrow \mathcal{W}_\ell(W_L, W_R) \in \mathbb{R}^{B \times 8 \times 1024}$；
     2. 对 $k = 0, 1, \dots, K - 1$（$t_k = k/K$）：
        $$X_{\text{mid}} = X + \frac{h}{2} v_\theta(X, t_k, \ell), \qquad X \leftarrow X + h \, v_\theta(X_{\text{mid}}, t_{k+1/2}, \ell)$$
     3. 分离信号与噪声：$G_P = X[:, :4] \in \mathbb{R}^{B \times 4 \times 1024}$（**保留为压缩父节点**），$Z_{\text{noise}} = X[:, 4:] \in \mathbb{R}^{B \times 4 \times 1024}$（**仅在训练算完正则项后立即丢弃，推理时直接丢弃！**）。
   - **反向加噪与严格逆过程还原 `restore_pair(G_P, l, tau=0.0, noise_scale=1.0, K=4, rng=None) -> (hat_W_L, hat_W_R)`（$t: 1 \to 0$，使用 `-v_θ`！）**：
     1. **反向加噪**：采样 $\epsilon \sim \mathcal{N}(0, I)$（推理时若 $\tau = 0$ 则直接补零张量 $\mathbf{0} \in \mathbb{R}^{B \times 4 \times 1024}$），构造逆过程起点：
        $$\tilde{X} \leftarrow \text{concat}\big(G_P, \; (\tau \cdot \text{noise\_scale}) \cdot \epsilon\big)_{\text{dim}=1} \in \mathbb{R}^{B \times 8 \times 1024}$$
     2. **严格逆向积分**（对 $k = K - 1, K - 2, \dots, 0$，$t_{k+1} = (k+1)/K$，中点同为 $t_{k+1/2} = \frac{k + 0.5}{K}$）：
        $$\tilde{X}_{\text{mid}} = \tilde{X} - \frac{h}{2} v_\theta(\tilde{X}, t_{k+1}, \ell), \qquad \tilde{X} \leftarrow \tilde{X} - h \, v_\theta(\tilde{X}_{\text{mid}}, t_{k+1/2}, \ell)$$
     3. $(\hat{W}_L, \hat{W}_R) \leftarrow \mathcal{W}_\ell^{-1}(\tilde{X})$。
   - **整树压缩 `compress_tree(leaves, d, K)` 与整树/按需分支逆还原 `restore_tree(root, d, tau, scales, K)` + 可选根一致性后验引导 `DPS`**：
     - 整树压缩即自底向上（$\ell = 0 \to d - 1$）递归调用 `compress_pair`（每层丢弃 $Z_{\text{noise}}$）直达唯一树根 $G_{\text{root}} \in \mathbb{R}^{4 \times 1024}$；
     - 整树逆还原即自顶向下（$\ell = d - 1 \to 0$）递归调用 `restore_pair` 直达 $2^d$ 个预测叶子 $\hat{W}_0$；
     - **多步根节点重压缩后验纠偏（`+Root-DPS`，无外挂纯逆问题精修）**：在逆向还原得到底层叶子 $\hat{W}_0$ 后，可通过**同一个正向模型** `compress_tree(hat_W_0, d, K)` 重压回根做 $M_{\text{dps}} \in \{0, 3, 5\}$ 步 RMS 归一化根误差梯度校正 $\hat{W}_0 \leftarrow \hat{W}_0 - \frac{\eta}{M_{\text{dps}}} \frac{\nabla \|\text{compress\_tree}(\hat{W}_0, d) - G_{\text{root}}\|_2^2}{\text{RMS}(\nabla) + 10^{-6}}$（在 `MSC valid` 上网格验证 $\eta \in \{0.0, 0.1, 0.25, 0.4\}$ 是否带来正增益）。

---

## 3. 生僻人名/年份多样化增强与词级高熵焦点损失（`augment_msc.py` & `sonar_loss.py`）

### 3.1 `MSC train` 内部多样化姓名与年份增强（`augment_msc.py`，严禁接触 `LoCoMo`！）
1. 构建纯合成多样化词库（写入硬断言：与 `data/test_sents.json` 中提取的 `LoCoMo` 20 个说话人名不许做针对性硬编码拷贝，而是采用音节组合 + 标准英文罕见/常见名广谱词表生成 `>= 2,000` 个不同姓名，外加 `1950..2035` 随机年份与两位数数字）。
2. 从 `MSC train` 的 `8,870` 段对话中随机抽取 `1,200` 段对话（约 `18,000` 个 DP 叶块、`~55,000` 句），将每段对话内的原说话人名（如 `Ethan`, `Kevin`）**整段一致地替换**为随机抽取的多样化姓名（连同句内对该人名的称呼及句中四位年份一并一致替换），用本地 `cointegrated/SONAR_200_text_encoder`（乘对齐 `scale`）编码为 `RUN / 'aug_w_train.npy'` 及对应句文本 `RUN / 'aug_sents.json'`（耗时 `< 40 秒`）。
3. 训练采样时，每个 batch 以 `75%` 概率从原始 `MSC train` 语义树采样，以 `25%` 概率从姓名/年份多样化增强语义树采样，彻底打破 `MSC` 300 个固定名字的流形坍缩！

### 3.2 句子信息量权重与冻结 `SONAR` 解码器词级高熵交叉熵（`sonar_loss.py`）
1. **词表信息量（Subword Surprisal）统计（仅在 `MSC train` 上统计一次）**：
   - 用 `NllbTokenizer` 分词全部 `train_sents.json`，统计每个 token $v$ 的经验频率 $p(v)$，定义基础词信息量 $I(v) = \text{clip}(-\log p(v), 1.5, 12.0)$；
   - 若 token 解码出的子词包含阿拉伯数字（`0-9`）或非句首冒号前的首字母大写专名片段，额外乘以 **`2.0×` 实体数字焦点系数**；
   - 对每句训练句 $s$，预计算其分词 ID 序列（截断/补齐至 `max_len = 48`）及**句子级信息密度权重** $w_{\text{sal}}(s) \in [0.4, 3.0]$（全训练集有效句均值归一化为 `1.0`：含数字/生僻专名的句子自动获得 `2.0 ~ 3.0×` 高权重，短于 6 词且无实体的寒暄句如 `"Hey how are you?"` 自动降权至 `0.4×`！）。
2. **冻结 `SONAR` 解码器可微词级焦点损失 `FrozenSonarTokenLoss`**：
   - 加载 `raxtemur/SONAR_200_text_decoder`（`M2M100ForConditionalGeneration`，`bfloat16`，`eval()`，**全部参数 `requires_grad_(False)`**，仅占 `~1.2 GB` 显存）；
   - **Step 0 必过梯度探针校验**：取 32 句 `MSC valid` 真实向量，送入 `encoder_outputs = BaseModelOutput(last_hidden_state=(e * scale)[:, None, :])` 计算加权交叉熵，断言平均真实句 token CE `< 0.45` 且对输入向量的梯度 `grad.isfinite().all() and grad.norm() > 0`！
   - 在每个训练步中，从当前 batch `D = 2, 3, 4` 还原出的有效非空句槽 $\hat{w}_{\text{act}}$ 中按信息密度权重优先抽样 **`128` 句**，反旋转回原始 `SONAR` 空间 $\hat{e} = (\hat{w}_{\text{act}} U^\top) \sigma + \mu$，通过冻结 `SONAR` 解码器一步并行算出加权 token 交叉熵 $\mathcal{L}_{\text{tok}}$！

---

## 4. `D = 1..4` 全深度闭环端到端训练协议（`train_split_flow.py`）

单阶段直通训练（仅设前 `2,000` 步无噪温和起步期，全程不冻结任何层，主攻 **`D = 3, 4`**！）：
1. **多深度同批融合与深层聚焦权重**：
   - 每步同时采样 `D = (1, 2, 3, 4)` 四种完整树：`BATCH = (32, 24, 16, 12)` 棵树（共 `32×2 + 24×4 + 16×8 + 12×16 = 480` 个叶子，`396` 次二合一合并），深度损失权重设为 **`WEIGHT = (0.10, 0.20, 0.35, 0.35)`（将 `70%` 优化算力直接聚焦在 `D = 3` 与 `D = 4`！）**；
   - 按层级同层合批（Level Fusion）执行正向 `compress_pair(..., K=4)` 与逆向 `restore_pair(..., K=4)`，对每个 ODE 步开启 `torch.utils.checkpoint`（单卡 H800 显存峰值 `< 20 GB`）。
2. **渐进式反向加噪瓶颈与词级损失日程（共 `24,000` 步，`AdamW lr = 2e-4, weight_decay = 0.01, warmup = 1000, cosine decay, EMA = 0.999`）**：
   - **前 `2,000` 步（平稳流形热身）**：逆向补噪系数 $\tau_{\text{tr}} = 0.0$（纯补零逆积分），词级解码损失系数 $\lambda_{\text{tok}} = 0.0$，先让单扩散模型在无损正交起点上平稳打开跨槽信息搬运通道；
   - **第 `2,000 ~ 24,000` 步（全闭环加噪分流 + 词级高熵焦点训练）**：
     - 追踪每层被丢弃槽 $Z_{\text{noise}}^{(\ell)}$ 的指数移动平均单维标准差 $\bar{\sigma}_\ell$；逆向还原时，batch 内 `50%` 样本取 $\tau_{\text{tr}} = 0.0$，`50%` 样本取 $\tau_{\text{tr}} \sim \mathcal{U}(0.0, 0.35)$ 乘 $\bar{\sigma}_\ell$ 注入随机高斯新噪声 $\epsilon \sim \mathcal{N}(0, I)$（逼迫正向 `+v_θ` 绝不敢把任何专名/数字遗留在丢弃槽内！）；
     - 词级高熵损失系数 $\lambda_{\text{tok}}$ 从第 `2,000` 步至第 `5,000` 步线性升温至 `0.08`（若初始量纲比 $\mathcal{L}_{\text{vec}}$ 大，按第 2,000 步梯度范数比自动缩放使词级梯度约占总梯度范数的 `25% ~ 35%`，防止淹没向量几何结构！）；
   - **总损失（空槽向量重构权重严格为 `0`！）**：
     $$\mathcal{L} = \sum_{d=1}^4 w_d \Big( \mathcal{L}_{\text{vec}}^{(\text{active, salience-weighted})}(d) + 0.10 \, \mathcal{L}_{\text{inter\_sym}}(d) + 0.05 \, \mathcal{L}_{\text{slot\_gate}}(d) \Big) + 0.01 \, \mathcal{L}_{\text{noise\_prior}} + \lambda_{\text{tok}}(s) \, \mathcal{L}_{\text{tok}}$$
     *(其中 $\mathcal{L}_{\text{inter\_sym}}$ 约束中间层逆向展开节点与正向压缩节点一致，保证 Step 2 按需只展开部分层级时中间节点同样精确可路由！)*
3. **验证选优门禁（每 `2,000` 步在 `MSC valid` 固定 `D = 2, 3, 4` 树上评测）**：
   - 同时统计 `MSC valid` 的活跃槽中心化余弦与抽样 `64` 个叶子的快速 `SONAR` 盲解码 `ROUGE-L` + 数字/专名召回率，按 `0.5 * mean_cos(D3, D4) + 0.5 * mean_rougeL(D3, D4)` 保存全周期最优 EMA 为 `checkpoints/best_split_flow.pt`。

---

## 5. 双阶段完整验证矩阵（一次跑通 Step 1 深度细节对决 + Step 2 树检索问答闭环！）

### 5.1 实验一（对标 Step 1.2b `20261226_221603`）：`D = 8 → 1` 理论上限与 `D = 3 ~ 4` 专名数字突破检验
在**完全相同的 `LoCoMo-10`（`4,294` 块）与 `MSC Valid`（`4,228` 块）固定测试窗口**上：
1. 先在 `MSC valid` 的 `D = 3, 4`（12 棵树）上标定最优逆向补噪温度 $\tau^* \in \{0.0, 0.10, 0.25\}$ 与根重压缩引导强度 $\eta^* \in \{0.0, 0.15, 0.30\}$；
2. 完整跑出 `D = 8 → 1`（重点对比 `D = 2, 3, 4, 5`）的横向对比大表：
   - `Linear Haar-PCA`（零参数线性标尺）
   - `v1.2b Haar-Tree Base` & `v1.2b Two-Stage (HaarTree + 12L Flow + DPS)`（直接导入 `20261226_221603` 同窗结果正面硬比！）
   - **`v2.0 Split-Flow Diffusion (Single Model, τ=τ*, η=0)`**（单扩散模型纯逆过程 `t: 1 → 0` 还原）
   - **`v2.0 Split-Flow Diffusion + Root-DPS (Single Model, τ=τ*, η=η*)`**（单扩散模型逆过程 + 同模型根重压一致性校准）
3. **关键细粒度指标与消融**：
   - 除 `Pool Top-1`、`Active Centered Cos`、`SONAR ROUGE-L` 外，重点单独列出 **`D = 2, 3, 4` 的数字召回率、专有名词召回率及 `LoCoMo` 20 个真实说话人前缀精确保留率（`Speaker Name Exact Match %`）**！
   - 测量逆向 ODE 步数曲线 `K = 1, 2, 4, 8, 12`（展示连续流扩散多步逆演化轨迹的真实增益）；
   - 在**与 `20261226_221603` 完全相同的 12 组段落**上输出 `reconstructed_samples.md`（直接并排展示 `原文 | Linear PCA | v1.2b 两阶段 | v2.0 单扩散模型`，直观检验 `Jolene`、`2010 in Paris`、`Japan → Boston`、`last photo`、`Pepper/Precious/Panda`、`1993` 在 `D = 3, 4` 上的改善情况！）。

### 5.2 实验二（对标 Step 2 `20261227_190712`）：单扩散模型按需树检索与 `Llama-3.1-8B-Instruct` 端到端问答评测
直接基于 `best_split_flow.pt` 压出的全对话压缩森林（$D_c \in \{2, 3, 4\}$，即 `4× / 8× / 16×` 压缩）：
1. **训零存储跨空间多切面路由头 $\mathcal{R}_\vartheta(G, \ell)$（修复前版早停门禁 Bug！）**：
   - 复用 `20261227_190712` 已缓存的 `bge_train.npy / bge_valid.npy / bge_locomo_queries.npy`（零重复提取开销！）；
   - 在 `MSC train` 上对 `best_split_flow.pt` 的正向节点与 `-v_θ` 逆展开节点训练 `12,000` 步，**验证选模门禁改为按 `MSC valid` 全部 `624` 个根的全池硬检索 `pooled Recall@5` 选最优步**（彻底修掉前版因段内 5 根饱和停在 `2,000` 步漏掉 `+6.5%` 召回的问题！）。
2. **纯单扩散模型按需分支逆还原 + 问答评测（`LoCoMo Test conv 5..9` & `LoCoMo All conv 0..9`）**：
   - 给定 Query，自顶向下 Beam Search（`B = 8`）**仅对命中的树枝调用 `-v_θ`（`restore_pair`）逆向展开**至 Top-$K$ 叶子（同时评测 `K = 5` 与 `K = 8`），可选叠加沿展开脊柱调用 `+v_θ` 的 `Steiner-Root DPS`；
   - 送入与 `20261227_190712` **100% 相同配置与提示词**的冻结 `/mnt/disk1/hf_models/Llama-3.1-8B-Instruct` 阅读器，正面对比 **`v1.2b (Step 2 旧版)` vs `Linear Haar-PCA` vs `v2.0 Single-Model Split-Flow`** 在 `D = 2 (4×), D = 3 (8×), D = 4 (16×)` 上的：
     - `Sent Recall@5 / Recall@8`（含 `Multi-hop` 专项召回，对比 `Semantic-Causal` vs `Chronological` vs `Random`）；
     - 盲解码文本中的 **`Answer Token Recall`**、**`Speaker Prefix Accuracy`**、**事实题误拒答率（`Factual Abstention Rate`）** 以及最终 **`QA Token F1 / EM`**！

---

## 6. 必交文件与高清图表清单（输出至 `runs/split_flow_v2/<NEW_RUN_ID>/`）

1. `report.md`：完整汇报单模型正逆扩散架构单测结果、训练收敛曲线、`D = 8 → 1` 深度上限与专名/说话人/数字保真对比大表（`v2.0` vs `v1.2b` vs `Linear PCA`）、逆向 ODE 步数 `K` 消融表，以及 `LoCoMo-10` 压缩树检索与 `Llama-3.1-8B` 端到端 QA 提升对比表（含拒答率变化诊断）。
2. `reconstructed_samples.md`（同窗 12 段跨深度逐句盲解码对比）与 `retrieved_qa_samples.md`（端到端检索还原问答案例对比）。
3. `depth_curve.csv`、`qa_results.csv`、`metrics.json`、`checkpoints/best_split_flow.pt`、`checkpoints/best_router_v2.pt`。
4. 300 DPI 论文级高清图表（`figures/`）：
   - `fig1_v2_vs_v1_depth_and_entities.png`：`D = 1..8` 上 `v2.0 单扩散模型` vs `v1.2b 两阶段` vs `Linear PCA` 的 `ROUGE-L`、专名/说话人保真率与数字召回率曲线；
   - `fig2_ode_steps_and_split_flow.png`：单扩散模型逆过程步数 `K = 1, 2, 4, 8, 12` 演化增益与正逆分流噪声统计图；
   - `fig3_retrieval_and_qa_gain.png`：`4× / 8× / 16×` 压缩下 `v2.0` vs `v1.2b` vs `Linear PCA` 的检索召回率、事实题作答率与端到端 `QA F1` 跃升对比图。
