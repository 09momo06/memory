# AGENT 执行书（Step 1.1 修正版）：同主题多句切块修复 + 冷桥接扩散（Cold-Bridge DiffAE）深度上限测试

> **更新时间**：2026-12-24  
> **目标服务器与账户**：`5h800_wentr`（工作根目录：`/home/wentr/wtr/dmem`）  
> **前序诊断基准（只读保留）**：`runs/tree_diff/20261223_201857/` 与 `improvements/tree_diff_v1/`  
> **本版新增代码与输出目录**：代码写入 `improvements/tree_diff_v1_1/`（可直接复用 `tree_diff_v1` 模块与 `.cache/models/sonar_hf/` 已下载模型，无需重新下载），实验产物写入全新 `runs/tree_diff/<NEW_RUN_ID>/`。

---

## 0. 为什么要跑 Step 1.1？（前序运行 `20261223_201857` 暴露的 3 个精确数学缺陷）

前序运行 `20261223_201857` 走通了完整零泄露评测链路（`SONAR` 零压缩解码天花板 `ROUGE-L = 0.90~0.92`），但代码审计定位到 **3 个实现级数学缺陷**，导致 `[4, 1024]` 容量浪费了 75%，且扩散模型全面输给了确定性 AE：

1. **缺陷 1（DP 切块单句自相似满分漏洞）**：
   - 旧目标 $S(i,j) = \|\sum_{t=i}^j u_t\|_2 - \lambda$ 中，单句块自动获得自相似满分 `1.0`，当 $\lambda \approx 0.06$ 时需两句余弦 `> 0.88` 才合并，导致 **`99.98%` 的 DP 块只有 1 句话 + 3 个空槽（四槽利用率仅 `25.01%`）**！
   - 后果：`D = 1, 2` 实际只是把 2 句、4 句话塞进根节点的 4 个槽位（尚未发生跨槽压缩），一到 `D = 3`（8 句话首次超出 4 槽）就断崖暴跌；且因为每块空着 3 个槽，语义树、时间树、随机树三条线完全重合。
   - 同时旧寒暄过滤排除了超过 5 词或带称呼人名的问候（如 `"Caroline: Hey Mel! Good to see you!"`），剥离率仅 `0.12%`。
2. **缺陷 2（扩散采样每层硬加 $\sigma=1.0$ 白噪声 + `v-pred` 叠加余弦损失导致速度场有偏）**：
   - 旧 `Splitter.split` 在每一层分裂时都人为注入 `sigma = 1.0` 的满方差高斯白噪声，把精确记忆逆重构搅成了随机游走；
   - 旧损失 `mse(v, target) + 0.5 * (1 - cos(x_t - t*v, x_0))` 使学到的速度场 $v_\theta$ 偏离真实概率流 ODE，导致欧拉步数从 `K = 5` 增加到 `K = 50` 时 `MSE` 反而从 `1.05` 恶化到 `1.35`，且 `12L 扩散` 在 `D = 1, 2` 远不如 `12L 确定性 AE`（`ROUGE-L 0.46 vs 0.85`）。
3. **缺陷 3（拓扑对照覆盖不全 & Phase B 未采样 `d = 1`）**：
   - 旧 `evaluate.py` 只在受损的 `diff_12L` 上测了 `语义树 vs 时间树 vs 随机树`，未在 `det_12L` 上跑三种树拓扑对照；旧 `phase_b` 只采样 `d in [2..5]` 未兼顾 `d = 1`。

**Step 1.1 目标**：在不违背任何零泄露红线的前提下，精准修复以上 3 处缺陷，完整跑通 **`D = 8 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1`** 全深度曲线，测出真正满载同主题 `[4, 1024]` 段落树上的深度极限拐点 $D_{\max}$ 与自训扩散模型的真实精炼优势。

---

## 1. 硬性红线（与 Step 1 完全一致）

1. **严禁任何空闲占卡程序**（仅在实际训练和评测时动态选择当前空闲显存最大的单张 H800，跑完立即释放；严禁触碰其他用户进程）。
2. **只读保护**：严禁修改或删除 `data/`、`archive_20261215/`、`improvements/dlm_tree_v1/`、`runs/dlm_tree/`、`improvements/tree_diff_v1/` 以及 `runs/tree_diff/20261223_201857/`。
3. **零数据泄露**：逆向还原输入**仅限唯一根向量 $G_{\text{root}} \in \mathbb{R}^{4 \times 1024}$ 和深度 `D`**，严禁传入任何真值子节点、配对表或槽位掩码。

---

## 2. 修复一：按滞后阶校准的成对亲和度同主题 DP 切块（`topic_chunker.py`）

### 2.1 纯寒暄过滤升级（识别带称呼人名的多子句寒暄，严保全部事实句）
对每句 `"Speaker: Body"` 提取 `Body`：
1. **绝不剔除安全锁**：若 `Body` 含有任何阿拉伯数字、英文数词或事实时间锚点词（`yesterday|last week|last month|last year|this month|this week|ago|years|months|days|monday|...|sunday`），直接保留（返回 `False`）。
2. **称呼剥离后纯社交问候判定**：
   - 将句中紧跟在寒暄引导词（`hi|hey|hello|dear|thanks|thank you|bye|goodbye|good morning|good afternoon|good evening|cool|awesome|yeah`）后面的**对话角色称呼名**（可由该段对话出现过的 `Speaker` 集合自动提取，如 `Mel`、`Caroline`、`Jon`、`Maria`）临时视作普通称呼占位符 `<NAME>`；
   - 若词数 `<= 12` 且将句按 `. ! ? , -` 拆成子句后，**每一个非空子句**去标点小写后都落在纯寒暄子句集合内（例如 `hey <name>`、`hi <name>`、`good to see you`、`good to see you too`、`great to meet you`、`nice to meet you`、`long time no see`、`how are you`、`how are you doing`、`how have you been`、`whats up`、`anything new`、`anything new happening`、`anything fun going on`、`doing great`、`good thanks`、`that is nice`、`sounds good`、`yeah i agree`、`thank you` 等），则判定为纯寒暄剥离！
   - 注意：像 `"Andrew: Hey Audrey! So, I started a new job as a Financial Analyst last week..."` 第二子句不在寒暄集合内，会被 **100% 保留**；而 `"Caroline: Hey Mel! Good to see you!"` 两个子句都是纯寒暄，会被干净剥离！

### 2.2 消除说话人交替振荡的上下文话题向量 + 分阶分位数成对亲和度 DP
保留句向量在 `[4, 1024]` 叶子张量中**完全不修改**（仍用原始标准化句向量 $z_t = (e_t - \mu_{\text{global}})/\sigma_{\text{global}}$）；仅在计算切块话题相关性时：
1. **对称三句语境平滑（消除 `A -> B -> A -> B` 说话人前缀交替负相关，绑定一问一答）**：
   设某段对话过滤纯寒暄后有 $M$ 句，去全局均值的单位句向量为 $u_0, \dots, u_{M-1}$。定义每句的局部语境话题向量（首尾边界取 $u_{-1}=u_0, u_M=u_{M-1}$）：
   $$\tilde{c}_t = \text{unit}\big(0.25\, u_{t-1} + 0.50\, u_t + 0.25\, u_{t+1}\big)$$
   （在双人交替对话中，$\tilde{c}_t$ 与 $\tilde{c}_{t+1}$ 均恰好包含 50% 说话人 A + 50% 说话人 B，彻底消除说话人前缀奇偶跳变！）。
2. **分滞后阶自适应谷底线 $\tau_d$（零人工阈值，消除滑窗重叠偏置）**：
   - 先在整个划分（如 `train`）所有对话内统计滞后阶 $d \in \{1, 2, 3\}$ 的全局 **30% 分位数** $\tau_d^{\text{global}} = \text{Quantile}_{0.30}(\{\cos(\tilde{c}_t, \tilde{c}_{t+d})\})$（`valid` 与 `test` 只用各自对话自身或 `train` 的 $\tau_d^{\text{global}}$ 作短对话平滑，不跨集泄露）；
   - 对当前长度 $M$ 的对话，对每个滞后阶 $d \in \{1, 2, 3\}$，若 $M - d \ge 12$，取该对话自身的 **30% 分位数** $\tau_d = \text{Quantile}_{0.30}(\{\cos(\tilde{c}_t, \tilde{c}_{t+d})\}_{t=0}^{M-1-d})$；若短对话 $M - d < 12$，取 $0.5\,\text{Quantile}_{0.30}^{\text{conv}} + 0.5\,\tau_d^{\text{global}}$。
3. **受容量约束的成对相关聚类动态规划（单句 `0` 分，同话题合住加分，跨话题混住扣分）**：
   对任意连续候选块 $B = [i..j]$（长度 $L = j - i + 1 \in \{1, 2, 3, 4\}$）：
   - 若 $L = 1$（单句块）：**$S(i, i) = 0.0$**（彻底取消单句自相似满分奖励！）；
   - 若 $L \in \{2, 3, 4\}$：
     $$S(i, j) = \sum_{i \le a < b \le j} \Big( \cos(\tilde{c}_a, \tilde{c}_b) - \tau_{b-a} \Big)$$
   - 用精确 $O(4M)$ 动态规划最大化整段对话总得分：
     $$\text{DP}[j] = \max_{1 \le L \le \min(4, j)} \Big( \text{DP}[j - L] + S(j - L, j - 1) \Big)$$
   - *自适应微调保护*：若首轮用 `q = 0.30` 跑出的 `train` 平均每块句数不在 `[2.5, 3.6]` 区间内，仅允许在 `q in {0.20, 0.25, 0.30, 0.35}` 中自动选定使 `train` 平均每块句数最接近 `3.1` 句的单一分位数 `q`（固定应用于 `train/valid/test`）。

### 2.3 启动 GPU 训练前必过的 10 秒 CPU 切块门禁（Pre-Flight Chunking Gate）
写完 `topic_chunker.py` 后必须立即通过 `assert` 门禁（未通过严禁启动训练！）：
1. `train / valid / test` 的纯寒暄剥离率均落在 **`1.2% ~ 9.0%`**；
2. `train / valid / test` 的 DP 平均每块有效句数均落在 **`[2.5, 3.7]`**（即 `[4, 1024]` 四槽利用率在 **`62.5% ~ 92.5%`**），且单句块（`1` 句块）占比 **`< 25%`**；
3. 在**未平滑的原始中心化句向量 $u_t$** 上测量，DP 切块的块内相邻余弦 `within_raw_cos` 严格高于跨块边界相邻余弦 `across_raw_cos`（且优于机械 `Fixed-4` 的块内/跨块对比度）！

---

## 3. 修复二：冷桥接扩散还原器（`Tree Cold-Bridge DiffAE`：`x_0`-Prediction + 零端点白噪 + 后验一致性引导）

### 3.1 直接预测干净子节点 $\hat{X}_0$ 的残差网络参数化（统一 `Diff` 与 `Det` 骨架）
在 `model_tree_diff.py` 中，正向压缩器 `Compressor` 保持 4 层双向瓶颈 Transformer + 残差中心结构；逆向分裂器 `Splitter`（`12L` 或 `6L` AdaLN-Zero DiT，`d_model=1536, nhead=12, ffn=4096`）改为**直接预测干净左右子节点 $\hat{X}_0 \in \mathbb{R}^{8 \times 1024}$ 的残差形式**：
$$\hat{X}_{0,\theta}(X_t, t, G_P, \ell) = [G_P; G_P] + f_\theta(X_t, t, G_P, \ell)$$
- 当 `diff=False`（`det_12L` 确定性基线）时：固定输入 $X_1 = [G_P; G_P]$，无时间步调制，一步输出 $\hat{X}_0$；
- 当 `diff=True`（`diff_12L` / `diff_6L` 冷桥接扩散）时：输入当前桥接态 $X_t \in \mathbb{R}^{8 \times 1024}$、连续退化度 $t \in [0, 1]$、干净父条件 $G_P \in \mathbb{R}^{4 \times 1024}$ 及层级 $\ell \in \{0..7\}$，输出当前步对干净子节点的估计 $\hat{X}_{0,\theta}(X_t, t, G_P, \ell)$。

### 3.2 端点钉死桥接轨迹（Pinned Bridge）与自条件两步展开训练
令真实子节点为 $X_0 = [E_L; E_R] \in \mathbb{R}^{8 \times 1024}$，父节点展开先验为 $P = [\tilde{G}_P; \tilde{G}_P] \in \mathbb{R}^{8 \times 1024}$：
1. **端点零白噪钉死桥（Pinned Brownian Bridge）**：
   - 时间步采样：以 **`25%` 概率取精确起点 $t = 1.0$**（锁死 `K = 1` 首步精度不低于 `Det-AE`！），以 **`75%` 概率采样 $t \sim \mathcal{U}(0, 1)$**；
   - 桥接加噪轨迹：
     $$X_t = (1 - t) X_0 + t P + \sigma_{\text{bridge}} \sqrt{t(1 - t)} \, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I), \quad \sigma_{\text{bridge}} = 0.15$$
     注意：因子 $\sqrt{t(1-t)}$ 在 **$t = 1$ 和 $t = 0$ 两端严格为 `0`**！即推理起点 $t = 1$ 时 $X_1 = P = [G_P; G_P]$ 完全确定，中间时刻 $t \in (0, 1)$ 的小扰动（`0.15`）赋予网络将偏离流形的中间态拉回 `SONAR` 语义流形的去噪恢复力！
2. **自条件两步展开冷精炼训练（Self-Conditioned 2-Step Unrolled Refinement，占扩散训练步的 `30%`）**：
   -为了让模型在 `K = 5, 10, 20` 步推理时真正学会**在自己上一步预测的基础上纠错精修**（而不是只见过真值线性插值）：
   - 在 `30%` 的扩散迭代步中：
     1. 先算首步预测 $\hat{X}_0^{(1)} = \mathcal{D}_\theta(P, t=1.0, \tilde{G}_P, \ell)$；
     2. 采样中间退化时刻 $t_2 \sim \mathcal{U}(0.10, 0.75)$，用首步预测构造真实推理中间态 $X_{t_2} = (1 - t_2) \hat{X}_0^{(1)}.\text{detach}() + t_2 P$；
     3. 再算二步精炼预测 $\hat{X}_0^{(2)} = \mathcal{D}_\theta(X_{t_2}, t_2, \tilde{G}_P, \ell)$；
     4. 同时对 $\hat{X}_0^{(1)}$ 与 $\hat{X}_0^{(2)}$ 施加完整重构损失（各占 `0.5` 权重）！
3. **无偏一致的 `x_0` + 重压缩循环一致性损失（Cycle-Consistent Embedding Diffusion Loss）**：
   对任意预测 $\hat{X}_0$，所有损失项拥有**完全相同的唯一全局最优解 $\hat{X}_0^* = X_0$**（彻底根除旧版 `v-pred` 的速度场方向偏移！）：
   $$\mathcal{L}(\hat{X}_0, X_0, G_P) = \|\hat{X}_0 - X_0\|_2^2 + 0.5\,\mathcal{L}_{\text{geom}}(\hat{X}_0, X_0) + 0.2\,\big\|\mathcal{C}_\phi(\hat{X}_0, \ell) - G_P\big\|_2^2 + 0.1\,\mathcal{L}_{\text{iso}}(G_P)$$
   其中 $\big\|\mathcal{C}_\phi(\hat{X}_0, \ell) - G_P\big\|_2^2$ 为**重压缩循环一致性损失（Cycle Consistency）**：要求还原出的左右孩子重新压回去必须严格等于父节点 $G_P$！

### 3.3 冷扩散确定性迭代采样（Cold Sampling）与后验重压缩引导（`+DPS`）
逆向分裂父节点 $G_P$ 时（**全程不注入破坏性的 $\sigma = 1.0$ 随机高斯白噪！**）：
1. **标准无引导冷桥接采样（`Cold-Bridge DiffAE`, $K$ 步，默认 `K = 20`）**：
   - 初始化 $X_{t_K} = [G_P; G_P]$（$t_K = 1.0$），时间网格 $t_k = k / K$（$k = K, K-1, \dots, 1$）；
   - 在第 $k$ 步：
     1. 预测干净子节点：$\hat{X}_0^{(k)} = \mathcal{D}_\theta(X_{t_k}, t_k, G_P, \ell)$；
     2. **Bansal Cold Diffusion 一致性递推更新（NeurIPS 2023 Algorithm 2）**：
        $$X_{t_{k-1}} = X_{t_k} + (t_{k-1} - t_k)\big([G_P; G_P] - \hat{X}_0^{(k)}\big)$$
        （注：当 $K = 1$ 时，$X_0 = \hat{X}_0^{(1)}$，数学上严格包含单步回归为 $K=1$ 特例；当 $K = 5, 10, 20$ 时，逐步消去一阶重构残差！在进入正式全量评测前，可在 `MSC valid` 小子集上验证 Bansal 更新与标准替换更新 $X_{t_{k-1}} = (1-t_{k-1})\hat{X}_0^{(k)} + t_{k-1}[G_P; G_P]$ 哪个在 `K=20` 的 `valid D3 cos` 更高，固定选优者并写入报告，严禁碰 `test`！）。
2. **扩散独有的重压缩后验一致性引导（`Cold-Bridge DiffAE + DPS`，Chung et al. ICLR 2023）**：
   - 为什么多步扩散能做到单步确定性 AE 做不到的事？因为在每一步去噪 $k = K \dots 1$ 得到流形先验预测 $\hat{X}_0^{(k)}$ 后，我们可以利用正向压缩器 $\mathcal{C}_\phi$ 检查测量似然 $\mathcal{E}(\hat{X}_0) = \|\mathcal{C}_\phi(\hat{X}_0, \ell) - G_P\|_2^2$，沿梯度做一步精确逆问题纠偏：
     $$\hat{X}_0^{(k)} \leftarrow \hat{X}_0^{(k)} - \eta \cdot \frac{g}{\|g\|_{\text{rms}} + 10^{-6}}, \quad g = \nabla_{\hat{X}_0} \big\|\mathcal{C}_\phi(\hat{X}_0^{(k)}, \ell) - G_P\big\|_2^2$$
   - 在 `MSC valid` 的 `D = 3` 小子集上从 $\eta \in \{0.02, 0.05, 0.10\}$ 中标定最优引导步长 $\eta^*$，在评测中同时汇报不加引导的 **`Cold-Diff 12L (K=20)`** 和加了后验引导的 **`Cold-Diff 12L + DPS (K=20)`**！

### 3.4 Phase B 训练均衡性修复（`train.py`）
- 在 `phase_b` 中，采样深度改为 **$d \in \{1, 2, 3, 4, 5\}$**（加入 $d = 1$，保证浅层高保真能力在 Phase B 中持续增强不退化），并确保 `d = 4, 5` 时每个 step 至少包含 `4 ~ 8` 棵子树（开启 `low_memory=True` 梯度检查点即可轻松放进单张 H800 80GB 显存）；
- 选模指标改为在 `MSC valid` 固定子集上综合衡量 **`0.5 * cos(D=2) + 0.5 * cos(D=4)`**（避免只盯已坍缩区的单一深度导致浅中层欠优）。

---

## 4. 修复三：全深度 `D = 8 -> 1` 完整评测矩阵与窗口鲁棒性（`evaluate.py`）

1. **LoCoMo `D = 8` 窗口自适应步长**：
   - 当每块平均装入 `~3.1` 句话后，LoCoMo 最短的一段对话（`832` 句）约产生 `~245` 个块（略小于 `256`），其余 9 段对话各有 `300 ~ 490` 个块。
   - 在 `windows()` 函数中：优先取每段对话内不重叠的 $2^D$ 窗口；若在 `D = 8`（或 `D = 7`）不重叠窗口总数 `< 12` 棵树，则在长度 `>= 256` 的长对话内以半窗步长 `stride = width // 2` 取滑动窗口凑齐 `12 ~ 20` 棵树（严禁跨不同对话人物拼接 LoCoMo，也不要因某一段不足 `256` 块而触发 `AssertionError`）。
2. **统一跑满 `D = 8 -> 7 -> 6 -> 5 -> 4 -> 3 -> 2 -> 1` 全曲线**：
   - 便于与前序运行 `20261223_201857` 做一一对应的全深度前后对比。
3. **补齐完整对照矩阵**：
   - **实验 A（树拓扑对比 @ `D = 8..1`）**：必须在 **`Cold-Diff 12L`** 和 **`Det-AE 12L`** 两个模型上**同时评测** `Semantic-Causal Tree` vs `Chronological Tree` vs `Random Tree`（检验满载多句同主题叶子下，跨时间语义配对在真正发生容量竞争的 `D = 1, 2, 3, 4` 层带来的真实增益！）；
   - **实验 B（还原器对比 @ `D = 8..1`, `Semantic-Causal Tree`）**：`Cold-Diff 12L (K=20)` vs `Cold-Diff 12L + DPS (K=20)` vs `Cold-Diff 6L (K=20)` vs `Det-AE 12L`；
   - **实验 C（冷扩散步数单调增益检验 @ `D = 1, 2, 3, 4, 6`）**：`K = 1, 5, 10, 20, 50` 步（重点检验修复后 `K = 1 -> 20` 是否消除了旧版越走越偏的问题并实现正向精炼！）；
   - **实验 D（切块对比 @ `D = 2, 3, 4`）**：`修正后同主题 DP 切块` vs `机械 Fixed-4 切块`（注意：在各自切块上评估块内语义纯净度及树还原精度）。

---

## 5. 交付产物检查清单（输出至 `runs/tree_diff/<NEW_RUN_ID>/`）

1. `chunk_stats.json`：验证四槽利用率提升至 `62.5% ~ 92.5%`、单句块 `< 25%`、寒暄剥离率 `1.2% ~ 9.0%`；
2. `report.md`：包含与旧版 `20261223_201857` 的修复前后关键指标对照、完整 `D = 8 -> 1` 主表、实验 A/B/C/D 四组消融表，以及对**真实多句段落叶子下的可恢复深度上限 $D_{\max}$（按节点数及按实际覆盖原始句子数双重口径汇报！）**的清晰定论；
3. `reconstructed_samples.md`：展示多句同主题段落（`2 ~ 4` 句完整小段落！）在 `D = 8 -> 1` 各深度的原文 vs `SONAR` 盲解码逐句对比；
4. `metrics.json`、`depth_curve.csv`、`checkpoints/best_tree_diff_12L.pt` 及 300 DPI 论文级高清图表 `figures/fig1_depth_limit_curve.png`、`fig2_diffusion_steps_and_scale.png`、`fig3_topic_chunking_coherence.png`。
