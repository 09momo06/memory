# AGENT 执行书（Step 1.2b 收官修复版）：修正 Stage 2 残差噪声单维尺度（`÷32`）与 `x_1` 参数化流匹配精修

> **更新时间**：2026-12-26  
> **目标服务器与账户**：`5h800_wentr`（工作根目录：`/home/wentr/wtr/dmem`）  
> **直接只读复用资产（零重跑 Stage 1 与 Det12！）**：`runs/tree_diff/20261224_230542/` 中的正交基 `pca.pt`、`kl.pt`、静态树 `trees/`、线性标尺 `linear.json`、已收敛的 Stage 1 最优潜树 `checkpoints/best_haar_tree.pt` 以及完全不受 `sigma` 影响的确定性对照模型 `checkpoints/det12.pt` 均已验证无误，**直接只读复用，严禁重跑 Stage 1 或 `det12`**！  
> **本版代码与输出路径**：代码写入 `improvements/tree_diff_v1_2b/`（在 `tree_diff_v1_2` 基础上仅修正 Stage 2 流模型），运行产物输出至全新 `runs/tree_diff/<NEW_RUN_ID>/`。

---

## 0. 修复根因与收官目标

在 `20261224_230542` 中，Stage 1 潜树底座与 `det12` 已彻底打穿深层瓶颈（MSC `D=3` 达 `100% Top-1 / 0.851 Cos / 0.691 R-L`，`D=4` 达 `99.8% Top-1 / 0.794 Cos / 0.594 R-L`），但代码审计发现 `train_stage2.py` 存在 **1 处单位尺度 Bug** 拖累了 `flow12 / flow6`：

1. **残差噪声标准差多乘了 $\sqrt{1024} = 32$ 倍（`sum_channel` 误替 `mean_channel`）**：
   - `train_stage2.py` 第 39 行写了 `energy += residual.square().sum(); count += len(residual)`，按槽计数而未除以通道数 `1024`，算出了 `1024` 维向量的 **L2 总范数**（`12.00 ~ 32.44`），而非**单维标准差**（真实值为 `0.375 ~ 1.014`）；
   - 随后 `source = draft + sigma * torch.randn_like(draft)` 将 `sigma = 22.5` 直接乘在单维方差为 `1.0` 的 `randn_like` 上，注入了方差比整句话大 **506 倍** 的白噪声（L2 模长高达 `720` vs 真实信号模长 `32`），迫使流模型耗费 95% 容量从 32 倍球面外往回拉，导致 `D = 3 ~ 5` 上 `flow12` 落后于未受噪声污染的 `det12`。
2. **速度参数化与 `det12` 目标函数对齐升级（`SiT / EDM` 干净目标 $\hat{W}_1$ 参数化）**：
   - 在之前直接预测 `truth - source` 时，大部分 MSE 梯度消耗在拟合已知解析项 `draft - x` 上，且缺少 `det12` 拥有的 `+0.5 Cosine` 超球面方向保真项；
   - 改为**干净端点 $\hat{W}_1$ 残差参数化（`draft + val`）**：用与 `det12` 完全一致的 `MSE + 0.5 Cosine` 监督 $\hat{W}_{1,\theta}(X_s, s, \text{paths}, d)$，再由精确代数关系 $v_\theta(X_s, s) = \frac{\hat{W}_{1,\theta}(X_s, s) - X_s}{\max(1 - s, 0.05)}$ 驱动二阶 Heun ODE 积分！这样在 `K = 1, tau = 0` 时数学上严格保底对齐 `det12`，在 `K = 10 ~ 20` 步流形积分 + 步长归一化的 `Full-Tree DPS` 下进一步超越 `det12`！

---

## 1. 硬性纪律（同前）

1. **严禁任何空闲占卡程序**：动态选取当前空闲显存最大的单张 H800，跑完立即释放；严禁干扰他人进程。
2. **只读保护**：严禁修改 `runs/tree_diff/20261224_230542/`、`improvements/tree_diff_v1_2/` 及任何历史目录。

---

## 2. 三处精准代码修改规范（`improvements/tree_diff_v1_2b/`）

### 2.1 修正单维残差标准差 $\sigma_{\text{coord}}(d)$（`train_stage2.py`）
在 `prepare(base, data, dev)` 中，按**活跃槽总元素个数 `residual.numel()`（即 `len(residual) * 1024`）**计算单维均方根残差：
```python
residual = (x - y)[idx.to(dev) >= 0]          # [N_active, 1024]
energy += float(residual.double().square().sum())
elem_count += residual.numel()                # N_active * 1024 !
scales[str(d)] = (energy / elem_count) ** 0.5
```
- **必过门禁断言**：保存 `flow_residual_scales.json`（`definition = "sqrt(mean_active(mean_channel(residual**2)))"`）并断言：
  `assert 0.30 < scales['1'] < 0.45 and 0.55 < scales['3'] < 0.72 and 0.62 < scales['4'] < 0.80`（确认单维尺度精确回归 `~0.375 ~ 0.703`，即原值精确除以 `32`！）。

### 2.2 干净目标 $\hat{W}_1$ 参数化流匹配与二阶 Heun + 步长不变 `Full-Tree DPS`（`model_flow_diff.py`）
1. **统一残差输出（`Refiner.forward`）**：
   无论 `self.flow` 为 `True` 或 `False`，输出均为干净叶子预测：
   ```python
   return draft + val
   ```
   （保持与 `20261224_230542` 的 `det12.pt` 参数结构与前向公式 **100% 逐字节兼容**，可直接加载现成 `det12.pt` 并断言在 `MSC valid D=3` 上复现 `0.8509` 余弦！）。
2. **`x_1` 参数化无偏条件流训练损失（`Refiner.loss` for `self.flow=True`）**：
   - 采样流时间 $s$：以 `20%` 概率取精确起点 $s = 0.0$，以 `80%` 概率采样 $s \sim \mathcal{U}(0.0, 0.96)$；
   - 构造自适应单维高斯源：$X_{\text{src}} = \text{draft} + \sigma_{\text{coord}}(d) \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$；
   - 直线流插值：$X_s = (1 - s) X_{\text{src}} + s \, W_0$；
   - 预测干净端点 $\hat{W}_1 = \text{self}(X_s, s, \text{paths}, d)$，施加与 `det12` 完全对齐的球面+欧氏目标：
     $$\mathcal{L}_{\text{flow}}(\theta) = \|\hat{W}_1 - W_0\|_2^2 + 0.5 \cdot \big(1 - \cos(\hat{W}_1, W_0)\big)$$
3. **二阶 Heun ODE 积分器与步长归一化整树根引导（`BlindDecoder.expand`）**：
   - 初始化流起点：$X_0 = \text{draft} + \tau \cdot \sigma_{\text{coord}}(d) \cdot \epsilon$（固定种子 `42`）；
   - 当 `steps == 1` 时：直接一步预测 $\hat{W}_1 = \text{refiner}(X_0, s=0, \text{paths}, d)$（若 `eta > 0` 则做一步 `-eta * root_gradient` 精修后返回）；
   - 当 `steps > 1`（记 $K = \text{steps}, h = 1/K$）时，对 $i = 0 \dots K - 1$（$s_i = i/K, s_{i+1} = (i+1)/K$）：
     - 定义导出速度函数：`vel(x_cur, s_val) = (refiner(x_cur, s_val, paths, d) - x_cur) / max(1.0 - s_val, 0.05)`；
     - 若是最后一步 $i == K - 1$：直接取干净端点预测 `x = refiner(x, s_i, paths, d)`（消除 $s \to 1$ 除法数值放大）；
     - 若 $i < K - 1$：标准二阶 Heun 更新 `w1 = refiner(x, s_i, paths, d)`, `v1 = (w1 - x) / (1.0 - s_i)`, `x_mid = x + h * v1`, `w2 = refiner(x_mid, s_{i+1}, paths, d)`, `v2 = (w2 - x_mid) / max(1.0 - s_{i+1}, 0.05)`, `x = x + 0.5 * h * (v1 + v2)`；
     - **步长不变的 `Full-Tree DPS` 整树根一致性引导**：当 `self.eta > 0` 时，取当前干净叶子估计 `clean = x if i == K - 1 else w2`，执行步长归一化的整树根梯度校正：
       ```python
       x = x - (self.eta / self.steps) * root_gradient(self.base, clean, r, d)
       ```
       （使总引导预算 `self.eta` 不随步数 $K$ 改变而爆炸，在真实单维残差尺度下平稳收敛到满足 $\mathcal{C}_{\text{tree}}^*(\hat{W}) = W_{\text{root}}$ 的流形最优解！）。

### 2.3 验证集超参网格标定（`evaluate.py`）
- 仅重新训练 `flow12`（20,000 步）与 `flow6`（20,000 步），直接软链接或复制验证 `20261224_230542` 的 `best_haar_tree.pt`、`det12.pt`、`pca.pt`、`kl.pt`、`trees/`、`linear.json`；
- 在 `MSC valid` 的 `D = 3, 4` 固定 12 棵树上（**严禁碰 `LoCoMo test`**）对真实尺度下的流温度 $\tau \in \{0.0, 0.15, 0.35, 0.60\}$ 与总整树引导强度 $\eta \in \{0.0, 0.05, 0.15, 0.30, 0.50\}$ 做网格标定（选出 `0.5 * (pool_top1 + centered_slot_cos)/2 + 0.5 * sonar_rougeL` 最优的 $(\tau^*, \eta^*)$，兼顾余弦、检索与文本解码）；
- 跑满与 `20261224_230542` 完全一致的 `D = 8 -> 1` 五级阶梯主表（重点对比修复 `÷32` 尺度前后的 `flow12` / `flow12 + DPS` vs `det12`）及实验 A/B/C，输出全新 `report.md`、`reconstructed_samples.md`、`metrics.json`、`depth_curve.csv` 和三张高清图表！
