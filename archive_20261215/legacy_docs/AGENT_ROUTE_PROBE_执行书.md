# AGENT_ROUTE_PROBE 执行书：前缀坐标能不能当索引

执行目录 `/home/lj/wtr/dmem`。本轮**零训练更新**，只读既有资产，回答一个问题：

> 32 KiB 根里存下来的前缀坐标，能不能直接当作检索键，让 query 顺着根定位到正确的叶？

这是"压缩即索引"路线的前置判决实验。它出结果之前，不训练任何树模型——因为若前缀不可路由，树和 sidecar 都失去挂载点。

---

## 0. 本轮要回答的 6 个问题（先冻结，不许事后改）

| 编号 | 问题 | 为什么必须现在答 |
|---|---|---|
| **R1** | 用存的坐标直接比，root 内 4 选 1 命中率是多少？ | 这是整个索引路线的上限 |
| **R2** | 不对称配额（128/128/256/512）会不会让路由系统性偏向 m4？ | 若偏向显著，链式结构在检索上直接出局 |
| **R3** | max-over-rows 与 mean-over-rows 差多少？ | 决定打分规则，影响后面所有实验 |
| **R4** | 用 A2 还原后的 1024 维当键，比直接用前缀好多少？ | 决定"下钻时要不要还原"，省 2 次前向 |
| **R5** | 纯文本 BM25 基线 vs 向量路由，谁赢？ | 若文本赢，整个向量索引的叙事要重写 |
| **R6** | 全局 176 选 1（44 根 × 4 叶）还能不能定位？ | 决定索引能否扩展，也是唯一能暴露叶间混淆的设置 |

**本轮不回答**：QA 正确率、树值不值得训练、sidecar 收益。那些留给后续阶段，不要在本轮报告里顺带宣称。

---

## 硬性规则

1. 沿用 `AGENT.md` 的共享服务器规则：只用 conda 环境 `dmem`（`.conda/envs/dmem/bin/python`），需要 GPU 时先 `nvidia-smi` 确认空闲并 `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<已确认卡号>`，**不写死卡号、不碰别人的进程**。
2. **只读保护**：`runs/a2_instance_diversity/20261201_114252`、`runs/dmem_v3/20261127_151738_v3`、`runs/a2_*`、`runs/dmem_followup/20261206_232518` 一律只读。开跑前后各校验一次输入 SHA，不一致立即停止。
3. **不训练**：本轮 `training_optimizer_updates` 必须为 0。允许的唯一前向是：一次 A2 还原（K4）、一次 SONAR 编码（Q_para）。
4. **不改方法**：不动 `sidecar.py`、`layout_codec.py`、`slots.py`、任何 `frozen/` 内容。新代码只写在 `improvements/route_probe_20261208/`。
5. **不准编造数值**：报告里每个数字都必须能追到 `aggregate.csv` / `per_query.csv`。没跑的写"未运行"并说明原因。
6. 不读 LoCoMo test。本轮不需要它。
7. 新 RUN 建在 `runs/route_probe/<YYYYMMDD_HHMMSS>/`，每阶段写 `status.json`（PASS/FAIL/SKIP + 产物 SHA），**以清单为准，不以源文件存在认定完成**。
8. 遇到停止条件就停，附证据，不要自行换方案。

---

## 1. 已核实的资产入口

以下路径已在本轮开头核实，可直接使用；**内部文件名以各阶段 `manifest.jsonl` 为准**，不要凭记忆猜。

| 资产 | 路径 | 说明 |
|---|---|---|
| 源 RUN | `runs/dmem_followup/20261206_232518` | 44 根评测、输入缓存、共享模型哈希 |
| 根清单 | `<源 RUN>/prepare/stage1_roots.jsonl` 最近一份 | 字段 `root_id / source / condition / rows` |
| 逐根结果 | `<源 RUN>/evaluate/<ts>/case_manifest.jsonl` | 含 `method / root_id / path / sha256` |
| 清单 | `<源 RUN>/inventory/<ts>/inventory.json` | 键 `new_fit`、`checkpoints`（含 `new4096_500`） |
| 输入缓存 | `<源 RUN>/cache` 及各 stage 的 `*_cache` | 每根含 `root.fp16`（32768 B）、原文、SONAR 原向量、PCA 目标 |
| 布局 | `improvements/dmem_followup_20261206/layout_codec.py` | 4 叶 × 16 句，宽度 `(128,128,256,512)`，8 字节对齐 |
| A2 权重 | `inventory.checkpoints.new4096_500` | 单步、64 槽、500 更新，仅 K4 使用 |

**规模**：44 根 = 32 controlled（四格各 8）+ 8 natural_new + 4 natural_regression；每根 64 句 = 4 叶 × 16。

---

# 阶段 0：冻结与核验（CPU，约 20 分钟）

## 步骤 0.1 建 RUN 与只读校验

```bash
cd /home/lj/wtr/dmem
export XDG_CACHE_HOME=/home/lj/wtr/dmem/.cache
.conda/envs/dmem/bin/python -m improvements.route_probe_20261208.run --stage audit
```

**验收**：
- 生成 `manifest.jsonl`，含源 RUN 全部受保护文件的 SHA256 快照。
- `audit.json` 里 `protected_unchanged: true`、`training_optimizer_updates: 0`、`read_locemo_test: false`。
- 打印 44 根、每根 64 句、每根 `root.fp16` 长度恰为 32768。

**停止条件**：任一哈希不符；根数不是 44；某根字节数 ≠ 32768。

## 步骤 0.2 复算布局

用 `layout_codec.load/dump` 重建 `(128,128,256,512)`，与 `root.fp16` 反序列化结果逐项比对。

**验收**：`layout_roundtrip_max_error == 0.0`（对存储值而言），`layout_table_bytes ≈ 2064`（共享配置，不计入每根）。

**注意写清楚**：这里验证的是"存储的 fp16 值与布局反序列化一致"，**不是**"没有量化误差"。fp16 相对误差另列一行，别混淆。

---

# 阶段 1：冻结 query 集（CPU，约 40 分钟）

## 步骤 1.1 构造 query

每一条句子都是一条 query：44 × 64 = **2816 条**，标签 `leaf = slot // 16`。

三档 query（分开打分，不许混）：

| 档 | 内容 | 来源 | 需要 GPU |
|---|---|---|---|
| `Q_exact` | 原句 SONAR 向量（1024 维） | 输入缓存 | 否 |
| `Q_para` | 同事实换模板的改写句向量 | 复用 `section4_data` 的 EXPRESSION 模板集 | 是（≤2048 句，≤15 min） |
| `Q_text` | 原句文本 | 输入缓存 | 否（仅 BM25 用） |

`Q_para` 只对 controlled 的 32 根做（自然对话无模板）。若 EXPRESSION 模板集不可直接复用，**跳过 `Q_para` 并如实标注"未运行"**，不要自己编改写。

## 步骤 1.2 唯一性审计（这一步不能省）

对每条 query 计算：

- `s_same` = 与同叶 16 句中其余句子的最大余弦
- `s_other` = 与其它三叶共 48 句的最大余弦
- `margin = s_same - s_other`

规则：
- `margin < 0.05` → 标 `AMBIGUOUS`
- 别的叶子有句子与它同时满足 `margin < 0.05` → 标 `AMBIGUOUS`
- `AMBIGUOUS` **不进主表**，但比例必须报告

**理由**：controlled 四格的叶是按关系类别严格配平的（13/1/16/13/8/13），同一个事实可能在四个叶都出现。这类 query 路由不可能对，混进主表会把结果压成 25% 并让所有方法看起来一样差。

**验收**：
- `queries.jsonl` 落盘并冻结 SHA（字段：`root_id, slot, leaf, text, split, condition, s_same, s_other, margin, status`）
- 报告四格 + 自然集各自的可用 query 数与被排除比例

**停止条件**：排除后可用 query 少于 30%。此时改设计（改用跨根干扰或放宽 margin 到 0.03），并写进 RUNLOG，不要硬跑。

---

# 阶段 2：构造检索键（CPU，约 20 分钟）

每个叶子一个键，7 种变体，**全部零训练**：

| 键 | 定义 | 用途 |
|---|---|---|
| `K1_prefix_own` | 存的 `(128,128,256,512)`，各叶取自己的宽度 | 部署现状 |
| `K2_prefix_u128` | 四叶统一截到前 128 维 | **消除配额偏置的主对照** |
| `K3_prefix_u64` | 统一截到 64 维 | 下限探测 |
| `K4_restored_1024` | 过 A2 还原后的 1024 维 | 检验"下钻要不要还原" |
| `K5_centroid_128` | 每叶 16 行平均后取前 128 维 | 检验"质心够不够" |
| `K6_bm25` | 叶内 16 句的 BM25（k1=1.2, b=0.75，纯 Python 实现） | 文本基线 |
| `K7_oracle` | 答案句自己的 1024 维 | 上限 |

**结构变体（同样零训练，纯 numpy 重打包）**：

- `S_chain` = `(128,128,256,512)`（现成的 `root.fp16`）
- `S_balanced` = `(256,256,256,256)`：从同一批 PCA 目标重新打包，验证 ≤32768 字节且被掩码位置与目标逐项相等

这条直接检验"平衡树在检索上是否优于链"——**不需要训练**，是上一轮论断的直接判决。

**验收**：
- `S_balanced` 每根恰好 32768 字节，掩码位置与目标前缀 `max_error == 0`
- `K6` 的语料不含答案文本以外的信息（不许把 query 文本塞进语料）
- `keys.json` 记录每种键的实际字节数与是否共享

---

# 阶段 3：主评测（CPU，约 30 分钟）

## 步骤 3.1 打分

- 主规则：`score = max over 16 rows cosine(query, key)`
- 同时保存 `top3_mean` 与 `mean` 的分数，供阶段 4 消融
- 余弦前不做额外归一化；`K6` 用 BM25 分，不参与余弦

## 步骤 3.2 两种任务

| 任务 | 候选集 | 指标 |
|---|---|---|
| **root 内** | 同一根的 4 叶 | recall@1（= accuracy）、@2、MRR |
| **全局** | 44 根 × 4 叶 = 176 | recall@1、@4、MRR |

全局路由的候选里**必须包含同根其它三叶**，否则测不出叶间混淆。

## 步骤 3.3 偏置诊断（对应 R2）

- 混淆矩阵（叶 × 叶），按真实叶归一化
- `selection_bias[leaf] = 被选次数 / 总次数 - 0.25`
- 分别报 `S_chain` 与 `S_balanced`

**验收**：
- `per_query.csv`（每行一条 query：root_id、slot、真实叶、各键的 argmax、分数、status）
- `aggregate.csv`（按 `source × condition × query档 × 键 × 结构` 分组）
- `confusion.json`

**停止条件**：无。本阶段是纯测量，任何结果都要落盘，包括全错。

---

# 阶段 4：消融（CPU，约 30 分钟）

四组，每组只改一个因素：

1. **池化**：`max` / `top3_mean` / `mean`，配 `K1` 与 `K2`
2. **维数**：`K2`(128) vs `K3`(64)，看 recall 掉多少
3. **配额**：`S_chain` vs `S_balanced`，看 R2 的偏置是否消失、recall 是否上升
4. **键类型**：`K2` vs `K5`(质心) vs `K6`(BM25) vs `K7`(oracle)

**验收**：`ablation.csv`，每行一个因素取值，含 `delta` 相对 `K2@max@S_chain`。

**判读预注册**（看过数字前就写死）：

- 若 `mean - max > 0.05` → 池化规则重要，后续一律用 max
- 若 `max - mean < 0.03` → 池化不重要，简化实现
- 若 `K5` 与 `K2` 差 < 0.03 → 质心键可替代完整前缀，索引层可以很便宜
- 若 `S_balanced` 比 `S_chain` recall 高 ≥0.05 且偏置更小 → **平衡结构在检索上确定更优**，后续树实验只做平衡

---

# 阶段 5：反事实——下钻要不要还原（CPU/GPU，约 1 小时）

只对 `Q_exact`、只对 32 个 controlled 根（可控、可复算）。

对比两种下钻方式：

| 方式 | 键 | 前向次数 |
|---|---|---|
| `D_store` | 直接用存的前缀 | 0 |
| `D_restore` | 先用 A2 还原 c2/c1，再用还原结果当键 | 1–2 |

**验收**：
- 两者 recall@1 之差、每根耗时 P50/P95、GPU 前向计数
- 若 `D_restore - D_store < 0.03` 且耗时显著更高 → 记为"路由不需要还原"，写进结论

**注意**：链结构有 2 层决策，平衡结构只有 1 层。两者分开报，不要合到一个平均数里。

---

# 阶段 6：报告与决策门（CPU，约 30 分钟）

## 步骤 6.1 报告

`report.md` 必须按 R1–R6 逐个回答，且每个数字后标注来源文件。固定结构：

1. 可用 query 数、被 ambiguous 排除的比例（四格 + 自然集分列）
2. R1 主表：`键 × 结构`，root 内 recall@1/@2
3. R2 偏置表：每叶 `selection_bias`，链 vs 平衡
4. R3 池化消融
5. R4 还原 vs 不还原（recall 差 + 耗时）
6. R5 BM25 vs 向量（这是最可能翻盘的一格）
7. R6 全局 176 选 1
8. 失败案例各 3 条：走错叶、找对叶但分数很接近、全局被别的根抢走

## 步骤 6.2 决策门（Go / No-Go）

| 观测 | 结论 | 下一步 |
|---|---|---|
| `K2@max` root 内 recall@1 ≥ 0.85，且 BM25 ≤ `K2`+0.05 | 前缀即索引成立 | 进入平衡树训练（本文件之外） |
| 0.60 ≤ recall@1 < 0.85 | 可用但偏弱 | 加质心键（约 2% 字节）复测后决定 |
| recall@1 < 0.60 | 前缀不可路由 | **停止树路线**，改质心/文本索引，重新定位贡献 |
| `S_chain` 的 m4 偏置 > +0.10 | 配额偏置显著 | 后续只做统一配额（平衡） |
| `D_restore - D_store` < 0.03 | 还原对路由无益 | 路由不还原，省 2 次前向 |
| BM25 > `K2` + 0.10 | 向量索引无优势 | 老实报告，重写论文叙事 |

**报告结尾必须直接写一句话**：树值不值得做，理由是哪几个数字。

---

## 预算与禁止事项

- 总计约 3 小时 CPU + ≤15 分钟 GPU（仅 `Q_para` 编码与 `K4` 还原）。**零训练更新。**
- 禁止：训练任何模型、改 `sidecar/layout/slots/frozen`、动旧 RUN、把 ambiguous query 混进主表、用 LoCoMo test、把"存储值零误差"写成"无量化误差"。

## 交付清单

```
runs/route_probe/<ts>/
  manifest.jsonl            输入/模型/代码哈希
  audit.json                只读校验 + 零训练声明
  queries.jsonl             冻结 query 集（含 ambiguous 标记）
  keys.json                 7 种键 × 2 种结构，实际字节数
  per_query.csv             逐条预测
  aggregate.csv             分组聚合
  ablation.csv              四组消融
  confusion.json            叶 × 叶混淆与偏置
  counterfactual.csv        D_store vs D_restore
  report.md                 R1–R6 逐条回答
  status.json               各阶段 PASS/FAIL/SKIP + 产物 SHA
```

## RUNLOG 格式（沿用 `AGENT.md`）

```
### [步骤号] 名称  (开始 → 结束)
命令：…
结果：关键数值 / 输出最后几行
验收：通过 / 未通过（原因）
改动：无 / 具体描述
```
