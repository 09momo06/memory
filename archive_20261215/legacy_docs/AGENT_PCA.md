# AGENT_PCA.md：DCT 修复 + 全局 PCA（特征维压缩）算子

你是执行实验的 coding agent。已完成：主实验（`AGENT.md`）、单层 7 算子对比（`AGENT_OPS.md`）、多层树 7 算子（`AGENT_TREE_OPS.md`）。本次做两件事：

1. **修复 DCT 基的域错位**（一行改动），验证多层 DCT 的 m2 是否被救回；
2. **新增第 8 个算子：全局 PCA（压特征维，右乘）**，先跑**不需要训练**的不还原基线，再决定要不要训练。

从上到下执行，每一步满足"验收"才进入下一步。

## 硬性规则

1. 沿用 `AGENT.md` 的共享服务器规则：只用 conda 环境 `dmem`，只用 `CUDA_VISIBLE_DEVICES` 指定的那一张 H800，不碰别人的进程。
2. **不要覆盖已有结果**：`results/`、`results/ops/`、`results/ops_tree/` 里已有的 json、pt、md 一律不动。本次输出写到 `results/pca/`、`ckpt/pca/`。
3. 不准编造数值。改动代码要写进 `results/pca/RUNLOG_PCA.md`，并重跑对应单测。
4. 遇到"停止条件"停下来报告。

---

## 背景与更正：DCT 的基修复**不会**改善多层结果

有人建议把 DCT 的基改成 `B = C16[:8].T @ C8`，理由是"把频域系数换成时序域降采样，修复拼接后的域错位"。
**本地验证后确认这个改动是错的方向，不要指望它救回 m2**，理由是可验证的：

```
B_new = B_old @ C8        →  投影 P8 = B_new B_newᵀ = B_old B_oldᵀ 完全相同
z_new  = C8ᵀ z_old        →  存下来的 8 个坐标只是对旧坐标做了一次旋转
```

也就是说**保留的子空间完全没变**（`P8 相同: True`），压缩-展开的映射也没变；
实测"再压一层后两个子块各自的相对损失"在新旧基下逐位相同（0.713 / 0.723）。
所以重训多层 DCT 预计收益接近零。**注意这只是实验证据，不是证明**：单层可证等价，多层组合没有证明（块内坐标旋转会改变拼接后的内容）。是否花一小时重训由你决定，不重训不影响其他实验。

根因不是"频域 vs 时序域"，而是：**第 1 层以上，节点的行轴已经不是句子位置，而是"压缩后的坐标序号"。**
对坐标序号做低通（无论用什么基）都没有语义，两个子块都会被同等程度地混合。
真正能改变保留子空间的做法是**按子块分别压缩（层级感知）**——而这正是本次要加的 PCA 算子天生具备的性质。

**因此步骤 1、2 改为（DCT 重训为可选项，默认不做）：**

```bash
conda activate dmem && export CUDA_VISIBLE_DEVICES=<卡号>
mkdir -p results/pca ckpt/pca
python test_ops.py         # all ops ok
python test_tree_ops.py    # all tree ops ok
python eval_ops.py --op dct --mode none --results results/ops_v2    # 应仍为 top1 = 0.9007
rm -rf results/ops_v2      # 仅核对用
```

`ops.py` 里的基改动保留（单层等价、投影不变、坐标更好读）。默认不重训多层 DCT。

**可选诊断（30 分钟，很有价值）**：链结构里 DCT 的 m1=0.4417 而 m2=0.0030，但 c1 = [z1; z2] 的两个半区在构造上完全对称，
这个 44 个百分点的差距从结构上无法解释。请在服务器上跑：

```bash
python - <<'EOF'
import json, numpy as np, torch
from common import DEV, Evaluator
from ops import OPS
from ops_model import load_model_p
from tree_ops import comp, unpack
# 复用 eval_tree_ops 的选组，重建 c1、还原 c1h，分别看两个半区与真值 z1/z2 的相对误差
EOF
```

把"c1h 左半 vs z1"和"c1h 右半 vs z2"的相对误差都记进 RUNLOG。如果右半误差远大于左半，说明确有实现层面的问题，回报再查；如果两者接近，说明
0.003 是评测/检索层面的假象（例如右半的还原向量落在整个测试集的密集区），也要记下来。

## 步骤 3：拟合全局 PCA（不需要训练）

```bash
python pca_mem.py data/train_emb.npy data/ops/pca.npz
```

**验收**：打印 `拟合样本数` 和 `累计方差占比 (前 k 个主成分)`。把方差占比原样抄进 RUNLOG。

**停止条件**：前 512 个主成分的累计方差占比 **< 0.80**。这说明 SONAR 空间没有强各向异性，PCA 截断会大量丢信息，先停下来报告，不要继续。

## 步骤 4：PCA 不还原基线（不需要训练，这是决策点）

```bash
python test_pca.py            # all pca ok（服务器上会多一行 torch part ok）
python pca_baseline.py
```

**验收**：生成 `results/pca/pca_none.json`，以及 12 个 `restored_pca_none_{single,balanced,chain}_m{1..4}.pt`。

把下面的对比表填进 RUNLOG：

| | PCA | SVD（当前最好） | DCT | 相邻合并 |
|---|---|---|---|---|
| 单层 全部块 Top-1 | new `single_all` | 0.9006 | 0.9007 | 0.4834 |
| 平衡树 平均 Top-1 | new `balanced_mean_top1` | 0.6345 | 0.4123 | 0.2240 |
| 链 平均 Top-1 | new `chain_mean_top1` | 0.5699 | 0.4257 | 0.2292 |
| 压缩 1/2/3 次 Top-1 | new `top1_by_times_compressed` | 0.9021/0.5967/0.4627 | 0.9014/0.4101/0.1991 | 0.4836/0.2231/0.1065 |

（SVD/DCT/合并 的数字来自 `results/ops_tree/e3_*_none.json` 的 `top1_by_times_compressed`。）

再解码看文本（不需要训练）：

```bash
python decode_eval.py --src results/pca/restored_pca_none_single_m4.pt --name pca_none_single --results results/pca
python decode_eval.py --src results/pca/restored_pca_none_chain_m1.pt  --name pca_none_chain_m1 --results results/pca
```

**这一步的判断标准（写进 RUNLOG 的"结论"）**：
- 如果 PCA 的**单层** Top-1 明显低于 DCT/SVD（比如低 5 个点以上），说明截断低方差主成分丢掉的信息太多，PCA 这条路走不通，**报告后停止，不要训练**。
- 如果接近或更好，尤其**换人率明显更低、专名召回更高**，说明"不混叠"的优势压过了"截断尾部"的代价，进入步骤 5。

**停止条件**：出现上面第一条。

## 步骤 5（仅在步骤 4 通过后）：训练单层 PCA 还原网络

```bash
nohup python train_pca.py --steps 30000 --out ckpt/pca/single.pt > logs/pca_single.log 2>&1 &
# 完成后：
python eval_pca.py --mode none
python eval_pca.py --mode cold --ckpt ckpt/pca/single.pt
python decode_eval.py --src results/pca/restored_pca_cold.pt --name pca_cold --results results/pca
```

**验收**：`results/pca/e1_pca_cold.json` 里 `consistency_err` < 1e-3，且有长度为 8 的 `traj`。
把 `cos / top1` 和 `x_K`（不还原）填进和对齐的其他算子表（`results/ops/e1_*_cold.json`）。

---

## 交付

- `results/pca/RUNLOG_PCA.md`：每一步记录 + DCT 新旧对比表 + PCA 决策表 + 结论
- `results/pca/pca_none.json`、`e1_pca_*.json`、`dec_pca_*.json`、`samples_pca_*.txt`
- `ckpt/pca/single.pt`（若进入步骤 5）

---

## 代码修订记录（2026-11-25，正式执行前的自查修正）

1. **PCA 的掩码改为按布局（layout）计算**，不再用"统一 2^lv 分块"。
   旧写法在不平衡树里对 m3 保留 `0:128 ∪ 256:384`（保留能量更少），
   现在每个叶子按自己的预算保留**连续前缀**：链结构下 m1/m2 保留 `0:128`、m3 保留 `0:256`、m4 保留 `0:512`。
   `test_pca.py` 已把这一点写成断言（`CHAIN_BUDGET` / `BALANCED_BUDGET`，以及"m3 是连续前缀"）。
   注意：`compress_node / unpack_node / mask_vec` 的第二个参数现在是 **layout 元组**，不再是层级整数。
2. `test_pca.py` 里最后一处网络测试的 batch 形状已修正（batch=1、时间步=1）。
3. `eval_pca.py` 的 `x_K` 现在是**真正的不还原指标**（t=K 展开态单独计算），不再误用"第一步还原后的结果"。
4. `ops.py` 的 DCT 注释已改为只陈述可证明的部分（单层等价），不再声称"修复了 m2"。
5. 本文件的交付清单已删除与"不重训 DCT"矛盾的条目。

---

## 步骤 6：多层（单层结果达标后再做）

单层的 PCA 结果已经接近 E0 上限（BLEU-4 73.76 / 专名 90.9% / 换人率 1.39%），
所以真正的问题是**深度**：每个叶子压 3 次后只剩 128 维，还能不能撑住。

```bash
python make_tree_pca.py                      # 第 1、2 层训练数据，约 2–5 分钟
nohup python train_pca.py --multilevel --steps 30000 --out ckpt/pca/multi.pt > logs/pca_multi.log 2>&1 &
# 训练完成后：
python eval_tree_pca.py --mode none
python eval_tree_pca.py --mode cold --ckpt ckpt/pca/multi.pt
python decode_eval.py --src results/pca/restored_pca_cold_chain_m1.pt --name pca_cold_chain_m1 --results results/pca
python decode_eval.py --src results/pca/restored_pca_cold_chain_m4.pt --name pca_cold_chain_m4 --results results/pca
```

**验收**：
- `results/pca/e3_pca_{none,cold}.json` 里的 `n_groups` = 208（与 `e3_*_*.json` 同口径）。
- cold 的 `consistency_err` < 1e-3。
- `leaf_min_pairwise_diff` 三个数都 > 0（不同叶子的还原结果不能完全相同）。
- `e3_pca_none.json` 的 `single` 应与 `e1_pca_none.json` 的 `x_K` 一致（同一批块的单层展开）。

**要填进 RUNLOG 的对比表**（数值来自 `results/ops_tree/e3_*_none.json` 的 `top1_by_times_compressed`）：

| 算子 | 压缩 1 次 | 2 次 | 3 次 |
|---|---:|---:|---:|
| PCA | 待填 | 待填 | 待填 |
| SVD | 0.9021 | 0.5967 | 0.4627 |
| DCT | 0.9014 | 0.4101 | 0.1991 |
| 相邻合并 | 0.4836 | 0.2231 | 0.1065 |

**判断标准**：PCA 在 2 次、3 次上的领先幅度，比单层更能说明问题。
单层 PCA 已经接近上限（99.25%），所以**不要用单层的增益衡量它**——要看绝对值和随深度的下降速度。
