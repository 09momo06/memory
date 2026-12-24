
# PCA多层训练与树评测

开始：2026-11-25T16:04:43.567253+08:00

用户明确要求：make_tree_pca.py；train_pca.py --multilevel --steps 30000 --out ckpt/pca/multi.pt；不还原/还原树评测；不平衡树m1、m4解码。使用GPU0，默认bs=256、lr=3e-4，从头训练3层级RestorerPCA。复用已拟合data/ops/pca.npz，不重新拟合；不占卡。

已有none叶子文件保留：评测先写results/pca/tree_multi，逐一核对none结果与原pca_none.json及对应208组tensor相同后，仅复制原来不存在的e3 JSON和cold张量到results/pca。原单层结果不改。指南关于single与全846块x_K相等的描述存在查询样本范围差异；以同208组旧基线作为严格一致性核验，同时把差别记录下来。

此实验是原单节点多层混合训练，验证仍为第0层PCA空间loss选模，不是svd_chain的完整树端到端训练。实验源码不修改，只新增logs/pca_multi_*编排和验收。

### 数据生成完成 2026-11-25T16:05:02.621170+08:00

```json
{
  "passed": true,
  "samples_per_level": [
    28384,
    14641,
    14641
  ],
  "upper_shape": [
    14641,
    16,
    1024
  ],
  "dtype": "float16",
  "sampled_reconstruction_exact": true
}
```

### 训练完成 2026-11-25T16:13:22.025875+08:00

```json
{
  "passed": true,
  "steps": 30000,
  "bs": 256,
  "lr": 0.0003,
  "best_logged_step": 29500,
  "step_indexing": "zero-based original log",
  "best_val": 0.3469454050064087,
  "no_restore_val": 0.4432966411113739,
  "reduction_percent": 21.735160425174058,
  "final_line": "saved best ckpt to ckpt/pca/multi.pt (val 0.3469, no-restore 0.4433, reduction 21.74%)"
}
```

### 树评测 none 2026-11-25T16:13:29.610998+08:00

```json
{
  "op": "pca",
  "mode": "none",
  "ckpt": null,
  "n_groups": 208,
  "depth": {
    "single": [
      1,
      1,
      1,
      1
    ],
    "balanced": [
      2,
      2,
      2,
      2
    ],
    "chain": [
      3,
      3,
      2,
      1
    ]
  },
  "x_K_note": "none = 直接展开；cold = 逐层 cold 还原",
  "single": {
    "m1": [
      0.946,
      0.9922
    ],
    "m2": [
      0.9463,
      0.9937
    ],
    "m3": [
      0.9451,
      0.9904
    ],
    "m4": [
      0.9461,
      0.994
    ]
  },
  "single_mean_top1": 0.9926,
  "balanced": {
    "m1": [
      0.8647,
      0.991
    ],
    "m2": [
      0.8659,
      0.9934
    ],
    "m3": [
      0.8636,
      0.9904
    ],
    "m4": [
      0.8652,
      0.9931
    ]
  },
  "balanced_mean_top1": 0.992,
  "chain": {
    "m1": [
      0.7801,
      0.9832
    ],
    "m2": [
      0.7817,
      0.9847
    ],
    "m3": [
      0.8636,
      0.9904
    ],
    "m4": [
      0.9461,
      0.994
    ]
  },
  "chain_mean_top1": 0.9881,
  "top1_by_times_compressed": {
    "1": 0.9929,
    "2": 0.9917,
    "3": 0.9839
  },
  "leaf_min_pairwise_diff": {
    "single": 7.635859,
    "balanced": 6.677382,
    "chain": 6.274497
  }
}
```

### 树评测 cold 2026-11-25T16:13:38.108496+08:00

```json
{
  "op": "pca",
  "mode": "cold",
  "ckpt": "ckpt/pca/multi.pt",
  "n_groups": 208,
  "depth": {
    "single": [
      1,
      1,
      1,
      1
    ],
    "balanced": [
      2,
      2,
      2,
      2
    ],
    "chain": [
      3,
      3,
      2,
      1
    ]
  },
  "x_K_note": "none = 直接展开；cold = 逐层 cold 还原",
  "single": {
    "m1": [
      0.9499,
      0.9922
    ],
    "m2": [
      0.9501,
      0.9937
    ],
    "m3": [
      0.9491,
      0.9904
    ],
    "m4": [
      0.95,
      0.994
    ]
  },
  "single_mean_top1": 0.9926,
  "balanced": {
    "m1": [
      0.8682,
      0.991
    ],
    "m2": [
      0.892,
      0.9937
    ],
    "m3": [
      0.8671,
      0.9904
    ],
    "m4": [
      0.8918,
      0.9937
    ]
  },
  "balanced_mean_top1": 0.9922,
  "chain": {
    "m1": [
      0.7873,
      0.982
    ],
    "m2": [
      0.7991,
      0.9856
    ],
    "m3": [
      0.8899,
      0.9904
    ],
    "m4": [
      0.95,
      0.994
    ]
  },
  "chain_mean_top1": 0.988,
  "top1_by_times_compressed": {
    "1": 0.9929,
    "2": 0.9918,
    "3": 0.9838
  },
  "leaf_min_pairwise_diff": {
    "single": 7.635859,
    "balanced": 6.677382,
    "chain": 6.274497
  },
  "consistency_err": 1.4901161193847656e-08
}
```

### 完成 2026-11-25T16:16:14.950436+08:00

# PCA多层树实验结果

同208组LoCoMo测试数据；每个叶子3328句。cos为反标准化SONAR空间相似度，Top-1为原句检索。

## PCA各结构：直接展开与多层网络还原

| 结构 | 不还原cos | 还原cos | 不还原Top-1 | 还原Top-1 |
|---|---:|---:|---:|---:|
| single | 0.9459 | 0.9498 | 99.26% | 99.26% |
| balanced | 0.8648 | 0.8798 | 99.20% | 99.22% |
| chain | 0.8429 | 0.8566 | 98.81% | 98.80% |

## 不平衡树各叶子

| 叶子 | 压缩次数 | 不还原cos | 还原cos | 不还原Top-1 | 还原Top-1 |
|---|---:|---:|---:|---:|---:|
| m1 | 3 | 0.7801 | 0.7873 | 98.32% | 98.20% |
| m2 | 3 | 0.7817 | 0.7991 | 98.47% | 98.56% |
| m3 | 2 | 0.8636 | 0.8899 | 99.04% | 99.04% |
| m4 | 1 | 0.9461 | 0.9500 | 99.40% | 99.40% |

## 8算子多层网络：各结构平均余弦相似度

| 算子 | 单层参照 | 平衡树 | 不平衡树 |
|---|---:|---:|---:|
| merge_adj | 0.8269 | 0.6918 | 0.6814 |
| merge_fixed | 0.8304 | 0.7033 | 0.7017 |
| merge_global | 0.8507 | 0.7141 | 0.6988 |
| dct | 0.8677 | 0.6602 | 0.6562 |
| random | 0.8384 | 0.6612 | 0.6495 |
| select_fl | 0.7705 | 0.6367 | 0.6318 |
| svd | 0.9152 | 0.7951 | 0.7880 |
| pca | 0.9498 | 0.8798 | 0.8566 |

## 压缩次数与不还原Top-1

| 算子 | 1次 | 2次 | 3次 |
|---|---:|---:|---:|
| pca | 99.29% | 99.17% | 98.39% |
| svd | 90.21% | 59.67% | 46.27% |
| dct | 90.14% | 41.01% | 19.91% |
| merge_adj | 48.36% | 22.31% | 10.65% |

## 不平衡树m1/m4解码

| 叶子 | BLEU-4 | ROUGE-L | 数字召回 | 专名召回 | 换人率 |
|---|---:|---:|---:|---:|---:|
| m1 | 24.24 | 57.38 | 0.00% | 18.97% | 4.33% |
| m4 | 72.82 | 89.95 | 83.33% | 91.35% | 1.35% |

说明：多层模型只用各层节点独立退化训练，按valid第0层PCA空间loss选模，未改为完整树端到端监督或原SONAR cos选模。各结构根节点存储方式不同于单层参照，不能视为相同总压缩预算。PCA共享基和算子附加信息应计入实际存储成本。

一致性核验：none三种结构与前一阶段同208组基线及12份叶子张量完全一致。全846块x_K=[0.9458,0.9925]只用于全部块口径，不要求与各208组叶子查询的分数完全相同。

```json
{
  "passed": true,
  "finished_at": "2026-11-25T16:16:14.949910+08:00",
  "completed_training_steps": 30000,
  "n_groups": 208,
  "sentences_per_decoded_leaf": 3328,
  "consistency_err": 1.4901161193847656e-08,
  "all_leaf_pairwise_diffs_positive": true,
  "old_none_tensors_exactly_preserved": true,
  "old_files_protected": 1029,
  "experiment_source_unchanged": true,
  "gpu_idle_reservation": false
}
```
