# 多层树算子实验运行记录

### [步骤1] 代码与环境核对

开始时间：2026-11-23T15:06:23.895102+08:00

所需11个文件已在服务器项目目录，记录SHA256，不重复覆盖。项目物理路径 /mnt/disk2/lj/dmem；仅用独立dmem环境。原物理GPU4（PCI D8:00.0）当前枚举为GPU2，CUDA_VISIBLE_DEVICES=2。主实验和单层实验、原始训练数据共213个已有文件已生成SHA256保护清单。

命令：python test_ops.py；python test_tree_ops.py；在results/ops_tree/smoke_work工作目录执行bash ../../../smoke_tree_ops.sh。冒烟脚本不作修改，通过独立工作目录与源码符号链接将其所有假数据和输出限制在results/ops_tree/内，既有假数据和结果不受影响。实验代码改动：无。

### [步骤1] 验收通过（2026-11-23T15:09:59.974986+08:00）

all ops ok；all tree ops ok；TREE OPS SMOKE TEST PASSED。假数据数值不用于实验结论。只读核对 dct 单层还原 top1 = 0.982。实验源码无改动。新增 logs/tree_run.sh、logs/tree_validate.py、logs/tree_hold.py 仅负责既定命令编排、验收、保护核对及空闲占卡；不改算子、网络、采样或训练。辅助脚本创建后重跑上述三项测试。

### [步骤2] 验收通过（2026-11-23T15:16:08.829189+08:00）

命令：依次 python make_tree_ops.py --op OP。每个算子4个文件均存在、形状/类型正确且有限。主实验 n=14641；各算子 n：merge_adj=14641, merge_fixed=14641, merge_global=14641, dct=14641, random=14641, select_fl=14641, svd=14641。实验代码改动：无。

### [步骤3] 开始训练

GPU2剩余显存81067 MiB，每批7个；统一steps=30000、bs=256、lr=0.0003。命令：nohup python train_ops.py --op OP --multilevel --steps 30000 --bs 256 --lr 0.0003 --out ckpt/ops_tree/OP.pt > logs/tree_OP.log 2>&1 &。

步骤1附加只读兼容性核对：7个已有ckpt/ops/*.pt均可由当前RestorerP严格加载，levels=0且权重有限；无修改或覆盖。
辅助脚本准备时默认shell未找到python，已改用明确的Python路径生成占卡脚本；在完整测试重跑前修正，不涉及实验源码或结果。

### [步骤3] 验收通过（2026-11-23T15:54:07.471626+08:00）

7个算子统一 steps=30000、bs=256、lr=0.0003。日志层级样本数均为[28384,14641,14641]，61次验证记录，checkpoint严格加载、权重有限且对应日志最优值。X≥Y按指南原样保留。

```text
saved best ckpt to ckpt/ops_tree/merge_adj.pt (step 11000, val 0.3327, no-restore 0.3430, reduction 2.99%)
saved best ckpt to ckpt/ops_tree/merge_fixed.pt (step 6000, val 0.3763, no-restore 0.3948, reduction 4.68%)
saved best ckpt to ckpt/ops_tree/merge_global.pt (step 13000, val 0.2806, no-restore 0.2916, reduction 3.77%)
saved best ckpt to ckpt/ops_tree/dct.pt (step 28500, val 0.2560, no-restore 0.3883, reduction 34.08%)
saved best ckpt to ckpt/ops_tree/random.pt (step 29999, val 0.2700, no-restore 0.5132, reduction 47.38%)
saved best ckpt to ckpt/ops_tree/select_fl.pt (step 8500, val 0.4097, no-restore 0.5641, reduction 27.37%)
saved best ckpt to ckpt/ops_tree/svd.pt (step 29999, val 0.1485, no-restore 0.2245, reduction 33.85%)
```

实验代码改动：无。

步骤4 merge_adj不还原与主实验各叶子Top-1比较（新−主实验，百分点）：
```json
{
  "single": {
    "m1": 0.0,
    "m2": 0.0,
    "m3": 0.0,
    "m4": 0.0
  },
  "balanced": {
    "m1": -0.9899999999999992,
    "m2": -0.7200000000000012,
    "m3": -0.9300000000000003,
    "m4": -0.9300000000000003
  },
  "chain": {
    "m1": -1.5899999999999999,
    "m2": -0.02999999999999947,
    "m3": -1.049999999999998,
    "m4": 0.0
  }
}
```
单层差异验收通过；平衡树与不平衡树上层节点采用√组大小×组均值，允许与主实验数值不同。两者原始数值保存在merge_adj_main_comparison.json。

步骤4 merge_adj none：{"op": "merge_adj", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.8307, 0.4853], "m2": [0.8305, 0.482], "m3": [0.8287, 0.4823], "m4": [0.8292, 0.4841]}, "single_mean_top1": 0.4834, "balanced": {"m1": [0.6995, 0.2209], "m2": [0.7026, 0.2281], "m3": [0.6994, 0.223], "m4": [0.6989, 0.2239]}, "balanced_mean_top1": 0.224, "chain": {"m1": [0.6297, 0.1238], "m2": [0.6032, 0.0892], "m3": [0.6959, 0.2197], "m4": [0.8292, 0.4841]}, "chain_mean_top1": 0.2292, "top1_by_times_compressed": {"1": 0.4836, "2": 0.2231, "3": 0.1065}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 6.878906, "balanced": 6.024414, "chain": 5.527344}}

步骤4 merge_adj cold：{"op": "merge_adj", "mode": "cold", "ckpt": "ckpt/ops_tree/merge_adj.pt", "n_groups": 208, "single": {"m1": [0.8283, 0.5246], "m2": [0.8278, 0.5192], "m3": [0.8255, 0.506], "m4": [0.8262, 0.5114]}, "single_mean_top1": 0.5153, "balanced": {"m1": [0.692, 0.2431], "m2": [0.695, 0.2446], "m3": [0.6901, 0.2314], "m4": [0.6901, 0.2383]}, "balanced_mean_top1": 0.2394, "chain": {"m1": [0.6191, 0.1346], "m2": [0.5923, 0.0971], "m3": [0.6881, 0.2302], "m4": [0.8262, 0.5114]}, "chain_mean_top1": 0.2433, "top1_by_times_compressed": {"1": 0.5145, "2": 0.2375, "3": 0.1159}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 6.878906, "balanced": 6.024414, "chain": 5.704614}, "consistency_err": 2.86102294921875e-06}

步骤4 merge_fixed none：{"op": "merge_fixed", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.8249, 0.4952], "m2": [0.8268, 0.4949], "m3": [0.8247, 0.4925], "m4": [0.825, 0.4952]}, "single_mean_top1": 0.4944, "balanced": {"m1": [0.7152, 0.2374], "m2": [0.7159, 0.2386], "m3": [0.7162, 0.2326], "m4": [0.7159, 0.2368]}, "balanced_mean_top1": 0.2364, "chain": {"m1": [0.6517, 0.0859], "m2": [0.6524, 0.0796], "m3": [0.7162, 0.2326], "m4": [0.825, 0.4952]}, "chain_mean_top1": 0.2233, "top1_by_times_compressed": {"1": 0.4946, "2": 0.2356, "3": 0.0828}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 5.012695, "balanced": 3.451049, "chain": 2.844249}}

步骤4 merge_fixed cold：{"op": "merge_fixed", "mode": "cold", "ckpt": "ckpt/ops_tree/merge_fixed.pt", "n_groups": 208, "single": {"m1": [0.8305, 0.6514], "m2": [0.8325, 0.6469], "m3": [0.8293, 0.6337], "m4": [0.8293, 0.6469]}, "single_mean_top1": 0.6447, "balanced": {"m1": [0.7039, 0.2551], "m2": [0.703, 0.253], "m3": [0.7038, 0.244], "m4": [0.7027, 0.2428]}, "balanced_mean_top1": 0.2487, "chain": {"m1": [0.6362, 0.0817], "m2": [0.6374, 0.0799], "m3": [0.7039, 0.2431], "m4": [0.8293, 0.6469]}, "chain_mean_top1": 0.2629, "top1_by_times_compressed": {"1": 0.6452, "2": 0.2476, "3": 0.0808}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 5.16675, "balanced": 3.972571, "chain": 3.647438}, "consistency_err": 9.5367431640625e-07}

步骤4 merge_global none：{"op": "merge_global", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.8502, 0.4781], "m2": [0.8495, 0.479], "m3": [0.8512, 0.476], "m4": [0.8481, 0.4814]}, "single_mean_top1": 0.4786, "balanced": {"m1": [0.7199, 0.2272], "m2": [0.7128, 0.2148], "m3": [0.7161, 0.2124], "m4": [0.7166, 0.2293]}, "balanced_mean_top1": 0.2209, "chain": {"m1": [0.632, 0.1409], "m2": [0.6231, 0.1259], "m3": [0.6912, 0.1689], "m4": [0.8481, 0.4814]}, "chain_mean_top1": 0.2293, "top1_by_times_compressed": {"1": 0.4792, "2": 0.2105, "3": 0.1334}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 7.126953, "balanced": 7.126953, "chain": 6.914062}}

步骤4 merge_global cold：{"op": "merge_global", "mode": "cold", "ckpt": "ckpt/ops_tree/merge_global.pt", "n_groups": 208, "single": {"m1": [0.8511, 0.5063], "m2": [0.8507, 0.5018], "m3": [0.8521, 0.4919], "m4": [0.8488, 0.5033]}, "single_mean_top1": 0.5008, "balanced": {"m1": [0.7166, 0.2338], "m2": [0.7114, 0.2239], "m3": [0.7135, 0.226], "m4": [0.7151, 0.2398]}, "balanced_mean_top1": 0.2309, "chain": {"m1": [0.6309, 0.1421], "m2": [0.627, 0.128], "m3": [0.6884, 0.1767], "m4": [0.8488, 0.5033]}, "chain_mean_top1": 0.2375, "top1_by_times_compressed": {"1": 0.5013, "2": 0.22, "3": 0.1351}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 7.126953, "balanced": 7.126953, "chain": 6.914062}, "consistency_err": 3.337860107421875e-06}

步骤4 dct none：{"op": "dct", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.827, 0.902], "m2": [0.8274, 0.9084], "m3": [0.826, 0.8897], "m4": [0.8266, 0.9035]}, "single_mean_top1": 0.9009, "balanced": {"m1": [0.6785, 0.4174], "m2": [0.6418, 0.4108], "m3": [0.6795, 0.4126], "m4": [0.6414, 0.4084]}, "balanced_mean_top1": 0.4123, "chain": {"m1": [0.6727, 0.3966], "m2": [0.4899, 0.0015], "m3": [0.6493, 0.4011], "m4": [0.8266, 0.9035]}, "chain_mean_top1": 0.4257, "top1_by_times_compressed": {"1": 0.9014, "2": 0.4101, "3": 0.1991}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 5.529419, "balanced": 5.768662, "chain": 3.762999}}

步骤4 dct cold：{"op": "dct", "mode": "cold", "ckpt": "ckpt/ops_tree/dct.pt", "n_groups": 208, "single": {"m1": [0.8668, 0.9694], "m2": [0.8702, 0.9811], "m3": [0.8658, 0.9678], "m4": [0.8678, 0.9778]}, "single_mean_top1": 0.974, "balanced": {"m1": [0.6676, 0.4733], "m2": [0.6546, 0.466], "m3": [0.6676, 0.4636], "m4": [0.6508, 0.4534]}, "balanced_mean_top1": 0.4641, "chain": {"m1": [0.6481, 0.4417], "m2": [0.4583, 0.003], "m3": [0.6507, 0.4579], "m4": [0.8678, 0.9778]}, "chain_mean_top1": 0.4701, "top1_by_times_compressed": {"1": 0.9748, "2": 0.4628, "3": 0.2223}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 5.812385, "balanced": 5.5672, "chain": 4.690301}, "consistency_err": 3.5762786865234375e-06}

步骤4 random none：{"op": "random", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.7443, 0.8633], "m2": [0.7435, 0.8702], "m3": [0.7421, 0.8576], "m4": [0.744, 0.8633]}, "single_mean_top1": 0.8636, "balanced": {"m1": [0.6338, 0.5403], "m2": [0.6047, 0.3921], "m3": [0.6313, 0.5436], "m4": [0.6055, 0.3858]}, "balanced_mean_top1": 0.4654, "chain": {"m1": [0.5534, 0.1403], "m2": [0.5532, 0.1815], "m3": [0.5997, 0.3795], "m4": [0.744, 0.8633]}, "chain_mean_top1": 0.3911, "top1_by_times_compressed": {"1": 0.8635, "2": 0.4483, "3": 0.1609}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 5.816429, "balanced": 3.935429, "chain": 3.44656}}

步骤4 random cold：{"op": "random", "mode": "cold", "ckpt": "ckpt/ops_tree/random.pt", "n_groups": 208, "single": {"m1": [0.8379, 0.9411], "m2": [0.8399, 0.9417], "m3": [0.8364, 0.9351], "m4": [0.8394, 0.9435]}, "single_mean_top1": 0.9404, "balanced": {"m1": [0.6845, 0.5445], "m2": [0.6397, 0.4047], "m3": [0.6812, 0.5379], "m4": [0.6393, 0.4168]}, "balanced_mean_top1": 0.476, "chain": {"m1": [0.5683, 0.128], "m2": [0.5553, 0.1626], "m3": [0.6351, 0.3942], "m4": [0.8394, 0.9435]}, "chain_mean_top1": 0.4071, "top1_by_times_compressed": {"1": 0.941, "2": 0.4596, "3": 0.1453}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 6.068716, "balanced": 4.764497, "chain": 4.481447}, "consistency_err": 5.4836273193359375e-06}

步骤4 select_fl none：{"op": "select_fl", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.7287, 0.497], "m2": [0.7282, 0.4979], "m3": [0.7275, 0.4961], "m4": [0.7277, 0.4985]}, "single_mean_top1": 0.4974, "balanced": {"m1": [0.545, 0.1626], "m2": [0.6366, 0.3356], "m3": [0.5463, 0.1689], "m4": [0.632, 0.3296]}, "balanced_mean_top1": 0.2492, "chain": {"m1": [0.4955, 0.0763], "m2": [0.5106, 0.1046], "m3": [0.6263, 0.3155], "m4": [0.7277, 0.4985]}, "chain_mean_top1": 0.2487, "top1_by_times_compressed": {"1": 0.4976, "2": 0.2624, "3": 0.0905}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 6.5, "balanced": 6.162109, "chain": 6.175781}}

步骤4 select_fl cold：{"op": "select_fl", "mode": "cold", "ckpt": "ckpt/ops_tree/select_fl.pt", "n_groups": 208, "single": {"m1": [0.7696, 0.4988], "m2": [0.7706, 0.5015], "m3": [0.7699, 0.4985], "m4": [0.772, 0.503]}, "single_mean_top1": 0.5004, "balanced": {"m1": [0.5906, 0.1647], "m2": [0.6837, 0.3386], "m3": [0.591, 0.1701], "m4": [0.6814, 0.3332]}, "balanced_mean_top1": 0.2517, "chain": {"m1": [0.5286, 0.0775], "m2": [0.5527, 0.1061], "m3": [0.674, 0.3173], "m4": [0.772, 0.503]}, "chain_mean_top1": 0.251, "top1_by_times_compressed": {"1": 0.501, "2": 0.2648, "3": 0.0918}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 6.5, "balanced": 6.162109, "chain": 6.208984}, "consistency_err": 1.1920928955078125e-07}

步骤4 svd none：{"op": "svd", "mode": "none", "ckpt": null, "n_groups": 208, "single": {"m1": [0.8857, 0.8981], "m2": [0.8863, 0.8999], "m3": [0.8865, 0.8957], "m4": [0.8856, 0.9084]}, "single_mean_top1": 0.9005, "balanced": {"m1": [0.7973, 0.6247], "m2": [0.7966, 0.6484], "m3": [0.796, 0.6304], "m4": [0.7966, 0.6346]}, "balanced_mean_top1": 0.6345, "chain": {"m1": [0.7612, 0.4543], "m2": [0.7602, 0.4712], "m3": [0.7576, 0.4456], "m4": [0.8856, 0.9084]}, "chain_mean_top1": 0.5699, "top1_by_times_compressed": {"1": 0.9021, "2": 0.5967, "3": 0.4627}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 6.993164, "balanced": 6.333552, "chain": 6.355327}}

步骤4 svd cold：{"op": "svd", "mode": "cold", "ckpt": "ckpt/ops_tree/svd.pt", "n_groups": 208, "single": {"m1": [0.9153, 0.9615], "m2": [0.9158, 0.9697], "m3": [0.9148, 0.9597], "m4": [0.9151, 0.97]}, "single_mean_top1": 0.9652, "balanced": {"m1": [0.7966, 0.6809], "m2": [0.7952, 0.6947], "m3": [0.7935, 0.6746], "m4": [0.7951, 0.692]}, "balanced_mean_top1": 0.6855, "chain": {"m1": [0.7475, 0.4922], "m2": [0.7462, 0.5072], "m3": [0.7434, 0.4727], "m4": [0.9151, 0.97]}, "chain_mean_top1": 0.6105, "top1_by_times_compressed": {"1": 0.9662, "2": 0.643, "3": 0.4997}, "depth": {"single": [1, 1, 1, 1], "balanced": [2, 2, 2, 2], "chain": [3, 3, 2, 1]}, "leaf_min_pairwise_diff": {"single": 7.123814, "balanced": 6.184857, "chain": 6.378377}, "consistency_err": 1.239776611328125e-05}

### [步骤4] 14组树评测验收通过（2026-11-23T15:55:23.180811+08:00）

组数均208，一致性误差均<1e-3，各结构不同叶子差异均>0，merge_adj单层与主实验差异≤0.1个百分点。未触发停止条件。

步骤4 主实验不还原结果原始值（与上文通用框架原始值及差值对应；均来自JSON）：
```json
{
  "tag": "none",
  "ckpt": null,
  "pairing": "same",
  "n": 208,
  "chain": {
    "m1": [
      0.6192,
      0.1397
    ],
    "m2": [
      0.5949,
      0.0895
    ],
    "m3": [
      0.6891,
      0.2302
    ],
    "m4": [
      0.8292,
      0.4841
    ]
  },
  "chain_depth": [
    3,
    3,
    2,
    1
  ],
  "balanced": {
    "m1": [
      0.6895,
      0.2308
    ],
    "m2": [
      0.6953,
      0.2353
    ],
    "m3": [
      0.6919,
      0.2323
    ],
    "m4": [
      0.6893,
      0.2332
    ]
  },
  "balanced_depth": [
    2,
    2,
    2,
    2
  ],
  "single": {
    "m1": [
      0.8307,
      0.4853
    ],
    "m2": [
      0.8305,
      0.482
    ],
    "m3": [
      0.8287,
      0.4823
    ],
    "m4": [
      0.8292,
      0.4841
    ]
  }
}
```

步骤4 DCT重点观察：不平衡树m1和m2均压缩3次，Top-1分别为0.4417和0.003, m2−m1 = -43.87个百分点。指南所述的频率排列与拼接位置影响是可能解释；本实验未进行额外机制检验，仅记录差异。

步骤5 不平衡树最旧叶子m1 merge_adj：{"name": "tree_merge_adj_cold_chain_m1", "n_sent": 3328, "BLEU4": 11.04, "ROUGE_L": 21.86, "chrF": 21.35, "num_recall": 0.4286, "n_num": 21, "name_recall": 0.1382, "n_name": 738, "speaker_acc": 0.4465, "speaker_format": 0.0054, "speaker_missing": 0.0376, "speaker_swap": 0.2695, "speaker_other": 0.241, "n_speaker_swap": 897}

步骤5 不平衡树最旧叶子m1 merge_fixed：{"name": "tree_merge_fixed_cold_chain_m1", "n_sent": 3328, "BLEU4": 2.5, "ROUGE_L": 18.93, "chrF": 17.43, "num_recall": 0.0, "n_num": 21, "name_recall": 0.1003, "n_name": 738, "speaker_acc": 0.5255, "speaker_format": 0.0069, "speaker_missing": 0.0198, "speaker_swap": 0.372, "speaker_other": 0.0757, "n_speaker_swap": 1238}

步骤5 不平衡树最旧叶子m1 merge_global：{"name": "tree_merge_global_cold_chain_m1", "n_sent": 3328, "BLEU4": 16.25, "ROUGE_L": 24.83, "chrF": 26.18, "num_recall": 0.5238, "n_num": 21, "name_recall": 0.2236, "n_name": 738, "speaker_acc": 0.5316, "speaker_format": 0.0033, "speaker_missing": 0.0418, "speaker_swap": 0.1995, "speaker_other": 0.2239, "n_speaker_swap": 664}

步骤5 不平衡树最旧叶子m1 dct：{"name": "tree_dct_cold_chain_m1", "n_sent": 3328, "BLEU4": 15.13, "ROUGE_L": 33.5, "chrF": 30.37, "num_recall": 0.4286, "n_num": 21, "name_recall": 0.2575, "n_name": 738, "speaker_acc": 0.5469, "speaker_format": 0.0039, "speaker_missing": 0.0472, "speaker_swap": 0.268, "speaker_other": 0.134, "n_speaker_swap": 892}

步骤5 不平衡树最旧叶子m1 random：{"name": "tree_random_cold_chain_m1", "n_sent": 3328, "BLEU4": 2.56, "ROUGE_L": 17.68, "chrF": 15.81, "num_recall": 0.0, "n_num": 21, "name_recall": 0.0393, "n_name": 738, "speaker_acc": 0.3591, "speaker_format": 0.0039, "speaker_missing": 0.0126, "speaker_swap": 0.2037, "speaker_other": 0.4207, "n_speaker_swap": 678}

步骤5 不平衡树最旧叶子m1 select_fl：{"name": "tree_select_fl_cold_chain_m1", "n_sent": 3328, "BLEU4": 10.17, "ROUGE_L": 16.86, "chrF": 18.63, "num_recall": 0.4286, "n_num": 21, "name_recall": 0.1111, "n_name": 738, "speaker_acc": 0.2984, "speaker_format": 0.0036, "speaker_missing": 0.0228, "speaker_swap": 0.2449, "speaker_other": 0.4303, "n_speaker_swap": 815}

步骤5 不平衡树最旧叶子m1 svd：{"name": "tree_svd_cold_chain_m1", "n_sent": 3328, "BLEU4": 12.75, "ROUGE_L": 35.94, "chrF": 32.3, "num_recall": 0.4286, "n_num": 21, "name_recall": 0.6491, "n_name": 738, "speaker_acc": 0.8717, "speaker_format": 0.0024, "speaker_missing": 0.052, "speaker_swap": 0.0538, "speaker_other": 0.0201, "n_speaker_swap": 179}

## 结果摘要

1. 按不平衡树还原后的平均 Top-1 排序：

| 算子 | 不平衡树 | 单层 | 平衡树 |
|---|---:|---:|---:|
| svd | 0.6105 | 0.9652 | 0.6855 |
| dct | 0.4701 | 0.9740 | 0.4641 |
| random | 0.4071 | 0.9404 | 0.4760 |
| merge_fixed | 0.2629 | 0.6447 | 0.2487 |
| select_fl | 0.2510 | 0.5004 | 0.2517 |
| merge_adj | 0.2433 | 0.5153 | 0.2394 |
| merge_global | 0.2375 | 0.5008 | 0.2309 |

2. 被压缩1→2→3次时还原后的Top-1（三种结构合并统计）：

| 算子 | 1次 | 2次 | 3次 | 1→3下降（百分点） |
|---|---:|---:|---:|---:|
| merge_adj | 0.5145 | 0.2375 | 0.1159 | 39.86 |
| merge_fixed | 0.6452 | 0.2476 | 0.0808 | 56.44 |
| merge_global | 0.5013 | 0.2200 | 0.1351 | 36.62 |
| dct | 0.9748 | 0.4628 | 0.2223 | 75.25 |
| random | 0.9410 | 0.4596 | 0.1453 | 79.57 |
| select_fl | 0.5010 | 0.2648 | 0.0918 | 40.92 |
| svd | 0.9662 | 0.6430 | 0.4997 | 46.65 |

以1次到3次Top-1的绝对降幅衡量，下降最慢的是 merge_global（36.62 个百分点）。

3. 还原增益（还原−不还原，百分点）：

| 算子 | 单层 | 平衡树 | 不平衡树 | 趋势（单层→平衡→不平衡） |
|---|---:|---:|---:|---|
| merge_adj | +3.19 | +1.54 | +1.41 | 减小 |
| merge_fixed | +15.03 | +1.23 | +3.96 | 非单调 |
| merge_global | +2.22 | +1.00 | +0.82 | 减小 |
| dct | +7.31 | +5.18 | +4.44 | 减小 |
| random | +7.68 | +1.06 | +1.60 | 非单调 |
| select_fl | +0.30 | +0.25 | +0.23 | 减小 |
| svd | +6.47 | +5.10 | +4.06 | 减小 |

4. 不平衡树m1和m2（均压3次）：

| 算子 | m1 | m2 | m2−m1（百分点） |
|---|---:|---:|---:|---:|
| merge_adj | 0.1346 | 0.0971 | -3.75 |
| merge_fixed | 0.0817 | 0.0799 | -0.18 |
| merge_global | 0.1421 | 0.1280 | -1.41 |
| dct | 0.4417 | 0.0030 | -43.87 |
| random | 0.1280 | 0.1626 | +3.46 |
| select_fl | 0.0775 | 0.1061 | +2.86 |
| svd | 0.4922 | 0.5072 | +1.50 |

DCT：m1=0.4417，m2=0.0030，m2−m1=-43.87 个百分点。此处仅记录实测差异，不据此判定机制。

5. 不平衡树m1解码（每算子208组×16句=3328句）：

| 算子 | BLEU-4 | 专名召回 | 换人率 |
|---|---:|---:|---:|
| merge_adj | 11.04 | 13.82% | 26.95% |
| merge_fixed | 2.50 | 10.03% | 37.20% |
| merge_global | 16.25 | 22.36% | 19.95% |
| dct | 15.13 | 25.75% | 26.80% |
| random | 2.56 | 3.93% | 20.37% |
| select_fl | 10.17 | 11.11% | 24.49% |
| svd | 12.75 | 64.91% | 5.38% |

验收：213个已有保护文件SHA256未改变；实验源码未改动。可选不平衡树m4和平衡树m1文本解码未运行，优先完成7组必做m1解码。


### 深度下降的两种口径（补充）

| 算子 | 1次→3次绝对下降（百分点） | 3次/1次相对保留率 |
|---|---:|---:|
| merge_adj | 39.86 | 22.53% |
| merge_fixed | 56.44 | 12.52% |
| merge_global | 36.62 | 26.95% |
| dct | 75.25 | 22.80% |
| random | 79.57 | 15.44% |
| select_fl | 40.92 | 18.32% |
| svd | 46.65 | 51.72% |

按绝对百分点下降最少：merge_global；按相对保留率最高：svd。两种口径的起点不同，分别列出。

交付核验：168个保存的叶子张量形状、数值和组索引正确；23296条预测REF与原始数据对齐，实体指标复算一致；7份samples各80对与预测一致。已有213个保护文件SHA256未改变。可选m4和平衡树m1解码未运行。

最终验收完成（2026-11-23T16:05:54.115904+08:00）：编排与交付核验退出码均0；曲线图视觉复核通过；全部必做交付完成。实验源码未改动，213个已有保护文件SHA256一致。GPU已恢复40GiB占用，独立占卡PID记录在logs/tree_hold.pid，停止文件为logs/tree_hold.stop。

用户要求更新（2026-11-23T16:32:48.746166+08:00）：停止当前占卡，并且以后不再占卡；此前40GiB空闲占用要求撤销。已通过停止文件释放占卡进程，并在项目AGENTS.md持久记录。
