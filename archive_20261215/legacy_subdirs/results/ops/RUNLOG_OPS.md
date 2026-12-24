# 单层算子对比运行记录

### [步骤1] 代码与环境检查（2026-11-18T15:00:00.594873+08:00）

用户指令：执行 AGENT_OPS.md。使用物理 GPU 4、CUDA_VISIBLE_DEVICES=4、项目内 dmem 环境。共享卡共用已由用户授权；检查时其他用户约占6GB，剩余显存超过45GB，不操作其他用户进程。

首次 python test_ops.py 通过并输出 all ops ok，日志 logs/ops_test_initial.log；假数据数值不作为实验结果。

执行适配：缺少 make_ops.py，搜索项目后仍未找到。新增该文件仅调用既有 ops.compute_P(op, X, workers=1)，按指南单进程预计算21个投影文件；不定义或改变算子。smoke_ops.sh 的原假数据与输出路径不符合输出隔离规则，改用 data/ops、results/ops、ckpt/ops 下的临时子目录，只清理自己创建的临时数据和模型。修改后已启动重跑 python test_ops.py 与 bash smoke_ops.sh，两者通过后才执行真实预计算。CPU线程设为1，避免CPU小矩阵计算及七进程训练的线程争用，不改变steps、bs、lr。

主实验保护：原有 results 文件、ckpt/main.pt、data/*.npy 的SHA256清单为 results/ops/protected_main_manifest.json。首次记录辅助程序使用了Python3.10不支持的hashlib.file_digest，已改为分块SHA256计算并成功生成清单；未修改实验算法。ops.py、ops_model.py、训练超参数均未修改。

### [步骤1] 测试完成（2026-11-18T15:00:44+08:00）

命令：python test_ops.py；bash smoke_ops.sh。验收：all ops ok、OPS SMOKE TEST PASSED，均通过。日志：logs/ops_test.log、logs/ops_smoke.log。假数据结果不计入实验。

### [步骤2] 投影预计算完成（2026-11-18T15:03:08+08:00）

命令：python make_ops.py（单进程，workers=1）。验收：21个投影文件均通过形状、类型与有限性检查，test N=846，见 projection_validation.json；日志 logs/ops_make.log。

### [步骤3] 不还原基线完成（2026-11-18T15:03:26+08:00）

命令：7个算子逐个运行 python eval_ops.py --op OP --mode none。验收：7个JSON已生成；merge_adj Top-1严格等于主实验0.4834，见 merge_adj_baseline_check.json。

### [步骤4] 训练开始（2026-11-18T15:03:27+08:00）

7个模型统一 steps=15000、bs=256、lr=0.0003。启动时GPU4剩余显存 74777 MiB，按指南每批 7 个；只使用GPU4。命令：nohup python train_ops.py --op OP --steps 15000 --bs 256 --lr 0.0003 --out ckpt/ops/OP.pt。

### [步骤4] 训练验收

```text
saved best ckpt to ckpt/ops/merge_adj.pt (step 4500, val 0.3324, no-restore 0.3430, reduction 3.07%)
saved best ckpt to ckpt/ops/merge_fixed.pt (step 3500, val 0.3763, no-restore 0.3948, reduction 4.69%)
saved best ckpt to ckpt/ops/merge_global.pt (step 5500, val 0.2799, no-restore 0.2916, reduction 4.01%)
saved best ckpt to ckpt/ops/dct.pt (step 14999, val 0.2387, no-restore 0.3883, reduction 38.53%)
saved best ckpt to ckpt/ops/random.pt (step 14999, val 0.2508, no-restore 0.5132, reduction 51.13%)
saved best ckpt to ckpt/ops/select_fl.pt (step 4000, val 0.4128, no-restore 0.5641, reduction 26.82%)
saved best ckpt to ckpt/ops/svd.pt (step 14999, val 0.1388, no-restore 0.2245, reduction 38.18%)
```

验收：7个模型训练完成。X>=Y的算子如实保留，不按失败处理。未修改训练超参数。

步骤5 merge_adj：{"op": "merge_adj", "mode": "cold", "n_blocks": 846, "x_K": [0.8297, 0.4834], "traj": [[0.8296, 0.4885], [0.8294, 0.4904], [0.8291, 0.4935], [0.8289, 0.4968], [0.8286, 0.501], [0.8283, 0.507], [0.8281, 0.5117], [0.8276, 0.5145]], "consistency_err": 5.960464477539062e-07, "cos": 0.8276, "top1": 0.5145}

步骤5 merge_fixed：{"op": "merge_fixed", "mode": "cold", "n_blocks": 846, "x_K": [0.8253, 0.4944], "traj": [[0.8259, 0.5107], [0.8264, 0.5271], [0.8273, 0.5473], [0.8279, 0.5658], [0.8282, 0.5844], [0.8283, 0.6006], [0.8287, 0.619], [0.8292, 0.6391]], "consistency_err": 2.384185791015625e-07, "cos": 0.8292, "top1": 0.6391}

步骤5 merge_global：{"op": "merge_global", "mode": "cold", "n_blocks": 846, "x_K": [0.8496, 0.4786], "traj": [[0.85, 0.4841], [0.8501, 0.4857], [0.8502, 0.4896], [0.8503, 0.4936], [0.8504, 0.4978], [0.8503, 0.501], [0.8501, 0.5042], [0.8498, 0.5058]], "consistency_err": 7.152557373046875e-07, "cos": 0.8498, "top1": 0.5058}

步骤5 dct：{"op": "dct", "mode": "cold", "n_blocks": 846, "x_K": [0.8267, 0.9007], "traj": [[0.8345, 0.9319], [0.8423, 0.9551], [0.8497, 0.9665], [0.857, 0.9709], [0.864, 0.977], [0.8708, 0.9802], [0.8774, 0.9806], [0.8834, 0.982]], "consistency_err": 4.0531158447265625e-06, "cos": 0.8834, "top1": 0.982}

步骤5 random：{"op": "random", "mode": "cold", "n_blocks": 846, "x_K": [0.7435, 0.8637], "traj": [[0.7501, 0.8696], [0.7642, 0.8873], [0.773, 0.9073], [0.78, 0.9188], [0.7946, 0.9133], [0.8223, 0.9338], [0.8306, 0.9402], [0.8461, 0.947]], "consistency_err": 3.814697265625e-06, "cos": 0.8461, "top1": 0.947}

步骤5 select_fl：{"op": "select_fl", "mode": "cold", "n_blocks": 846, "x_K": [0.7279, 0.4973], "traj": [[0.7327, 0.4975], [0.7374, 0.4978], [0.7421, 0.498], [0.7473, 0.4984], [0.7527, 0.4989], [0.7583, 0.4992], [0.7646, 0.4997], [0.7709, 0.501]], "consistency_err": 0.0, "cos": 0.7709, "top1": 0.501}

步骤5 svd：{"op": "svd", "mode": "cold", "n_blocks": 846, "x_K": [0.8859, 0.9006], "traj": [[0.8924, 0.9181], [0.8981, 0.9312], [0.9032, 0.9436], [0.9078, 0.9548], [0.9118, 0.9613], [0.9153, 0.9668], [0.9181, 0.9696], [0.9201, 0.9718]], "consistency_err": 5.7220458984375e-06, "cos": 0.9201, "top1": 0.9718}

### [步骤5] 验收通过：7个还原指标JSON及张量已生成，一致性误差均小于1e-3。

步骤6 merge_adj：{"name": "ops_merge_adj_cold", "n_sent": 13536, "BLEU4": 35.06, "ROUGE_L": 51.51, "chrF": 48.47, "num_recall": 0.5696, "n_num": 79, "name_recall": 0.4885, "n_name": 2989, "speaker_acc": 0.7296, "speaker_format": 0.0016, "speaker_missing": 0.0752, "speaker_swap": 0.1631, "speaker_other": 0.0304, "n_speaker_swap": 2208}

步骤6 merge_fixed：{"name": "ops_merge_fixed_cold", "n_sent": 13536, "BLEU4": 22.26, "ROUGE_L": 49.65, "chrF": 43.78, "num_recall": 0.519, "n_num": 79, "name_recall": 0.5661, "n_name": 2989, "speaker_acc": 0.7056, "speaker_format": 0.0017, "speaker_missing": 0.0684, "speaker_swap": 0.1574, "speaker_other": 0.0669, "n_speaker_swap": 2130}

步骤6 merge_global：{"name": "ops_merge_global_cold", "n_sent": 13536, "BLEU4": 38.39, "ROUGE_L": 54.46, "chrF": 52.17, "num_recall": 0.6835, "n_num": 79, "name_recall": 0.6119, "n_name": 2989, "speaker_acc": 0.7852, "speaker_format": 0.0015, "speaker_missing": 0.0844, "speaker_swap": 0.1067, "speaker_other": 0.0223, "n_speaker_swap": 1444}

步骤6 dct：{"name": "ops_dct_cold", "n_sent": 13536, "BLEU4": 47.0, "ROUGE_L": 73.5, "chrF": 64.43, "num_recall": 0.7848, "n_num": 79, "name_recall": 0.6765, "n_name": 2989, "speaker_acc": 0.7799, "speaker_format": 0.0034, "speaker_missing": 0.0854, "speaker_swap": 0.0836, "speaker_other": 0.0477, "n_speaker_swap": 1131}

步骤6 random：{"name": "ops_random_cold", "n_sent": 13536, "BLEU4": 41.06, "ROUGE_L": 67.03, "chrF": 58.58, "num_recall": 0.6329, "n_num": 79, "name_recall": 0.5858, "n_name": 2989, "speaker_acc": 0.6285, "speaker_format": 0.0034, "speaker_missing": 0.0799, "speaker_swap": 0.0765, "speaker_other": 0.2117, "n_speaker_swap": 1035}

执行编排补充：新增 logs/ops_run_1_3.sh、logs/ops_run_4_7.sh 与 logs/ops_finalize.py，仅负责逐步启动既定命令、检查停止条件、汇总JSON和核对主实验文件SHA256；不实现或改动算子、网络、采样、训练损失及超参数。实验源码层面的变动仅为前文所列缺失预计算驱动和冒烟输出隔离，这两处改动后已重跑两项测试并通过。7个真实模型全部使用 steps=15000、bs=256、lr=0.0003，无OOM重试或超参数变更。

步骤6 select_fl：{"name": "ops_select_fl_cold", "n_sent": 13536, "BLEU4": 44.26, "ROUGE_L": 52.74, "chrF": 53.25, "num_recall": 0.6962, "n_num": 79, "name_recall": 0.5139, "n_name": 2989, "speaker_acc": 0.5943, "speaker_format": 0.003, "speaker_missing": 0.0816, "speaker_swap": 0.1297, "speaker_other": 0.1914, "n_speaker_swap": 1755}

步骤6 svd：{"name": "ops_svd_cold", "n_sent": 13536, "BLEU4": 57.33, "ROUGE_L": 76.7, "chrF": 71.78, "num_recall": 0.8734, "n_num": 79, "name_recall": 0.9063, "n_name": 2989, "speaker_acc": 0.8596, "speaker_format": 0.0024, "speaker_missing": 0.0955, "speaker_swap": 0.0222, "speaker_other": 0.0202, "n_speaker_swap": 301}

### [步骤6] 7组还原文本解码完成。可选的7组不还原文本解码未运行：优先完成指南规定的还原比较。

步骤 7 中断，退出码 1；后续步骤未执行，见 logs/ops_steps_4_7.log。

步骤7验收辅助脚本首次执行因位于logs目录而无法导入项目ops模块（ModuleNotFoundError）退出，7组训练、评测、解码和作图均已成功完成。这不是实验停止条件。通过设置PYTHONPATH为项目根目录修复执行环境，仅重试验收和结果摘要，不改动任何算子、模型、训练或解码代码，不重复实验。首次退出记录保存在logs/ops_steps_4_7_first_attempt.exit。

### [步骤7] 汇总与最终验收

命令：python summarize_ops.py；python logs/ops_finalize.py。验收：向量、模型、文本指标、逐句实体统计、主实验文件保护检查通过；图表等待视觉复核。

## 结果摘要

1. 按还原后 Top-1 从高到低排序：

| 算子 | 不还原 Top-1 | 还原 Top-1 | 增益（百分点） |
|---|---:|---:|---:|
| dct | 0.9007 | 0.9820 | +8.13 |
| svd | 0.9006 | 0.9718 | +7.12 |
| random | 0.8637 | 0.9470 | +8.33 |
| merge_fixed | 0.4944 | 0.6391 | +14.47 |
| merge_adj | 0.4834 | 0.5145 | +3.11 |
| merge_global | 0.4786 | 0.5058 | +2.72 |
| select_fl | 0.4973 | 0.5010 | +0.37 |

2. 各算子还原增益见上表；最大增益为 merge_fixed：+14.47 个百分点。

3. merge_adj 单层模型 Top-1=0.5145；主实验多层模型=0.5146；相差 -0.01 个百分点。

4. select_fl 与 merge_adj 的还原文本指标（同13536句）：

| 算子 | BLEU-4 | 专名召回 | 换人率 |
|---|---:|---:|---:|
| select_fl | 44.26 | 51.39% | 12.97% |
| merge_adj | 35.06 | 48.85% | 16.31% |

5. 除svd本身外，最接近svd还原Top-1的算子是 dct：0.9820，svd还原为 0.9718，绝对差 0.010200。svd不还原Top-1=0.9006。
超过svd不还原Top-1的还原结果：dct=0.9820, random=0.9470, svd=0.9718。

一致性误差最大值：5.7220459e-06，全部小于1e-3。主实验保护清单中89个文件SHA256均未改变。

可选的不还原文本解码未运行；7组还原解码均完成。

交付核验（2026-11-18T16:07:26.884680+08:00）：全部必需输出存在且非空，曲线视觉检查通过；单元测试、冒烟、基线严格一致、一致性阈值、统一训练设置和模型/文本核验均通过。主实验89个保护文件SHA256全部一致。详细验收为 results/ops/final_validation.json 与 delivery_validation.json。验收脚本导入路径问题已解决并重试成功，未重跑或改变实验。可选7组不还原文本解码未运行。
