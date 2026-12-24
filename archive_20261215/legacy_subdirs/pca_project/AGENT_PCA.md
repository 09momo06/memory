# PCA 专用运行指南

本目录只维护 PCA 实验。先阅读 `AGENTS.md`、`README.md`、`docs/PCA方案.md` 和 `docs/实验结果.md`。
历史实验已经完成，用户只要求整理时，不要重启训练或解码。

## 运行约束

1. 不运行任何占卡、显存预留、GPU 保活脚本。只在实际计算期间用卡。
2. 使用指定的可用 GPU，不碰其他人的进程；`env.sh` 不默认指定卡号。
3. `ckpt/pca/`、`results/pca/`、`logs/` 是历史结果，复现写到独立 `runs/`。
4. 保持原训练定义；若修改方法，另建实验目录，并记录代码、参数、指标及相应核验。
5. 不因历史 Top-1 数值高而宣称文本事实无损。语义主指标是配对原始 SONAR 余弦。

## 快速入口

```bash
bash run_experiments.sh test          # CPU 单测
bash run_experiments.sh single 0      # 卡 0；单层训练、向量评测和 none/cold 文本评测
bash run_experiments.sh multi 0       # 卡 0；多层训练、树评测与 m1/m4 文本评测
bash run_experiments.sh all 0         # 顺序执行单层和多层
```

默认 30000 步，脚本前台执行。`runs/时间_阶段/` 收录本次模型、结果与运行日志；
脚本正常退出后才算完成。训练结束前不能对尚未写完的模型启动后续评测。

## 手动入口

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=0         # 先确认该卡可用
mkdir -p runs/manual/results runs/manual/ckpt

# 已打包拟合参数与多层训练节点，无需重复生成；需要重建时：
python pca_mem.py data/train_emb.npy runs/manual/pca.npz
# 若要使用新拟合参数，先另建数据目录并以 --data 指向它，避免覆盖历史数据。

python pca_baseline.py --results runs/manual/results
python train_pca.py --steps 30000 --out runs/manual/ckpt/single.pt
python eval_pca.py --mode none --results runs/manual/results
python eval_pca.py --mode cold --ckpt runs/manual/ckpt/single.pt --results runs/manual/results
python decode_eval.py --src runs/manual/results/restored_pca_cold.pt --name pca_cold --results runs/manual/results

python train_pca.py --multilevel --steps 30000 --out runs/manual/ckpt/multi.pt
python eval_tree_pca.py --mode none --results runs/manual/results
python eval_tree_pca.py --mode cold --ckpt runs/manual/ckpt/multi.pt --results runs/manual/results
python decode_eval.py --src runs/manual/results/restored_pca_cold_chain_m1.pt --name pca_cold_chain_m1 --results runs/manual/results
python decode_eval.py --src runs/manual/results/restored_pca_cold_chain_m4.pt --name pca_cold_chain_m4 --results runs/manual/results
```

## 验收口径

- PCA 基正交、特征值降序、坐标变换往返误差通过单测；压缩掩码嵌套。
- 全部单层测试为 846 块/13536 句；树为 208 组、每个叶子 3328 句。
- Cold 的保留坐标最大误差小于 1e-3，各叶子结果不能完全相同。
- 同组树单层参考与全部 846 块属于不同查询子集，不能要求两者汇总分数完全相等。
- 当前多层训练是独立节点混合，不能称为完整树端到端训练。
- 本机已安装环境可复用；迁移说明在 `environment/README.md`。
