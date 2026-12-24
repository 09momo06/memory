# SVD 不平衡树端到端训练

本目录为新增实现。原 `ops.py`、`ops_model.py`、`tree_ops.py`、`train_ops.py` 及已有数据、模型、结果均不修改。复用原 SVD 算子和 RestorerP；只训练原来的不平衡树，不包含平衡树训练。

## 方法

4个连续、同对话的16句块构成一棵树：

```text
z1=C(m1), z2=C(m2), z3=C(m3), z4=C(m4)
c1=[z1;z2]
c2=[C(c1);z3]
root=[C(c2);z4]   # 16个向量，不再压缩root
```

还原路径为 `root -> c2_hat(level=2) -> c1_hat(level=1) -> m1..m4_hat(level=0)`。每节点完整执行8步Cold采样；没有用原始孩子坐标替换上层预测，没有detach或截断父子梯度。叶子预测直接依赖上层误差，最终叶子损失可反传至两层祖先。

训练目标：四个叶子等权平均，每个叶子的损失为标准化空间的MSE加`1-cosine`。默认不额外加入随机t的单节点辅助损失，训练中的cosine项仍在标准化空间计算；选模的语义相似度在反标准化SONAR空间计算，两者口径分别记录。训练保留原网络dropout，验证关闭dropout。

验证用MSC `valid`的完整不平衡树、完整8步Cold采样；对每个还原句向量和其对应的原句向量先反标准化（向量×sigma+mu），再直接计算余弦相似度。checkpoint按四叶等权平均余弦相似度`mean_cos`选择，同分时选叶子损失更小者；同时记录m1..m4的`cos`、最旧两叶`oldest_pair_cos`及局部压缩坐标一致性误差。不使用Top-1或检索候选池。

这个连续指标评价的是SONAR句向量语义相似度，不是解码文字后重新编码的相似度。余弦值不等于正确率，也不保证人名、数字和否定关系完全正确。验证不读取LoCoMo test；后续test只用于最终评测。

注意：局部一致性仍是对“上层传入的坐标”保持一致，不能自动纠正这些坐标中的错误。该实现通过最终叶子监督优化祖先输出，没有改变原来的Cold约束。

## 数据与存储

自动从`train_x.npy/train_meta.npy`及`valid_x.npy/valid_meta.npy`选择起始块编号可被4整除的四个连续块，严格检查对话一致和块编号连续。当前真实数据为train 4609组、valid 135组。这里统计的是四块树，与旧训练的三块上层节点14641条口径不同。

复用原CPU `tree_ops.comp('svd', ...)`构造叶子和两个上层节点；独立缓存root、6个节点的B和完整P日程，全部float32，以匹配原树评测。缓存位于`data/svd_chain_v1/`，由原始X、meta、编码源码的SHA256及组选择参数确定身份。完成后才发布缓存，已有原始数组和`data/ops`均只读。

保存完整B/P仍有附加信息开销，本实现没有解决SVD日程的存储优化问题。

## 执行

从项目根目录、独立`dmem`环境运行。显式选择一张当前可用GPU；不要直接使用历史卡号，也不要启动占卡程序。

```bash
export CUDA_VISIBLE_DEVICES=<当前选定的一张GPU>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nohup python -m svd_chain.train \
  --init ckpt/ops_tree/svd.pt \
  --steps 30000 --bs 4 --accum 4 --lr 1e-4 \
  --run-dir results/svd_chain_v1 \
  > logs/svd_chain_v1.log 2>&1 &
```

`--init`仅加载模型权重，不继承旧优化器/调度器状态；省略则从头训练。所有正式默认网络参数与原RestorerP一致（宽512、6层、3层级）。学习率采用AdamW + cosine decay。一次更新默认16棵树（4棵/微批×4次梯度累积），实际每棵包含4个叶子；短批次按样本数加权。不能将此batch size或训练耗时与旧的单节点一步训练直接等同。

默认开启activation checkpointing，以重计算换显存，不截断跨步或跨层梯度。仍可能需要根据显存降低`--bs`并相应提高`--accum`。可选`--amp`仅让神经网络forward用bf16，投影和Cold更新保持float32；验证始终float32。不自动改变超参数。

每次必须使用不存在的`--run-dir`，避免覆盖。程序保留初始化模型的整树验证结果作为step=0候选，因此新训练变差时不会覆盖更好的初始候选。step表示已完成的优化器更新次数。

输出：
- `best.pt`：整树验证选出的最佳权重，默认架构可由原`load_model_p`加载。
- `config.json`：配置、源码/初始化权重/数据缓存/归一化统计的来源校验值。
- `baseline.json`、`initial_validation.json`、`best_validation.json`。
- `training_log.json`：逐次验证、叶子指标、梯度范数、学习率。
- `completed.json`：训练结束信息；中断时此前checkpoint和日志仍保留。当前不支持优化器状态断点续训。

原`eval_tree_ops.py`可加载默认架构新checkpoint，但会评估全部三种结构；训练与选模始终仅使用不平衡树。如需只评不平衡树，可使用本模块的`restore_chain`接口另写评测入口。`--width/--layers`的小配置仅供CPU冒烟测试，不能用原默认架构加载器直接加载。

## 验证

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m svd_chain.test_training
```

测试覆盖原始树推理数值一致、m1损失经过两个祖先的梯度、真实上层预测作为下层输入、带dropout的checkpoint梯度一致、对话边界、整树语义相似度选模、反标准化和短批次加权以及缓存失效。正式训练尚需真实GPU显存/吞吐验证，测试通过不代表模型效果已经改善。
