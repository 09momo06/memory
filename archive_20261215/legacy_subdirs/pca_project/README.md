# PCA 记忆压缩与还原实验

本文件夹独立收录 PCA 算子的方案、代码、输入数据、训练模型、实验结果、日志和真实文本示例。
不包含其他算子的对比实验。原项目保留；这里的数据和模型都是实际副本，没有数据软链接。

## 建议阅读顺序

1. [PCA 方案](docs/PCA方案.md)：坐标变换、压缩布局、不平衡树、网络与训练方式。
2. [实验结果](docs/实验结果.md)：单层、多层与文本指标，数据范围及局限。
3. [64 句完整例子](results/pca/root64_example_20261125/comparison_64.md)：原文、直接展开、网络还原。
4. [精选文本例子](results/pca/text_examples_20261125/examples.md)：单层和深层的逐句对照。
5. [运行指南](AGENT_PCA.md)：测试、复现、迁移及输出位置。

## 文件布局

| 位置 | 内容 |
|---|---|
| `pca_mem.py` | PCA 拟合、白化坐标、掩码、压缩/展开和树结构 |
| `pca_model.py` | Transformer 还原网络和 8 步 Cold 采样 |
| `train_pca.py` | 单层或 0/1/2 层节点混合训练 |
| `make_tree_pca.py` | 生成多层训练节点 |
| `pca_baseline.py` | PCA 直接展开基线 |
| `eval_pca.py`、`eval_tree_pca.py` | 单层、树结构向量评测 |
| `decode_eval.py`、`entity.py` | SONAR 解码、文本指标和轻量实体指标 |
| `common.py` | 仅公共常量和原实现的 Evaluator |
| `prep_data.py`、`encode.py` | 通用文本预处理和 SONAR 编码/标准化入口 |
| `test_pca.py` | PCA 数学性质、布局、网络和采样测试 |
| `data/` | MSC 训练/验证、LoCoMo 测试文本和向量、PCA 参数及多层节点 |
| `ckpt/pca/` | 已完成的 `single.pt`、`multi.pt` 与训练曲线 |
| `results/pca/` | 原始 JSON、还原向量、完整解码文本、示例、历史验收记录 |
| `results/*ceiling*` | SONAR 不压缩的共同参考上限 |
| `logs/` | PCA 历史拟合、训练、评测和解码日志 |
| `environment/` | 运行环境说明和现有包版本快照 |
| `MANIFEST.json` | 原文件来源、校验值与整理时的适配说明 |
| `PACKAGING_VALIDATION.json` | 本次整理后的独立运行核验 |

## 在本机使用

```bash
cd /home/lj/wtr/dmem/pca_project
bash run_experiments.sh test
```

这只执行 CPU 单测。需要重新训练时，在确认卡可用后指定卡号，例如卡 0：

```bash
bash run_experiments.sh single 0
bash run_experiments.sh multi 0
```

新实验写入独立的 `runs/时间_阶段/`，保留这里收录的历史结果。
训练/向量评测代码和数据不依赖原项目源码；本机运行脚本复用原有 Python 环境及 SONAR 缓存。
迁移到其他服务器还需准备运行环境及 SONAR 权重，见 [环境说明](environment/README.md)。

整理日期：2026-11-27。本次只整理和核验，没有重新训练或解码。
