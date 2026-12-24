# 运行环境

已有实验使用 Python 3.10、PyTorch 2.6.0+cu124、fairseq2 0.4.6、sonar-space 0.4.0。
`packages.freeze.txt` 是整理时现有环境的完整版本快照，不是跨平台一键安装清单。
fairseq2n 的构建必须匹配 PyTorch/CUDA；SONAR 还需要 libsndfile 和模型权重。

本机 `source env.sh` 优先复用已安装的 dmem Python 和 SONAR 缓存；没有复制整个
conda 环境、下载缓存和 SONAR 预训练权重。数据、实验模型和 PCA 结果均为本目录内的真实副本。
迁移时先准备上述运行环境，设置 `PCA_PYTHON=/新环境/bin/python`，并提供 SONAR 缓存，
或在联网环境首次解码时下载。`PCA_SONAR_CACHE` 可指定原项目 `.cache` 同结构的缓存目录。
仅运行向量训练/评测和单测不需要 SONAR 解码模型。
