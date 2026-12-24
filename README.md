# dmem：类脑语义关联记忆树与掩码扩散渐进回忆

当前项目主线已收敛至 **「纯前向关联隐向量树压缩 + 预训练掩码扩散语言模型 (Masked DLM) 渐进回忆」**。

## 目录结构

- `AGENT_DLM_TREE_执行书.md`：**交给 Coding Agent (Codex) 执行的完整阶段规范（主入口）**
- `实验指南_回归主线版_20261215.md`：人类可读版研究设计与分阶段实验指南
- `AGENTS.md`：GPU 使用红线与 Agent 目录导航说明
- `data/`：MSC 训练/验证集与 LoCoMo 测试对话、时间戳及 1,986 条 QA 映射数据
- `improvements/`
  - `dlm_tree_v1/`：当前主线代码目录
  - `dmem_dataset_v1/`：LoCoMo QA 与块时间戳映射校验工具（只读）
- `runs/dlm_tree/`：当前主线实验运行输出目录
- `archive_20261215/`：前期历史阶段（SONAR / 7 算子 / PCA / dmem_v3 / a2 / route_probe 等）无损归档目录（详见 `archive_20261215/ARCHIVE_MANIFEST.md`）
