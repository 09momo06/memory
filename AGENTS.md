# GPU 使用要求（用户于 2026-11-23 更新）

用户明确要求：以后不再运行任何空闲占卡、显存预留或 GPU 保活任务。此前关于抢卡时预先占用显存、任务结束后恢复 40 GiB 占用的指令已撤销。

仅在实际训练、推理或必要测试时使用 GPU，任务结束后释放。不要启动 gpu_hold.py、gpu_handoff.py、logs/tree_hold.py 或其他具有相同占卡用途的程序；不要执行旧编排脚本中的占卡/恢复占卡步骤。

---

# 当前主线任务导航（2026-12-24 更新）

1. **当前唯一主执行规范**：请直接阅读并严格执行根目录下的 `AGENT_STEP1_1_TREE_DIFF_修复执行书.md`（对 Step 1 初版 `20261223_201857` 的同主题多句切块与冷桥接扩散 `Cold-Bridge DiffAE` 精准修正实验）。
2. **新代码与新实验输出位置**：
   - 新增代码统一写在 `improvements/tree_diff_v1_1/`（可复用 `.cache/models/sonar_hf/` 中已下载的 SONAR 模型，无需重复下载）；
   - 运行产物统一写在新的 `runs/tree_diff/<NEW_RUN_ID>/`；
   - Python 环境统一使用 `/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`；
   - `data/` 为共享数据集与预计算 `SONAR` 向量资产（只读复用）。
3. **历史归档与前序阶段保护**：
   - `archive_20261215/`、`improvements/dlm_tree_v1/`、`runs/dlm_tree/`、`improvements/tree_diff_v1/` 以及前序诊断结果 `runs/tree_diff/20261223_201857/` 均为只读备查资产，**不要修改、覆盖或删除其中的文件**。
