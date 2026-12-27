# GPU 使用要求（用户于 2026-11-23 更新）

用户明确要求：以后不再运行任何空闲占卡、显存预留或 GPU 保活任务。此前关于抢卡时预先占用显存、任务结束后恢复 40 GiB 占用的指令已撤销。

仅在实际训练、推理或必要测试时使用 GPU，任务结束后释放。不要启动 gpu_hold.py、gpu_handoff.py、logs/tree_hold.py 或其他具有相同占卡用途的程序；不要执行旧编排脚本中的占卡/恢复占卡步骤。

---

# 当前主线任务导航（2026-12-26 更新）

1. **当前唯一主执行规范**：请直接阅读并严格执行根目录下的 `AGENT_STEP1_2B_FLOW_SCALE_FIX_执行书.md`（Step 1.2b 收官修复版：修正 Stage 2 残差噪声单维尺度 `÷32` Bug 与 `x_1` 参数化条件流匹配精修）。
2. **新代码与新实验输出位置**：
   - 新增代码统一写在 `improvements/tree_diff_v1_2b/`；
   - 运行产物统一写在新的 `runs/tree_diff/<NEW_RUN_ID>/`；
   - **直接只读复用** `runs/tree_diff/20261224_230542/` 中已验证完毕的 `pca.pt`、`kl.pt`、`trees/`、`linear.json`、Stage 1 最优潜树 `checkpoints/best_haar_tree.pt` 及确定性精修基线 `checkpoints/det12.pt`（无需重跑 Stage 1 或 `det12`！仅重训修正尺度后的 `flow12` 与 `flow6` 并完成评测）；
   - Python 环境统一使用 `/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`。
3. **历史归档与前序阶段保护**：
   - `data/`、`archive_20261215/`、`improvements/dlm_tree_v1/`、`improvements/tree_diff_v1/`、`improvements/tree_diff_v1_1/`、`improvements/tree_diff_v1_2/` 及所有既有 `runs/` 子目录（含 `20261224_230542`）均为只读保护资产，**不要修改、覆盖或删除其中的文件**。
