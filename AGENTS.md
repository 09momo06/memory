# GPU 使用要求（用户于 2026-11-23 更新）

用户明确要求：以后不再运行任何空闲占卡、显存预留或 GPU 保活任务。此前关于抢卡时预先占用显存、任务结束后恢复 40 GiB 占用的指令已撤销。

仅在实际训练、推理或必要测试时使用 GPU，任务结束后释放。不要启动 gpu_hold.py、gpu_handoff.py、logs/tree_hold.py 或其他具有相同占卡用途的程序；不要执行旧编排脚本中的占卡/恢复占卡步骤。

---

# 当前主线任务导航（2026-12-27 更新）

1. **当前唯一主执行规范**：请直接阅读并严格执行根目录下的 `AGENT_STEP2_TREE_RETRIEVAL_执行书.md`（Step 2：基于压缩潜树的自顶向下 Query 路由与局部斯坦纳子树流扩散还原 `Tree-Routed Selective Flow-DiffAE`）。
2. **新代码与新实验输出位置**：
   - 新增代码统一写在 `improvements/tree_retrieval_v1/`；
   - 运行产物统一写在新的 `runs/tree_retrieval/<NEW_RUN_ID>/`；
   - **直接只读复用**已验证完毕的一阶段资产：`runs/tree_diff/20261224_112747/`（切块与归一化统计）、`runs/tree_diff/20261224_230542/`（`pca.pt`、`kl.pt`、`checkpoints/best_haar_tree.pt`、`checkpoints/det12.pt`）、`runs/tree_diff/20261226_221603/`（`flow_residual_scales.json`、`checkpoints/flow12.pt`）以及本地模型 `/home/wentr/wtr/dmem/.cache/models/sonar_hf/`、`/mnt/disk1/hf_models/bge-m3`、`/mnt/disk1/hf_models/Llama-3.1-8B-Instruct`（无需重跑 Stage 1 或 Stage 2 主干！）；
   - Python 环境统一使用 `/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`。
3. **历史归档与前序阶段保护**：
   - `data/`、`archive_20261215/`、`improvements/dlm_tree_v1/`、`improvements/tree_diff_v1/`、`improvements/tree_diff_v1_1/`、`improvements/tree_diff_v1_2/`、`improvements/tree_diff_v1_2b/` 及所有既有 `runs/` 子目录（含 `20261224_230542` 与 `20261226_221603`）均为只读保护资产，**不要修改、覆盖或删除其中的文件**。
