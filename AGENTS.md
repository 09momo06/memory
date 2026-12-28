# GPU 使用要求（用户于 2026-11-23 更新）

用户明确要求：以后不再运行任何空闲占卡、显存预留或 GPU 保活任务。此前关于抢卡时预先占用显存、任务结束后恢复 40 GiB 占用的指令已撤销。

仅在实际训练、推理或必要测试时使用 GPU，任务结束后释放。不要启动 gpu_hold.py、gpu_handoff.py、logs/tree_hold.py 或其他具有相同占卡用途的程序；不要执行旧编排脚本中的占卡/恢复占卡步骤。

---

# 当前主线任务导航（2026-12-28 更新）

1. **当前唯一主执行规范**：请直接阅读并严格执行根目录下的 `AGENT_V2_SPLIT_FLOW_DIFF_执行书.md`（v2.0 治本重训版：彻底废除 Stage 1 小树自编码 + Stage 2 叶子修图的两阶段拼接，实现真正的**单扩散模型正向去噪压缩、逆过程加噪还原 `Single-Model Split-Flow Diffusion Tree`**，同时完成 `D = 8 → 1` 深度专名数字突破检验与 `LoCoMo-10` 压缩树检索问答闭环验证）。
2. **新代码与新实验输出位置**：
   - 新增代码统一写在 `improvements/split_flow_v2/`；
   - 运行产物统一写在新的 `runs/split_flow_v2/<NEW_RUN_ID>/`；
   - **只读复用基础数据与参照基线**：`data/`、`runs/tree_diff/20261224_112747/`（切块与归一化统计）、`runs/tree_diff/20261224_230542/`（`pca.pt`、`kl.pt`、`trees/`、`linear.json`）、`runs/tree_diff/20261226_221603/`（`v1.2b` 对照基准）、`runs/tree_retrieval/20261227_190712/`（已缓存的 `bge_*.npy` 与 `Step 2` 旧版对照基准），以及本地模型 `/home/wentr/wtr/dmem/.cache/models/sonar_hf/`、`/mnt/disk1/hf_models/bge-m3`、`/mnt/disk1/hf_models/Llama-3.1-8B-Instruct`；
   - Python 环境统一使用 `/home/wentr/wtr/dmem/.conda/envs/dmem_dlm/bin/python`。
3. **历史归档与前序阶段保护**：
   - `data/`、`archive_20261215/`、`improvements/dlm_tree_v1/`、`improvements/tree_diff_v1*`、`improvements/tree_retrieval_v1/` 及所有既有 `runs/` 子目录均为只读保护资产，**不要修改、覆盖或删除其中的文件**。
