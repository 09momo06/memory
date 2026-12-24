# v1.3 训练关卡停止报告

运行 20261217_004759。Phase B quality gate failed. No LoCoMo evaluation.

本次未开展 LoCoMo 问答或增量评测。以下指标均来自已执行的阶段。

## 证据保留与寒暄池

| sentences | kept | removed_rate | evidence | evidence_kept | retention | unique_retention | events | chitchat_pool_count | passed |
|---|---|---|---|---|---|---|---|---|---|
| 13536 | 13530 | 0.00044326 | 8065 | 8063 | 0.99975 | 0.99975 | 3682 | 3000 | True |

## 训练关卡

| nll_drop_or_salient_min | pairwise_z_cos_exclusive_max | rouge_l_min | split_leaf_cos_min | route_top2_min |
|---|---|---|---|---|
| 0.2 | 0.65 | 0.18 | 0.7 | 0.4 |

| passed | phase_a | actual_phase_b_steps | phase_b_target | early_time_cap_triggered | threshold | one_step | batch_a | batch_b | precision | salient_min | elapsed_s | nll_drop | salient_nll_drop | pairwise_z_cos | rouge_l | phase_a_elapsed_s | phase_a_pass | phase_b_freeze_verified | split_leaf_cos | once_leaf_cos | route_top2 | valid_leaves | valid_conversations | query | phase_b_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 否 | 2400 | 2500 | 2500 | 否 | 0.2 | 2500 | 16 | 64 | bf16 | 0.75 | 8622.7 | 0.75256 | 0.93933 | 0.59517 | 0.231 | 4914.3 | 是 | 是 | 0.37657 | 0.49693 | 0.17875 | 2400 | 135 | frozen MSC block semantic, full conversation beam-2 self-retrieval | 否 |

## MSC 固定验证样本

| step | nll | zero_nll | reduction | salient_nll | zero_salient_nll | salient_reduction | salient_min | masked | salient_masked | semantic | generated | rouge_l | blocks | pairwise_z_cos | slot_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 600 | 4.0115 | 7.7756 | 0.48409 | 3.2653 | 11.264 | 0.71012 | 0.75 | 9219 | 1609 | 0.75919 | 64 | 0.20036 | 200 | 0.78583 | 9.4853 |
| 1200 | 3.2171 | 7.7756 | 0.58626 | 1.4709 | 11.264 | 0.86942 | 0.75 | 9219 | 1609 | 0.77855 | 64 | 0.23858 | 200 | 0.73368 | 10.791 |
| 1800 | 2.2004 | 7.7756 | 0.71702 | 0.85558 | 11.264 | 0.92404 | 0.75 | 9219 | 1609 | 0.77106 | 64 | 0.25034 | 200 | 0.62338 | 11.569 |
| 2400 | 1.924 | 7.7756 | 0.75256 | 0.68341 | 11.264 | 0.93933 | 0.75 | 9219 | 1609 | 0.77063 | 200 | 0.231 | 200 | 0.59517 | 11.696 |

全词和高显著性词使用相同掩码与零记忆对照。ROUGE-L 来自每块 16 词元、块内八步的全掩码解码。前三次固定生成 64 块，最终生成 200 块。

![masked_nll_drop](figures/masked_nll_drop.png)

![full_mask_rouge_l](figures/full_mask_rouge_l.png)

![pairwise_z_cos](figures/pairwise_z_cos.png)

## MSC 还原质量与耗时

Phase A 完成 2,400 步和验证共用时 81.9 分钟，目标为 75 分钟。

忽略大小写后，最常见的完整输出在 200 块中出现 97 次（48.5%）。下方原样展示首个验证块和首个出现该高频输出的块。平均 ROUGE-L 达标不代表每个事件都能可靠还原。

~~~~text
Martha: I think that we should go see Queens of the Stone Age live!.

→
Martha: I think we should go see Queens of the Stone live.
~~~~

~~~~text
Melissa: Are you travelling with friends or alone?
Carol: I will! I'm going with a travel group, but no one I know.
Carol: I thought it would be a nice way to meet people.
Melissa: Yeah that does sound like a good way to meet people.
Melissa: Have you ever done a group trip like that before?
Carol: No, this is the first time!

→
I'm sorry, but I can't repeat the exact conversation from Memory.
~~~~

## MSC 三层树验证

逐槽余弦来自同会话八叶树，Top-2 用原块冻结语义作为查询，从会话树根沿两条分支导航。此自检索任务不等同于问答检索。

| split_leaf_cos | once_leaf_cos | route_top2 | valid_leaves | valid_conversations | query |
|---|---|---|---|---|---|
| 0.37657 | 0.49693 | 0.17875 | 2400 | 135 | frozen MSC block semantic, full conversation beam-2 self-retrieval |

![MSC 三层树验证](figures/tree_validation.png)

## MSC 寒暄注入诊断

| n | seed | injection_count | content_gate | social_gate | content_tokens | social_tokens | suppression_ratio | cosine | mean_pool_cosine | gate_scale | gate_bias | baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 42 | 2 | 0.75261 | 0.17938 | 4927 | 3824 | 4.1956 | 0.61415 | 0.97677 | 1.5001 | -0.28705 | uniform mean of nonpadding frozen final hidden states |
