# v1.2 训练关卡停止报告

运行 20261216_165741。Phase A quality gate failed. Phase B not started.

本次未开展 LoCoMo 问答或增量评测。以下指标均来自已执行的阶段。

## 证据保留与寒暄池

| sentences | kept | removed_rate | evidence | evidence_kept | retention | unique_retention | events | chitchat_pool_count | passed |
|---|---|---|---|---|---|---|---|---|---|
| 13536 | 13530 | 0.00044326 | 8065 | 8063 | 0.99975 | 0.99975 | 3682 | 3000 | True |

## 训练关卡

| nll_drop_or_salient_min | pairwise_z_cos_exclusive_max | rouge_l_min | split_leaf_cos_min | route_top2_min |
|---|---|---|---|---|
| 0.15 | 0.65 | 0.18 | 0.7 | 0.4 |

| passed | phase_a | actual_phase_b_steps | phase_b_target | early_time_cap_triggered | threshold | one_step | batch_a | batch_b | precision | salient_min | elapsed_s | nll_drop | salient_nll_drop | pairwise_z_cos | rouge_l | phase_a_pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 否 | 3000 | 0 | 3000 | 否 | 0.15 | 0 | 16 | 64 | bf16 | 0.75 | 2444 | 0.031205 | 0.045691 | 0.020942 | 0.022817 | 否 |

## MSC 固定验证样本

| step | nll | zero_nll | reduction | salient_nll | zero_salient_nll | salient_reduction | salient_min | masked | salient_masked | semantic | rouge_l | blocks | pairwise_z_cos | slot_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 5.9019 | 5.9376 | 0.0060164 | 5.9332 | 5.9263 | -0.0011691 | 0.75 | 9504 | 1655 | 0.57419 | 0.062298 | 200 | 0.2725 | 7.8072 |
| 1000 | 5.7572 | 5.9235 | 0.028066 | 5.8302 | 6.008 | 0.029602 | 0.75 | 9504 | 1655 | 0.47499 | 0.022099 | 200 | 0.042569 | 7.879 |
| 1500 | 5.7717 | 5.8699 | 0.016725 | 5.7247 | 5.8828 | 0.026876 | 0.75 | 9504 | 1655 | 0.4086 | 0.019979 | 200 | 0.073472 | 7.8776 |
| 2000 | 5.7207 | 5.879 | 0.026925 | 5.6579 | 5.8666 | 0.035579 | 0.75 | 9504 | 1655 | 0.39445 | 0.0207 | 200 | 0.03822 | 7.8989 |
| 2500 | 5.7028 | 5.8791 | 0.029984 | 5.6113 | 5.872 | 0.044404 | 0.75 | 9504 | 1655 | 0.47178 | 0.024658 | 200 | 0.01897 | 7.915 |
| 3000 | 5.6962 | 5.8796 | 0.031205 | 5.6118 | 5.8805 | 0.045691 | 0.75 | 9504 | 1655 | 0.48448 | 0.022817 | 200 | 0.020942 | 7.918 |

全词和高显著性词使用相同掩码与零记忆对照。ROUGE-L 使用无明文的 96 词元画布和八步解码。

![masked_nll_drop](figures/masked_nll_drop.png)

![full_mask_rouge_l](figures/full_mask_rouge_l.png)

![pairwise_z_cos](figures/pairwise_z_cos.png)

## MSC 寒暄注入诊断

| n | seed | injection_count | content_gate | social_gate | content_tokens | social_tokens | suppression_ratio | cosine | mean_pool_cosine | gate_scale | gate_bias | baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 42 | 2 | 0.70367 | 0.14286 | 4927 | 3824 | 4.9256 | 0.96089 | 0.97714 | 1.4981 | -0.56087 | uniform mean of nonpadding frozen final hidden states |
