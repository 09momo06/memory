# 关联记忆树与渐进回忆 v1.1

运行 `20261216_111341`。训练只用 MSC，问答评测只用 LoCoMo。随机种子为 42。Phase A 完成 2000 步，Phase B 及一步对照均完成 2500 步。问答使用只读 Qwen2.5-7B-Instruct，零温贪心解码，最多生成 64 个新 token。

## 五项实测结论

**Q1　压缩内去寒暄。** msc_valid 上实词平均门控高于寒暄词，注入稳定度高于均值池化基线 （差值 +0.0071737）。locomo 上实词平均门控高于寒暄词，注入稳定度高于均值池化基线 （差值 +0.0069688）。门控含信息量先验，稳定度与均值池化的差异不能单独归因于一致性损失。

**Q2　关联树与机械链。** 4 vs 2 在类别 1–4 的 F1 差为 +0.0000，95% 区间 [-0.0002, +0.0003]（区间含零）。

**Q3　扩散与一步解码。** 4 vs 3 在类别 1–4 的 F1 差为 -0.0018，95% 区间 [-0.0039, -0.0002]（下降）。该比较同时改变分裂头和文本解码。表 3 单独改变文本去噪步数。

**Q4　定位与多尺度回忆。** 组 4 与组 5 的证据覆盖率分别为 0.84% 和 1.90%。组 5 可额外读取同父兄弟。定位指标不代表恢复了正确事实，文末保留宏观印象和逐步显影原文。

**Q5　同父兄弟联合回忆。** 静态评测中，5 vs 4 在类别 1 的 F1 差为 +0.0000，95% 区间 [+0.0000, +0.0000]（区间含零）。5 vs 4 在类别 2 的 F1 差为 +0.0000，95% 区间 [+0.0000, +0.0000]（区间含零）。流式评测中，stream5 vs stream4 在类别 1 的 F1 差为 +0.0000，95% 区间 [+0.0000, +0.0000]（区间含零）。stream5 vs stream4 在类别 2 的 F1 差为 +0.0000，95% 区间 [+0.0000, +0.0000]（区间含零）。

## 表 1A　寒暄清理与黄金证据保留

| removed_rate | retention | unique_retention | pool_n |
|---|---|---|---|
| 0.00044326 | 0.99975 | 0.99975 | 3000 |

重复计数和去重证据保留率均须达到 98%，MSC 训练寒暄池须至少含 500 条。清理率记录为实测值。

## 表 1B　压缩内去寒暄及训练关卡

| split | n | content_gate | social_gate | suppression_ratio | cosine | mean_pool_cosine | cosine_delta |
|---|---|---|---|---|---|---|---|
| msc_valid | 200 | 0.65288 | 0.14229 | 4.5885 | 0.98622 | 0.97905 | 0.0071737 |
| locomo | 200 | 0.65207 | 0.13593 | 4.7972 | 0.98145 | 0.97448 | 0.0069688 |

每个评测集取 200 块，每块注入两句 MSC 训练寒暄。抑制比为实词与寒暄词的平均门控之比。

| nll_drop | salient_nll_drop | actual_phase_b_steps | early_time_cap_triggered |
|---|---|---|---|
| 0.1363 | 0.25315 | 2500 | 否 |

Phase A 的全词或高显著词掩码 NLL 相对零记忆基线降幅至少一项达到 12%。

验证每次使用相同的 200 个 MSC 块、掩码位置和噪声水平。块内归一化信息量至少 0.75 的词元计入高显著性子集。

| step | nll | zero_nll | reduction | salient_nll | zero_salient_nll | salient_reduction | salient_min | masked | salient_masked | semantic | rouge_l | blocks | slot_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 3.4569 | 3.8744 | 0.10775 | 4.9562 | 6.0947 | 0.18679 | 0.75 | 6489 | 1022 | 0.4591 | 0.0072145 | 200 | 7.8236 |
| 1000 | 3.4068 | 3.8744 | 0.12068 | 4.7798 | 6.0947 | 0.21574 | 0.75 | 6489 | 1022 | 0.69623 | 0.025446 | 200 | 7.8366 |
| 1500 | 3.3528 | 3.8744 | 0.13463 | 4.5865 | 6.0947 | 0.24745 | 0.75 | 6489 | 1022 | 0.67404 | 0.020787 | 200 | 7.843 |
| 2000 | 3.3463 | 3.8744 | 0.1363 | 4.5518 | 6.0947 | 0.25315 | 0.75 | 6489 | 1022 | 0.66208 | 0.024672 | 200 | 7.8442 |

各阶段独立选择当时最大空闲显存的单卡。设备编号为物理编号，空闲显存的单位为 MiB。

| task | index | free_mib | mode |
|---|---|---|---|
| probe | 1 | 81068 | bf16 |
| train | 1 | 81068 | bf16 |
| static | 1 | 81068 | bf16 |
| reader | 1 | 81064 | bf16 |
| reader | 1 | 81064 | bf16 |
| stream | 1 | 81064 | bf16 |
| stream_reader | 1 | 81064 | bf16 |

## 表 2　静态问答与分支 Recall@2

LoCoMo 共 10 段长对话，按映射后的黄金证据计分，包含 1,974 个问题。类别 1–4 使用逐题分数的微平均。类别 5 单列拒答率。空白表示不适用。Recall@2 从两个导航分支的取回事件计算黄金句 ID 的覆盖比例，联合组也包含取回的同父兄弟。语义余弦使用冻结 DLM 的平均隐藏状态，比较回忆文本与黄金证据。

组 0 为闭卷，组 1 与组 2 分别为机械链的一步和扩散解码，组 3 与组 4 分别为关联树的一步和扩散解码，组 5 在组 4 基础上加入联合回忆。Oracle 以冻结 DLM 检索两个未压缩原文块，作为理论上限的原文参照。

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | — | — | 0.012222 | 0.0019621 | 0.012262 | 0.012391 | 0.010731 | 0 | 0.00048077 | 0.0057428 | 0.0067653 | 0.017513 | 0.017852 | 0.91685 |
| 1 | 0.00596 | 0.51259 | 0.001388 | 0.00065402 | 0.001308 | 0.0035587 | 0.002847 | 0 | 0 | 0.010112 | 0.0093633 | 0.00026487 | 0.00043703 | 1 |
| 2 | 0.0081458 | 0.46127 | 0.00047962 | 0 | 0.00057673 | 0 | 0 | 0 | 0 | 0.0057428 | 0.0057882 | 0.00026487 | 0.00043703 | 1 |
| 3 | 0.011251 | 0.48737 | 0.0023295 | 0.001308 | 0.0022372 | 0.0035587 | 0.002847 | 0 | 0 | 0.010112 | 0.0093633 | 0.0019807 | 0.0021303 | 0.99101 |
| 4 | 0.0084024 | 0.5204 | 0.00050038 | 0 | 0.00044224 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00043514 | 0.00040865 | 0.99551 |
| 5 | 0.018976 | 0.5202 | 0.00062495 | 0 | 0.00056682 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00066216 | 0.00063568 | 0.99775 |
| Oracle | 0.3458 | 0.89452 | 0.2035 | 0.082407 | 0.19705 | 0.14308 | 0.13188 | 0.056801 | 0.055433 | 0.057814 | 0.055949 | 0.29514 | 0.28786 | 0.8427 |

## 原始生成质量与局限

固定长度显影保留了原始结束符。下表统计每条回忆中 `<|endoftext|>` 的平均次数、出现至少两次的比例，类别 1–4 的 fact_abstention 使用类别 5 的同一拒答判定，忽略大小写和末尾标点并接受同义拒答。literal_abstention 只计算逐字匹配 `Insufficient information` 的比例，带句号不计入。组 4 和组 5 的归一化拒答率分别为 99.67% 和 99.61%。这些符号随原文传给 Reader。语义向量只编码前 192 个词元，重复符号可能挤占有效内容。本轮没有独立去符号对照，无法量化它们对分数的因果影响。

| group | n | mean_end_tokens | repeated_end_rate | fact_abstention | literal_abstention |
|---|---|---|---|---|---|
| 1 | 1974 | 105.33 | 1 | 0.99411 | 0 |
| 2 | 1974 | 173.06 | 1 | 0.99411 | 0 |
| 3 | 1974 | 127.44 | 1 | 0.99346 | 0 |
| 4 | 1974 | 168.46 | 1 | 0.99673 | 0 |
| 5 | 1974 | 282.54 | 1 | 0.99608 | 0 |
| stream4 | 1974 | 168.71 | 1 | 0.99738 | 0 |
| stream5 | 1974 | 282.59 | 1 | 0.99542 | 0 |

## 配对比较与科学验收

F1 差按同题配对计算，按对话进行 10,000 次自助抽样，给出 95% 区间。区间含零的比较未确认差异。增益与下降均按 F1 原始方向报告。

| compare | category | delta | ci_low | ci_high | verdict |
|---|---|---|---|---|---|
| 4 vs 2 | 1–4 | 2.0763e-05 | -0.00021687 | 0.00026653 | 区间含零 |
| 4 vs 3 | 1–4 | -0.0018291 | -0.0038978 | -0.00020659 | 下降 |
| 5 vs 4 | 1–4 | 0.00012458 | -0.0002588 | 0.0006689 | 区间含零 |
| 5 vs 4 | 1 | 0 | 0 | 0 | 区间含零 |
| 5 vs 4 | 2 | 0 | 0 | 0 | 区间含零 |
| stream5 vs stream4 | 1–4 | 0.00014534 | 0 | 0.00045819 | 区间含零 |
| stream5 vs stream4 | 1 | 0 | 0 | 0 | 区间含零 |
| stream5 vs stream4 | 2 | 0 | 0 | 0 | 区间含零 |
| 4 vs 0 | 1–4 | -0.011721 | -0.015634 | -0.0087477 | 下降 |
| 5 vs 0 | 1–4 | -0.011597 | -0.015514 | -0.0086964 | 下降 |
| 2 vs 0 | 1–4 | -0.011742 | -0.015562 | -0.0090111 | 下降 |
| 3 vs 0 | 1–4 | -0.009892 | -0.012691 | -0.0079511 | 下降 |
| 5 vs 3 | 1–4 | -0.0017045 | -0.0037937 | -3.5089e-20 | 下降 |
| 5 vs 2 | 1–4 | 0.00014534 | -0.00020965 | 0.00064788 | 区间含零 |

同预算内部消融排序未达到预设方向。

| comparison | delta | passed |
|---|---|---|
| 4 vs 2 | 2.0763e-05 | 是 |
| 4 vs 3 | -0.0018291 | 否 |
| 5 vs 2 | 0.00014534 | 是 |
| 5 vs 3 | -0.0017045 | 否 |
| 2 vs 0 | -0.011742 | 否 |
| 3 vs 0 | -0.009892 | 否 |

## 表 3　扩散步数与合并深度

组名的 k 为文本去噪步数，d 为合并深度。深度 1、2、3 分别对应 2×、4×、8× 合并。

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5_k1 | 0.018976 | 0.487 | 0.00050038 | 0 | 0.00043601 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00043514 | 0.0003973 | 0.99551 |
| 5_k2 | 0.018976 | 0.5388 | 0.00040695 | 0 | 0.00034881 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00026487 | 0.00023838 | 0.99551 |
| 5_k4 | 0.018976 | 0.48354 | 0.00040695 | 0 | 0.00034881 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00026487 | 0.00023838 | 0.99775 |
| 5 | 0.018976 | 0.5202 | 0.00062495 | 0 | 0.00056682 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00066216 | 0.00063568 | 0.99775 |

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2_d1 | 0.013237 | 0.46411 | 0.00050038 | 0 | 0.00067016 | 0.00050839 | 0.00050839 | 0 | 0 | 0.0044944 | 0.0057882 | 0.00026487 | 0.00043703 | 1 |
| 2_d2 | 0.0098415 | 0.47352 | 0.00040695 | 0 | 0.00045782 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00026487 | 0.00043703 | 1 |
| 2 | 0.0081458 | 0.46127 | 0.00047962 | 0 | 0.00057673 | 0 | 0 | 0 | 0 | 0.0057428 | 0.0057882 | 0.00026487 | 0.00043703 | 1 |
| 4_d1 | 0.012518 | 0.43937 | 0.0012119 | 0.00065402 | 0.0013228 | 0 | 0 | 0 | 0 | 0.0070873 | 0.0073698 | 0.0014568 | 0.0016289 | 0.99551 |
| 4_d2 | 0.010164 | 0.51907 | 0.00040695 | 0 | 0.00045782 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00026487 | 0.00043703 | 1 |
| 4 | 0.0084024 | 0.5204 | 0.00050038 | 0 | 0.00044224 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00043514 | 0.00040865 | 0.99551 |
| 5_d1 | 0.025456 | 0.4259 | 0.0012478 | 0.00065402 | 0.0011897 | 0.00050839 | 0.00050839 | 0 | 0 | 0.0044944 | 0.0037453 | 0.001627 | 0.0016005 | 0.99326 |
| 5_d2 | 0.020469 | 0.52123 | 0.00040695 | 0 | 0.00034881 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00026487 | 0.00023838 | 0.99775 |
| 5 | 0.018976 | 0.5202 | 0.00062495 | 0 | 0.00056682 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00066216 | 0.00063568 | 0.99775 |

![扩散步数](figures/fig1_diffusion_steps_curve.png)

![压缩深度](figures/fig2_compression_depth_tradeoff.png)

## 表 4　流式增量写入与问答

冻结参数，单次写入沿受影响路径纯前向重算。agreement 为逐题答案字符串与对应静态组完全一致的比例。变化量以对应静态组为基线。

| inserts | mean_ms | p95_ms | max_merges |
|---|---|---|---|
| 3428 | 33.069 | 39.916 | 3 |

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention | agreement | f1_change | cat1_f1_change | cat2_f1_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stream4 | 0.0087802 | 0.51068 | 0.00040695 | 0 | 0.00034881 | 0 | 0 | 0 | 0 | 0.0044944 | 0.0037453 | 0.00026487 | 0.00023838 | 1 | 0.99696 | -9.3432e-05 | 0 | 0 |
| stream5 | 0.015121 | 0.50809 | 0.00055229 | 0 | 0.00051759 | 0 | 0 | 0 | 0 | 0.0069913 | 0.0066449 | 0.00026487 | 0.00023838 | 1 | 0.99493 | -7.2669e-05 | 0 | 0 |

## 联合回忆原样案例

共有 1529 个符合条件的实测轨迹，其中联合回忆 F1 为零 1526 个，低于单点 1 个，高于单点 1 个。同一问题优先展示两个直接同父叶子的轨迹。案例先纳入可用的零分及退步案例，再纳入增益案例，其余按记录顺序选取。

### c00_q000

~~~~text
qid
c00_q000
conv
0
category
2
f1
0.0
single_f1
0.0
question
When did Caroline go to the LGBTQ support group?
original
["Caroline: Hey Mel! Good to see you!\nCaroline: How have you been?\nMelanie: Hey Caroline! Good to see you!", "Melanie: Talk to you soon!"]
root
["[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 6 July 2023] [Session Date: 23 August 2023] [Session Date: 14 August 2023] [Session Date: 17 August 2023] [Session Date: 15 July 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like pets.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a to<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
7 May 2023
~~~~

### c00_q001

~~~~text
qid
c00_q001
conv
0
category
2
f1
0.0
single_f1
0.0
question
When did Melanie paint a sunrise?
original
["Melanie: Hey, Caroline! Nice to hear from you!\nMelanie: Love the necklace, any special meaning to it?\nCaroline: Thanks, Melanie! This necklace is super special to me - a gift from my grandma in my home country, Sweden.", "Melanie: We even went on another camping trip in the forest.\nCaroline: Awesome, Mel! Family support's huge.\nCaroline: What else do you guys like doing together?\nMelanie: We enjoy hiking in the mountains and exploring forests."]
root
["[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 6 July 2023] [Session Date: 23 August 2023] [Session Date: 14 August 2023] [Session Date: 17 August 2023] [Session Date: 15 July 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like a.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
2022
~~~~

### c07_q059

~~~~text
qid
c07_q059
conv
7
category
4
f1
0.0
single_f1
0.14285714285714285
question
What do Deborah and her husband do together?
original
["Jolene: Stay safe!", "Jolene: Wow, those flowers are beautiful!\nJolene: What type are they?\nJolene: It looks so peaceful there."]
root
["[Session Date: 9 February 2023] [Session Date: 22 February 2023] [Session Date: 9 July 2023] [Session Date: 20 September 2023] [Session Date: 8 September 2023] [Session Date: 12 September 2023] [Session Date: 17 September 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 19 August 2023] [Session Date: 21 August 2023] [Session Date: 24 August 2023] [Session Date: 15 September 2023] [Session Date: 30 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like music.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a to<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
They are traveling together.
gold
play detective games together, spend time outdoors and explore nature
~~~~

### c00_q114

~~~~text
qid
c00_q114
conv
0
category
4
f1
0.3333333333333333
single_f1
0.0
question
What do sunflowers represent according to Caroline?
original
["Caroline: I might try it sometime!\nCaroline: Check out this piece I made!\nMelanie: Wow, Caroline! This painting is awesome.", "Caroline: It inspired me to make some art.\nMelanie: That's awesome, Caroline! You drew it?\nMelanie: What does it mean to you?\nCaroline: Thanks, Melanie! Yeah, I drew it."]
root
["[Session Date: 28 August 2023] [Session Date: 13 October 2023] [Session Date: 13 September 2023] [Session Date: 20 October 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like a.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Love and admiration.
single_prediction
Insufficient information.
gold
warmth and happiness
~~~~

### c00_q002

~~~~text
qid
c00_q002
conv
0
category
3
f1
0.0
single_f1
0.0
question
What fields would Caroline be likely to pursue in her educaton?
original
["Melanie: Especially after the accident, I've thought a lot about how much I need them.\nMelanie: They mean the world to me and I'm so thankful to have them.\nMelanie: Thankfully, they enjoyed the Grand Canyon a lot!", "Caroline: The kids look so cute, Mel!\nCaroline: I bet they bring lots of joy.\nCaroline: How did they handle the accident?\nMelanie: Thanks! They were scared but we reassured them and explained their brother would be OK. They're tough kids.\nCaroline: Kids are amazingly resilient in tough situations.\nCaroline: They have an amazing ability to bounce back.\nMelanie: They're really amazing. Wish I was that resilient too.\nMelanie: But they give me the strength to keep going.\nCaroline: Our loved ones give us strength to tackle any challenge - it's amazing!"]
root
["[Session Date: 28 August 2023] [Session Date: 13 October 2023] [Session Date: 20 October 2023] [Session Date: 13 September 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 9 June 2023] [Session Date: 15 July 2023] [Session Date: 20 July 2023] [Session Date: 6 July 2023] [Session Date: 28 August 2023] [Session Date: 12 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like music.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a to<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
Psychology, counseling certification
~~~~

### c00_q003

~~~~text
qid
c00_q003
conv
0
category
1
f1
0.0
single_f1
0.0
question
What did Caroline research?
original
["Melanie: Hey, Caroline! Nice to hear from you!\nMelanie: Love the necklace, any special meaning to it?\nCaroline: Thanks, Melanie! This necklace is super special to me - a gift from my grandma in my home country, Sweden.", "Melanie: We even went on another camping trip in the forest.\nCaroline: Awesome, Mel! Family support's huge.\nCaroline: What else do you guys like doing together?\nMelanie: We enjoy hiking in the mountains and exploring forests."]
root
["[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 6 July 2023] [Session Date: 23 August 2023] [Session Date: 14 August 2023] [Session Date: 17 August 2023] [Session Date: 15 July 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like a.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
Adoption agencies
~~~~

### c00_q004

~~~~text
qid
c00_q004
conv
0
category
1
f1
0.0
single_f1
0.0
question
What is Caroline's identity?
original
["Melanie: It's great to have a supporter!\nCaroline: No worries, Mel! Your friendship means so much to me. Enjoy your day!", "Melanie: Great chatting with you!\nMelanie: Feel free to reach out any time."]
root
["[Session Date: 6 July 2023] [Session Date: 23 August 2023] [Session Date: 14 August 2023] [Session Date: 17 August 2023] [Session Date: 15 July 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like music.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a to<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
Transgender woman
~~~~

### c00_q005

~~~~text
qid
c00_q005
conv
0
category
2
f1
0.0
single_f1
0.0
question
When did Melanie run a charity race?
original
["Melanie: Hey, Caroline! Nice to hear from you!\nMelanie: Love the necklace, any special meaning to it?\nCaroline: Thanks, Melanie! This necklace is super special to me - a gift from my grandma in my home country, Sweden.", "Melanie: We even went on another camping trip in the forest.\nCaroline: Awesome, Mel! Family support's huge.\nCaroline: What else do you guys like doing together?\nMelanie: We enjoy hiking in the mountains and exploring forests."]
root
["[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 6 July 2023] [Session Date: 23 August 2023] [Session Date: 14 August 2023] [Session Date: 17 August 2023] [Session Date: 15 July 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like a.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
The sunday before 25 May 2023
~~~~

### c00_q006

~~~~text
qid
c00_q006
conv
0
category
2
f1
0.0
single_f1
0.0
question
When is Melanie planning on going camping?
original
["Caroline: Wow, Mel, you're amazing!\nCaroline: Volunteering and making a difference- it's so heartwarming.\nCaroline: You're an inspiration to us all!", "Caroline: It made me remember how essential it is to be kind and show support.\nMelanie: That sounds great, Caroline.\nMelanie: Volunteering is a great way to meet people."]
root
["[Session Date: 20 July 2023] [Session Date: 28 August 2023] [Session Date: 20 October 2023] [Session Date: 13 October 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 8 May 2023] [Session Date: 15 July 2023] [Session Date: 9 June 2023] [Session Date: 13 October 2023] [Session Date: 25 May 2023] [Session Date: 27 June 2023] [Session Date: 20 October 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like a.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
June 2023
~~~~

### c00_q007

~~~~text
qid
c00_q007
conv
0
category
1
f1
0.0
single_f1
0.0
question
What is Caroline's relationship status?
original
["Melanie: It's great to have a supporter!\nCaroline: No worries, Mel! Your friendship means so much to me. Enjoy your day!", "Melanie: Great chatting with you!\nMelanie: Feel free to reach out any time."]
root
["[Session Date: 6 July 2023] [Session Date: 23 August 2023] [Session Date: 14 August 2023] [Session Date: 17 August 2023] [Session Date: 15 July 2023] [Session Date: 25 August 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>", "[Session Date: 8 May 2023] [Session Date: 20 October 2023] [Session Date: 25 August 2023] [Session Date: 27 June 2023] [Session Date: 15 July 2023] They are traveling.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>"]
parent
They like music.<|eot_id|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step1
Samuel:: I________________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step2
Samuel:: I________________________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step4
Samuel:: I________________________________<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
step8
Samuel:: I love a to<|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|><|endoftext|>
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
Single
~~~~
