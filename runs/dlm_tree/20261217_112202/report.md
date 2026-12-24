# 关联记忆树与渐进回忆 v1.4

运行 `20261217_112202`。训练只用 MSC，问答评测只用 LoCoMo。随机种子为 42。Phase A 完成 2400 步，Phase B 及一步对照均完成 2000 步。问答使用只读 Qwen2.5-7B-Instruct，零温贪心解码，最多生成 64 个新 token。

记忆编码使用双向 ICAE 与仅编码启用的 EncLoRA。解码时将 24 个槽嵌入用户消息，冻结原始 LLaDA，按 16 词元分块解码。轨迹拼接各子块在同一块内步数的状态。

主提示头为 `Dialogue transcript:`。屏蔽特殊控制符和非英文词元，允许常用英文引号与破折号。仅首块屏蔽五类拒答词根，可能影响本来就包含道歉的对话。

Phase B 冻结编码器，将相邻两路主成分按奇偶通道交织，用独立的四步残差网络分裂。路由对九个原型取最大余弦。主题读出单独训练。

MSC 训练集 119,020 个冻结叶子中随机抽取 16,384 个中心化槽拟合主基底。前 512 个方向的能量占比为 83.92%，正交误差最大值为 3.72e-05。

## 五项实测结论

**Q1　压缩内去寒暄。** msc_valid 上门控比超过 2.5 倍，注入稳定度低于均值池化基线 （差值 -0.23298）。locomo 上门控比超过 2.5 倍，注入稳定度低于均值池化基线 （差值 -0.23675）。门控含信息量先验，稳定度与均值池化的差异不能单独归因于一致性损失。

**Q2　关联树与机械链。** 4 vs 2 在类别 1–4 的 F1 差为 -0.0041，95% 区间 [-0.0098, +0.0030]（区间含零）。

**Q3　扩散与一步解码。** 4 vs 3 在类别 1–4 的 F1 差为 +0.0233，95% 区间 [+0.0149, +0.0325]（增益）。组 3 与 4 的四步分裂和逐题叶向量哈希一致，仅改变文本去噪步数。组 5 步数曲线未呈单调增益。

**Q4　定位与多尺度回忆。** 组 4 与组 5 的证据覆盖率分别为 14.30% 和 17.00%。组 4 的目标为 15%。组 5 可额外读取同父兄弟。定位指标不代表恢复了正确事实，文末保留宏观印象和逐步显影原文。

**Q5　同父兄弟联合回忆。** 静态评测中，5 vs 4 在类别 1 的 F1 差为 +0.0021，95% 区间 [-0.0080, +0.0118]（区间含零）。5 vs 4 在类别 2 的 F1 差为 +0.0027，95% 区间 [-0.0038, +0.0106]（区间含零）。流式评测中，stream5 vs stream4 在类别 1 的 F1 差为 +0.0056，95% 区间 [+0.0025, +0.0091]（增益）。stream5 vs stream4 在类别 2 的 F1 差为 +0.0040，95% 区间 [-0.0009, +0.0105]（区间含零）。共进行 3682 次零更新写入，平均耗时 32.63 毫秒，P95 为 35.32 毫秒。

## 表 1A　寒暄清理与黄金证据保留

| removed_rate | retention | unique_retention | pool_n |
|---|---|---|---|
| 0.00044326 | 0.99975 | 0.99975 | 3000 |

重复计数和去重证据保留率均须达到 98%，MSC 训练寒暄池须至少含 500 条。清理率记录为实测值。

## 表 1B　压缩内去寒暄及训练关卡

| split | n | content_gate | social_gate | suppression_ratio | cosine | mean_pool_cosine | cosine_delta |
|---|---|---|---|---|---|---|---|
| msc_valid | 200 | 0.75405 | 0.18175 | 4.1487 | 0.74378 | 0.97677 | -0.23298 |
| locomo | 200 | 0.76152 | 0.17921 | 4.2494 | 0.73391 | 0.97066 | -0.23675 |

每个评测集取 200 块，每块注入两句 MSC 训练寒暄。抑制比为实词与寒暄词的平均门控之比。

| nll_drop | salient_nll_drop | actual_phase_b_steps | pairwise_z_cos | rouge_l | split_leaf_cos | once_leaf_cos | route_top2 |
|---|---|---|---|---|---|---|---|
| 0.67482 | 0.90953 | 2000 | 0.6786 | 0.40359 | 0.95881 | 0.95474 | 0.98844 |

Phase A 的全词或高显著词掩码 NLL 相对零记忆基线降幅至少一项达到 25%，块间余弦低于 0.70，全掩码八步 ROUGE-L 至少 0.25。Phase B 四步逐槽余弦至少 0.75 且严格高于一步，MSC 全会话原块自检索的 Top-2 命中率至少 60%。

全掩码还原前三次生成固定前 64 块，最终生成全部 200 块。NLL 验证每次使用相同的 200 个 MSC 块、掩码位置和噪声水平。块内归一化信息量至少 0.75 的词元计入高显著性子集。

| step | nll | zero_nll | reduction | salient_nll | zero_salient_nll | salient_reduction | salient_min | masked | salient_masked | semantic | generated | rouge_l | blocks | pairwise_z_cos | slot_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 600 | 4.6969 | 7.3567 | 0.36156 | 4.0588 | 10.841 | 0.6256 | 0.75 | 9219 | 1609 | 0.33808 | 64 | 0.21652 | 200 | 0.61356 | 9.0086 |
| 1200 | 3.8606 | 7.3567 | 0.47522 | 2.4023 | 10.841 | 0.77841 | 0.75 | 9219 | 1609 | 0.4339 | 64 | 0.33891 | 200 | 0.60246 | 9.7233 |
| 1800 | 2.688 | 7.3567 | 0.63463 | 1.2662 | 10.841 | 0.8832 | 0.75 | 9219 | 1609 | 0.48758 | 64 | 0.43067 | 200 | 0.66213 | 10.362 |
| 2400 | 2.3922 | 7.3567 | 0.67482 | 0.98074 | 10.841 | 0.90953 | 0.75 | 9219 | 1609 | 0.48168 | 200 | 0.40359 | 200 | 0.6786 | 10.508 |

## MSC 还原质量与耗时

Phase A 完成 2,400 步和验证共用时 53.0 分钟。

忽略大小写后，最常见的完整输出在 200 块中出现 1 次（0.5%）。下方原样展示首个验证块和另一个验证样例。平均 ROUGE-L 达标不代表每个事件都能可靠还原。

~~~~text
Martha: I think that we should go see Queens of the Stone Age live!.

→
Martha: I think we should go see Queens of Stone Age live.
~~~~

~~~~text
Jerry: The body works in mysterious ways!
Maria: I tried some of the fish I caught, I still don't like to eat fish.
Jerry: What kind of fish are in your private lake.

→
Jerry: What kind of fish do you have have in your private lake?
~~~~

## MSC 三层树验证

逐槽余弦来自同会话八叶树，Top-2 用原块冻结语义作为查询，从会话树根沿两条分支导航。此自检索任务不等同于问答检索。

| split_leaf_cos | once_leaf_cos | route_top2 | valid_leaves | valid_queries | valid_conversations | query |
|---|---|---|---|---|---|---|
| 0.95881 | 0.95474 | 0.98844 | 2400 | 3374 | 253 | MSC train-centered frozen MSC block semantic, full conversation beam-2 self-retrieval |

![MSC 三层树验证](figures/tree_validation.png)

各阶段独立选择当时最大空闲显存的单卡。设备编号为物理编号，空闲显存的单位为 MiB。

| task | index | free_mib | mode |
|---|---|---|---|
| probe | 1 | 81068 | bf16 |
| train | 1 | 81068 | bf16 |
| static | 1 | 81068 | bf16 |
| reader | 1 | 81068 | bf16 |
| stream | 1 | 81068 | bf16 |
| stream_reader | 1 | 81068 | bf16 |

## 表 2　静态问答与分支 Recall@2

LoCoMo 共 10 段长对话，按映射后的黄金证据计分，包含 1,974 个问题。类别 1–4 使用逐题分数的微平均。类别 5 单列拒答率。空白表示不适用。Recall@2 从两个导航分支的取回事件计算黄金句 ID 的覆盖比例，联合组也包含取回的同父兄弟。语义余弦将冻结 DLM 语义向量减去 MSC 训练集前 4,096 块的均值，再做 L2 归一化，比较回忆文本与黄金证据。

组 0 为闭卷，组 1 与组 2 分别为机械链的一步和扩散解码，组 3 与组 4 分别为关联树的一步和扩散解码，组 5 在组 4 基础上加入联合回忆。Oracle 以冻结 DLM 检索两个未压缩原文块，作为原文参照。

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | — | — | 0.012222 | 0.0019621 | 0.012262 | 0.012391 | 0.010731 | 0 | 0.00048077 | 0.0057428 | 0.0067653 | 0.017513 | 0.017852 | 0.91685 |
| 1 | 0.14546 | 0.18429 | 0.0068442 | 0.0032701 | 0.0066129 | 0.0030842 | 0.0035029 | 0.003125 | 0.003125 | 0 | 0 | 0.010248 | 0.0096863 | 0.98652 |
| 2 | 0.14536 | 0.27937 | 0.031421 | 0.015043 | 0.030605 | 0.014684 | 0.01594 | 0.012723 | 0.012463 | 0.01236 | 0.012306 | 0.046181 | 0.044378 | 0.93708 |
| 3 | 0.14296 | 0.18485 | 0.0040755 | 0.0019621 | 0.0037295 | 0.0023725 | 0.0023725 | 0.00089286 | 0.00078125 | 0.01573 | 0.014981 | 0.0046235 | 0.0041149 | 0.97753 |
| 4 | 0.14296 | 0.28326 | 0.027342 | 0.011772 | 0.027342 | 0.023085 | 0.023654 | 0.012504 | 0.012671 | 0.019422 | 0.019048 | 0.035267 | 0.035053 | 0.93933 |
| 5 | 0.17001 | 0.2944 | 0.033186 | 0.011118 | 0.032398 | 0.025141 | 0.025661 | 0.015238 | 0.013713 | 0.022607 | 0.021292 | 0.043849 | 0.042959 | 0.94382 |
| Oracle | 0.30494 | 0.46335 | 0.18144 | 0.077175 | 0.17697 | 0.10949 | 0.10418 | 0.048096 | 0.046103 | 0.057099 | 0.055258 | 0.26958 | 0.26418 | 0.84944 |

## 附表　分裂头对照

固定关联树与八步文本解码。逐槽余弦来自 MSC 验证集，问答与覆盖率来自 LoCoMo。

| head | steps | split_leaf_cos | qa_f1 | recall | text_steps |
|---|---|---|---|---|---|
| once | 1 | 0.95474 | 0.023712 | 0.14357 | 8 |
| split | 4 | 0.95881 | 0.027342 | 0.14296 | 8 |

## 原始生成质量与局限

从首个会话结束符截断，显影过程中永久屏蔽填充符。下表统计每条回忆中 `<|endoftext|>` 的平均次数、出现至少两次的比例，类别 1–4 的 fact_abstention 使用类别 5 的同一拒答判定，忽略大小写和末尾标点并接受同义拒答。literal_abstention 只计算逐字匹配 `Insufficient information` 的比例，带句号不计入。组 4 和组 5 的归一化拒答率分别为 90.71% 和 89.01%。Reader 只读取带各自日期的叶子，根和父节点主题仅用于案例。语义向量只编码前 192 个词元。本轮没有独立去符号对照，无法量化它们对分数的因果影响。

| group | n | mean_end_tokens | repeated_end_rate | fact_abstention | literal_abstention |
|---|---|---|---|---|---|
| 1 | 1974 | 0 | 0 | 0.97449 | 0 |
| 2 | 1974 | 0 | 0 | 0.91498 | 0 |
| 3 | 1974 | 0 | 0 | 0.97515 | 0 |
| 4 | 1974 | 0 | 0 | 0.90713 | 0 |
| 5 | 1974 | 0 | 0 | 0.89012 | 0 |
| stream4 | 1974 | 0 | 0 | 0.92217 | 0 |
| stream5 | 1974 | 0 | 0 | 0.89274 | 0 |

### 多尺度读出的重复情况

| level | displays | unique_texts | most_frequent | fraction | conversations_with_most_frequent |
|---|---|---|---|---|---|
| root | 2938 | 33 | 1157 | 0.39381 | 10 |
| parent | 3947 | 66 | 511 | 0.12947 | 10 |
| leaf | 6873 | 1347 | 114 | 0.016587 | 1 |

按组 5 每道题实际展示的文本计数，未按节点去重。同一节点可被多个问题命中，因此不同文本数不能直接用来估计不同节点数量。根摘要中最常见的一句占 39.38%，出现在 10 段不同对话中。跨会话反复生成相同摘要表明宏观读出缺乏区分度。原块自检索和隐向量恢复成绩不能证明根摘要准确。

## 配对比较与科学验收

F1 差按同题配对计算，按对话进行 10,000 次自助抽样，给出 95% 区间。区间含零的比较未确认差异。增益与下降均按 F1 原始方向报告。

| compare | category | delta | ci_low | ci_high | verdict |
|---|---|---|---|---|---|
| 4 vs 2 | 1–4 | -0.0040797 | -0.0098033 | 0.0029518 | 区间含零 |
| 4 vs 3 | 1–4 | 0.023266 | 0.014858 | 0.032492 | 增益 |
| 5 vs 4 | 1–4 | 0.0058446 | -0.00023606 | 0.011556 | 区间含零 |
| 5 vs 4 | 1 | 0.002056 | -0.0079793 | 0.01181 | 区间含零 |
| 5 vs 4 | 2 | 0.0027344 | -0.0038195 | 0.010606 | 区间含零 |
| stream5 vs stream4 | 1–4 | 0.0049012 | 0.0025881 | 0.0078452 | 增益 |
| stream5 vs stream4 | 1 | 0.0055703 | 0.0024791 | 0.0090999 | 增益 |
| stream5 vs stream4 | 2 | 0.0040083 | -0.0009305 | 0.010503 | 区间含零 |
| 4 vs 0 | 1–4 | 0.01512 | 0.0054142 | 0.024997 | 增益 |
| 5 vs 0 | 1–4 | 0.020965 | 0.010417 | 0.031919 | 增益 |
| 2 vs 0 | 1–4 | 0.0192 | 0.0097071 | 0.030345 | 增益 |
| 3 vs 0 | 1–4 | -0.008146 | -0.011183 | -0.0060171 | 下降 |
| 5 vs 3 | 1–4 | 0.029111 | 0.019109 | 0.040288 | 增益 |
| 5 vs 2 | 1–4 | 0.0017649 | -0.0083046 | 0.012682 | 区间含零 |

同预算内部消融排序未达到预设方向。

| comparison | delta | passed |
|---|---|---|
| 4 vs 2 | -0.0040797 | 否 |
| 4 vs 3 | 0.023266 | 是 |
| 5 vs 2 | 0.0017649 | 是 |
| 5 vs 3 | 0.029111 | 是 |
| 2 vs 0 | 0.0192 | 是 |
| 3 vs 0 | -0.008146 | 否 |

## 表 3　扩散步数与合并深度

组名的 k 为每个 16 词元子块的去噪步数，d 为合并深度。深度 1、2、3 分别对应 8×、16×、32× 理论总压缩比（96 词元压至 24 槽后继续合并）。

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5_k1 | 0.17001 | 0.20043 | 0.0082429 | 0.0039241 | 0.0080212 | 0.0060837 | 0.0059851 | 0.0020833 | 0.0020833 | 0.01573 | 0.014981 | 0.010521 | 0.01023 | 0.97303 |
| 5_k2 | 0.17001 | 0.26037 | 0.025793 | 0.0052322 | 0.025577 | 0.018397 | 0.018423 | 0.016786 | 0.015964 | 0.017019 | 0.017114 | 0.032636 | 0.032537 | 0.94157 |
| 5_k4 | 0.17001 | 0.28837 | 0.034928 | 0.013734 | 0.034562 | 0.021019 | 0.022352 | 0.011629 | 0.010119 | 0.021712 | 0.020148 | 0.049874 | 0.049503 | 0.92809 |
| 5 | 0.17001 | 0.2944 | 0.033186 | 0.011118 | 0.032398 | 0.025141 | 0.025661 | 0.015238 | 0.013713 | 0.022607 | 0.021292 | 0.043849 | 0.042959 | 0.94382 |

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2_d1 | 0.15065 | 0.2928 | 0.02658 | 0.010464 | 0.026258 | 0.010184 | 0.010459 | 0.0080662 | 0.0073492 | 0.0089093 | 0.010375 | 0.041006 | 0.040447 | 0.93483 |
| 2_d2 | 0.12991 | 0.26956 | 0.025356 | 0.012426 | 0.024498 | 0.014746 | 0.014984 | 0.0033929 | 0.0033929 | 0.026751 | 0.026039 | 0.037138 | 0.03557 | 0.94382 |
| 2 | 0.14536 | 0.27937 | 0.031421 | 0.015043 | 0.030605 | 0.014684 | 0.01594 | 0.012723 | 0.012463 | 0.01236 | 0.012306 | 0.046181 | 0.044378 | 0.93708 |
| 4_d1 | 0.14591 | 0.28994 | 0.025908 | 0.0098103 | 0.025584 | 0.017045 | 0.01726 | 0.0040774 | 0.0036086 | 0.01381 | 0.014469 | 0.038486 | 0.037932 | 0.94607 |
| 4_d2 | 0.13686 | 0.27922 | 0.024077 | 0.0091563 | 0.023854 | 0.010739 | 0.0095595 | 0.0076711 | 0.0075409 | 0.012436 | 0.011459 | 0.036036 | 0.036178 | 0.9573 |
| 4 | 0.14296 | 0.28326 | 0.027342 | 0.011772 | 0.027342 | 0.023085 | 0.023654 | 0.012504 | 0.012671 | 0.019422 | 0.019048 | 0.035267 | 0.035053 | 0.93933 |
| 5_d1 | 0.17952 | 0.30235 | 0.029342 | 0.011118 | 0.029251 | 0.025968 | 0.025823 | 0.0059438 | 0.0052145 | 0.025594 | 0.027139 | 0.039795 | 0.03979 | 0.93483 |
| 5_d2 | 0.15717 | 0.28812 | 0.031871 | 0.012426 | 0.030905 | 0.01341 | 0.013453 | 0.01372 | 0.011757 | 0.026146 | 0.026726 | 0.045584 | 0.044497 | 0.93933 |
| 5 | 0.17001 | 0.2944 | 0.033186 | 0.011118 | 0.032398 | 0.025141 | 0.025661 | 0.015238 | 0.013713 | 0.022607 | 0.021292 | 0.043849 | 0.042959 | 0.94382 |

![扩散步数](figures/fig1_diffusion_steps_curve.png)

![压缩深度](figures/fig2_compression_depth_tradeoff.png)

## 表 4　流式增量写入与问答

冻结参数，单次写入沿受影响路径纯前向重算。agreement 为逐题答案字符串与对应静态组完全一致的比例。变化量以对应静态组为基线。

| inserts | mean_ms | p95_ms | max_merges |
|---|---|---|---|
| 3682 | 32.628 | 35.317 | 3 |

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention | agreement | f1_change | cat1_f1_change | cat2_f1_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stream4 | 0.12306 | 0.28273 | 0.022409 | 0.0071942 | 0.021422 | 0.0092975 | 0.0086696 | 0.0088666 | 0.0084945 | 0.023428 | 0.024031 | 0.031857 | 0.030347 | 0.94607 | 0.86778 | -0.004933 | -0.013787 | -0.0036372 |
| stream5 | 0.14628 | 0.30301 | 0.02731 | 0.0078483 | 0.026486 | 0.014868 | 0.014426 | 0.012875 | 0.012475 | 0.024744 | 0.02456 | 0.037255 | 0.036073 | 0.94831 | 0.846 | -0.0058764 | -0.010273 | -0.0023633 |

## 联合回忆原样案例

共有 1529 个符合条件的实测轨迹，其中联合回忆 F1 为零 1423 个，低于单点 21 个，高于单点 42 个。同一问题优先展示两个直接同父叶子的轨迹。案例先纳入可用的零分及退步案例，再纳入增益案例，其余按记录顺序选取。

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
["Caroline: Those moments really make me thankful. Family is everything.", "Caroline: We want it to spread understanding and acceptance - let's make it happen!"]
root
["Jason: I've't seen a good of a movie in years long ago", "Jason: I've't seen a good of a movie in a long time"]
parent
Margaret: I'm't sure to be the best at but I'm trying
step1
Caroline___ spread___________
step2
Caroline___ spread understanding_ acceptance________
step4
Caroline___ spread understanding and acceptance__'s make_ happen__
step8
Caroline: I wanna spread understanding and acceptance. Let's make it happen!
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
["Caroline: What other creative projects do you do with them, besides pottery?\nMelanie: We love painting together lately, especially nature-inspired ones.\nMelanie: Here's our latest work from last weekend.", "Melanie: My kids and I just finished another painting like our last one."]
root
["Jason: I've't seen a good of a movie in years long ago", "Margaret: I've't seen a good of a movie in a few years"]
parent
Jason: I've't seen a good of a movie in a long time
step1
_______ finished____ last___
step2
Mel___ kids__ finished____ last___
step4
Melanie: My kids__ finished_ painting__ last___
step8
Melanie: My kids have just finished another painting after our last one.
prediction
Insufficient information.
single_prediction
Insufficient information.
gold
2022
~~~~

### c00_q039

~~~~text
qid
c00_q039
conv
0
category
1
f1
0.1
single_f1
0.10526315789473684
question
In what ways is Caroline participating in the LGBTQ community?
original
["Caroline: Those moments really make me thankful. Family is everything.", "Caroline: We want it to spread understanding and acceptance - let's make it happen!"]
root
["Jason: I've't seen a good of a movie in years long ago", "Laura: I've been meaning to get a tattoo for my name, Laura. Laura: Laura: I'm going to get a tattoo for my name. ####"]
parent
Margaret: I'm't sure to be the best at but I'm trying
step1
Caroline___ spread___________
step2
Caroline___ spread understanding_ acceptance________
step4
Caroline___ spread understanding and acceptance__'s make_ happen__
step8
Caroline: I wanna spread understanding and acceptance. Let's make it happen!
prediction
Using her voice to push for acceptance.
single_prediction
Using voice to push for acceptance.
gold
Joining activist group, going to pride parades, participating in an art show, mentoring program
~~~~

### c00_q088

~~~~text
qid
c00_q088
conv
0
category
4
f1
0.09090909090909091
single_f1
0.10526315789473684
question
What is Caroline excited about in the adoption process?
original
["Caroline: Those moments really make me thankful. Family is everything.", "Caroline: We want it to spread understanding and acceptance - let's make it happen!"]
root
["Jason: I've't seen a good of a movie in years long ago", "Jason: I've't seen a good of a movie in a long time"]
parent
Margaret: I'm't sure to be the best at but I'm trying
step1
Caroline___ spread___________
step2
Caroline___ spread understanding_ acceptance________
step4
Caroline___ spread understanding and acceptance__'s make_ happen__
step8
Caroline: I wanna spread understanding and acceptance. Let's make it happen!
prediction
Caroline is considering adopting and wants to start a charity to help support children in need.
single_prediction
Caroline is excited about starting a charity to help support children in need.
gold
creating a family for kids who need one
~~~~

### c00_q111

~~~~text
qid
c00_q111
conv
0
category
4
f1
1.0
single_f1
0.0
question
What creative project do Mel and her kids do together besides pottery?
original
["Caroline: What other creative projects do you do with them, besides pottery?\nMelanie: We love painting together lately, especially nature-inspired ones.\nMelanie: Here's our latest work from last weekend.", "Melanie: My kids and I just finished another painting like our last one."]
root
["Jason: I've't seen a good of a movie in years long ago", "Margaret: I've't seen a good of a movie in a long time"]
parent
Jason: I've't seen a good of a movie in a long time
step1
_____ projects_________.________ lately_____._
step2
____ creative projects________ pottery.
_______ lately____ ones._
step4
_: What other creative projects_______ besides pottery.
Melanie:___ painting lately____ ones._
step8
Caroline: What other creative projects do you and Melanie do with them besides pottery.
Melanie: I've been painting lately, especially nature inspired ones.
prediction
Painting.
single_prediction
Insufficient information.
gold
painting
~~~~

### c00_q150

~~~~text
qid
c00_q150
conv
0
category
4
f1
0.15384615384615385
single_f1
0.0
question
How did Melanie feel about her family supporting her?
original
["Caroline: Those moments really make me thankful. Family is everything.", "Caroline: We want it to spread understanding and acceptance - let's make it happen!"]
root
["Jason: I've't seen a good of a movie in years long ago", "Jason: I've't seen a good of a movie in a long time"]
parent
Margaret: I'm't sure to be the best at but I'm trying
step1
Caroline___ spread___________
step2
Caroline___ spread understanding_ acceptance________
step4
Caroline___ spread understanding and acceptance__'s make_ happen__
step8
Caroline: I wanna spread understanding and acceptance. Let's make it happen!
prediction
Melanie felt appreciated by Caroline's acknowledgment of her support.
single_prediction
Insufficient information.
gold
She appreciated them a lot
~~~~

### c01_q041

~~~~text
qid
c01_q041
conv
1
category
4
f1
0.15384615384615385
single_f1
0.0
question
What was Gina's favorite dancing memory?
original
["Gina: No worries, Jon! Sounds like what I said was helpful.\nGina: You're incredibly talented and passionate about dance.\nGina: Don't forget, believe in yourself and your abilities.", "Gina: Last Friday at dance class with a group of friends I felt it.\nGina: Your studio will be a go-to spot for self-expression.\nGina: Keep up the good work and don't forget your passion for dance."]
root
["Laura: I've't tried a lot of them, but I've tried", "Jason: I've't seen a good of a movie in a long time"]
parent
Jason: I've't seen a good of a movie in a long time
step1
Gina_______________ Gina___________-expression__
step2
Gina: Last_____________ Gina:_________ self-expression__
step4
Gina: Last_ at__ class___ of_ felt__ Gina: The studio_____ spot for self-expression__
step8
Gina: Last night at the dance class, a group of friends felt very free Gina: The studio got to be a hot spot for self-expression.
prediction
Last night at the dance class, a group of friends felt very free. The studio got to be a hot spot for self-expression.
single_prediction
Insufficient information.
gold
Winning first place at a regionals dance competition
~~~~

### c01_q066

~~~~text
qid
c01_q066
conv
1
category
4
f1
0.2
single_f1
0.0
question
What is Jon offering to the dancers at his dance studio?
original
["Gina: It's awesome to see it all coming together! You, Jon?\nGina: What do you have going for your dance studio?\nJon: Thanks, Gina! I'm expanding my dance studio's social media presence and offering workshops and classes to local schools and centers.\nJon: I'm also hosting a dance competition next month to showcase local talent and bring more attention to my studio.", "Jon: I'm also working on an online platform to show off the dance studio's stuff.\nGina: Sounds like a great plan, Jon!\nGina: An online platform can really show off your studio and get investors."]
root
["Jason: I've't seen a good of a movie in a long time", "Laura: I've been watching a lot of movies lately, mostly the ones. Laura: I've been watching a lot of movies lately, mostly the ones"]
parent
Laura: I've been watching Game of Thrones lately Laura: Hi, Laura. I'm going to the auburn games on the 1st.
step1
_ina___________ together__
step2
Gina:__________ together__
step4
Gina: It's great______ come together__
step8
Gina: It's great to see all the dances come together!
prediction
A great experience and a place of support.
single_prediction
Insufficient information.
gold
One-on-one mentoring and training
~~~~

### c02_q023

~~~~text
qid
c02_q023
conv
2
category
1
f1
0.75
single_f1
0.0
question
What desserts has Maria made?
original
["John: I graduated last week!\nMaria: I bet! What are your plans for the future?\nJohn: Thanks! I'm considering going into policymaking because of my degree and my passion for making a positive impact.", "Maria: Thanks, John! It had lots of great things like salads, sandwiches, and homemade desserts.\nMaria: My favorite is the amazing banana split sundae - I enjoy it after a day of volunteering.\nMaria: It's a little moment of joy in life - balance is key!\nJohn: Mm, yum! A bit of joy is definitely important.\nJohn: How do you find balance in your life?"]
root
["Margaret: I've't seen a good of a movie in a long time"]
parent
Margaret: I've't seen a good of a movie in a long time
step1
Maria_____________._:_______ae_______
step2
Maria:_________ sandwiches__._:______ sundae____ volunteering__
step4
Maria:_______ salads and sandwiches_ homemade. John:____ banana split sundae___ after volunteering._
step8
Maria: Hello! I had a lot of salads and sandwiches and homemade. John: I also had a banana split sundae to enjoy it after volunteering.
prediction
Banana split sundae.
single_prediction
Insufficient information.
gold
Banana split sundae, Peach cobbler
~~~~

### c02_q026

~~~~text
qid
c02_q026
conv
2
category
1
f1
0.2
single_f1
0.0
question
What has Maria done to feel closer to her faith?
original
["Maria: It was really fulfilling and I received lots of compliments from other volunteers.\nMaria: It was a great reminder about why connecting with and helping others is so important.\nMaria: And, I bought a cross necklace to feel closer to my faith- which has made me happy.", "Maria: Staying positive makes a big difference, even in tough times.\nMaria: Yesterday, I took up some community work with my friends from church.\nMaria: It was super rewarding!"]
root
["Margaret: I've't seen a good of a movie in a long time"]
parent
Margaret: I've't tried a lot of them, but I've tried
step1
Maria___ fulfilling___________:____ reminder__________
step2
Maria:__ fulfilling________ volunteers__:__ a_ reminder_ why________
step4
Maria:__ fulfilling_____ of compliments from volunteers_ Maria:__ a great reminder of why connecting____ important__
step8
Maria: was really fulfilling and I received a lot of compliments from volunteers. Maria: It was a great reminder of why connecting and helping others is important.
prediction
Maria joined a nearby church.
single_prediction
Insufficient information.
gold
Join a local church, buy a cross necklace
~~~~
