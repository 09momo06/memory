# 关联记忆树与渐进回忆 v1.5

运行 `20261217_164150`。训练只用 MSC，问答评测只用 LoCoMo。随机种子为 42。复用 `20261217_112202` 已完成 2400 步的 Phase A，本轮新增 0 步。Phase B 及一步对照均完成 2000 步。问答使用只读 Qwen2.5-7B-Instruct，零温贪心解码，最多生成 64 个新 token。

记忆编码使用双向 ICAE 与仅编码启用的 EncLoRA。解码时将 24 个槽嵌入用户消息，冻结原始 LLaDA，按 16 词元分块解码。轨迹拼接各子块在同一块内步数的状态。

主提示头为 `Dialogue transcript:`。屏蔽特殊控制符和非英文词元，允许常用英文引号与破折号。仅首块屏蔽五类拒答词根，可能影响本来就包含道歉的对话。

Phase B 冻结编码器，将配对兄弟的主成分按奇偶通道交织，用独立的四步残差网络分裂。路由对九个原型取最大余弦。路由配对扣除 0.03 × 时间序号距离 / 当前层节点数。长度头和宏观头的峰值学习率分别为 0.001 与 0.00002，长度损失系数为 0.01。主题读出先无梯度分裂至叶子，再对对应槽取均值。

MSC 训练集 119,020 个冻结叶子中随机抽取 16,384 个中心化槽拟合主基底。前 512 个方向的能量占比为 83.92%，正交误差最大值为 3.72e-05。

## 相同问题上的版本对照

旧版为 20261217_112202。两版逐题对齐，F1 差按对话重采样 10,000 次计算 95% 区间。两版同时改变了文本解码、搜索和树训练，不能将问答变化全部归因于长度预测。

| group | old_recall | new_recall | old_f1 | new_f1 | delta_f1 | ci_low | ci_high |
|---|---|---|---|---|---|---|---|
| 0 | — | — | 0.012222 | 0.012222 | 0 | 0 | 0 |
| 1 | 0.14546 | 0.12011 | 0.0068442 | 0.039873 | 0.033029 | 0.021166 | 0.044823 |
| 2 | 0.14536 | 0.11889 | 0.031421 | 0.059803 | 0.028382 | 0.016901 | 0.039433 |
| 3 | 0.14296 | 0.11968 | 0.0040755 | 0.042042 | 0.037966 | 0.027604 | 0.050072 |
| 4 | 0.14296 | 0.11968 | 0.027342 | 0.067356 | 0.040014 | 0.031514 | 0.049621 |
| 5 | 0.17001 | 0.14895 | 0.033186 | 0.086412 | 0.053226 | 0.04446 | 0.061894 |
| Oracle | 0.30494 | 0.30494 | 0.18144 | 0.18144 | 0 | 0 | 0 |
| stream4 | 0.12306 | 0.10411 | 0.022409 | 0.058459 | 0.036051 | 0.026137 | 0.04681 |
| stream5 | 0.14628 | 0.12602 | 0.02731 | 0.069827 | 0.042517 | 0.03342 | 0.050611 |

## 五项实测结论

**Q1　压缩内去寒暄。** msc_valid 上门控比超过 2.5 倍，注入稳定度低于均值池化基线 （差值 -0.23298）。locomo 上门控比超过 2.5 倍，注入稳定度低于均值池化基线 （差值 -0.23675）。门控含信息量先验，稳定度与均值池化的差异不能单独归因于一致性损失。

同一批注入在去均值后，开启门控相对关闭门控的余弦变化为 msc_valid +0.0139，locomo +0.0119。

**Q2　关联树与机械链。** 4 vs 2 在类别 1–4 的 F1 差为 +0.0076，95% 区间 [-0.0003, +0.0176]（区间含零）。

**Q3　扩散与一步解码。** 4 vs 3 在类别 1–4 的 F1 差为 +0.0253，95% 区间 [+0.0168, +0.0341]（增益）。组 3 与 4 的四步分裂和逐题叶向量哈希一致，仅改变文本去噪步数。组 5 步数曲线呈单调增益。

**Q4　定位与多尺度回忆。** 组 4 与组 5 的证据覆盖率分别为 11.97% 和 14.90%。组 4 的目标为 15%。组 5 可额外读取同父兄弟。定位指标不代表恢复了正确事实，文末保留宏观印象和逐步显影原文。

**Q5　同父兄弟联合回忆。** 静态评测中，5 vs 4 在类别 1 的 F1 差为 +0.0106，95% 区间 [-0.0066, +0.0274]（区间含零）。5 vs 4 在类别 2 的 F1 差为 +0.0134，95% 区间 [+0.0048, +0.0229]（增益）。流式评测中，stream5 vs stream4 在类别 1 的 F1 差为 +0.0061，95% 区间 [-0.0065, +0.0209]（区间含零）。stream5 vs stream4 在类别 2 的 F1 差为 +0.0051，95% 区间 [-0.0130, +0.0243]（区间含零）。共进行 3682 次零更新写入，平均耗时 47.11 毫秒，P95 为 67.52 毫秒。

## 表 1A　寒暄清理与黄金证据保留

| removed_rate | retention | unique_retention | pool_n |
|---|---|---|---|
| 0.00044326 | 0.99975 | 0.99975 | 3000 |

重复计数和去重证据保留率均须达到 98%，MSC 训练寒暄池须至少含 500 条。清理率记录为实测值。

## 表 1B　压缩内去寒暄及训练关卡

| split | n | content_gate | social_gate | suppression_ratio | cosine | mean_pool_cosine | centered_cosine | gate_off_cosine | gate_off_centered_cosine | centered_gate_on_minus_off | cosine_delta |
|---|---|---|---|---|---|---|---|---|---|---|---|
| msc_valid | 200 | 0.75405 | 0.18175 | 4.1487 | 0.74378 | 0.97677 | 0.56569 | 0.73372 | 0.55174 | 0.01395 | -0.23298 |
| locomo | 200 | 0.76152 | 0.17921 | 4.2494 | 0.73391 | 0.97066 | 0.55249 | 0.72522 | 0.54059 | 0.011897 | -0.23675 |

每个评测集取 200 块，每块注入两句 MSC 训练寒暄。抑制比为实词与寒暄词的平均门控之比。关闭门控时有效位置均设为 1。两组使用相同的注入及 MSC 训练槽均值，中心化后逐槽计算余弦。

| nll_drop | salient_nll_drop | actual_phase_b_steps | pairwise_z_cos | rouge_l | split_leaf_cos | once_leaf_cos | route_top2 |
|---|---|---|---|---|---|---|---|
| 0.67482 | 0.90953 | 2000 | 0.6786 | 0.40359 | 0.95856 | 0.95469 | 0.99081 |

表中 NLL 降幅、块间余弦和 rouge_l 引自已验证的历史 Phase A。Phase A 的全词或高显著词掩码 NLL 相对零记忆基线降幅至少一项达到 25%，块间余弦低于 0.70，全掩码八步 ROUGE-L 至少 0.25。Phase B 四步逐槽余弦至少 0.75 且严格高于一步，MSC 全会话原块自检索的 Top-2 命中率至少 60%。

## 全画布解码与长块完整度

LengthHead 在原叶子和恢复叶子上联合学习含一个 EOT 的有效长度。length_mae 在全部 MSC 验证原块上计算，门槛为 10 个词元。恢复叶子的误差另列。正文使用预测长度，前 80% 禁止 EOT。宏观解码固定 32 个位置。

按真实目标长度分组，对照同一批 200 个 MSC 验证块，旧值来自历史 Phase A，均使用冻结原叶子及八步解码。词数按空白切分。生成变长本身不能证明事实正确。

![预测长度与分段还原质量](figures/canvas_comparison.png)

| tokens | n | original_words | old_words | new_words | old_rouge_l | new_rouge_l |
|---|---|---|---|---|---|---|
| all | 200 | 40.5 | 17.77 | 39.025 | 0.40359 | 0.74014 |
| 1–32 | 21 | 16.857 | 14.429 | 17.238 | 0.63622 | 0.8799 |
| 33–64 | 112 | 34.179 | 18.009 | 33.411 | 0.44881 | 0.80555 |
| 65–96 | 67 | 58.478 | 18.418 | 55.239 | 0.25507 | 0.58699 |

## MSC 还原质量与耗时

本轮 Stage 2 用时 61.5 分钟，含权重核验、重建缓存、Phase B 和验证。

忽略大小写后，最常见的完整输出在 200 块中出现 1 次（0.5%）。下方原样展示首个验证块和另一个验证样例。平均 ROUGE-L 不能衡量每个事件是否准确还原。

~~~~text
Martha: I think that we should go see Queens of the Stone Age live!.

→
Martha: I think we should go to Queens of Stone Age live.
~~~~

~~~~text
Jerry: The body works in mysterious ways!
Maria: I tried some of the fish I caught, I still don't like to eat fish.
Jerry: What kind of fish are in your private lake.

→
Jerry: The body works in mysterious ways.
Maria: I tried some of the fish I caught but I still don't eat much fish.
Jerry: What kind of fish are there in your private lake?
~~~~

## MSC 三层树验证

逐槽余弦来自同会话八叶树，Top-2 用原块冻结语义作为查询，中间层保留四个候选，最终取两片叶子。此自检索任务不等同于问答检索。

| split_leaf_cos | once_leaf_cos | route_top2 | valid_leaves | valid_queries | valid_conversations | length_mae | restored_length_mae | query | full_mask_rouge_l | avg_generated_words | generated_blocks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.95856 | 0.95469 | 0.99081 | 2400 | 3374 | 253 | 1.2229 | 1.3424 | MSC train-centered frozen MSC block semantic, internal beam 4, final top 2 | 0.74014 | 39.025 | 200 |

![MSC 三层树验证](figures/tree_validation.png)

各进程独立查询 GPU。静态召回完成后按追加指示优先选空闲的 GPU 1，否则选空闲显存最多的单卡。设备编号为物理编号，空闲显存的单位为 MiB。

| task | index | free_mib | mode |
|---|---|---|---|
| probe | 2 | 57361 | bf16 |
| train | 2 | 57373 | bf16 |
| static | 2 | 52719 | bf16 |
| reader | 2 | 57291 | bf16 |
| stream | 2 | 52161 | bf16 |
| stream_reader | 2 | 57433 | bf16 |

## 表 2　静态问答与分支 Recall@2

LoCoMo 共 10 段长对话，按映射后的黄金证据计分，包含 1,974 个问题。类别 1–4 使用逐题分数的微平均。类别 5 单列拒答率。空白表示不适用。Recall@2 从两个导航分支的取回事件计算黄金句 ID 的覆盖比例，联合组也包含取回的同父兄弟。语义余弦将冻结 DLM 语义向量减去 MSC 训练集前 4,096 块的均值，再做 L2 归一化，比较回忆文本与黄金证据。

组 0 为闭卷，组 1 与组 2 分别为机械链的一步和扩散解码，组 3 与组 4 分别为关联树的一步和扩散解码，组 5 在组 4 基础上加入联合回忆。Oracle 以冻结 DLM 检索两个未压缩原文块，作为原文参照。

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | — | — | 0.012222 | 0.0019621 | 0.012262 | 0.012391 | 0.010731 | 0 | 0.00048077 | 0.0057428 | 0.0067653 | 0.017513 | 0.017852 | 0.91685 |
| 1 | 0.12011 | 0.26277 | 0.039873 | 0.014388 | 0.039495 | 0.04652 | 0.045941 | 0.0087798 | 0.0090678 | 0.034771 | 0.031912 | 0.050047 | 0.049746 | 0.92809 |
| 2 | 0.11889 | 0.37779 | 0.059803 | 0.020929 | 0.057839 | 0.039119 | 0.038254 | 0.019201 | 0.018134 | 0.031439 | 0.030435 | 0.085226 | 0.08245 | 0.88315 |
| 3 | 0.11968 | 0.26567 | 0.042042 | 0.014388 | 0.040562 | 0.048476 | 0.045369 | 0.011801 | 0.011124 | 0.036018 | 0.033933 | 0.05206 | 0.050883 | 0.92809 |
| 4 | 0.11968 | 0.38374 | 0.067356 | 0.028123 | 0.064981 | 0.054885 | 0.051148 | 0.0276 | 0.026149 | 0.03176 | 0.029526 | 0.090472 | 0.088186 | 0.90562 |
| 5 | 0.14895 | 0.37017 | 0.086412 | 0.038587 | 0.084257 | 0.065463 | 0.062774 | 0.040969 | 0.040361 | 0.050689 | 0.047914 | 0.11455 | 0.11205 | 0.87416 |
| Oracle | 0.30494 | 0.46335 | 0.18144 | 0.077175 | 0.17697 | 0.10949 | 0.10418 | 0.048096 | 0.046103 | 0.057099 | 0.055258 | 0.26958 | 0.26418 | 0.84944 |

## 附表　分裂头对照

固定关联树与八步文本解码。逐槽余弦来自 MSC 验证集，问答与覆盖率来自 LoCoMo。

| head | steps | split_leaf_cos | qa_f1 | recall | text_steps |
|---|---|---|---|---|---|
| once | 1 | 0.95469 | 0.068886 | 0.12035 | 8 |
| split | 4 | 0.95856 | 0.067356 | 0.11968 | 8 |

## 原始生成质量与局限

从首个会话结束符截断，显影过程中永久屏蔽填充符。下表统计每条回忆中 `<|endoftext|>` 的平均次数、出现至少两次的比例，类别 1–4 的 fact_abstention 使用类别 5 的同一拒答判定，忽略大小写和末尾标点并接受同义拒答。literal_abstention 只计算逐字匹配 `Insufficient information` 的比例，带句号不计入。组 4 和组 5 的归一化拒答率分别为 78.55% 和 73.64%。Reader 只读取带各自日期的叶子，根和父节点主题仅用于案例。语义向量只编码前 192 个词元。本轮没有独立去符号对照，无法量化它们对分数的因果影响。

| group | n | mean_end_tokens | repeated_end_rate | fact_abstention | literal_abstention |
|---|---|---|---|---|---|
| 1 | 1974 | 0 | 0 | 0.84565 | 0 |
| 2 | 1974 | 0 | 0 | 0.81295 | 0 |
| 3 | 1974 | 0 | 0 | 0.83976 | 0 |
| 4 | 1974 | 0 | 0 | 0.78548 | 0 |
| 5 | 1974 | 0 | 0 | 0.73643 | 0 |
| stream4 | 1974 | 0 | 0 | 0.81491 | 0 |
| stream5 | 1974 | 0 | 0 | 0.77698 | 0 |

### 多尺度读出的重复情况

| level | displays | unique_texts | most_frequent | fraction | cross_conversation_texts | conversations_with_most_frequent |
|---|---|---|---|---|---|---|
| root | 3440 | 323 | 84 | 0.024419 | 0 | 1 |
| parent | 3947 | 609 | 85 | 0.021535 | 0 | 1 |
| leaf | 7419 | 1219 | 84 | 0.011322 | 0 | 1 |

按组 5 每道题实际展示的文本计数，未按节点去重。同一节点可被多个问题命中，因此不同文本数不能直接用来估计不同节点数量。根摘要中最常见的一句占 2.44%，出现在 1 段不同对话中。根摘要中有 0 种文本出现在多段会话，父摘要中有 0 种。此处只统计完全相同的文本。多样性提高不能证明摘要中的人名或事件准确，案例中仍可能出现重复或不通顺的句子。

## 配对比较与科学验收

F1 差按同题配对计算，按对话进行 10,000 次自助抽样，给出 95% 区间。区间含零的比较未确认差异。增益与下降均按 F1 原始方向报告。

| compare | category | delta | ci_low | ci_high | verdict |
|---|---|---|---|---|---|
| 4 vs 2 | 1–4 | 0.0075527 | -0.00031091 | 0.017552 | 区间含零 |
| 4 vs 3 | 1–4 | 0.025314 | 0.016801 | 0.034123 | 增益 |
| 5 vs 4 | 1–4 | 0.019056 | 0.0096131 | 0.028024 | 增益 |
| 5 vs 4 | 1 | 0.010578 | -0.0065552 | 0.027375 | 区间含零 |
| 5 vs 4 | 2 | 0.013368 | 0.0047808 | 0.022939 | 增益 |
| stream5 vs stream4 | 1–4 | 0.011368 | 0.0011851 | 0.021003 | 增益 |
| stream5 vs stream4 | 1 | 0.0061004 | -0.0065195 | 0.02091 | 区间含零 |
| stream5 vs stream4 | 2 | 0.0050966 | -0.013016 | 0.024299 | 区间含零 |
| 4 vs 0 | 1–4 | 0.055135 | 0.04224 | 0.068471 | 增益 |
| 5 vs 0 | 1–4 | 0.074191 | 0.062629 | 0.086009 | 增益 |
| 2 vs 0 | 1–4 | 0.047582 | 0.03605 | 0.058899 | 增益 |
| 3 vs 0 | 1–4 | 0.02982 | 0.019472 | 0.041315 | 增益 |
| 5 vs 3 | 1–4 | 0.044371 | 0.039491 | 0.048192 | 增益 |
| 5 vs 2 | 1–4 | 0.026609 | 0.015431 | 0.038863 | 增益 |

同预算内部消融排序达到预设方向。

| comparison | delta | passed |
|---|---|---|
| 4 vs 2 | 0.0075527 | 是 |
| 4 vs 3 | 0.025314 | 是 |
| 5 vs 2 | 0.026609 | 是 |
| 5 vs 3 | 0.044371 | 是 |
| 2 vs 0 | 0.047582 | 是 |
| 3 vs 0 | 0.02982 | 是 |

## 表 3　扩散步数与合并深度

组名的 k 为每个 16 词元子块的去噪步数，d 为合并深度。深度 1、2、3 分别对应 8×、16×、32× 理论总压缩比（96 词元压至 24 槽后继续合并）。

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5_k1 | 0.14895 | 0.25341 | 0.050901 | 0.016351 | 0.048765 | 0.052002 | 0.048815 | 0.011208 | 0.011773 | 0.045037 | 0.042657 | 0.066293 | 0.063505 | 0.89213 |
| 5_k2 | 0.14895 | 0.32002 | 0.079214 | 0.027469 | 0.076526 | 0.060895 | 0.057402 | 0.029593 | 0.028461 | 0.051578 | 0.049997 | 0.10721 | 0.10408 | 0.85169 |
| 5_k4 | 0.14895 | 0.3538 | 0.083595 | 0.034663 | 0.082214 | 0.068061 | 0.06336 | 0.02374 | 0.02413 | 0.049785 | 0.04641 | 0.11521 | 0.11448 | 0.85393 |
| 5 | 0.14895 | 0.37017 | 0.086412 | 0.038587 | 0.084257 | 0.065463 | 0.062774 | 0.040969 | 0.040361 | 0.050689 | 0.047914 | 0.11455 | 0.11205 | 0.87416 |

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2_d1 | 0.13614 | 0.39039 | 0.076809 | 0.030739 | 0.07536 | 0.04811 | 0.04677 | 0.02683 | 0.026498 | 0.028126 | 0.025563 | 0.11065 | 0.10885 | 0.87865 |
| 2_d2 | 0.11593 | 0.38435 | 0.061717 | 0.021583 | 0.060246 | 0.04582 | 0.043448 | 0.016145 | 0.014779 | 0.034051 | 0.031954 | 0.087358 | 0.086214 | 0.89663 |
| 2 | 0.11889 | 0.37779 | 0.059803 | 0.020929 | 0.057839 | 0.039119 | 0.038254 | 0.019201 | 0.018134 | 0.031439 | 0.030435 | 0.085226 | 0.08245 | 0.88315 |
| 4_d1 | 0.14026 | 0.39047 | 0.07252 | 0.026815 | 0.071013 | 0.042305 | 0.042726 | 0.03122 | 0.029527 | 0.04381 | 0.03793 | 0.10144 | 0.09982 | 0.87865 |
| 4_d2 | 0.12723 | 0.39105 | 0.07965 | 0.034663 | 0.078719 | 0.050593 | 0.048544 | 0.027299 | 0.028675 | 0.049322 | 0.046135 | 0.11257 | 0.11137 | 0.89213 |
| 4 | 0.11968 | 0.38374 | 0.067356 | 0.028123 | 0.064981 | 0.054885 | 0.051148 | 0.0276 | 0.026149 | 0.03176 | 0.029526 | 0.090472 | 0.088186 | 0.90562 |
| 5_d1 | 0.1758 | 0.37335 | 0.099009 | 0.034663 | 0.096375 | 0.069905 | 0.066589 | 0.041598 | 0.039125 | 0.036598 | 0.034007 | 0.13727 | 0.1348 | 0.83596 |
| 5_d2 | 0.15908 | 0.37697 | 0.092872 | 0.037279 | 0.091629 | 0.068773 | 0.06502 | 0.040956 | 0.041829 | 0.040409 | 0.038032 | 0.12631 | 0.12522 | 0.87416 |
| 5 | 0.14895 | 0.37017 | 0.086412 | 0.038587 | 0.084257 | 0.065463 | 0.062774 | 0.040969 | 0.040361 | 0.050689 | 0.047914 | 0.11455 | 0.11205 | 0.87416 |

![扩散步数](figures/fig1_diffusion_steps_curve.png)

![压缩深度](figures/fig2_compression_depth_tradeoff.png)

## 表 4　流式增量写入与问答

冻结参数，单次写入沿受影响路径纯前向重算。agreement 为逐题答案字符串与对应静态组完全一致的比例。变化量以对应静态组为基线。

| inserts | mean_ms | p95_ms | max_merges |
|---|---|---|---|
| 3682 | 47.106 | 67.52 | 3 |

| group | recall | semantic | f1 | em | rouge_l | cat1_f1 | cat1_rouge_l | cat2_f1 | cat2_rouge_l | cat3_f1 | cat3_rouge_l | cat4_f1 | cat4_rouge_l | cat5_abstention | agreement | f1_change | cat1_f1_change | cat2_f1_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stream4 | 0.10411 | 0.37462 | 0.058459 | 0.020275 | 0.05795 | 0.042722 | 0.041939 | 0.029167 | 0.028023 | 0.044705 | 0.04586 | 0.076362 | 0.076009 | 0.9191 | 0.75025 | -0.0088967 | -0.012163 | 0.0015662 |
| stream5 | 0.12602 | 0.35773 | 0.069827 | 0.023545 | 0.068313 | 0.048823 | 0.045743 | 0.034263 | 0.033675 | 0.039915 | 0.039613 | 0.093599 | 0.092127 | 0.89438 | 0.6925 | -0.016586 | -0.016641 | -0.0067054 |

## 联合回忆原样案例

共有 1529 个符合条件的实测轨迹，其中联合回忆 F1 为零 1244 个，低于单点 65 个，高于单点 129 个。同一问题优先展示两个直接同父叶子的轨迹。案例先纳入可用的零分及退步案例，再纳入增益案例，其余按记录顺序选取。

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
["Caroline: Since we last spoke, some big things have happened.\nCaroline: Last week I went to an LGBTQ+ pride parade.\nCaroline: Everyone was so happy and it made me feel like I belonged.", "Caroline: A lot's happened since we talked.\nCaroline: I went to a pride parade last Friday and it was awesome - so much energy and love everywhere.\nCaroline: Really made me proud and reminded me how important it is to keep standing up for equality."]
root
["Caroline: Caroline's I've been a bit of a perfectioner lately. Caroline: Caroline's I've been trying to be a bit more relaxed lately. Caroline", "Carolineanie: I'm glad to hear that you's been from afar family Melanie: I'm glad to hear that you've been from afar family Caroline family"]
parent
Caroline: Caroline since last we spoke we talked about things happened happened Caroline: Caroline last week I went to a event with it was so much and so music Caroline
step1
Caroline:______________ Last week_________________________._
step2
Caroline: Since__ spoke__________ Last week_ went___________ Everyone was_ happy________._
step4
Caroline: Since we last spoke, some________ Last week_ went______ parade_
Caroline: Everyone was so happy___ me___ belonged._
step8
Caroline: Since we last spoke, some big things have happened.
Caroline: Last week I went to the lgbt pride parade.
Caroline: Everyone was so happy and it made me feel like I belonged.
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
["Melanie: Have you tried it yet?\nCaroline: Nah, I haven't. I've been busy painting - here's something I just finished.\nMelanie: Wow Caroline, that looks amazing!\nMelanie: Those colors are so vivid, it really looks like a real sunset.", "Melanie: What gave you the idea to paint it?\nCaroline: Thanks, Melanie! I painted it after I visited the beach last week.\nCaroline: Just seeing the sun dip below the horizon, all the amazing colors - it was amazing and calming."]
root
["Carolineanie: I've been reading a lot of self fiction books lately. Melanie: I've been reading a lot of science fiction and fantasy books lately.", "Carolineanie: I'm glad to hear you're doing so well Caroline! Carolineanie: I'm glad to hear you're doing so well, Caroline! Caroline"]
parent
Carolineanie: I haven't painted since painting at beach house, just finished Melanie: I've tried it before but haven't painted it's been for years
step1
Melanie______________ I painted______________ the____ horizon_______________
step2
Melanie:__ me__________ I painted it after____________ the sun__ the horizon__________.____
step4
Melanie: What gave me_ idea_ paint______ I painted it after__ to the beach_ week_____ the sun_ below the horizon with all__ colors_____. I___
step8
Melanie: What gave me the idea to paint the picture?
Mel: I painted it after I went to the beach last week.
Caroline: Seeing the sun set below the horizon with all those beautiful colors was so amazing and calming. I agree.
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
0.058823529411764705
single_f1
0.07142857142857142
question
In what ways is Caroline participating in the LGBTQ community?
original
["Caroline: It was wonderful to see how the audience related to what I said and how it inspired them to be better allies.\nCaroline: Conversations about gender identity and inclusion are so necessary and I'm thankful for being able to give a voice to the trans community.\nMelanie: Wow, Caroline, you're doing an awesome job of inspiring others with your journey.\nMelanie: It's great to be part of it and see how you're positively affecting so many.", "Melanie: Talking about inclusivity and acceptance is crucial, and you're so brave to speak up for the trans community.\nMelanie: Keep up the great work!\nCaroline: Thanks Mel! Your kind words mean a lot.\nCaroline: Sharing our experiences isn't always easy, but I feel it's important to help promote understanding and acceptance."]
root
["Carolineanie: I'm glad to hear that you're feeling a little better Melanie: I'm glad to hear that you're feeling a little better Caroline Caroline", "Carolineanie: I'm happy to be helping others and making a difference! Melanie: I'm glad to be helping you and others and making a difference!"]
parent
Melanie: I'm glad to hear that you're feeling a better better Melanie: I'm glad to hear that you're feeling a better better than better
step1
Caroline_______ audience_______ by____________ identity__ is necessary________________ community__Caroline___________ your__
_______________________._
step2
Caroline: It_____ audience_______ by______Mel____ about identity__ is necessary________ voice___ voice___ community.
Caroline___________ your_.
Mel___________ community and_________._
step4
Caroline: It's_ to see an audience_______ by_____
Melanie:_ conversations about identity__ is necessary and I'm____ a voice___ voice_ the_ community.
Caroline:_'s_____ inspiring__ your_.
Melanie: It's______ this community and I'm_____ affecting_._
step8
Caroline: It's wonderful to see an audience that's feel related to and inspired by their friends and allies.
Melanie: Having conversations about identity and gender is necessary and I'm grateful that I have a voice to give my voice in the trans community.
Caroline: It's wonderful to see you people inspiring others on your journey.
Melanie: It's great to be a part of this community and I'm glad that I'm directly affecting others.
prediction
Caroline is sharing her experiences, using her voice to promote better understanding and acceptance, and lifting others up within the LGBTQ community.
single_prediction
Caroline is using her voice to make a difference and lift others up within the LGBTQ community.
gold
Joining activist group, going to pride parades, participating in an art show, mentoring program
~~~~

### c00_q057

~~~~text
qid
c00_q057
conv
0
category
2
f1
0.0
single_f1
0.2857142857142857
question
When did Caroline encounter people on a hike and have a negative experience?
original
["Caroline: Hey Mel! How're ya doin'?\nCaroline: Recently, I had a not-so-great experience on a hike.\nCaroline: I ran into a group of religious conservatives who said something that really upset me.", "Caroline: Hey, Mel! How's it going?\nCaroline: There's something I want to tell you.\nCaroline: I went hiking last week and got into a bad spot with some people."]
root
["Carolineanie: I's been a bit of a gry person lately. Melanie: I'm glad to hear you're making a break, Carolineanie.", "Melanie: I'm going to the australian outback later this summer Melanie: I'm going to the australian outback later this summer Melanie Australia"]
parent
Caroline: Caroline: I ran into a group of religious and spotted some people Caroline: Caroline: I had something to great to tell to them experience at hike
step1
Caroline__ Mel____________ I_______Caroline_______ got__________
step2
Caroline:_ Mel__'s_________ I______
Caroline:______ got into_________
step4
Caroline:_ Mel,_'s___
Caroline:___ I______
Caroline: I went hiking last__ got into a____ some people__
step8
Caroline: Hey Mel, how's it going?
Caroline: There's something I'd like to tell you.
Caroline: I went hiking last week and got into a bad spot because of some people.
prediction
Caroline encountered people on a hike and had a negative experience recently while hiking, specifically mentioning running into a group of religious conservatives that said something upsetting to her.
single_prediction
Last week.
gold
The week before 25 August 2023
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
0.4
single_f1
0.0
question
When did Melanie run a charity race?
original
["Melanie: Congrats Caroline! Good on you for going after what you really care about.", "Caroline: We want it to spread understanding and acceptance - let's make it happen!"]
root
["Melanie: I'm looking to find a place to play music music. Melanie: I'm looking to find a place to play music and play music.", "Caroline: I'm't sure if I'm ready for a relationship yet. Caroline: I'm not sure if I'm ready for a relationship yet either."]
parent
Carolineanie: Hey Caroline, good luck on your going! Carolineanie Carolineanie: Caroline, I'm going and it's really nice to me! Carolineanie
step1
_____ spread_________
step2
Caroline:___ spread_________
step4
Caroline: I want it spread understanding________
step8
Caroline: I want it spread understanding. Let's make it happen.
prediction
Last week, as mentioned in the conversation from 25 May 2023.
single_prediction
Last week.
gold
The sunday before 25 May 2023
~~~~

### c00_q015

~~~~text
qid
c00_q015
conv
0
category
1
f1
0.18181818181818182
single_f1
0.15384615384615385
question
What activities does Melanie partake in?
original
["Melanie: No doubts, Caroline. You have such a caring heart - they'll get all the love and stability they need!\nMelanie: Excited for this new chapter!", "Melanie: Those joyful moments definitely show us life's beauty."]
root
["Melanie: I's been trying to be a lot more active lately. Melanie: I'm trying to be a lot more active with my kids too.", "Melanie: I'm going to the australian outback later this summer Melanie: I'm going to the australian outback later this summer Melanie Australia"]
parent
Melanie: Those cheerful people might actually care about life, they're better Melanie: I'm excited about the new chapter in my life, I'm better
step1
Melanie________________
step2
Melanie:____ moments__________
step4
Melanie: Those__ joyful moments______'s beauty._
step8
Melanie: Those are the joyful moments, they they show you life's beauty.
prediction
Melanie engages in painting, particularly nature and art-inspired pieces, and enjoys activities like beach trips and family camping.
single_prediction
Melanie partakes in painting, particularly nature and art-inspired paintings.
gold
pottery, camping, painting, swimming
~~~~

### c00_q038

~~~~text
qid
c00_q038
conv
0
category
1
f1
0.3157894736842105
single_f1
0.0
question
What activities has Melanie done with her family?
original
["Melanie: No doubts, Caroline. You have such a caring heart - they'll get all the love and stability they need!\nMelanie: Excited for this new chapter!", "Melanie: Those joyful moments definitely show us life's beauty."]
root
["Melanie: I's been trying to be a lot more active lately. Melanie: I'm trying to be a lot more active with my kids too.", "Melanie: I'm going to the australian outback later this summer Melanie: I'm going to the australian outback later this summer Melanie Australia"]
parent
Melanie: Those cheerful people might actually care about life, they're better Melanie: I'm excited about the new chapter in my life, I'm better
step1
Melanie________________
step2
Melanie:____ moments__________
step4
Melanie: Those__ joyful moments______'s beauty._
step8
Melanie: Those are the joyful moments, they they show you life's beauty.
prediction
Melanie has engaged in pottery, painting, and family camping trips with her family.
single_prediction
Insufficient information.
gold
Pottery, painting, camping, museum, swimming, hiking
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
0.08
single_f1
0.0
question
What is Caroline excited about in the adoption process?
original
["Caroline: So glad you bonded over our love of nature.\nCaroline: Last Friday I went to a council meeting for adoption.\nCaroline: It was inspiring and emotional - so many people wanted to create loving homes for children in need.", "Caroline: Wow, Mel, you're amazing!\nCaroline: Volunteering and making a difference- it's so heartwarming.\nCaroline: You're an inspiration to us all!"]
root
["Caroline: I'm glad she's able to meow her way now. Caroline: I'm glad she's able to meow her own way now. Caroline", "Carolineanie: I'm glad I're helping someone else's family too. Melanie: I'm glad I'm helping a part of someone else's family."]
parent
Caroline: Wow, Mel're amazing! Caroline: That's heartwarming. Caroline: Volunteering at a shelter making adoption easier, it's so heartwarming
step1
Caroline____________Caroline____ went__ council___________________ loving_____._
step2
Caroline:__________
Caroline____ went to_ council meeting__________________ loving___ in need._
step4
Caroline:____ bonded__ our__
Caroline: Last__ went to_ council meeting_ adoption_
Caroline:________ people wanted to_ loving__ children in need._
step8
Caroline: So Caroline and we bonded based over our nature.
Caroline: Last night I went to a council meeting about adoption.
Caroline: It was inspiring and emotional that so many people wanted to give loving homes to children in need.
prediction
Caroline is excited about the inclusivity of support in the adoption process and her own family expanding with adopted children.
single_prediction
Caroline is excited about taking the step to raise a child through adoption.
gold
creating a family for kids who need one
~~~~

### c00_q089

~~~~text
qid
c00_q089
conv
0
category
4
f1
0.24242424242424243
single_f1
0.08
question
What does Melanie think about Caroline's decision to adopt?
original
["Caroline: Their inclusivity and support really spoke to me.\nMelanie: That's great, Caroline! Loving the inclusivity and support.\nMelanie: Anything you're excited for in the adoption process?\nCaroline: I'm thrilled to make a family for kids who need one.", "Caroline: It's a big decision, but I think I'm ready to give all my love to a child.\nCaroline: I got lots of help from this adoption advice/assistance group I attended. It was great!\nMelanie: Caroline, congrats! So proud of you for taking this step."]
root
["Carolineanie: I'm glad I're helping someone else's family too. Melanie: I'm glad I'm helping a part of someone else's family.", "Melanie: I's been trying to be a lot more active lately. Melanie: I'm trying to be a lot more active with my kids too."]
parent
Melanie: I'm glad to have a family with kids and one child Caroline: I'm glad to have a family with kids and one child Caroline one
step1
Caroline__'s______________ child__Mel__________ and______ance________ Caroline____________ step___
step2
Caroline:_'s a_____________ child_
Melanie_________ and______ance group_ attended_____ Caroline__'m________ this step___
step4
Caroline:_'s a big decision but__'m______ a child.
Melanie:______ adoption_ and___/assistance group I attended_____ Caroline, I'm________ this step.!_
step8
Caroline: It's a big decision but think I'm ready to give my to raise a child.
Melanie: I've learned a lot from adoption advice and the adoption advice/assistance group I attended.
Melanie: Caroline, I'm so proud you're brave enough to take this step.!
prediction
Melanie thinks positively about Caroline's decision to adopt, expressing pride in Caroline's bravery and believing she will provide love and stability.
single_prediction
Melanie thinks positively about Caroline's decision to adopt, expressing pride in her bravery.
gold
she thinks Caroline is doing something amazing and will be an awesome mom
~~~~

### c00_q100

~~~~text
qid
c00_q100
conv
0
category
4
f1
0.23529411764705882
single_f1
0.14285714285714285
question
What kind of place does Caroline want to create for people?
original
["Caroline: We all have unique paths, and by working together we can build a more inclusive and understanding world.\nCaroline: I'm going to keep using my voice to make a change and lift others up.\nCaroline: And you're part of that!", "Caroline: Knowing I'm helping create a more loving world is amazing.\nCaroline: I'm really thankful for my friends, family and mentors' support.\nCaroline: It inspires me to keep making art, too."]
root
["Carolineanie: I'm happy to be helping others and making a difference! Melanie: I'm glad to be helping you and others and making a difference!", "Melanie: I's been trying to be a lot more active lately. Melanie: I'm trying to be a lot more active with my kids too."]
parent
Caroline: Caroline: Caroline: Caroline: Caroline: Caroline: Caroline Caroline: Caroline: Caroline: Caroline: Caroline: Caroline: Caroline: Caroline: Caroline:
step1
Caroline_ We_____________ understanding____Caroline__________ a__ lift________________
step2
Caroline: We all____________ understanding___
Caroline:_________ a_ and lift____Caroline_______ too___
step4
Caroline: We all have unique paths_ working_______ understanding_ world.
Caroline: I'm_______ a_ and lift_ up.
Caroline:______ too.__
step8
Caroline: We all have unique paths, working together to build a more inclusive and understanding new world.
Caroline: I'm going to use my voice to make a difference and lift others up.
Caroline: You're part of that, too.
prediction
Caroline wants to create a more inclusive and understanding world.
single_prediction
A more inclusive and understanding new world.
gold
a safe and inviting place for people to grow
~~~~
