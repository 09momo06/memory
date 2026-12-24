## 结果摘要

比较口径：E0 与 E1 使用同一批 846 块、13536 句；E3 为 208 组，单个叶子的文本评测为 3328 句。历史的3200句 E0 与未截断到完整块的全句 E0 不用于本轮主比较。

1. **E0**：BLEU-4 80.72，ROUGE-L 92.51，数字召回 97.47%，专名召回 98.49%。

2. **E1**：Top-1 从 48.34% 到 51.46%，提高 3.12 个百分点；BLEU-4 从 34.0 到 34.93，变化 +0.93。cos 从 0.8297 到 0.8283，变化 -0.0014。

3. **E2**：8步 Top-1 单调上升：48.83% → 49.03% → 49.40% → 49.73% → 50.04% → 50.59% → 51.15% → 51.46%。

4. **E3**：四个叶子的平均 Top-1：

| 结构 | 不还原 | 主方法 | 主方法增益（百分点） |
|---|---:|---:|---:|
| 单层 | 48.34% | 51.46% | 3.11 |
| 平衡树 | 23.29% | 24.87% | 1.58 |
| 链 | 23.59% | 25.04% | 1.45 |

主方法链结构 m1 的 Top-1 为 14.63%，m4 为 51.77%，相差 37.14 个百分点。

5. **实体召回与丢失交集**：

| 设置 | 数字召回 | 专名召回 |
|---|---:|---:|
| E0 上限 | 97.47% | 98.49% |
| 不还原 | 56.96% | 51.02% |
| 主方法 | 58.23% | 49.18% |

按原实体抽取和命中规则，逐句、逐参考实体出现位置统计：

| 实体 | 主方法丢失 | 其中 E0 也丢失 | 占主方法丢失的比例 |
|---|---:|---:|---:|
| 数字 | 33 | 2 | 6.06% |
| 专名 | 1519 | 42 | 2.76% |
| 合计 | 1552 | 44 | 2.84% |

这里统计的是与不压缩编解码上限的丢失交集，不能单独归因于编码器，也不以汇总召回率之比冒充实体交集。

## 原样示例

### main_cold：较好（block 0，位置 14）

```text
REF: Caroline: The support group has made me feel accepted and given me courage to embrace myself.
HYP: Caroline: The support group has made me feel accepted and given me courage to embrace myself.
```

### main_cold：失败（block 2，位置 9）

```text
REF: Melanie: Thanks, Caroline! The event was really thought-provoking.
HYP: Caroline: It's good to know. I'm taking care of myself. I'm taking care of myself.
```

未召回的参考实体：Caroline。

### tree_main_m1：较好（block 20，位置 2）

```text
REF: Melanie: Just got some new shoes, too!
HYP: Melanie! Just got some new shoes, too!
```

### tree_main_m1：失败（block 759，位置 6）

```text
REF: Dave: Definitely, Cal! Let's grab some food and I'll show you my favorite spots in the city.
HYP: Dave: Wow! Save it for me. Save it for me.
```

未召回的参考实体：Cal。

