## E1 单层还原（test 前 n 块；cos / top1）

| tag | 退化 | 采样 | project | cos | top1 |
|---|---|---|---|---|---|
| main_cold | sim | cold | False | 0.8283 | 0.5146 |
| none_sim | sim | none | False | 0.8297 | 0.4834 |

## 文本解码（E0 上限 / 还原后）

| name | 句数 | BLEU-4 | ROUGE-L | chrF | 数字召回 | 专名召回 | 说话人严格正确 | 前缀丢失 | 换人 | 格式差异 | 其他 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ceiling_allblocks | 13536 | 80.72 | 92.51 | 89.04 | 0.9747 | 0.9849 | 0.8376 | 0.1424 | 0.0005 | 0.0013 | 0.0182 |
| main_cold | 13536 | 34.93 | 51.36 | 48.44 | 0.5823 | 0.4918 | 0.7312 | 0.0734 | 0.163 | 0.0018 | 0.0307 |
| none_sim | 13536 | 34.0 | 50.51 | 47.71 | 0.5696 | 0.5102 | 0.7334 | 0.0707 | 0.1642 | 0.0014 | 0.0303 |
| tree_main_m1 | 3328 | 12.03 | 23.48 | 23.43 | 0.3333 | 0.1911 | 0.5288 | 0.0373 | 0.3675 | 0.0012 | 0.0652 |
| tree_main_m4 | 3328 | 35.04 | 51.27 | 48.65 | 0.5556 | 0.4973 | 0.7392 | 0.0652 | 0.1575 | 0.0027 | 0.0355 |

## E3 树实验（每格 cos / top1）

| tag | pairing | 结构 | m1 | m2 | m3 | m4 |
|---|---|---|---|---|---|---|
| main | same | single | 0.829 / 0.5156 | 0.8295 / 0.5207 | 0.8271 / 0.5042 | 0.8279 / 0.5177 |
| main | same | balanced | 0.6857 / 0.2455 | 0.6925 / 0.2608 | 0.6875 / 0.2428 | 0.6857 / 0.2455 |
| main | same | chain | 0.6131 / 0.1463 | 0.5897 / 0.0953 | 0.6856 / 0.2422 | 0.8279 / 0.5177 |
| none | same | single | 0.8307 / 0.4853 | 0.8305 / 0.482 | 0.8287 / 0.4823 | 0.8292 / 0.4841 |
| none | same | balanced | 0.6895 / 0.2308 | 0.6953 / 0.2353 | 0.6919 / 0.2323 | 0.6893 / 0.2332 |
| none | same | chain | 0.6192 / 0.1397 | 0.5949 / 0.0895 | 0.6891 / 0.2302 | 0.8292 / 0.4841 |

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

