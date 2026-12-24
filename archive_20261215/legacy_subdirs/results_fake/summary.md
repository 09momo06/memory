## E1 单层还原（test 前 n 块；cos / top1）

| tag | 退化 | 采样 | project | cos | top1 |
|---|---|---|---|---|---|
| fixed_cold | fixed | cold | False | 0.9654 | 0.5 |
| main_cold | sim | cold | False | 0.9724 | 0.5 |
| none_fixed | fixed | none | False | 0.9654 | 0.5 |
| none_sim | sim | none | False | 0.9724 | 0.5 |

## E3 树实验（每格 cos / top1）

| tag | pairing | 结构 | m1 | m2 | m3 | m4 |
|---|---|---|---|---|---|---|
| main | same | single | 0.9721 / 0.4958 | 0.9723 / 0.4958 | 0.9728 / 0.4958 | 0.973 / 0.5042 |
| main | same | balanced | 0.9355 / 0.2458 | 0.9314 / 0.25 | 0.9343 / 0.2542 | 0.9359 / 0.2458 |
| main | same | chain | 0.8949 / 0.15 | 0.8907 / 0.15 | 0.9108 / 0.2 | 0.973 / 0.5042 |
| none | same | single | 0.9721 / 0.5 | 0.9723 / 0.5 | 0.9728 / 0.5 | 0.973 / 0.5 |
| none | same | balanced | 0.9355 / 0.25 | 0.9314 / 0.25 | 0.9343 / 0.2542 | 0.9359 / 0.2458 |
| none | same | chain | 0.8949 / 0.15 | 0.8907 / 0.15 | 0.9108 / 0.2 | 0.973 / 0.5 |

## E4 合并相似度诊断

```
{
 "sim": {
  "quantiles(10,25,50,75,90)": [
   0.886,
   0.895,
   0.901,
   0.906,
   0.908
  ],
  "frac<0.0": 0.0,
  "frac<0.2": 0.0,
  "frac<0.4": 0.0
 },
 "fixed": {
  "quantiles(10,25,50,75,90)": [
   0.889,
   0.895,
   0.9,
   0.904,
   0.907
  ],
  "frac<0.0": 0.0,
  "frac<0.2": 0.0,
  "frac<0.4": 0.0
 },
 "random_pair_quantiles(10,50,90)": [
  -0.029,
  0.012,
  0.065
 ],
 "corr(block_min_merge_sim, block_restore_cos)": 0.7585
}
```
