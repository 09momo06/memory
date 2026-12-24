# dataset_v1：真实数据方案

本目录只做一件事：把 LoCoMo 的 QA 标注映射到现有的 846 个块，让"该还原哪段记忆"有 gold。
不改任何既有文件，不训练、不评测。

---

## 1. 数据怎么分工

| 用途 | 数据 | 规模 | 说明 |
|---|---|---|---|
| 训练 | MSC `train` | 28384 块 | 真实多 session 对话，已经在用 |
| 验证 | MSC `valid` | 806 块 | 只用于选模，不参与训练 |
| 评测 | LoCoMo | 846 块 / 13536 句 | 只评测。**不参与训练** |
| 诊断 | 合成受控集 | 32 根 | 降级：只用来给错误分类，不进训练、不进主表 |

合成的受控数据不是没用，是它只能回答"编号为什么丢"这类机制问题。
它不能回答"这套东西有没有用"，因为它的四个叶在设计上就是同分布的。

## 2. LoCoMo 的 QA 怎么变成金标

`locomo10.json` 里每条 QA 带 `evidence`，形如 `["D1:3"]`，指向某个 turn 的 `dia_id`。
本模块把它映射成句子下标和块下标：

```
dia_id → turn → 该 turn 切出的若干句 → 句子下标 → 块下标 = 句子下标 // 16
```

映射的前提是句子序列和现有 `data/test_sents.json` 完全一致，所以脚本第一步就逐条比对，
不一致直接退出，不产出任何东西。这样块编号和 `data/test_x.npy`（`[846,16,1024]`）严格对齐。

## 3. 三个指标

1. **块级 recall@k**：query 就是 QA 的 question，看命中的块里有没有 evidence 所在的块。
   这是"路由"的唯一合法指标，比之前那套"叶内相似度 margin"干净得多。
2. **答案准确率**：只解压命中块 → 还原文字 → 交给冻结的 reader 答题。
   这是终评，也是你说的"最终看模型能不能答对"。
3. **无关内容率**：还原出来的文字里，和 evidence 无关的句子占多少。
   这是用来和 RAG 划清界限的那个数。

## 4. 泄漏纪律

- LoCoMo 只进评测。任何形式的微调、选超参、调阈值都不许碰它。
- 选模只看 MSC valid。
- 默认前 5 段对话算 dev，后 5 段算 test；`--dev-convs` 可以改。
- 报告里必须写清楚：最终确认用的是哪几段、有没有被反复看过。

## 5. 用法

```bash
cd /home/lj/wtr/dmem
.conda/envs/dmem/bin/python -m improvements.dataset_v1.locomo_qa --check
.conda/envs/dmem/bin/python -m improvements.dataset_v1.locomo_qa \
    --out data/locomo_qa_blocks.jsonl
```

第一条只做句子校验（几秒），通过了再跑第二条。产物：

- `data/locomo_qa_blocks.jsonl`：每条 QA 一行，含 `question / answer / evidence / sent_ids / blocks / split / category`
- `data/locomo_qa_blocks.manifest.json`：数量、覆盖情况、源文件与产物的 SHA256

字段说明：

| 字段 | 含义 |
|---|---|
| `split` | `dev` / `test`，按对话切 |
| `blocks` | evidence 落在哪些块（可能不止一个，多跳题会出现） |
| `sent_ids` | 全局句子下标，和 `test_sents.json` 一致 |
| `missing_evidence` | evidence 里的 dia_id 在对话里找不到的回数 |

## 6. 已知限制

- LoCoMo 只有 10 段对话，test 只有 5 段，结论的方差会大，别报太细的小数。
- 一部分 QA 是多跳的，evidence 跨块，recall@1 会偏低；这类要单独报，不能混进平均。
- 有些 QA 的答案不在 evidence 里（属于对抗/开放域），脚本不判断，交给评测阶段过滤。
- 想加 LongMemEval 的话，它自带 500 题、长历史，结构比 LoCoMo 规整，可以复用同一套映射思路。
