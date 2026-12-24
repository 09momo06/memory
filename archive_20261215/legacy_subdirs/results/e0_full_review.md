# 全量 LoCoMo SONAR E0 复核

生成时间：2026-11-17T10:39:18.465810+08:00

覆盖全部 10 段对话、13626 句，包含原分块舍弃的 90 句尾部。沿用项目切句、说话人前缀和只使用 text 的规则。直接编码再解码，不压缩；复用已有 13536 句编码，补编码 90 句。解码 batch_size=32，其余模型与解码参数保持不变。

| 指标 | 全量结果 |
|---|---:|
| BLEU-4 | 80.67 |
| ROUGE-L | 92.49 |
| chrF | 89.02 |
| 数字召回 | 97.47%（77/79） |
| 专名召回 | 98.44%（2967/3014） |
| 说话人正确率 | 83.74% |

数据源：`dec_ceiling_full.json`、`ceiling_full_audit.json`。原 846 个完整块范围的结果另存 `dec_ceiling_allblocks.json`，共 13536 句。原先 3200 句的结果保留不变。

## 数字召回的两处损失

两处都是 `4th` 改写为 `fourth`，数字 4 的语义保留；原指标按阿拉伯数字字符串匹配，因此计为未召回。保留原指标，不额外更改评分规则。

```text
REF: John: Yeah, last year I had a basketball game where we were trailing big time in the 4th quarter.
HYP: John: Yeah, last year I had a basketball game where we were lagging big time in the fourth quarter.
```

```text
REF: John: My favorite was when we were down 10 in the 4th and I hit the buzzer-beater shot to win.
HYP: John: My favorite was when we were down 10 in the fourth and I hit the buzzer-shot to win.
```

## 全量说话人错误

严格前缀比较共发现 2216 句不一致。

| 类型 | 句数 |
|---|---:|
| 无前缀或未按标准格式解析出前缀 | 1942 |
| 大小写或引号格式变化 | 17 |
| 明确换成同一对话另一位说话人 | 7 |
| John → Jon 拼写变化 | 116 |
| 其他姓名缩写、拼写或前缀异常 | 134 |

多数属于前缀缺失或格式问题，但确实存在说话人串换，不能将全部不一致都视为格式问题。自动文件中 speaker_from_another_conversation 这 116 句全部是 John → Jon，仅因 Jon 恰好也是其他对话的人名而命中，不能据此推断跨对话混淆。其他 134 句包含姓名缩写、拼写变化、姓名改写及正文被解析为前缀等情况，保留原始证据，不把它们统称为真实换人。

### 明确的 7 处同对话换人

对话 3，句子索引 146：

```text
REF: Maria: Oh John, that sounds tough.
HYP: John: Oh John, that sounds hard.
```

对话 4，句子索引 533：

```text
REF: Nate: Sorry to hear that, Joanna.
HYP: Joanna: Sorry to hear that, Joanna.
```

对话 6，句子索引 1031：

```text
REF: Andrew: That's such a lovely picture, Audrey!
HYP: Audrey: That is such a lovely picture, Audrey!
```

对话 7，句子索引 240：

```text
REF: James: Hey John! Long time no chat - I adopted a pup from a shelter in Stamford last week and my days have been so much happier with him in the fam.
HYP: John: Hey John! Long no talk- - I adopted a puppy from a shelter in Stamford last week and my days have been much happier with him in the family.
```

对话 8，句子索引 38：

```text
REF: Jolene: Sorry to hear about your dad, Deborah.
HYP: Deborah: Sorry to hear about your dad, Deborah.
```

对话 10，句子索引 566：

```text
REF: Dave: Your car looks great, Calvin!
HYP: Calvin: Your car looks great, Calvin!
```

对话 10，句子索引 626：

```text
REF: Calvin: Thanks for the offer, Dave.
HYP: Dave: Thanks for the offer, Dave.
```

## 各对话结果

对话编号为原始数据顺序的 1–10。数据源：`dec_ceiling_full_by_conversation.json`。

| 对话 | 句数 | BLEU-4 | ROUGE-L | chrF | 数字召回 | 专名召回 | 说话人正确率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1067 | 79.30 | 92.45 | 89.65 | 100.00% | 99.35% | 90.91% |
| 2 | 841 | 70.40 | 88.75 | 83.94 | 100.00% | 95.83% | 89.06% |
| 3 | 1609 | 79.76 | 92.53 | 89.12 | 100.00% | 98.89% | 91.36% |
| 4 | 1331 | 78.95 | 91.91 | 87.77 | 100.00% | 97.64% | 64.99% |
| 5 | 1628 | 77.09 | 91.26 | 87.45 | 81.82% | 98.55% | 95.21% |
| 6 | 1535 | 79.26 | 92.27 | 88.00 | 100.00% | 93.79% | 78.05% |
| 7 | 1547 | 85.00 | 94.59 | 92.09 | 100.00% | 99.70% | 94.51% |
| 8 | 1368 | 83.42 | 93.65 | 90.70 | 100.00% | 100.00% | 89.40% |
| 9 | 1177 | 81.64 | 92.77 | 89.70 | 100.00% | 98.17% | 71.45% |
| 10 | 1523 | 82.60 | 93.21 | 89.74 | 100.00% | 98.97% | 71.04% |

## 分布在全部 10 段对话的 20 对原样示例

每段各选一个完全一致和一个严格说话人不一致的例子。全部预测保存在 `predictions_ceiling_full.jsonl` 和 `samples_ceiling_full.txt`。

### 对话 1

```text
REF: Caroline: How have you been?
HYP: Caroline: How have you been?
```

```text
REF: Caroline: Hey Mel! Good to see you!
HYP: Hey Mel! Good to see you!
```

### 对话 2

```text
REF: Gina: Sorry about your job Jon, but starting your own business sounds awesome!
HYP: Gina: Sorry about your job Jon, but starting your own business sounds awesome!
```

```text
REF: Gina: Hey Jon! Good to see you. What's up? Anything new?
HYP: Hey! Jon! Good to see you. What's up? Any new?
```

### 对话 3

```text
REF: John: Anything exciting happening for you?
HYP: John: Anything exciting happening for you?
```

```text
REF: Maria: Hey John! Long time no see! What's up?
HYP: Hey John! Long time no see! What's up?
```

### 对话 4

```text
REF: Nate: Anything fun going on?
HYP: Nate: Anything fun going on?
```

```text
REF: Nate: Hey Joanna! Long time no see! What's up?
HYP: Hey Joanna, long time no see! What's up?
```

### 对话 5

```text
REF: Tim: Anything interesting happening for you?
HYP: Tim: Anything interesting happening for you?
```

```text
REF: Tim: Last night I joined a fantasy literature forum and had a great talk about my fave books.
HYP: T: Last night I joined a fantasy literature forum and had a great talk about my favorite books.
```

### 对话 6

```text
REF: Audrey: So I got these new collars and tags for my dogs - so cute!
HYP: Audrey: So I got these new collars and tags for my dogs - so cute!
```

```text
REF: Audrey: Hey Andrew! Good to see ya!
HYP: Hey Andrew! Good to see you!
```

### 对话 7

```text
REF: John: Hey! Glad to finally talk to you.
HYP: John: Hey! Glad to finally talk to you.
```

```text
REF: John: I want to ask you, what motivates you?
HYP: Jon: I want to ask you, what motivates you?
```

### 对话 8

```text
REF: Deborah: How's your week going? Anything fun happened?
HYP: Deborah: How's your week going? Anything fun happened?
```

```text
REF: Jolene: Hi Deb! Good to meet you!
HYP: Hi Deb! Delighted to meet you!
```

### 对话 9

```text
REF: Evan: Glad you asked, we went to Rockies, check it out.
HYP: Evan: Glad you asked, we went to Rockies, check it out.
```

```text
REF: Sam: Hey Evan, good to see you!
HYP: Hey Evan, good to see you!
```

### 对话 10

```text
REF: Dave: I attended this awesome event recently.
HYP: Dave: I attended this awesome event recently.
```

```text
REF: Calvin: Hey Dave! Nice to meet you!
HYP: Hey Dave! Nice to meet you!
```

已完成全量 E0；阶段 3 和训练尚未启动。结束后已恢复物理 GPU 4 的 40 GiB 临时保留。
