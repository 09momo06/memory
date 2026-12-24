# E0 复核材料

生成时间：2026-11-17T10:11:43.903365+08:00

测试句直接经过 SONAR 编码和解码，不进行压缩。按脚本默认评估前 200 块，共 3200 句。全部指标来自 `dec_ceiling.json`。

| 指标 | 结果 |
|---|---:|
| BLEU-4 | 77.13 |
| ROUGE-L | 91.45 |
| chrF | 87.99 |
| 数字召回 | 100.00% |
| 专名召回 | 98.49% |
| 说话人正确率 | 90.72% |

数字召回分母为 14 处阿拉伯数字，专名召回分母为 859 处按项目规则抽取的候选。

已观察到部分说话人前缀丢失，示例见下面第一对；指标不是对全部事实正确性的证明。

## 前 20 对原样 REF/HYP

```text
===== block 0 =====
REF: Caroline: Hey Mel! Good to see you!
HYP: Hey Mel! Good to see you!

REF: Caroline: How have you been?
HYP: Caroline: How have you been?

REF: Melanie: Hey Caroline! Good to see you!
HYP: Hey Caroline! Good to see you!

REF: Melanie: I'm swamped with the kids & work.
HYP: Melanie: I'm awash with the kids & work.

REF: Melanie: What's up with you? Anything new?
HYP: Melanie: What's up with you? Anything new?

REF: Caroline: I went to a LGBTQ support group yesterday and it was so powerful.
HYP: Caroline: I went to a LGBTQ support group yesterday and it was so powerful.

REF: Melanie: Wow, that's cool, Caroline!
HYP: Melanie: Wow, that is cool, Caroline!

REF: Melanie: What happened that was so awesome?
HYP: Melanie: What happened that was so awesome?

REF: Melanie: Did you hear any inspiring stories?
HYP: Melanie: Did you hear any inspiring stories?

REF: Caroline: The transgender stories were so inspiring!
HYP: Caroline: The transgender stories were so inspiring!

REF: Caroline: I was so happy and thankful for all the support.
HYP: Caroline: I was so happy and thankful for all the support.

REF: Melanie: Wow, love that painting!
HYP: Melanie: Wow, love that painting!

REF: Melanie: So cool you found such a helpful group.
HYP: Melanie: So cool you found such a helpful group.

REF: Melanie: What's it done for you?
HYP: Melanie: What's it done for you?

REF: Caroline: The support group has made me feel accepted and given me courage to embrace myself.
HYP: Caroline: The support group has made me feel accepted and given me courage to embrace myself.

REF: Melanie: That's really cool. You've got guts. What now?
HYP: Melanie: That's really cool. You got guts. What now?

===== block 1 =====
REF: Caroline: Gonna continue my edu and check out career options, which is pretty exciting!
HYP: Caroline: Gonna continue my edu and check out career options, which is pretty exciting!

REF: Melanie: Wow, Caroline! What kinda jobs are you thinkin' of?
HYP: Wow, Caroline, what kind of jobs are you thinking of?

REF: Melanie: Anything that stands out?
HYP: Melanie: Anything that stands out?

REF: Caroline: I'm keen on counseling or working in mental health - I'd love to support those with similar issues.
HYP: Caroline: I'm keen on counseling or working in mental health - I'd like to support those with similar problems.

```

## 原始 JSON

```json
{
  "name": "ceiling",
  "n_sent": 3200,
  "BLEU4": 77.13,
  "ROUGE_L": 91.45,
  "chrF": 87.99,
  "num_recall": 1.0,
  "n_num": 14,
  "name_recall": 0.9849,
  "n_name": 859,
  "speaker_acc": 0.9072
}
```

按 AGENT.md 的 E0 关卡暂停，阶段 3、训练和 E1/E2/E3 均未运行。已恢复物理 GPU 4 的 40 GiB 临时保留，正式任务前通过本项目停止文件交接。项目位于 `/mnt/disk2/lj/dmem`，原 `/home/lj/wtr/dmem` 为同一项目的入口。
