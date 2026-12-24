"""Verify the Stage 1 stop record without tuning filters or running other stages."""
import csv
from pathlib import Path
import sys
from .config import DATA, ROOT, read, rows, sha, save, hashes, table


def verify(run):
    status = read(run/'status.json')
    s0 = status['stage0_preflight']
    s1 = status['stage1_chunk_audit']
    assert s0['status']=='PASS' and s1['status']=='FAIL'
    assert hashes()==read(run/'protected_hashes_before.json')
    assert (run/'old_env_before.sha256').read_bytes()==(run/'old_env_after.sha256').read_bytes()
    for stage in [s0,s1]:
        for filename,digest in list(stage['sha256'].items()):
            path = run/filename
            if not path.exists() and path.parent.name.startswith('tmp') and path.name=='_remote_module_non_scriptable.py':
                stage.setdefault('expired_torch_temporary_files',{})[filename]=stage['sha256'].pop(filename)
                continue
            assert sha(path)==digest, filename
        for filename,digest in stage['source_sha256'].items():
            assert sha(ROOT/filename)==digest, filename
    stats = read(run/'filter_audit.json')
    original = len(read(DATA/'test_sents.json'))
    retained = {i for block in rows(run/'locomo.jsonl') for i in block['ids']}
    evidence = [i for q in rows(DATA/'locomo_qa_blocks.jsonl') for i in q['sent_ids']]
    hits = sum(i in retained for i in evidence)
    assert (original,len(retained),len(evidence),hits)==tuple(
        stats[k] for k in ['sentences','kept','evidence','evidence_kept'])
    removed = original-len(retained)
    rate = removed/original
    coverage = hits/len(evidence)
    with (run/'filter_audit.csv').open() as f:
        row = list(csv.DictReader(f))[-1]
    assert abs(rate-float(row['removed_rate']))<1e-12 and coverage==float(row['retention'])
    assert rate<.1 and coverage>=.95 and not stats['passed']
    summary = [dict(split=s,events=sum(1 for _ in rows(run/(s+'.jsonl'))))
               for s in ['train','valid','locomo']]
    table(run/'event_counts.csv',summary)
    s1['gates']=dict(removed_rate=dict(range=[.10,.35],actual=rate,passed=False),
                     evidence_retention=dict(minimum=.95,actual=coverage,passed=True))
    s1['stop_reason']='REMOVAL_RATE_BELOW_MINIMUM'
    s1['protected_inputs_unchanged_at_stop']=True
    s1['postcheck_source_sha256']=sha(Path(__file__))
    report = f"""# 关联记忆树实验停止报告

运行 `{run.name}` 在 Stage 1 停止。寒暄剔除率低于规定下限，Stage 2 至 Stage 5 未执行。

| Stage 1 指标 | 实测计数 | 实测比例 | 关卡要求 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 剔除句子 | {removed:,} / {original:,} | {rate:.4%} | 10%–35% | 未通过 |
| 保留黄金证据句引用 | {hits:,} / {len(evidence):,} | {coverage:.4%} | ≥95% | 通过 |
| 去重后保留黄金证据句 | {len(retained.intersection(evidence)):,} / {len(set(evidence)):,} | {stats['unique_retention']:.4%} | 辅助核验 | — |

证据按非空映射的句子 ID 统计。相同句子被多题引用时，第二行按引用次数计数，第三行只计一次。已从事件块重新计算两项关卡指标，与 [审计表](filter_audit.csv) 一致。各数据集的事件块数量见 [事件统计](event_counts.csv)。

过滤器从 MSC 训练集统计词频，按 MSC 验证集信息密度的第 18 百分位校准，并采用实现时设定的 4.5 上限。本次冻结阈值为 {stats['threshold']}。审计没有触发证据保留率低于 95% 时的保守放宽条件。未依据 LoCoMo 调整阈值或检查漏题内容。

## Stage 0 已通过

独立环境、公共模型文件及张量索引均通过核验，旧环境文件哈希一致。六项 CPU 测试全部通过。单卡 NF4 的 10-token 掩码预测、词嵌入范数和双向注意力实测见 [底座检查](backbone_check.json)。

## 停止时核验

五项受保护输入的 SHA256 与启动时一致。本次未进行训练、正式问答评测或增量实验。各阶段耗时、显存峰值和文件哈希见 [运行状态](status.json)。PyTorch 退出时自动删除的临时文件单独记录，不计入持久化产物。
"""
    (run/'report.md').write_text(report)
    for filename in ('report.md','event_counts.csv'):
        s1['sha256'][filename]=sha(run/filename)
    save(run/'status.json',status)
    for stage in [s0,s1]:
        assert all(sha(run/k)==v for k,v in stage['sha256'].items())
    print(s1['gates'],summary,'verified',len(s0['sha256'])+len(s1['sha256']))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
