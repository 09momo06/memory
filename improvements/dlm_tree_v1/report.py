"""Derive all tables, plots and cases from measured per-question output."""
import csv
import json
from collections import defaultdict
from math import isfinite
from statistics import mean
from .config import rows, read, save, table


ABLATIONS = ('0', '1', '2', '3', '4', '5', 'Oracle')
STEPS = ('5_k1', '5_k2', '5_k4', '5')
DEPTHS = {g: (f'{g}_d1', f'{g}_d2', g) for g in ('2', '4', '5')}
STATIC = (*ABLATIONS, '4_once', *STEPS[:-1], *(g for group in DEPTHS.values() for g in group[:-1]))
STREAM = ('stream4', 'stream5')


def records(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def reader_groups(path, expected, reference=None):
    groups = defaultdict(dict)
    for row in records(path):
        group, qid = row['group'], row['qid']
        if not qid or qid in groups[group]:
            raise RuntimeError(f'Missing or duplicate QA ID in {group}: {qid}')
        groups[group][qid] = row
    if set(groups) != set(expected):
        raise RuntimeError(f'Unexpected Reader groups in {path.name}: {sorted(groups)}')
    if reference is None:
        reference = groups[expected[0]]
    if (len(reference) != 1974 or len({r['conv'] for r in reference.values()}) != 10
            or {r['category'] for r in reference.values()} != set('12345')):
        raise RuntimeError('Incomplete LoCoMo protocol coverage')
    for group, sample in groups.items():
        if sample.keys() != reference.keys():
            raise RuntimeError(f'Mismatched LoCoMo QA IDs: {group}')
        for qid, row in sample.items():
            if any(row[k] != reference[qid][k] for k in ('conv', 'category', 'question', 'answer')):
                raise RuntimeError(f'Mismatched LoCoMo metadata in {group}: {qid}')
            fields = ('abstention',) if row['category'] == '5' else ('f1', 'em', 'rouge_l')
            if group != '0':
                fields += ('recall',)
                if row['semantic']:
                    fields += ('semantic',)
            if any(not isfinite(float(row[k])) for k in fields):
                raise RuntimeError(f'Non-finite LoCoMo metric in {group}: {qid}')
    return {g: groups[g] for g in expected}


def summarize(run, streaming=False):
    static = reader_groups(run/'per_query.csv', STATIC)
    groups = reader_groups(run/'stream.csv', STREAM, static['0']) if streaming else static
    result = {}
    for g, sample in groups.items():
        def avg(name, cat=None):
            vals = [float(r[name]) for r in sample.values() if r[name] and
                    (cat is None or r['category'] == str(cat))]
            return mean(vals) if vals else None
        result[g] = dict(group=g, **{k: avg(k) for k in ('recall', 'semantic', 'f1', 'em', 'rouge_l')},
                         **{f'cat{i}_{k}': avg(k, i) for i in range(1, 5) for k in ('f1', 'rouge_l')},
                         cat5_abstention=avg('abstention', 5))
    if streaming:
        for g, sample in groups.items():
            baseline = static[g.removeprefix('stream')]
            result[g]['agreement'] = mean(r['prediction'] == baseline[qid]['prediction']
                                          for qid, r in sample.items())
            for category in (None, '1', '2'):
                key = f'cat{category}_f1_change' if category else 'f1_change'
                result[g][key] = mean(float(r['f1']) - float(baseline[qid]['f1'])
                                      for qid, r in sample.items() if r['f1'] and
                                      (category is None or r['category'] == category))
        costs = records(run/'insertions.csv')
        if len({r['conv'] for r in costs}) != 10:
            raise RuntimeError('Incomplete incremental insertion coverage')
        latency = sorted(float(r['ms']) for r in costs)
        max_merges = max(int(r['merges']) for r in costs)
        if any(not isfinite(ms) or ms < 0 for ms in latency) or max_merges > 3:
            raise RuntimeError('Incremental insertion cost or depth violation')
        metrics = dict(inserts=len(costs), mean_ms=mean(latency),
                       p95_ms=latency[int(.95 * len(latency))], max_merges=max_merges)
        table(run/'incremental_cost.csv', [metrics])
        table(run/'incremental_scores.csv', list(result.values()))
        save(run/'stage4_incremental.json', dict(**metrics, groups=result))
    else:
        tree = read(run/'tree_validation.json')
        save(run/'splitter_ablation.json',[dict(head=name,steps=n,split_leaf_cos=tree[key],
             qa_f1=result[g]['f1'],recall=result[g]['recall'],text_steps=8)
             for name,n,g,key in [('once',1,'4_once','once_leaf_cos'),('split',4,'4','split_leaf_cos')]])
        table(run/'stage3_ablation_table.csv', [result[g] for g in ABLATIONS])
        table(run/'curves.csv', list(result.values()))
        save(run/'routing_metrics.json', {g: r['recall'] for g, r in result.items()})


def audits(run):
    filtering = read(run/'filter_audit.json')
    pool_n = len(read(run/'msc_chitchat_pool.json'))
    retention = [float(filtering[k]) for k in ('retention', 'unique_retention')]
    if not all(isfinite(v) and v >= .98 for v in retention) or pool_n < 500:
        raise RuntimeError('Stage 1 evidence retention or MSC pool gate failed')
    training = read(run/'training_gate.json')
    drops = [float(training[k]) for k in ('nll_drop', 'salient_nll_drop')]
    if not all(isfinite(v) for v in drops) or max(drops) < .25:
        raise RuntimeError('Stage 2 masked NLL improvement gate failed')
    actual = training['actual_phase_b_steps']
    capped = training['early_time_cap_triggered']
    if (type(capped) is not bool or type(actual) is not int or
            actual != 2000 or training['phase_a']!=2400 or not training['phase_b_freeze_verified']
            or training['pairwise_z_cos']>=.70 or training['rouge_l']<.25
            or training['split_leaf_cos']<.75 or training['route_top2']<.60
            or training['split_leaf_cos']<=training['once_leaf_cos'] or not 0<=training['length_mae']<=10
            or training['generated_blocks']!=200 or not training['phase_a_reused']):
        raise RuntimeError('Stage 2 Phase B completion outside permitted budget')
    suppression = read(run/'chitchat_suppression_audit.json')
    diagnostics = []
    for split in ('msc_valid', 'locomo'):
        values = suppression[split]
        if values['n'] != 200:
            raise RuntimeError(f'Incomplete chitchat audit on {split}')
        fields = ('content_gate', 'social_gate', 'suppression_ratio', 'cosine', 'mean_pool_cosine',
                  'centered_cosine','gate_off_cosine','gate_off_centered_cosine','centered_gate_on_minus_off')
        record = dict(split=split, n=values['n'], **{k: float(values[k]) for k in fields})
        if any(not isfinite(record[k]) for k in fields):
            raise RuntimeError(f'Non-finite chitchat audit on {split}')
        record['cosine_delta'] = record['cosine'] - record['mean_pool_cosine']
        diagnostics.append(record)
    return (dict(**{k: filtering[k] for k in ('removed_rate', 'retention', 'unique_retention')},
                 pool_n=pool_n), diagnostics,
            {k: training[k] for k in ('nll_drop', 'salient_nll_drop', 'actual_phase_b_steps',
                                       'pairwise_z_cos','rouge_l','split_leaf_cos','once_leaf_cos','route_top2')})


def render(data):
    keys = list(data[0])
    def fmt(v):
        if v is None or v == '':
            return '—'
        if isinstance(v, bool):
            return '是' if v else '否'
        try:
            return f'{float(v):.5g}'
        except ValueError:
            return str(v)
    return '\n'.join(['| '+' | '.join(keys)+' |','|'+'---|'*len(keys)]+[
        '| '+' | '.join(fmt(row[k]) for k in keys)+' |' for row in data])


def validation_notes(run):
    """Summarize repeated outputs without editing generation or changing scoring."""
    from collections import Counter
    gate = read(run/'training_gate.json')
    if not (run/'validation_canvas.json').exists():
        return []
    samples = read(run/'validation_canvas.json')
    counts = Counter(r['generated'].casefold() for r in samples)
    key,n = counts.most_common(1)[0]
    examples = [samples[0],next((r for r in samples[1:] if r['generated'].casefold()==key),samples[1])]
    notes = ['## MSC 还原质量与耗时',
             f"本轮 Stage 2 用时 {gate['elapsed_s']/60:.1f} 分钟，含权重核验、重建缓存、Phase B 和验证。",
             f"忽略大小写后，最常见的完整输出在 {len(samples)} 块中出现 {n} 次（{n/len(samples):.1%}）。"
             "下方原样展示首个验证块和另一个验证样例。"
             "平均 ROUGE-L 不能衡量每个事件是否准确还原。"]
    for row in examples:
        notes.append(f"~~~~text\n{row['source']}\n\n→\n{row['generated']}\n~~~~")
    if (run/'tree_validation.json').exists():
        metrics = read(run/'tree_validation.json')
        notes.extend(['## MSC 三层树验证',
                      '逐槽余弦来自同会话八叶树，Top-2 用原块冻结语义作为查询，中间层保留四个候选，最终取两片叶子。'
                      '此自检索任务不等同于问答检索。',
                      render([metrics])])
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        out = run/'figures'
        out.mkdir(exist_ok=True)
        fig,axes = plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
        for ax,field,title,threshold in zip(axes,['split_leaf_cos','route_top2'],
                                             ['Depth-3 leaf cosine','Within-session Top-2'],[.75,.60]):
            value = metrics[field]
            labels,values,colors = ['Top-2'],[value],['#217470' if value>=threshold else '#bb572c']
            if field=='split_leaf_cos':
                labels,values = ['1 step','4 steps'],[metrics['once_leaf_cos'],value]
                colors = ['#7d8e9d','#217470' if value>=threshold and value>values[0] else '#bb572c']
            bars = ax.bar(labels,values,width=.45,color=colors)
            ax.bar_label(bars,fmt='%.4f',padding=4)
            ax.set_ylim(min(-.05,value-.1),1.12)
            ax.set_title(title)
            ax.axhline(threshold,color='#293541',linestyle='--',label=f'Gate {threshold:.2f}')
            ax.legend(loc='lower right')
        fig.savefig(out/'tree_validation.png',dpi=220)
        plt.close(fig)
        notes.append('![MSC 三层树验证](figures/tree_validation.png)')
    return notes


def macro_diagnostics(run):
    """Count displayed texts, including repeated retrieval of the same node."""
    from collections import Counter
    counts = {name:Counter() for name in ('root','parent','leaf')}
    by_conv = {name:defaultdict(set) for name in counts}
    for row in rows(run/'recalled_memories/5.jsonl'):
        outputs = dict(root=row['root_text'],parent=[t['parent'] for t in row['trajectories']],
                       leaf=[s[-1] for s in row['leaf_steps']])
        for level,texts in outputs.items():
            counts[level].update(texts)
            for s in texts:
                by_conv[level][s].add(row['conv'])
    result = []
    for level,c in counts.items():
        total = sum(c.values())
        common,n = c.most_common(1)[0]
        result.append(dict(level=level,displays=total,unique_texts=len(c),most_frequent=n,
                           fraction=n/total,cross_conversation_texts=sum(len(v)>1 for v in by_conv[level].values()),
                           conversations_with_most_frequent=len(by_conv[level][common])))
    table(run/'readout_diagnostics.csv',result)
    return result


def canvas_comparison(run,plt):
    from .config import sha
    reuse = read(run/'phaseA_reuse.json')
    prior = run.parent/reuse['source_run']/'validation_2400.json'
    if sha(prior)!=reuse['source_validation_sha256']:
        raise RuntimeError('Source validation changed')
    old,new = read(prior),read(run/'validation_canvas.json')
    if len(new)!=200 or [r['source'] for r in old]!=[r['source'] for r in new]:
        raise RuntimeError('Unpaired MSC validation samples')
    summary = []
    for name,low,high in [('all',1,96),('1–32',1,32),('33–64',33,64),('65–96',65,96)]:
        ix = [i for i,r in enumerate(new) if low<=r['true_length']<=high]
        if not ix:
            continue
        def avg(data,key):
            return mean(len(data[i]['generated'].split()) if key=='words' else data[i][key] for i in ix)
        summary.append(dict(tokens=name,n=len(ix),original_words=mean(len(new[i]['source'].split()) for i in ix),
                            old_words=avg(old,'words'),new_words=avg(new,'words'),
                            old_rouge_l=avg(old,'rouge_l'),new_rouge_l=avg(new,'rouge_l')))
    table(run/'canvas_comparison.csv',summary)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    axes[0].scatter([r['true_length'] for r in new],[r['predicted_length'] for r in new],s=11,alpha=.55)
    axes[0].plot([0,96],[0,96],'--',color='0.4')
    axes[0].set(xlabel='True tokens incl. EOT',ylabel='Predicted tokens',title='MSC validation (200 blocks)')
    for ax,key,title in zip(axes[1:],['words','rouge_l'],['Generated words','ROUGE-L']):
        for label,version,color in [('v1.4','old','#75869c'),('v1.5','new','#147b71')]:
            ax.plot([r['tokens'] for r in summary[1:]],[r[version+'_'+key] for r in summary[1:]],
                    marker='o',label=label,color=color)
        ax.set(title=title,xlabel='True target length (tokens)')
        ax.set_ylim(bottom=0)
        ax.legend()
    fig.savefig(run/'figures'/'canvas_comparison.png',dpi=220)
    plt.close(fig)
    return summary


def version_comparison(run,current):
    """Read the previous evaluation only after training and both evaluations finish."""
    from .config import sha
    from numpy.random import default_rng
    import numpy as np
    prior = run.parent/read(run/'phaseA_reuse.json')['source_run']
    state = read(prior/'status.json')
    rng = default_rng(42)
    summary = []
    for stage,name,groups in [('stage3_qa_eval','per_query.csv',STATIC),('stage4_incremental','stream.csv',STREAM)]:
        if sha(prior/name)!=state[stage]['sha256'][name]:
            raise RuntimeError('Previous QA file changed')
        old = reader_groups(prior/name,groups,current['0'])
        for group in groups:
            data = current[group]
            by_conv = defaultdict(list)
            for q,row in data.items():
                if row['f1']:
                    by_conv[row['conv']].append(float(row['f1'])-float(old[group][q]['f1']))
            n = np.array([len(rows) for rows in by_conv.values()])
            sums = np.array([sum(rows) for rows in by_conv.values()])
            idx = rng.integers(0,len(n),size=(10000,len(n)))
            lo,hi = np.quantile(sums[idx].sum(1)/n[idx].sum(1),[.025,.975])
            def avg(rows,key):
                values = [float(r[key]) for r in rows.values() if r[key]]
                return mean(values) if values else None
            summary.append(dict(group=group,old_recall=avg(old[group],'recall'),new_recall=avg(data,'recall'),
                                old_f1=avg(old[group],'f1'),new_f1=avg(data,'f1'),delta_f1=sums.sum()/n.sum(),
                                ci_low=lo,ci_high=hi))
    table(run/'version_comparison.csv',summary)
    return [r for r in summary if r['group'] in (*ABLATIONS,*STREAM)]


def report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from numpy.random import default_rng
    import numpy as np
    filtering, diagnostics, training = audits(run)
    static = reader_groups(run/'per_query.csv', STATIC)
    stream = reader_groups(run/'stream.csv', STREAM, static['0'])
    out = run/'figures'
    out.mkdir(exist_ok=True)
    curves = records(run/'curves.csv')
    data = {r['group']:r for r in curves}
    for filename,x,xlabel,series in [
        ('fig1_diffusion_steps_curve',[1,2,4,8],'Text denoising steps',
         [('Semantic cosine','semantic',STEPS),
          ('QA token F1','f1',STEPS)]),
        ('fig2_compression_depth_tradeoff',[1,2,3],'Merge depth',
         [('Joint recall','f1',DEPTHS['5']), ('Associative tree','f1',DEPTHS['4']),
          ('Chain','f1',DEPTHS['2'])])]:
        separate = filename.startswith('fig1')
        fig, axes = plt.subplots(1, 2 if separate else 1, figsize=(8 if separate else 7,4),
                                 squeeze=False, layout='constrained')
        ax = axes[0,0]
        for i,(label,field,names) in enumerate(series):
            if separate:
                ax = axes[0,i]
                ax.set_title(label)
                ax.set_xlabel(xlabel)
                ax.set_xticks(x)
                ax.grid(alpha=.2)
            ax.plot(x,[float(data[n][field]) for n in names],marker='o',linewidth=2,label=label,color=f'C{i}')
        if filename == 'fig2_compression_depth_tradeoff':
            ax.set_xticks(x, ('1 (8×)', '2 (16×)', '3 (32×)'))
            ax.set_xlabel(xlabel)
            ax.set_ylabel('QA token F1')
            ax.grid(alpha=.2)
            ax.legend()
        fig.savefig(out/(filename+'.png'),dpi=350)
        plt.close(fig)
    predictions = static | stream
    rng = default_rng(42)
    intervals = []
    comparisons = [
        ('4', '2', None), ('4', '3', None), ('5', '4', None), ('5', '4', 1), ('5', '4', 2),
        ('stream5', 'stream4', None), ('stream5', 'stream4', 1), ('stream5', 'stream4', 2),
        ('4', '0', None), ('5', '0', None), ('2', '0', None), ('3', '0', None),
        ('5', '3', None), ('5', '2', None),
    ]
    for a, b, cat in comparisons:
        delta = defaultdict(list)
        for key, row in predictions[a].items():
            if row['f1'] and (cat is None or str(cat) == row['category']):
                delta[row['conv']].append(float(row['f1']) - float(predictions[b][key]['f1']))
        sums = np.array([sum(v) for v in delta.values()])
        counts = np.array([len(v) for v in delta.values()])
        idx = rng.integers(0, len(delta), size=(10000, len(delta)))
        lo, hi = np.quantile(sums[idx].sum(1) / counts[idx].sum(1), [.025, .975])
        verdict = '增益' if lo > 0 else '下降' if hi < 0 else '区间含零'
        intervals.append(dict(compare=a + ' vs ' + b, category=cat or '1–4',
                              delta=float(sums.sum() / counts.sum()), ci_low=float(lo),
                              ci_high=float(hi), verdict=verdict))
    table(run/'paired.csv', intervals)

    required = [(a, b) for a in ('4', '5') for b in ('2', '3')] + [('2', '0'), ('3', '0')]
    f1 = {g: float(data[g]['f1']) for g in ABLATIONS}
    efficacy = [dict(comparison=f'{a} vs {b}', delta=f1[a] - f1[b], passed=f1[a] > f1[b])
                for a, b in required]
    curve = [float(data[g]['f1']) for g in STEPS]
    monotonic = all(a<=b for a,b in zip(curve,curve[1:])) and curve[-1]>curve[0]
    questions = dict(q1=all(d['suppression_ratio']>2.5 and d['cosine_delta']>0 for d in diagnostics),
        q2=intervals[0]['ci_low']>0, q3=intervals[1]['ci_low']>0 and monotonic,
        q4=float(data['4']['recall'])>=.15,
        q5=all(float(data[a]['recall'])>float(data[b]['recall']) for a,b in [('5','4')])
           and mean(float(r['recall']) for r in stream['stream5'].values())>mean(float(r['recall']) for r in stream['stream4'].values())
           and all(intervals[i]['delta']>0 for i in (3,4,6,7)))
    save(run/'scientific_acceptance.json', dict(
        questions=questions,monotonic_f1=monotonic, supplementary_order=efficacy,
        chitchat=diagnostics, paired=intervals))
    q1 = []
    for row in diagnostics:
        gate = '门控比超过 2.5 倍' if row['suppression_ratio'] > 2.5 else '门控比未超过 2.5 倍'
        cosine = '高于' if row['cosine_delta'] > 0 else '等于' if row['cosine_delta'] == 0 else '低于'
        q1.append(f"{row['split']} 上{gate}，注入稳定度{cosine}均值池化基线 "
                  f"（差值 {row['cosine_delta']:+.5g}）。")
    def comparison(index):
        row = intervals[index]
        return (f"{row['compare']} 在类别 {row['category']} 的 F1 差为 {row['delta']:+.4f}，"
                f"95% 区间 [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]（{row['verdict']}）。")
    validation = canvas_comparison(run,plt)
    gate = read(run/'training_gate.json')
    devices = read(run/'device_config.json')
    from .qa_reader import score
    artifacts = []
    for group in ('1','2','3','4','5','stream4','stream5'):
        counts = [r['memory'].count('<|endoftext|>') for r in rows(run/'recalled_memories'/(group+'.jsonl'))]
        artifacts.append(dict(group=group, n=len(counts), mean_end_tokens=mean(counts),
                              repeated_end_rate=mean(c >= 2 for c in counts),
                              fact_abstention=mean(score(r['prediction'], None, 5)['abstention']
                                                   for r in predictions[group].values() if r['category'] != '5'),
                              literal_abstention=mean(r['prediction'].strip() == 'Insufficient information'
                                                   for r in predictions[group].values() if r['category'] != '5')))
    table(run/'generation_diagnostics.csv', artifacts)
    spectrum = read(run/'subspace.json')
    readouts = macro_diagnostics(run)
    cost = records(run/'incremental_cost.csv')[0]
    versions = version_comparison(run,predictions)
    sections = [
        '# 关联记忆树与渐进回忆 v1.5',
        f"运行 `{run.name}`。训练只用 MSC，问答评测只用 LoCoMo。随机种子为 42。"
        f"复用 `20261217_112202` 已完成 {gate['phase_a']} 步的 Phase A，本轮新增 0 步。Phase B 及一步对照均完成 {gate['actual_phase_b_steps']} 步。"
        '问答使用只读 Qwen2.5-7B-Instruct，零温贪心解码，最多生成 64 个新 token。',
        '记忆编码使用双向 ICAE 与仅编码启用的 EncLoRA。解码时将 24 个槽嵌入用户消息，冻结原始 LLaDA，按 16 词元分块解码。轨迹拼接各子块在同一块内步数的状态。',
        '主提示头为 `Dialogue transcript:`。屏蔽特殊控制符和非英文词元，允许常用英文引号与破折号。仅首块屏蔽五类拒答词根，可能影响本来就包含道歉的对话。',
        'Phase B 冻结编码器，将配对兄弟的主成分按奇偶通道交织，用独立的四步残差网络分裂。路由对九个原型取最大余弦。路由配对扣除 0.03 × 时间序号距离 / 当前层节点数。长度头和宏观头的峰值学习率分别为 0.001 与 0.00002，长度损失系数为 0.01。主题读出先无梯度分裂至叶子，再对对应槽取均值。',
        f"MSC 训练集 {spectrum['leaves']:,} 个冻结叶子中随机抽取 {spectrum['sampled_slots']:,} 个中心化槽拟合主基底。前 512 个方向的能量占比为 {spectrum['energy']['512']:.2%}，正交误差最大值为 {spectrum['orthogonality_max_error']:.3g}。",
        '## 相同问题上的版本对照',
        '旧版为 20261217_112202。两版逐题对齐，F1 差按对话重采样 10,000 次计算 95% 区间。两版同时改变了文本解码、搜索和树训练，不能将问答变化全部归因于长度预测。',
        render(versions),
        '## 五项实测结论',
        '**Q1　压缩内去寒暄。** ' + ''.join(q1) + '门控含信息量先验，稳定度与均值池化的差异不能单独归因于一致性损失。',
        '同一批注入在去均值后，开启门控相对关闭门控的余弦变化为 ' + '，'.join(
            f"{r['split']} {r['centered_gate_on_minus_off']:+.4f}" for r in diagnostics) + '。',
        '**Q2　关联树与机械链。** ' + comparison(0),
        '**Q3　扩散与一步解码。** ' + comparison(1) + '组 3 与 4 的四步分裂和逐题叶向量哈希一致，仅改变文本去噪步数。'
        + ('组 5 步数曲线呈单调增益。' if monotonic else '组 5 步数曲线未呈单调增益。'),
        '**Q4　定位与多尺度回忆。** ' +
        f"组 4 与组 5 的证据覆盖率分别为 {float(data['4']['recall']):.2%} 和 {float(data['5']['recall']):.2%}。"
        '组 4 的目标为 15%。组 5 可额外读取同父兄弟。定位指标不代表恢复了正确事实，文末保留宏观印象和逐步显影原文。',
        '**Q5　同父兄弟联合回忆。** 静态评测中，' + comparison(3) + comparison(4) +
        '流式评测中，' + comparison(6) + comparison(7) +
        f"共进行 {cost['inserts']} 次零更新写入，平均耗时 {float(cost['mean_ms']):.2f} 毫秒，P95 为 {float(cost['p95_ms']):.2f} 毫秒。",
        '## 表 1A　寒暄清理与黄金证据保留',
        render([filtering]),
        '重复计数和去重证据保留率均须达到 98%，MSC 训练寒暄池须至少含 500 条。'
        '清理率记录为实测值。',
        '## 表 1B　压缩内去寒暄及训练关卡',
        render(diagnostics),
        '每个评测集取 200 块，每块注入两句 MSC 训练寒暄。抑制比为实词与寒暄词的平均门控之比。关闭门控时有效位置均设为 1。两组使用相同的注入及 MSC 训练槽均值，中心化后逐槽计算余弦。',
        render([training]),
        '表中 NLL 降幅、块间余弦和 rouge_l 引自已验证的历史 Phase A。Phase A 的全词或高显著词掩码 NLL 相对零记忆基线降幅至少一项达到 25%，块间余弦低于 0.70，全掩码八步 ROUGE-L 至少 0.25。Phase B 四步逐槽余弦至少 0.75 且严格高于一步，MSC 全会话原块自检索的 Top-2 命中率至少 60%。',
        '## 全画布解码与长块完整度',
        'LengthHead 在原叶子和恢复叶子上联合学习含一个 EOT 的有效长度。length_mae 在全部 MSC 验证原块上计算，门槛为 10 个词元。恢复叶子的误差另列。正文使用预测长度，前 80% 禁止 EOT。宏观解码固定 32 个位置。',
        '按真实目标长度分组，对照同一批 200 个 MSC 验证块，旧值来自历史 Phase A，均使用冻结原叶子及八步解码。词数按空白切分。生成变长本身不能证明事实正确。',
        '![预测长度与分段还原质量](figures/canvas_comparison.png)',
        render(validation),
        *validation_notes(run),
        '各进程独立查询 GPU。静态召回完成后按追加指示优先选空闲的 GPU 1，否则选空闲显存最多的单卡。设备编号为物理编号，空闲显存的单位为 MiB。',
        render([{k:d[k] for k in ('task','index','free_mib','mode')} for d in devices if d['task']!='env']),
        '## 表 2　静态问答与分支 Recall@2',
        'LoCoMo 共 10 段长对话，按映射后的黄金证据计分，包含 1,974 个问题。'
        '类别 1–4 使用逐题分数的微平均。类别 5 单列拒答率。空白表示不适用。'
        'Recall@2 从两个导航分支的取回事件计算黄金句 ID 的覆盖比例，联合组也包含取回的同父兄弟。'
        '语义余弦将冻结 DLM 语义向量减去 MSC 训练集前 4,096 块的均值，再做 L2 归一化，比较回忆文本与黄金证据。',
        '组 0 为闭卷，组 1 与组 2 分别为机械链的一步和扩散解码，'
        '组 3 与组 4 分别为关联树的一步和扩散解码，组 5 在组 4 基础上加入联合回忆。'
        'Oracle 以冻结 DLM 检索两个未压缩原文块，作为原文参照。',
        render(records(run/'stage3_ablation_table.csv')),
        '## 附表　分裂头对照',
        '固定关联树与八步文本解码。逐槽余弦来自 MSC 验证集，问答与覆盖率来自 LoCoMo。',
        render(read(run/'splitter_ablation.json')),
        '## 原始生成质量与局限',
        '从首个会话结束符截断，显影过程中永久屏蔽填充符。下表统计每条回忆中 `<|endoftext|>` 的平均次数、出现至少两次的比例，'
        '类别 1–4 的 fact_abstention 使用类别 5 的同一拒答判定，忽略大小写和末尾标点并接受同义拒答。'
        'literal_abstention 只计算逐字匹配 `Insufficient information` 的比例，带句号不计入。'
        f"组 4 和组 5 的归一化拒答率分别为 {artifacts[3]['fact_abstention']:.2%} 和 {artifacts[4]['fact_abstention']:.2%}。"
        'Reader 只读取带各自日期的叶子，根和父节点主题仅用于案例。语义向量只编码前 192 个词元。'
        '本轮没有独立去符号对照，无法量化它们对分数的因果影响。',
        render(artifacts),
        '### 多尺度读出的重复情况',
        render(readouts),
        '按组 5 每道题实际展示的文本计数，未按节点去重。同一节点可被多个问题命中，因此不同文本数不能直接用来估计不同节点数量。'
        f"根摘要中最常见的一句占 {readouts[0]['fraction']:.2%}，出现在 {readouts[0]['conversations_with_most_frequent']} 段不同对话中。"
        f"根摘要中有 {readouts[0]['cross_conversation_texts']} 种文本出现在多段会话，父摘要中有 {readouts[1]['cross_conversation_texts']} 种。"
        '此处只统计完全相同的文本。多样性提高不能证明摘要中的人名或事件准确，案例中仍可能出现重复或不通顺的句子。',
        '## 配对比较与科学验收',
        'F1 差按同题配对计算，按对话进行 10,000 次自助抽样，给出 95% 区间。'
        '区间含零的比较未确认差异。增益与下降均按 F1 原始方向报告。',
        render(intervals),
        '同预算内部消融排序' + ('达到预设方向。' if all(r['passed'] for r in efficacy)
                                  else '未达到预设方向。'),
        render(efficacy),
        '## 表 3　扩散步数与合并深度',
        '组名的 k 为每个 16 词元子块的去噪步数，d 为合并深度。深度 1、2、3 分别对应 8×、16×、32× 理论总压缩比（96 词元压至 24 槽后继续合并）。',
        render([data[g] for g in STEPS]),
        render([data[g] for depth in DEPTHS.values() for g in depth]),
        '![扩散步数](figures/fig1_diffusion_steps_curve.png)',
        '![压缩深度](figures/fig2_compression_depth_tradeoff.png)',
        '## 表 4　流式增量写入与问答',
        '冻结参数，单次写入沿受影响路径纯前向重算。agreement 为逐题答案字符串与对应静态组完全一致的比例。'
        '变化量以对应静态组为基线。',
        render(records(run/'incremental_cost.csv')),
        render(records(run/'incremental_scores.csv')),
        '## 联合回忆原样案例',
    ]

    cases = []
    seen = set()
    for item in rows(run/'recalled_memories/5.jsonl'):
        key = str(item['qid'])
        if key in seen or key not in static['5']:
            raise RuntimeError(f'Invalid group 5 recall QA ID: {key}')
        seen.add(key)
        answer = static['5'][key]
        single = static['4'][key]
        if str(item['conv']) != answer['conv'] or item['question'] != answer['question']:
            raise RuntimeError(f'Group 5 recall metadata mismatch: {key}')
        if not item['trajectories'] or not answer['f1']:
            continue
        for trace in item['trajectories']:
            if (len(trace['steps']) != 8 or len(trace['early_late']) < 2
                    or not all(isinstance(value, str) for value in
                               [trace['parent'], *trace['steps'], *trace['early_late']])):
                raise RuntimeError(f'Incomplete group 5 recall trajectory: {key}')
        traces = item['trajectories']
        trace = next((value for value in traces if len(value['early_late']) == 2), traces[0])
        cases.append(dict(qid=key, conv=answer['conv'], category=answer['category'],
                          f1=float(answer['f1']), single_f1=float(single['f1']),
                          question=item['question'],
                          original=json.dumps(trace['early_late'], ensure_ascii=False),
                          root=json.dumps(item['root_text'], ensure_ascii=False),
                          parent=trace['parent'],
                          **{f'step{i}': trace['steps'][i - 1] for i in (1, 2, 4, 8)},
                          prediction=answer['prediction'], single_prediction=single['prediction'],
                          gold=answer['answer']))
    if seen != static['5'].keys() or len(cases) < 10:
        raise RuntimeError('Incomplete group 5 recall coverage or fewer than ten complete cases')
    failures = [x for x in cases if x['f1'] == 0]
    regressions = [x for x in cases if x['f1'] < x['single_f1']]
    wins = [x for x in cases if x['f1'] > x['single_f1']]
    selected = failures[:2]
    selected += [x for x in regressions if x not in selected][:2]
    selected += [x for x in wins if x not in selected][:10 - len(selected)]
    selected += [x for x in cases if x not in selected][:10 - len(selected)]
    table(run/'cases.csv', selected)
    sections.append(f'共有 {len(cases)} 个符合条件的实测轨迹，其中联合回忆 F1 为零 {len(failures)} 个，'
                    f'低于单点 {len(regressions)} 个，高于单点 {len(wins)} 个。'
                    '同一问题优先展示两个直接同父叶子的轨迹。案例先纳入可用的零分及退步案例，'
                    '再纳入增益案例，其余按记录顺序选取。')
    for x in selected:
        body = '\n'.join(f'{key}\n{value}' for key, value in x.items())
        fence = '~~~~'
        while fence in body:
            fence += '~'
        sections.append(f"### {x['qid']}\n\n{fence}text\n{body}\n{fence}")
    (run/'report.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8')


def stop_report(run,reason):
    """Only measured MSC diagnostics are available after a failed gate."""
    gate = read(run/'training_gate.json')
    if 'reason' not in gate:
        return
    sections = ['# v1.5 训练关卡停止报告',f"运行 {run.name}。{gate['reason']}",
                '本次未开展 LoCoMo 问答或增量评测。以下指标均来自已执行的阶段。',
                '## 证据保留与寒暄池',render(records(run/'filter_audit.csv')),
                '## 训练关卡',render([gate['required']]),
                render([{k:v for k,v in gate.items() if k not in ('required','frozen','reason')}])]
    sections.extend(validation_notes(run))
    if (run/'chitchat_suppression_audit.json').exists():
        sections.extend(['## MSC 寒暄注入诊断',render([read(run/'chitchat_suppression_audit.json')['msc_valid']])])
    (run/'report.md').write_text('\n\n'.join(sections)+'\n')
