"""Frozen experiment audit, aggregation, and paper figures. CPU only."""
from common import *
from collections import defaultdict
import re
import torch
from reader_protocol import score,ABSTENTIONS
from assets import weights
from PIL import Image
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

def mean(xs):
    seq=[v for v in xs if v is not None]
    return float(np.mean(seq)) if seq else None

def show(v):
    if v is None:return '—'
    if type(v)==float:return f'{v:.4f}' if not v or abs(v)>=1.e-4 else f'{v:.3g}'
    return str(v).replace('|','\\|').replace('\n',' ')

def table(rows,keys,cols=None):
    keys=keys.split()
    cols=cols.split() if cols else keys
    assert len(keys)==len(cols)
    line=lambda x:'| '+' | '.join(map(show,x))+' |'
    return '\n'.join([line(cols),line(['---']*len(cols))]+[line([r[k] for k in keys]) for r in rows])

def csv_file(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (RUN/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def refusal(r):
    return float(' '.join(r['prediction'].casefold().strip(' .!?"\'').split()) in ABSTENTIONS)

def summarize(rows):
    facts=[r for r in rows if r['category']!=5]
    multi=[r for r in rows if r['category']==1]
    k=rows[0]['K']
    n=sum(r['speaker_total'] for r in rows)
    metrics={key:mean(r[key] for r in rows) for key in ('r5','r8','f1','em','rouge_l','abstention','answer_token','down')}
    metrics.update(n=len(rows),facts=len(facts),multi=len(multi),speaker_em=sum(r['speaker_hits'] for r in rows)/n,
                   speaker_n=n,factual_abstention=mean(map(refusal,facts)),multi_r5=mean(r['r5'] for r in multi),
                   multi_r8=mean(r['r8'] for r in multi),multi_f1=mean(r['f1'] for r in multi))
    metrics['answer_rate']=1.-metrics['factual_abstention']
    metrics['recall']=metrics[f'r{k}']
    return metrics

def qa_results():
    pool=defaultdict(dict)
    with (RUN/'per_query_predictions.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            k=r['d'],r['topology'],r['K'],r['group']
            assert r['qi'] not in pool[k]
            assert all(r[key]==v for key,v in score(r['prediction'],r['answer'],r['category']).items())
            assert r['down']==8*r['d'] and len(r['decoded'])==r['K']
            pool[k][r['qi']]=r
    assert len(pool)==54 and all(len(v)==1974 for v in pool.values())
    out={}
    for split in ['Test','All']:
        for key,group in sorted(pool.items()):
            d,topo,k,kind=key
            selected=[r for r in group.values() if split=='All' or r['conv']>=5]
            a=summarize(selected)
            assert a['n']==(979 if split=='Test' else 1974)
            out[(split,*key)]=dict(split=split,d=d,topology=topo,K=k,model=kind,**a)
    # Verify overlap with the original Step 2 under exactly the same prompts.
    for split in ('Test','All'):
        prev=read(PREV/'metrics.json')[split]['groups']
        for old in prev:
            if old['group'] not in ('linear','steiner','chrono','random','k8'):continue
            group=old['group']
            key=split,old['d'],group if group in ('chrono','random') else 'semantic',old['k'],'linear' if group=='linear' else 'v1'
            for field in ['r5','r8','f1','em']:
                assert abs(old[field]-out[key][field])<1.e-8,(key,field,old[field],out[key][field])
    return pool,out

def reconstructions():
    indices=list(map(int,re.findall(r'^## 叶子 (\d+)',(FLOW/'reconstructed_samples.md').read_text(),re.M)))
    assert len(indices)==len(set(indices))==12
    doc=['# 固定 12 段的逐句盲还原','段落顺序与 20261226_221603 相同。空位用破折号表示。先盲展开，评分时才做窗口内叶对齐。']
    for idx in indices:
        doc.append(f'## 叶子 {idx}')
        for d in (4,3,2,1):
            columns={}
            for system,source in [('linear',OLD),('full',FLOW),('inverse',RUN),('dps',RUN)]:
                a=read(source/f'samples/test_D{d}_{system}.json')
                i=a['ids'].index(idx)
                if 'gold' in columns:assert columns['gold']==a['original_slots'][i]
                columns['gold']=a['original_slots'][i]
                columns[system]=a['decoded_slots'][i]
            rows=[{key:arr[i] if i<len(arr) else None for key,arr in columns.items()} for i in range(max(map(len,columns.values())))]
            doc +=[f'### D = {d}',table(rows,'gold linear full inverse dps','原文 Linear-PCA v1.2b v2纯逆过程 v2标定DPS')]
    (RUN/'reconstructed_samples.md').write_text('\n\n'.join(doc)+'\n')
    return indices

def qa_samples(pool):
    lines=['# 独立测试集问答案例','按题型选择相对旧版 F1 增减、召回提升和召回不足的实例。展示 D3、B8 的对照，路径为根编号和二进制左右分支。']
    cases=[]
    now=pool[3,'semantic',5,'v2']
    old=pool[3,'semantic',5,'v1']
    for cat in range(1,5):
        choices=[j for j,r in now.items() if r['conv']>=5 and r['category']==cat]
        for fn in (lambda i:now[i]['f1']-old[i]['f1'],lambda i:old[i]['f1']-now[i]['f1'],lambda i:now[i]['r5']-old[i]['r5'],lambda i:-now[i]['r5']):
            j=max((j for j in choices if j not in cases),key=fn)
            cases.append(j)
            r=now[j]
            lines +=[f"## {r['qid']} · Cat {cat}",r['question'],f"参考答案　{r['answer']}"]
            for kind,topo,k in [('linear','semantic',5),('v1','semantic',5),('v2','chrono',5),('v2','semantic',5),('v2','semantic',8)]:
                x=pool[3,topo,k,kind][j]
                paths=', '.join(f'{v//8} / {v%8:03b}' for v in x['coords'][:k])
                lines+=[f"### {kind} · {topo} · K={k} · 证据召回 {x[f'r{k}']:.4f}",paths,'展开轨迹　'+str(x['trace']),
                        '```text\n'+x['memory']+'\n```',f"Llama　{x['prediction']}　F1 {x['f1']:.4f}"]
    (RUN/'retrieved_qa_samples.md').write_text('\n\n'.join(lines)+'\n')
    return cases

def figures(depth,qa,training,noise):
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True,
        'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','lines.linewidth':2,'lines.markersize':5})
    colors=['#c17b27','#535daa','#14695b','#b54261','#607783']
    def save(fig,name):
        path=RUN/'figures'/(name+'.png')
        fig.savefig(path,dpi=300,facecolor='white',bbox_inches='tight')
        plt.close(fig)
        with Image.open(path) as im:
            assert im.size[0]>=2500 and im.info['dpi'][0]>=299
            im.thumbnail((960,600));im.save(RUN/('preview_'+name+'.png'))
    def plot(ax,x,y,i,name):
        ax.plot(x,y,color=colors[i],marker='so^vD'[i],label=name)
    fig,axes=plt.subplots(2,4,figsize=(16,7),layout='constrained')
    for j,split in enumerate(('test','valid')):
        for col,(metric,title) in enumerate(zip(['sonar_rougeL','entity_recall','speaker_em','number_recall'],['ROUGE-L','Proper names','Speaker prefix','Numbers'])):
            ax=axes[j,col]
            variants=[('linear','Linear PCA'),('full','Two-stage'),('dps','Split-Flow (η = 0)')] if depth['test',3,'dps']['eta']==0 else [('linear','Linear PCA'),('full','Two-stage'),('dps','Split-Flow'),('inverse','Inverse only')]
            for i,(g,label) in enumerate(variants):
                plot(ax,range(1,9),[depth[split,d,g][metric] for d in range(1,9)],i,label)
            ax.set(title=title if not j else '',xticks=range(1,9),xlabel='Tree depth' if j else '',ylabel=['LoCoMo-10','MSC valid'][j] if col==0 else '')
            if not j and col==0:ax.legend(fontsize=8,frameon=False)
    fig.suptitle('Blind reconstruction across tree depths',fontsize=16)
    save(fig,'fig1_v2_vs_v1_depth_and_entities')
    fig,ax=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    steps=[1,2,4,8,12]
    for i,d in enumerate([2,3,4,5]):
        for j,metric in enumerate(['sonar_rougeL','speaker_em']):
            plot(ax[j],steps,[depth['test',d,'inverse' if k==4 else f'k{k}'][metric] for k in steps],i,f'D = {d}')
            ax[j].set(xticks=steps,xlabel='Inverse RK2 steps',title=['LoCoMo ROUGE-L','Speaker prefix accuracy'][j])
    ax[0].legend(loc='lower center',bbox_to_anchor=(.5,1.10),frameon=False,ncol=2)
    ax[2].bar(np.arange(1,9),noise['empirical'],color=colors[1],label='Train corpus')
    ax[2].plot(range(1,5),noise['scales'][:4],marker='o',color=colors[0],label='EMA at selection')
    ax[2].set(title='Discarded subband SD',xlabel='Merge level + 1',xticks=range(1,9))
    ax[2].legend(frameon=False)
    save(fig,'fig2_ode_steps_and_split_flow')
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    for row,k in enumerate([5,8]):
        for col,(metric,title) in enumerate(zip(['recall','answer_rate','f1'],['Evidence recall','Factual answer rate','QA F1'])):
            ax=axes[row,col]
            for i,(g,label) in enumerate([('linear','Linear PCA'),('v1','Two-stage'),('v2','Split-Flow')]):
                plot(ax,range(3),[qa['Test',d,'semantic',k,g][metric] for d in (2,3,4)],i,label)
            ax.set_xticks(range(3),['4×','8×','16×'])
            ax.set(title=title if not row else '',ylabel=f'K = {k}' if not col else '',xlabel='Nominal compression' if row else '')
            if not row and not col:ax.legend(frameon=False)
    fig.suptitle('LoCoMo test   •   Semantic forest   /   Beam 8',fontsize=15)
    save(fig,'fig3_retrieval_and_qa_gain')
    fig,ax=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    log=training['train'];hist=training['history']
    for i,(field,title) in enumerate([('vec','Vector objective'),('tok','Frozen SONAR token CE')]):
        use=[r for r in log if i==0 or r['step']>=2000]
        ax[i].plot([r['step'] for r in use],[r[field] for r in use],color=colors[i],lw=1.2)
        ax[i].set(title=title,xlabel='Training step')
    plot(ax[2],[r['step'] for r in hist],[r['score'] for r in hist],2,'MSC valid')
    ax[2].axvline(training['best_step'],ls='--',color=colors[3])
    ax[2].set(title='EMA selection score',xlabel='Training step')
    save(fig,'fig4_training')

def generate():
    load_json=lambda n:read(n+'.json')
    meta={name:load_json(name) for name in ['training','probe','augmentation','train_sal','contracts','noise','calibration','grid','router','locked','qa_done']}
    tr=meta['training'];rt=meta['router']
    ck=weights(RUN/'checkpoints/best_split_flow.pt')
    assert ck['score']==max(r['score'] for r in tr['history']) and tr['step']==24000
    assert weights(RUN/'checkpoints/best_router_v2.pt')['score']==max(r['pooled_recall5'] for r in rt['history'])
    assert len(rt['history'])==6 and rt['roots']==624
    for file in (RUN/'roots').glob('*.pt'):
        root=weights(file)
        assert torch.is_tensor(root) and root.dtype==torch.bfloat16 and root.shape[1:]==(4,1024)
    depth_rows=read('depth.json')
    depth={(r['split'],r['depth'],r['variant']):r for r in depth_rows}
    assert len(depth)==144
    from speaker_audit import audit
    meta['speaker_audit']=audit(depth)
    csv_file('speaker_details.csv',meta['speaker_audit'])
    pool,qa=qa_results()
    meta.update(depth=depth_rows,qa=list(qa.values()),reconstructed_ids=reconstructions(),qa_cases=qa_samples(pool))
    csv_file('depth_curve.csv',depth_rows)
    csv_file('qa_results.csv',list(qa.values()))
    figures(depth,qa,tr,meta['noise'])
    a=meta['augmentation'];tests=meta['contracts'];probe=meta['probe']
    dev=meta['locked'];best=meta['calibration']['best'];bal=tr['balance']
    lines=['# 单模型分流扩散树　深度与检索评测',f'运行编号　{RUN.name}',
           '## 关键结果']
    for d in (2,3,4):
        old=depth['test',d,'full'];new=depth['test',d,'dps']
        p=qa['Test',d,'semantic',5,'v2'];ref=qa['Test',d,'semantic',5,'v1']
        lines.append(f"D{d}（{2**d}×）在 LoCoMo 固定窗口上的盲解码 ROUGE-L 为 {new['sonar_rougeL']:.4f}，相对两阶段模型变化 {new['sonar_rougeL']-old['sonar_rougeL']:+.4f}。独立测试集语义树 K5 的证据召回为 {p['r5']:.4f}，事实题 F1 为 {p['f1']:.4f}，相对旧版变化 {p['f1']-ref['f1']:+.4f}。")
    lines+=['D2 至 D4 在 K5 下的事实问答 F1 都高于旧版。盲解码的改进集中在名称和说话人，D2、D3 的 ROUGE-L 略低于两阶段模型。以下统一用 0 至 1 表示召回、准确率和 F1，差值以相同标度表示。','## 模型与隔离检查',
           f"12 层 AdaLN-Zero、宽度 1280、16 头、SwiGLU 3584、残差 dropout 0.05，含判空探针共 {tests['parameters']:,} 个参数。每次合并先以有效槽能量索引做 8 槽正交变换，再以同一速度场走 4 步显式中点积分。只保存前 4 槽，反向补入新噪声，按负步长调用原速度场。进入下一层的只有 4×1024 连续张量。丢弃通道后是有损压缩，有限步显式积分也存在离散误差。",
           f"正交基误差 {tests['orthogonality']:.3g}，8 层逆变换最大绝对误差 {max(r['inverse'] for r in tests['levels']):.3g}，零速度相对相同索引 fold / unfold 的最大误差 {max(r['zero'] for r in tests['levels']):.3g}。线性非零速度场在 K=1、2、4、8、12 的往返误差为 "+'、'.join(f"{x:.3g}" for x in tests['linear_roundtrip'])+'。检查了空槽向量损失与盲检索接口。',
           f"同一批 MSC valid 前 32 句的冻结解码器 CE 为 {probe['ce']:.4f}，输入梯度范数 {probe['grad']:.4f}。首轮实现将前缀大写片段也加倍且按全批词元平均，CE 为 0.5299，未过门禁。修正后保留说话人基础信息权重，正文大写子词与数字加倍，句内归一后按句平均。训练采用同一公式，通过分批计算输入梯度实现精确反传。",
           f"只在 MSC train 抽取 {a['convs']} 段完整对话，按长度调整至 {a['sentences']} 句、{a['leaves']} 个 DP 叶。独立拼音节和常见名池共 {a['pool']} 个候选，实际使用 {a['used']} 个，和原训练说话人交集为零。未用 LoCoMo 词汇构造或筛选姓名。同一对话内统一替换称呼和年份。原训练集的句权重均值为 {meta['train_sal']['mean']:.5f}，取值 0.4 至 3。实际使用增强批 {tr['augmented']} / 24,000。",
           '## 闭环训练与选优',
           f"四深度同步采样 32、24、16、12 棵树，每步 480 叶，权重 0.10、0.20、0.35、0.35。向量项为有效句加权 MSE 与半权余弦损失，空槽仅参与判空。中间层对称项使用 MSE，噪声项惩罚均值偏离 0 和标准差偏离 1。前 2,000 步逆过程补零，此后每层一半样本注入均匀温度乘该层噪声标准差。第 2,000 步向量及词级梯度在预测叶的范数为 {bal['vec_grad']:.6f} 与 {bal['token_grad']:.6f}。按 30% 范数比将最终系数调整为 {bal['alpha']:.6f}，至 5,000 步线性升温。AdamW 峰值学习率 0.0002，EMA 0.999。"]
    if (RUN/'activation_plan.json').exists():
        plan=read('activation_plan.json')
        meta['activation_plan']=plan
        audit=RUN/'resume_8000_8001.json'
        if audit.exists():
            resume=read(audit)
            lines.append(f"执行记录中第 8,000 步后由并行工作区的续训进程接管。每层保留激活的 RK2 步数为 {resume['keep']}，其余步骤使用 checkpoint。训练日志最大已分配显存 {max(x['peakGB'] for x in tr['train']):.2f} GB。")
            if any(resume['keep']):
                lines.append(f"这项执行方式偏离初版执行书逐步 checkpoint 和低于 20 GB 的设定。两个域的重放比较涵盖前向、梯度、参数、EMA、Adam 和随机数状态，最大差 {max(v['max_abs_diff'] for v in plan['verified'])}。首个恢复步与基准一致。")
    hist=[]
    for r in tr['history']:
        x=dict(step=r['step'],score=r['score'])
        for v in r['rows']:
            for f,k in [('cos','cos'),('rl','sonar_rougeL'),('num','number_recall'),('ent','entity_recall')]:
                x[f+str(v['d'])]=v[k]
        hist.append(x)
    lines+=[f"每 2,000 步在 MSC valid 固定窗口验证并盲解码各深度 64 叶，按 D3、D4 的有效槽余弦与 ROUGE-L 等权平均，选中第 {tr['best_step']} 步。数字样本少，分母为零时记作缺失。",
            table(hist,'step score cos2 rl2 num2 ent2 cos3 rl3 num3 ent3 cos4 rl4 num4 ent4'),
            '![训练收敛](figures/fig4_training.png)',
            '## 实验一　固定窗口盲还原',
            f"仅使用 MSC valid 的 D3、D4 各 12 棵树标定。目标为 0.25×Top-1 + 0.25×有效余弦 + 0.5×ROUGE-L。选中 τ={best['tau']}，η={best['eta']}，根校正 {best['M']} 步。另测 §2 诊断步长 0.1、0.25、0.4，不参与 §5 的候选选优。D5 至 D8 没有训练层级监督，其噪声尺度由训练树实测。",
            table(meta['calibration']['grid'],'tau eta M score'),
            'linear 为历史零参数物理标尺，base 为旧版确定性潜树，full 为旧版两阶段模型，inverse 与 dps 分别为 v2 纯逆过程及标定配置。历史行直接来自相同窗口的既有输出。全池 Top-1 在对齐前计算，向量与文本延续窗口内匈牙利对齐协议。每个深度的文本使用相同 200 个目标块。数字与专名按块内集合召回，专名沿用旧版大小写规则，含说话人。说话人按句序逐槽比较冒号前的完整姓名，漏句计错。']
    if not best['eta']:
        alternative=max((v for v in meta['calibration']['grid'] if v['eta']>0),key=lambda v:v['score'])
        lines.append(f"MSC valid 最佳非零引导得分 {alternative['score']:.6f}（η={alternative['eta']}，M={alternative['M']}），低于无引导 {best['score']:.6f}。按约定关闭整树与按需分支的根校正，dps 和 inverse 两行复用完全相同的输出。")

    lines+=['### LoCoMo 细节核对','每个深度 200 个段落均覆盖 10 段对话的 20 个说话人身份，18 个不同姓名字符串。同名者按对话区分。下表前缀微平均按金标句数加权，宏平均为 20 个身份等权。固定样本含 6 个数字，单个数字得失即可改变 16.67 个百分点。详见 [分身份明细](speaker_details.csv)。',
            table([depth['test',d,g] for d in (2,3,4) for g in ['linear','base','full','inverse','dps']],'depth variant number_hits number_total entity_hits entity_total speaker_hit speaker_total speaker_em speaker_macro','D 方法 数字命中 数字总数 专名命中 专名总数 前缀命中 句数 前缀微平均 前缀宏平均')]
    for split in ['test','valid']:
        lines.append('### '+('LoCoMo-10' if split=='test' else 'MSC valid'))
        lines.append(table([depth[split,d,g] for d in range(8,0,-1) for g in ['linear','base','full','inverse','dps']],
            'depth variant pool_top1_acc centered_slot_cos sonar_rougeL number_recall number_total entity_recall entity_total speaker_em speaker_total',
            'D 方法 全池Top1 有效余弦 RL 数字 数字数 专名 专名数 前缀 句数'))
        lines.append('#### 固定正向 K4，仅改变逆过程步数')
        lines.append(table([dict(d=d,**{f'K{k}':depth[split,d,'inverse' if k==4 else f'k{k}']['sonar_rougeL'] for k in [1,2,4,8,12]}) for d in range(8,0,-1)],'d K1 K2 K4 K8 K12'))
    lines+=['![深度与细节](figures/fig1_v2_vs_v1_depth_and_entities.png)','![步数与噪声](figures/fig2_ode_steps_and_split_flow.png)',
            '## 实验二　按需逆过程检索及问答',
            f"路由器只在原始 MSC train 正向与零温逆展开节点上训练。训练期固定轨迹仅在主机内存复用。每个候选模型检索 MSC valid 全部 624 根，以全池 Recall@5 选中第 {rt['best_row']['step']} 步。旧版按段内饱和分数选模。",
            table(rt['history'],'step pooled_recall5'),
            f"沿用缓存 BGE 查询，仅以对话 0–4 的 995 道开发题在 D3 语义树标定 λ={dev['lam']}。对话 5–9 的 979 题独立计分。全部 1,974 题含开发集。原始 1,986 题中空证据的 12 题不计分。每层只展开 8 个候选父节点，按需逆积分，沿用 MSC 标定的温度与根校正步长。若启用校正，仅在所选路径并集上回压。无路由向量、离散 ID 或说话人存入根。每根载荷 8,192 字节，阅读器阶段逐叶另计 2 字节日期索引。",
            table([dict(lam=k,r5=v) for k,v in dev['grid'].items()],'lam r5'),
            'v1 和 linear 已有的配置直接读取 20261227_190712 的预测，其余配置在独立进程用旧版冻结权重补齐。使用同一阅读器、提示词、日期行、贪心解码和 32 token 限额。完全一致的提示复用相同阅读器输出。R5、R8 按原证据句覆盖率逐题平均。返回叶的说话人按每块中检测到的前缀序列和金标前缀序列顺序比较，漏项计错。答案词召回剔除停用词及无有效答案词的题。事实题误拒答率统计 Cat 1–4 中命中拒答词表的比例，Cat 5 单独计拒答准确率。']
    for split in ('Test','All'):
        lines+=['### LoCoMo '+split]
        for topo in ('semantic','chrono','random'):
            items=[qa[split,d,topo,k,g] for d in (2,3,4) for k in (5,8) for g in ('linear','v1','v2')]
            lines+=['#### '+topo,table(items,'d K model r5 r8 multi_r5 multi_r8 answer_token speaker_em factual_abstention f1 em multi_f1 abstention',
                'D K 模型 R5 R8 多跳R5 多跳R8 答案词 前缀 误拒答 F1 EM 多跳F1 正确拒答')]
    lines+=['![检索与问答](figures/fig3_retrieval_and_qa_gain.png)','## 误差与适用范围']
    for d in [2,3,4]:
        here=qa['Test',d,'semantic',5,'v2']
        prev=qa['Test',d,'semantic',5,'v1']
        lines.append(f"D{d} 的事实题误拒答率较旧版变化 {here['factual_abstention']-prev['factual_abstention']:+.4f}，前缀准确率变化 {here['speaker_em']-prev['speaker_em']:+.4f}，多跳 F1 变化 {here['multi_f1']-prev['multi_f1']:+.4f}。")
    lines+=['### 逐句核验与限制',
            '固定样本 3040 的旧版 D3 将 Jolene 写成 Julie，年份从 2010 变为 2007。v2 D3 保留了 Jolene 和 Paris，却漏掉 2010。样本 3046 的 1993 在 v2 D3、D4 都丢失了。样本 3036 的 last photo 在两版 D3 都变成 first photo。仅凭说话人或整体相似度，无法确认这些事实仍然正确。',
            '样本 3842 的 Japan → Boston 在 v2 D3 变成 Japan → Vancouver，D4 反而保留了两个地点。样本 2045 的三个宠物名在 D3 只准确保留 Pepper。单个案例不一定随深度单调变化。',
            '按开发集和 MSC 锁定配置后比较测试集，D3 的语义树在多跳 R5 上胜过时间树，但总体 F1 略低。在 D4，语义树的多跳证据优势扩大。由于同时变化了编码器、路由头选优和训练目标，这组对比无法独立测定人名增强的因果贡献。']
    for d in (2,3,4):
        x,y=(qa['Test',d,t,5,'v2'] for t in ('semantic','chrono'))
        diff=qa['Test',d,'semantic',8,'v2']['f1']-x['f1']
        lines.append(f"D{d} 语义树相对时间树的多跳 R5 差 {x['multi_r5']-y['multi_r5']:+.4f}，总体事实 F1 差 {x['f1']-y['f1']:+.4f}。语义树从 K5 增至 K8 的 F1 差 {diff:+.4f}。")
    lines+=['深度实验使用固定窗口内事后匹配，检索实验使用整段对话森林，二者的解码指标不可直接互换。测试仅五段对话，差值描述该样本，不作总体显著性推断。详见[逐句对比](reconstructed_samples.md)和[问答追踪](retrieved_qa_samples.md)。']
    (RUN/'report.md').write_text('\n\n'.join(lines)+'\n')
    write('metrics.json',meta)
    out=['report.md','reconstructed_samples.md','retrieved_qa_samples.md','depth_curve.csv','qa_results.csv','metrics.json','checkpoints/best_split_flow.pt','checkpoints/best_router_v2.pt']
    assert all((RUN/f).stat().st_size>200 for f in out)
    write('verified.json',dict(run=RUN.name,files=out,figures=4,depth=len(depth),qa_rows=len(qa),qa_predictions=sum(len(v) for v in pool.values()),steps=tr['step'],router_steps=rt['history'][-1]['step']))
if __name__=='__main__':generate()
