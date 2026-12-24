"""Render only validated measurements. Undefined statistics are represented by a dash."""
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from common import RUN,read,write,load
from metrics import entities,NUM
from train import KINDS
from evaluate import options, DEPTHS, C_DEPTHS, K_LIST
from topic_chunker import gate

LABELS={'main':'冷扩散 12L 语义树','chrono':'冷扩散 12L 时间树','random':'冷扩散 12L 随机树','det':'确定性 12L 语义树',
        'small':'冷扩散 6L 语义树','fixed':'固定四句','dps':'冷扩散 12L + DPS','det_chrono':'确定性 12L 时间树','det_random':'确定性 12L 随机树'}
COLORS=['#176B87','#CD612F','#67778A','#77449C','#218365']
EN=['Cold · 12L','Cold + DPS · 12L','Cold · 6L','Deterministic · 12L','Semantic · 6L']
DIMS=['pool_top1_acc','sonar_rougeL']
NAMES=['Global Top-1','ROUGE-L']
SETS=['test','valid']
DATASETS=['LoCoMo-10','MSC Valid']
FIELDS=['centered_slot_cos','raw_sonar_cos','norm_mse','pool_top1_acc','pool_top5_acc','slot_count_acc',
        'slot_count_mae','sonar_rougeL','sonar_bleu4','number_recall','entity_recall','zero_rougeL','zero_bleu4']


def fmt(v):
    return '—' if v is None else f'{v:.4f}'


def passed(r):
    return r['pool_top1_acc']>=.85 and r['centered_slot_cos']>=.82 and r['sonar_rougeL']>=.50


def figures(db,ds,chunks):
    path=RUN/'figures'
    path.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.labelcolor':'#273547','axes.titleweight':'bold','axes.titlelocation':'left',
                         'axes.spines.left':False,'axes.edgecolor':'#BBC5CF','xtick.color':'#364960',
                         'ytick.color':'#364960','axes.axisbelow':True,'lines.linewidth':2.2})
    def finish(fig,filename,title):
        fig.suptitle(title,x=.06,y=.995,ha='left',fontsize=17,fontweight='bold',color='#162B43')
        for ax in fig.axes:
            ax.grid(axis='y',color='#E1E7EC')
        fig.tight_layout(rect=(.015,.075,.99,.955),h_pad=1.8,w_pad=2)
        fig.savefig(path/filename,dpi=300,facecolor='white')
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,s in enumerate(SETS):
        for j,key in enumerate(DIMS):
            ax=axes[i,j]
            ax.set_title(DATASETS[i]+'    /    '+NAMES[j])
            for a,variant in enumerate(['main','dps','small','det']):
                ax.plot(ds,[db[s,d,variant][key] for d in ds],color=COLORS[a],
                        marker='os^D'[a],linestyle=['-','--',':','-.'][a],label=EN[a])
            target=[.85,.50][j]
            bound=max(.001,max(max(line.get_ydata()) for line in ax.lines))
            ax.set(xticks=ds,xlabel='Depth D',ylim=(-.035*bound,min(1.04,bound*1.14)))
            if bound>=.9*target:
                ax.axhline(target,ls=':',lw=1,color='#999999')
            else:
                ax.text(.98,.95,f'Target {target:.2f}',transform=ax.transAxes,ha='right',va='top',color='#596579',fontsize=9)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    finish(fig,'fig1_depth_limit_curve.png','01    Recovery by tree depth')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,s in enumerate(SETS):
        ax=axes[i,0]
        ax.set_title(DATASETS[i]+'    /    ROUGE-L by cold sampling steps')
        for a,d in enumerate(C_DEPTHS):
            ax.plot(range(5),[db[s,d,'main' if k==20 else f'k{k}']['sonar_rougeL'] for k in [1,5,10,20,50]],
                    marker='o',label=f'D = {d}',color=COLORS[a])
        ax.set_xticks(range(5),['1','5','10','20','50'])
        ax.legend(frameon=False,ncol=3,fontsize=8)
        ax=axes[i,1]
        ax.set_title(DATASETS[i]+'    /    Global Top-1 by depth')
        for a,v in [(0,'main'),(4,'small')]:
            ax.plot(ds,[db[s,d,v]['pool_top1_acc'] for d in ds],color=COLORS[a],marker='o',label=EN[a])
        ax.set_xticks(ds)
        ax.legend(frameon=False)
    finish(fig,'fig2_diffusion_steps_and_scale.png','02    Sampling steps and decoder depth')
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for a,key in enumerate(['within_raw_cos','across_raw_cos']):
        axes[a].set_title(['Within-block cosine','Across-boundary cosine'][a])
        for i,v in enumerate(['dp','fixed']):
            y=[chunks[s][v][key] for s in SETS]
            axes[a].bar(np.arange(2)+.18*(2*i-1),[np.nan if z is None else z for z in y],
                        .35,color=COLORS[i],label=['Topic DP','Fixed 4'][i])
            for j,z in enumerate(y):
                if z is None:
                    axes[a].text(j-.18,0,'N/A',ha='center',va='bottom')
        axes[a].set_xticks([0,1],DATASETS)
    axes[2].set_title('DP minus fixed 4  /  ROUGE-L')
    for i,s in enumerate(SETS):
        g=[db[s,d,'main']['sonar_rougeL']-db[s,d,'fixed']['sonar_rougeL'] for d in (2,3,4)]
        axes[2].bar(np.arange(3)+.18*(2*i-1),g,.35,color=COLORS[i+3],label=DATASETS[i])
    axes[2].set_xticks([0,1,2],['D = 2','D = 3','D = 4'])
    axes[2].axhline(0,lw=1,color='#888888')
    fig.legend(*(tuple(a+b for a,b in zip(axes[0].get_legend_handles_labels(),axes[2].get_legend_handles_labels()))),
               loc='lower center',ncol=4,frameon=False)
    finish(fig,'fig3_topic_chunking_coherence.png','03    Topic cohesion and reconstruction')


PRIOR='20261223_201857'
VARIANTS=('main','dps','small','det','chrono','random','det_chrono','det_random')
FIGS=('fig1_depth_limit_curve.png','fig2_diffusion_steps_and_scale.png','fig3_topic_chunking_coherence.png')

def table(lines,headers,rows):
    def line(row):
        assert len(row)==len(headers)
        return '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in row)+' |'
    lines.extend([line(headers),line(['---']*len(headers))])
    lines.extend(line(row) for row in rows)
    lines.append('')

def samples():
    by_depth={}
    for d in DEPTHS:
        cell=read(f'samples/test_D{d}_main.json')
        by_depth[d]={k:(x,y) for k,x,y in zip(cell['ids'],cell['original_slots'],cell['decoded_slots'])}
    joint=set.intersection(*(set(v) for v in by_depth.values()))
    def priority(i):
        x=' '.join(by_depth[8][i][0])
        return bool(NUM.search(x)),len(entities(x)),len(x),-i
    lines=['# 多句叶子的逐槽盲解码','',
           'LoCoMo，语义树，Cold-Diff 12L，K = 20，无引导。每种块长按原文是否含数字、专名数、文本长度依次排序，取前四块。仅在生成后做一对一匹配。槽位由模型输出与空向量的相似度判断。空白输出及多生成的句子均保留。','']
    for n in (2,3,4):
        chosen=sorted((i for i in joint if len(by_depth[8][i][0])==n),key=priority,reverse=True)[:4]
        assert len(chosen)==4
        for i in chosen:
            src=by_depth[8][i][0]
            lines.extend([f'## 叶子 {i} · {n} 句',''])
            for d in DEPTHS:
                x,y=by_depth[d][i]
                assert src==x
                lines.extend([f'### D = {d}',''])
                table(lines,['句序','原文','SONAR 盲解码'],[(j+1,x[j] if j<len(x) else '（额外输出）',
                      (y[j] or '（空文本）') if j<len(y) else '（未生成）') for j in range(max(len(x),len(y)))])
    (RUN/'reconstructed_samples.md').write_text('\n'.join(lines))

def validate(rows):
    expected={f'{s}_D{d}_{v}':(kind,m,mode,k)
              for d in DEPTHS for s in SETS+(['native'] if d==4 else [])
              for kind in KINDS for v,m,mode,k in options(d,s,kind)}
    assert len(expected)==len(rows)==read('evaluation_done.json')['count']==175
    assert set(expected)=={r['id'] for r in rows}
    assert list(dict.fromkeys(r['depth'] for r in rows))==DEPTHS
    for r in rows:
        assert expected[r['id']]==(r['kind'],r['chunk'],r['tree'],r['steps'])
        data=read('samples/'+r['id']+'.json')
        zero=read(f"samples/{r['split']}_D{r['depth']}_{r['chunk']}_zero.json")
        assert data['ids']==zero['ids'] and len(set(data['ids']))==len(data['decoded'])==200
        assert data['original']==zero['original']
        assert r['pool']>4000 and r['leaves']==2**r['depth']*r['trees']
        assert all(r[f] is None or math.isfinite(r[f]) for f in FIELDS)
    import torch
    training={}
    for k in KINDS:
        st=read(k+'_status.json')
        assert st['phase_a']==st['phase_b']==sum(st['depths'])==20000 and min(st['depths'][1:])>0
        records=[q for p in sorted(RUN.glob(k+'_matching_*.json')) for q in read(p).values()]
        assert len(records)==12 and all(not a['greedy'] or max(b[2] for b in a['examples'])<.02 for a in records)
        ck=torch.load(RUN/f'checkpoints/best_tree_{k}.pt',weights_only=True,map_location='cpu',mmap=True)
        assert ck['kind']==k and ck['step']>20000 and all(torch.isfinite(t).all() for t in ck['ema'].values())
        assert np.isclose(ck['valid_cos'],np.mean(ck['valid_d2_d4'])) and ck['valid_cos']==st['best']
        trajectory={}
        for record in (RUN/(k+'.log')).read_text().splitlines():
            if record.startswith('valid '):
                _,step,mean,rest=record.split(maxsplit=3)
                vals=json.loads(rest.split(' depths')[0])
                assert np.isclose(float(mean),np.mean(vals))
                trajectory[int(step)]=vals
        assert sorted(trajectory)==list(range(4000,40001,4000))
        assert ck['step']==max((i for i in trajectory if i>20000),key=lambda i:np.mean(trajectory[i]))
        training[k]=dict(**st,selected_step=ck['step'],selected_cos=ck['valid_d2_d4'],trajectory=trajectory)
    return training

def report():
    rows=read('measurements.json')
    chunks=read('chunk_stats.json')
    gate(chunks)
    training=validate(rows)
    selected=read('selection.json')
    cal=read('calibration.json')
    check=read('step0_sonar_check.json')
    old=read(RUN.parent/PRIOR/'metrics.json')
    db={(r['split'],r['depth'],r['variant']):r for r in rows}
    before={(r['split'],r['depth'],r['variant']):r for r in old['measurements']}
    limits={s:{v:max((d for d in DEPTHS if passed(db[s,d,v])),default=None) for v in VARIANTS} for s in SETS}
    def coverage(r):
        return dict(depth=r['depth'],leaf_nodes=2**r['depth'],sentences_mean=r['sentences_mean'],
                    sentences_min=r['sentences_min'],sentences_max=r['sentences_max'])
    spans={s:{v:coverage(db[s,d,v]) if d else None for v,d in limits[s].items()} for s in SETS}
    write('metrics.json',dict(run_id=RUN.name,step0=check,chunking=chunks,selection=selected,training=training,
          calibration=cal,depths=DEPTHS,limits=limits,coverage=spans,measurements=rows,baseline_run=PRIOR))
    with (RUN/'depth_curve.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures(db,sorted(DEPTHS),chunks)
    samples()
    def triple(r):
        return ' / '.join(fmt(r[x]) for x in ('pool_top1_acc','centered_slot_cos','sonar_rougeL'))
    def load_count(r):
        return f"{r['sentences_mean']:.2f} [{r['sentences_min']}, {r['sentences_max']}]"
    lines=['# 满载多句语义树的压缩与盲重构','',f'运行编号 `{RUN.name}`。基准为 `{PRIOR}`。深度按 D8 → D1 实测。','',
           '## 恢复深度上限','',
           '沿用初版联合门槛，全库 Top-1 ≥ 0.85、有效槽中心化余弦 ≥ 0.82、盲解码 ROUGE-L ≥ 0.50。Dmax 取同时达标的最大实测深度。句数为每个根实际覆盖的有效原句均值 [最小值, 最大值]，已扣除纯寒暄和空槽。未达标时无法给出可恢复的叶子数和句数。','']
    for s,label in zip(SETS,DATASETS):
        shallow=db[s,1,'main']
        det=db[s,1,'det']
        c1=db[s,1,'k1']
        a,b=db[s,4,'main'],db[s,4,'dps']
        if not any(limits[s].values()):
            lines+=[f"**{label}** 的主表和拓扑对照均未测得达标的 Dmax。最浅的 D1 每根合并 2 个叶子，实际覆盖 {load_count(shallow)} 句。即使在这一负载下，确定性 12L 的有效槽余弦也只有 {det['centered_slot_cos']:.4f}，低于 0.82。初版确定性模型达到 D2，当时四个叶子通常只包含四句。两轮的单位叶子负载不同。",'']
        lines+=[f"冷扩散从 K1 增至 K20 时，D1 的 ROUGE-L 从 {c1['sonar_rougeL']:.4f} 变为 {shallow['sonar_rougeL']:.4f}，中心化余弦从 {c1['centered_slot_cos']:.4f} 变为 {shallow['centered_slot_cos']:.4f}。D4 加入 DPS 后 Top-1 从 {a['pool_top1_acc']:.2%} 变为 {b['pool_top1_acc']:.2%}。",'']
        table(lines,['还原器与拓扑','Dmax','叶子数','原句数 / 根','D1 三指标'],[
            (LABELS[v],d or '未达标',2**d if d else '—',load_count(db[s,d,v]) if d else '—',triple(db[s,1,v]))
             for v,d in limits[s].items()])
        lines+=['各对照表中的三指标依次为全库 Top-1、有效槽中心化余弦、ROUGE-L。','']
    lines+=['D1 只有一对叶子，按时间定向后三种拓扑必然相同。D2 及更深层才能比较配对策略。两套数据上，增加冷采样步数都没有带来稳定的单调收益。DP 改善了原始相邻句的块内外余弦对比度，但在实验 D 的各深度，DP 的 ROUGE-L 都低于 Fixed-4。两种切块评估的原句组合和每根负载不同。','']
    lines+=['## 切块门禁与初版对比','',
            '默认 q = 0.30 时训练集均值处于原规定范围，但三套数据单句块均超标。经用户授权，将训练集单句块占比 ≥ 25%% 纳入调参触发条件。其余选择规则不变。仅按训练集均值离 3.1 的距离，从四档选择 q = %.2f 并固定。首次门禁结果保存在 q030_stats.json。'%selected['selected'],'']
    table(lines,['q','训练均值','训练单句块'],[(q,fmt(z['mean']),f"{z['singleton']:.2%}") for q,z in sorted(selected['trials'].items())])
    def chunkline(s,label,z):
        a=z['dp']
        util=np.dot(a['fraction'],[1,2,3,4])/4
        return s,label,f"{z['removed_rate']:.2%}",a['n'],fmt(util*4),f'{util:.2%}',f"{a['fraction'][0]:.2%}"
    table(lines,['数据','版本','剥离率','块数','均句','利用率','单句块'],[chunkline(s,l,z[s]) for s in chunks for l,z in [('初版',old['chunking']),('修复',chunks)]])
    lines+=['块得分只累加块内不同句对的分阶余弦超额，单句为零。对话内用三句平滑向量计算分阶阈值，短对话与训练分位数等权平滑。写入叶子的向量保持原始标准化坐标。','']
    table(lines,['数据','切块','块内原始余弦','跨块原始余弦','差值'],[(s,m,*[fmt(z[m][k]) for k in ('within_raw_cos','across_raw_cos','contrast')]) for s,z in chunks.items() for m in ('dp','fixed')])
    lines+=['## 训练和评测协议','',
            f"复用本地 {check['encoder']} 和 {check['decoder']}。32 句复核最小余弦 {min(check['cos']):.8f}，零压缩 ROUGE-L 为 {check['rougeL']:.4f}。新实验以相同原句向量为输入。压缩器和还原器均从头训练。",'',
            '4 层压缩器和 6 或 12 层残差还原器使用 1536 维、12 头和 4096 维前馈层。冷桥按 25% 端点、75% 均匀时间采样，噪声幅度 0.15√(t(1−t))。约 30% 的迭代使用两步展开，第二步仅从首步分离梯度后的预测和父先验构造。损失依次为 x0 均方误差、0.5 倍几何项、0.2 倍循环重压缩误差、0.1 倍父向量约束。推理从父节点复制开始，全程无随机噪声。','',
            'Phase A、B 各 20000 步。A 按层均衡，训练树宽度 128 和 256 仅在多例相对 Blossom 匹配损失均小于 2% 时启用贪心，其他语义树使用无阈值最大权完美匹配。每对按最早时间定向。B 采样 D1 至 D5，每步分别含 32、16、8、4、4 棵树。按固定 MSC 验证子集 D2 与 D4 余弦均值选 Phase B 的 EMA。','']
    table(lines,['模型','参数量','自条件步数','B 各深度步数','选中步','D2','D4','均值'],[(k,t['parameters'],t['unrolled'],str(t['depths'][1:]),t['selected_step'],*map(fmt,t['selected_cos']),fmt(t['best'])) for k,t in training.items()])
    lines+=['12L 冷扩散在 Phase A 第 4000 步保存后恢复了一次，以载入 Phase B 预演的混合精度缓存修复。三组模型均在无梯度预演时禁用权重缓存，避免监督前向复用已脱离计算图的权重。','']
    lines+=['下表逐次列出训练期 MSC 验证余弦，单元格为 D2 / D4。沿用初版只在 Phase B 选模，Phase A 权重未参与最终评测。训练期冷扩散统一用 Bansal 更新。','']
    table(lines,['训练步']+KINDS,[(step,*[' / '.join(map(fmt,training[k]['trajectory'][step])) for k in KINDS]) for step in range(4000,40001,4000)])
    for k,t in training.items():
        first,last=t['trajectory'][20000],t['selected_cos']
        lines+=[f"{k} 从 Phase A 末到入选的 Phase B 检查点，D2 余弦变化 {last[0]-first[0]:+.4f}，D4 余弦变化 {last[1]-first[1]:+.4f}。",'']
    lines+=['在接触正式测试评测前，用固定 12 棵 MSC valid D3 树、K = 20 标定采样更新和 DPS。冻结的更新为 '+cal['rule']+'，η = '+str(cal['eta'])+'。','']
    table(lines,['更新或引导','MSC valid D3 余弦'],[(k,fmt(v)) for k,v in cal['rules'].items()]+[('η = '+k,fmt(v)) for k,v in cal['scores'].items()])
    lines+=['LoCoMo 窗口严格限于单段对话，D8 得到 %d 棵树，%d 个唯一叶子。MSC 沿用初版按验证集顺序拼成块流的协议，另测对话内 D4。每个根仅以 [4,1024] 向量及深度启动还原，DPS 仅用冻结压缩器和当前预测的父条件。真值配对及槽位掩码均不输入还原器。'%(db['test',8,'main']['trees'],db['test',8,'main']['unique_leaves']),'',
            '检索使用全划分的扁平块向量库。Fixed-4 的原始库不足 4001 块，另加入同集偏移一位的四句块作干扰项。生成后才做窗口内匈牙利匹配，集合指标不衡量原始时间顺序。文本每格评 200 个不同叶子，按预测槽与空向量的余弦判空，至少保留一槽。数字和专名召回使用正则近似。零压缩列是同批原向量直解。修复前后块长、测试窗口及候选库规模均有变化，跨版本差异包含负载变化。','']
    for s,label in zip(SETS,DATASETS):
        lines+=[f'## {label} 全深度主表','']
        table(lines,['D','根数','叶子 / 根','句数 / 根','Top-1','Top-5','中心余弦','原始余弦','MSE','槽数准确率','槽数 MAE','R-L','BLEU-4','数字召回','专名召回','零压缩 R-L'],[
            (d,r['trees'],2**d,load_count(r),*[fmt(r[key]) for key in ('pool_top1_acc','pool_top5_acc','centered_slot_cos','raw_sonar_cos','norm_mse','slot_count_acc','slot_count_mae','sonar_rougeL','sonar_bleu4','number_recall','entity_recall','zero_rougeL')]) for d in DEPTHS for r in [db[s,d,'main']]])
        if s=='valid': lines+=['MSC 原对话内 D4 的三指标为 '+triple(db['native',4,'main'])+'。','']
        lines+=['### 与初版 20261223_201857 逐深度对比','']
        table(lines,['D','旧扩散','冷扩散','旧确定性','新确定性'],[(d,*[triple(z[s,d,v]) for v in ('main','det') for z in (before,db)]) for d in DEPTHS])
        lines+=['### 实验 A · 树拓扑','']
        for name,variants in [('Cold-Diff 12L',('main','chrono','random')),('Det-AE 12L',('det','det_chrono','det_random'))]:
            table(lines,[name+' 深度','语义因果','时间','随机'],[(d,*[triple(db[s,d,v]) for v in variants]) for d in DEPTHS])
            deltas=[np.mean([db[s,d,variants[0]]['sonar_rougeL']-db[s,d,v]['sonar_rougeL'] for d in (1,2,3,4)]) for v in variants[1:]]
            lines+=[f'{name} 在 D1～4 的平均 ROUGE-L，语义树减去时间树为 {deltas[0]:+.4f}，减去随机树为 {deltas[1]:+.4f}。','']
        lines+=['### 实验 B · 还原器与引导','']
        table(lines,['D','12L 冷扩散','12L + DPS','6L 冷扩散','12L 确定性'],[(d,*[triple(db[s,d,v]) for v in VARIANTS[:4]]) for d in DEPTHS])
        lines+=['### 实验 C · 采样步数','']
        def at(d,k): return db[s,d,'main' if k==20 else f'k{k}']
        table(lines,['D']+[f'K = {k}' for k in K_LIST],[(d,*[triple(at(d,k)) for k in K_LIST]) for d in C_DEPTHS])
        def change(d):
            a,b=at(d,1),at(d,20)
            seq=[at(d,k)['sonar_rougeL'] for k in K_LIST]
            return (d,*[f'{b[k]-a[k]:+.5f}' for k in ('centered_slot_cos','norm_mse','sonar_rougeL')],'是' if min(np.diff(seq))>=0 else '否')
        table(lines,['D','K20−K1 余弦','K20−K1 MSE','K20−K1 R-L','五档 R-L 单调不降'],[change(d) for d in C_DEPTHS])
        lines+=['### 实验 D · 切块方式','']
        table(lines,['D','DP 三指标','DP 句数 / 根','Fixed-4 三指标','Fixed-4 句数 / 根'],[(d,*[item for v in ('main','fixed') for item in (triple(db[s,d,v]),load_count(db[s,d,v]))]) for d in (2,3,4)])
    lines+=['## 图表','']+[f'![图 {i}](figures/{f})\n' for i,f in enumerate(FIGS,1)]
    (RUN/'report.md').write_text('\n'.join(lines))
    for f in FIGS:
        with Image.open(RUN/'figures'/f) as im:
            assert min(im.info['dpi'])>=299.9 and min(im.size)>=1400
            im.verify()
    assert len(read('metrics.json')['measurements'])==len(list(csv.DictReader((RUN/'depth_curve.csv').open())))==175
    assert (RUN/'reconstructed_samples.md').read_text().count('### D = ')==96
    assert all(t in (RUN/'report.md').read_text() for t in [PRIOR,'Dmax']+['实验 '+i for i in 'ABCD'])
    write('verified.json',dict(run=RUN.name,rows=len(rows),depths=DEPTHS,figures=3,limits=limits,coverage=spans))
    print('PASS',RUN.name,limits,flush=True)

if __name__=='__main__':
    report()
