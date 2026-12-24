"""Render only validated measurements. Undefined statistics are represented by a dash."""
import csv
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
from evaluate import options

LABELS={'main':'语义 12L','chrono':'时间 12L','random':'随机 12L','det':'确定性 12L',
        'small':'语义 6L','fixed':'固定四句','mean3':'三次均值'}
COLORS=['#176B87','#CD612F','#67778A','#77449C','#218365']
EN=['Semantic · 12L','Time · 12L','Random · 12L','Deterministic · 12L','Semantic · 6L']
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
            for a,variant in enumerate(['main','chrono','random','det']):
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
        ax.set_title(DATASETS[i]+'    /    ROUGE-L by Euler steps')
        for a,d in enumerate([4,6,8]):
            ax.plot(range(5),[db[s,d,'main' if k==20 else f'k{k}']['sonar_rougeL'] for k in [1,5,10,20,50]],
                    marker='o',label=f'D = {d}',color=COLORS[a])
        ax.set_xticks(range(5),['1','5','10','20','50'])
        ax.legend(frameon=False,ncol=3,fontsize=9)
        ax=axes[i,1]
        ax.set_title(DATASETS[i]+'    /    Global Top-1 by depth')
        for a,v in [(0,'main'),(4,'small')]:
            ax.plot(ds,[db[s,d,v]['pool_top1_acc'] for d in ds],color=COLORS[a],marker='o',label=EN[a])
        ax.set_xticks(ds)
        ax.legend(frameon=False)
    finish(fig,'fig2_diffusion_steps_and_scale.png','02    Sampling steps and decoder depth')
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for a,key in enumerate(['within','across']):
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
        g=[db[s,d,'main']['sonar_rougeL']-db[s,d,'fixed']['sonar_rougeL'] for d in (4,6)]
        axes[2].bar(np.arange(2)+.18*(2*i-1),g,.35,color=COLORS[i+3],label=DATASETS[i])
    axes[2].set_xticks([0,1],['D = 4','D = 6'])
    axes[2].axhline(0,lw=1,color='#888888')
    fig.legend(*(tuple(a+b for a,b in zip(axes[0].get_legend_handles_labels(),axes[2].get_legend_handles_labels()))),
               loc='lower center',ncol=4,frameon=False)
    finish(fig,'fig3_topic_chunking_coherence.png','03    Topic cohesion and reconstruction')


def samples(ds):
    by_depth={}
    for d in ds:
        cell=read(f'samples/test_D{d}_main.json')
        by_depth[d]={k:(x,y) for k,x,y in zip(cell['ids'],cell['original'],cell['decoded'])}
    joint=set.intersection(*(set(v) for v in by_depth.values()))
    def priority(i):
        x=by_depth[ds[0]][i][0]
        return (bool(NUM.search(x)),len(entities(x)),len(x),-i)
    top=sorted(joint,key=priority,reverse=True)[:12]
    lines=['# 同一记忆在不同深度的原文与盲解码','',
           '按原文中数字、专名数量和篇幅排序选取，全程不使用恢复得分挑样。展示的是集合一一匹配后的对应块，同一叶子在不同深度的邻居可能不同。','']
    for i in top:
        lines.extend([f'## LoCoMo 叶子 {i}','', '**原文**','',by_depth[ds[0]][i][0],''])
        for d in ds:
            lines.extend([f'**D = {d}**','',by_depth[d][i][1] or '（无输出）',''])
    assert len(top)>=5
    (RUN/'reconstructed_samples.md').write_text('\n'.join(lines))


def report():
    rows=read('measurements.json')
    check=read('step0_sonar_check.json')
    chunks=read('chunk_stats.json')
    db={(r['split'],r['depth'],r['variant']):r for r in rows}
    ds=list(range(8,0 if read('depth_gate.json')['extend'] else 3,-1))
    assert len(db)==len(rows)==read('evaluation_done.json')['count']
    assert [*dict.fromkeys(r['depth'] for r in rows)]==ds
    for s in SETS:
        for d in ds:
            variants=['main','det','chrono','random','small','mean3']
            if d in (8,6,4):
                variants+=['k1','k5','k10','k50']
            if d in (4,6):
                variants+=['fixed']
            assert all((s,d,v) in db for v in variants)
    assert ('native',4,'main') in db
    for r in rows:
        assert len(read('samples/'+r['id']+'.json')['decoded'])==200 and r['pool']>4000
        assert all(r[f] is None or math.isfinite(r[f]) for f in FIELDS)
    def limit(s,v):
        return max((d for d in ds if passed(db[s,d,v])),default=None)
    limits={s:{v:limit(s,v) for v in ['main','chrono','random','det','small']} for s in SETS}
    import torch
    training={}
    greedy=[]
    for k in KINDS:
        status=read(k+'_status.json')
        records=[q for p in sorted(RUN.glob(k+'_matching_*.json')) for q in read(p).values()]
        assert len(records)==12
        for record in records:
            if record['greedy']:
                greedy.extend(item[2] for item in record['examples'])
        assert not greedy or max(greedy)<.02
        assert status['phase_a']==status['phase_b']==20000
        ck=torch.load(RUN/f'checkpoints/best_tree_{k}.pt',weights_only=True,map_location='cpu',mmap=True)
        assert ck['kind']==k and ck['step']>20000 and all(torch.isfinite(t).all() for t in ck['ema'].values())
        training[k]=dict(**status,selected_step=ck['step'])
    write('metrics.json',dict(run_id=RUN.name,step0=check,chunking=chunks,training=training,
                             depths=ds,limits=limits,measurements=rows))
    with (RUN/'depth_curve.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures(db,ds,chunks)
    samples(ds)
    lines=['# 连续向量语义树的压缩深度上限','',f'运行编号 `{RUN.name}`。深度扫描顺序为 '+ ' → '.join(map(str,ds))+'。','',
           '## 结论','',
           '在同一深度同时满足全库 Top-1 ≥ 0.85、有效槽余弦 ≥ 0.82、ROUGE-L ≥ 0.50 才算达标。Dmax 为已测试深度中的最大达标值。未达标不等价于 D = 0。这里测得的是给定数据、预算和结构下的经验上限。','']
    for s,label in zip(SETS,DATASETS):
        a,b=limits[s]['main'],limits[s]['chrono']
        diff=f'语义树相对时间树的深度差为 {a-b:+d} 层。' if a and b else '无法给出语义树比时间树多支撑的层数。'
        hit=[f"{LABELS[v]} 的 Dmax 为 {d}" for v,d in limits[s].items() if d]
        miss=[LABELS[v] for v,d in limits[s].items() if d is None]
        lines+=[f"**{label}**　"+'，'.join(hit+(['、'.join(miss)+' 在所有测试深度均未达标'] if miss else []))+'。'+diff,'']
        if 1 in ds:
            r=db[s,1,'main']
            q=db[s,1,'mean3']
            lines+=[f"主方法在 D1 的全库 Top-1 为 {r['pool_top1_acc']:.2%}，有效槽余弦为 {r['centered_slot_cos']:.4f}，ROUGE-L 为 {r['sonar_rougeL']:.4f}。三次采样取均值后，ROUGE-L 达 {q['sonar_rougeL']:.4f}，有效槽余弦为 {q['centered_slot_cos']:.4f}，仍低于 0.82。能在候选库中认出原块，并不保证能从向量中还原原句。",'']
            left,right=db[s,2,'det'],db[s,3,'det']
            lines+=[f"确定性 AE 从 D2 到 D3 的 Top-1 由 {left['pool_top1_acc']:.2%} 降至 {right['pool_top1_acc']:.2%}，有效槽余弦由 {left['centered_slot_cos']:.4f} 降至 {right['centered_slot_cos']:.4f}，ROUGE-L 由 {left['sonar_rougeL']:.4f} 降至 {right['sonar_rougeL']:.4f}。",'']
        for v in ['det','small','random','chrono']:
            delta=[np.mean([db[s,d,'main'][k]-db[s,d,v][k] for d in ds]) for k in DIMS]
            lines.append(f"- 与{LABELS[v]}相比，语义 12L 扩散在各深度等权平均的 Top-1 差为 {100*delta[0]:+.2f} 个百分点，ROUGE-L 差为 {delta[1]:+.4f}。")
        lines.append('')
    lines+=['## 坐标与训练检查','',
            f"编码器 `{check['encoder']}`，经确认使用解码器 `{check['decoder']}`。MSC Valid 前 32 句最小余弦 {min(check['cos']):.7f}，范数比 {min(check['norm_ratio']):.6f} 至 {max(check['norm_ratio']):.6f}，最大原始 L2 误差 {max(check['l2']):.6g}，解码缩放 {check['scale']:.6g}，零压缩 ROUGE-L {check['rougeL']:.4f}。英语双束，最多 64 个新词元。",'',
            '按指定层数、宽度和独立 AdaLN 调制实现，实际参数多于执行书估计。三组均从头完成两个阶段各 20,000 步。Phase A 每步每层抽 32 对，每 4,000 步按 EMA 刷新。Phase B 按 64 个叶子的预算采深度 2 至 5 子树，每层以 50% 概率使用上游四步恢复条件。以固定 MSC 验证子集 D4 有效槽余弦选 Phase B EMA。MSC 验证集参与选模，LoCoMo 为独立测试。','']
    for k,t in training.items():
        lines.append(f"- {k} 共 {t['parameters']:,} 个参数，选取第 {t['selected_step']} 步，验证余弦 {t['best']:.4f}。")
    lines+=['',f'训练中 128 与 256 节点层抽检了 {len(greedy)} 个采用贪心的窗口，按 2 + 余弦的移位总权，最大相对差为 {max(greedy,default=0):.3%}。小规模层用精确匹配。首次进入确定性模型 Phase B 时显存不足，已由第 20,000 步断点恢复。','']
    lines+=['','## 切块与纯寒暄','',
            '块内及跨块余弦均以相邻真实句统计。无相邻句时记为 —。同主题由内聚目标近似，没有人工主题标签。过滤同时排除时间词、数字和非首词大写等情形。','',
            '|数据|方式|剥离率|块数|1 / 2 / 3 / 4 句占比|块内|跨块|','|---|---|---:|---:|---|---:|---:|']
    for s in chunks:
        for k in ['dp','fixed']:
            a=chunks[s][k]
            lines.append(f"|{s}|{k}|{chunks[s]['removed_rate']:.2%}|{a['n']}|"+' / '.join(f'{z:.2%}' for z in a['fraction'])+f"|{fmt(a['within'])}|{fmt(a['across'])}|")
    for s in chunks:
        if chunks[s]['dp']['fraction'][0]>.9:
            lines+=['',f'{s} 中超过九成的 DP 块为单句。单位向量的和范数至多等于句数，若相邻余弦下四分位数很低，开块罚项不足以抵消合并造成的内聚得分损失。槽位容量不等于实际承载句数。']
        if not .02<=chunks[s]['removed_rate']<=.08:
            lines+=['',f'{s} 的剥离率未落在目标区间，沿用保守白名单，未按比例增删样本。']
    for s in ['test','valid']:
        c=chunks[s]['dp']
        load_factor=sum((j+1)*n for j,n in enumerate(c['sizes']))/c['n']
        lines+=['',f"{s} 每块平均 {load_factor:.5f} 句，四槽利用率 {load_factor/4:.2%}。D8 每根约覆盖 {256*load_factor:.1f} 句，相对逐句 1,024 维向量的实际压缩比约 {64*load_factor:.1f} 倍。"]
    _,sentences,_=load('test')
    ids=np.load(RUN/'test_dp.npz')
    lines+=['','### 五组真实连续切块','']
    for i,start in enumerate(ids['offset'][:5]):
        lines.append(f"**会话 {i+1}**")
        lines.append('')
        for j,b in enumerate(ids['ids'][start:start+3]):
            lines.append(f"- 块 {j+1}　"+' '.join(sentences[q] for q in b if q>=0))
        lines.append('')
    lines+=['## 盲测协议','',
            '验证及测试每层用完整图最大权 Blossom，配对后早左晚右。时间树与随机树单列。仅根向量与深度传给恢复器，扩散以种子 42、标准高斯噪声和 Euler 20 步为主配置，三次均值为独立整树采样后按位置平均。无任何真值掩码输入解码器。','',
            '先将预测块在全库扁平化标准化向量中做余弦近邻搜索，再按真叶有效槽平均余弦做匈牙利一对一指派确定核对 ID。Top-k 不参与指派，但核对 ID 仍受指派影响。向量列按有效槽统计。空槽按余弦 ≥ 0.80 盲判，全空时保留最不像空槽的一句。每格解码 200 块，数字与非句首专名（含说话者）按块内去重微平均，BLEU 为 0 至 100。零压缩列用同批原向量直接解码。','',
            '固定四句基线中，若原生库不足 4,001 块，检索池另加同一划分内从第 2 句起每四句一组的干扰项，仅用于检索。固定四句与 DP 的叶子数、每块句数和检索候选不同，差值反映整体方案。','']
    def table(title,subset):
        lines.extend(['### '+title,'','|集|D|方法|树数|叶数|池|中心余弦|原余弦|MSE|Top1|Top5|句数准确率|MAE|RL|BLEU|数字|专名|D0 RL|D0 BLEU|',
                      '|---'*19+'|'])
        for r in subset:
            v=r['variant']
            lines.append('|'+ '|'.join(map(str,[r['split'],r['depth'],LABELS.get(v,v),r['trees'],r['leaves'],r['pool']]+[fmt(r[k]) for k in FIELDS]))+'|')
        lines.append('')
    for s,label in zip(SETS,DATASETS):
        table(label+' 主结果',[db[s,d,'main'] for d in ds])
    table('MSC 原生单段对话',[db['native',4,'main']])
    for title,variants,depths in [('A　树拓扑',['main','chrono','random'],ds),('B　还原器',['main','small','det'],ds),
                          ('C　采样步数',['k1','k5','k10','main','k50'],[8,6,4]),('D　切块',['main','fixed'],[6,4]),
                          ('单次与三次采样均值',['main','mean3'],ds)]:
        table(title,[db[s,d,v] for s in SETS for d in depths for v in variants])
    for s,label in zip(SETS,DATASETS):
        d1=np.mean([db[s,d,'main']['sonar_rougeL']-db[s,d,'k1']['sonar_rougeL'] for d in [4,6,8]])
        d2=np.mean([db[s,d,'main']['sonar_rougeL']-db[s,d,'fixed']['sonar_rougeL'] for d in [4,6]])
        lines+=[f'{label} 在 D4、6、8 上 20 步相对 1 步的平均 ROUGE-L 差为 {d1:+.4f}。在 D4、6 上 DP 相对固定四句的平均差为 {d2:+.4f}。','']
    lines+=['## 样本与解释边界','',
            'LoCoMo 每段按时间从开头取不重叠窗口，D8 到 D4 各取两棵，较浅层按需增加窗口，保证可解码 200 个不同叶子。文本评估固定追踪十段对话各自前 20 块。MSC 按序组成不重叠流，固定种子 123 抽样并保留开头两块。叙事开头的问候偏多，不能把文本抽样当成全部对话的逐句平均。','',
            '数字与人名统计使用英文规则提取，数字样本很少，给出分母以免误读。确定性模型保留相同压缩结构和训练数据，拓扑随各自的 EMA 表征更新。切块对照复用同一个训练好的主模型。','',
            '|数据集|D|数字命中 / 总数|专名命中 / 总数|200 个解码块的不同输出数|','|---|---:|---:|---:|---:|']
    for s in SETS:
        for d in ds:
            r=db[s,d,'main']
            distinct=len(set(read('samples/'+r['id']+'.json')['decoded']))
            lines.append(f"|{s}|{d}|{r['number_hits']} / {r['number_total']}|{r['entity_hits']} / {r['entity_total']}|{distinct}|")
    lines.extend(['','[查看同源对话逐深度解码样例](reconstructed_samples.md)',''])
    lines+=['## 图表解读','',
            '图 1 的虚线分别标出 85% 与 0.50 的门槛。D1 每棵树只有两个叶子，三种拓扑的唯一配对相同，不能据此判断跨时间匹配的作用。', '',
            '图 2 显示增加步数未带来单调收益。在 D6、D8 的低保真区，重复采样步数和模型层数都未弥补信息损失。', '',
            '图 3 的块内平均数只基于少量多句块。DP 的 LoCoMo 与 MSC Valid 各自只有 '+ ' 对与 '.join(str(sum(i*n for i,n in enumerate(chunks[s]['dp']['sizes']))) for s in SETS)+' 对块内相邻句，无法据此证明大多数块的主题一致性。D4 上的文本增益没有延续至 D6。','']
    for p in sorted((RUN/'figures').glob('fig*.png')):
        lines.extend([f'![{p.stem}](figures/{p.name})',''])
    (RUN/'report.md').write_text('\n'.join(lines))
    for f in ['report.md','reconstructed_samples.md','metrics.json','depth_curve.csv']:
        assert (RUN/f).stat().st_size
    images=list((RUN/'figures').glob('*.png'))
    assert len(images)==3
    for f in images:
        with Image.open(f) as img:
            assert min(img.info['dpi'])>299 and img.width>2500
            img.verify()
    write('verified.json',dict(run=RUN.name,rows=len(rows),depths=ds,figures=len(images),limits=limits))


if __name__=='__main__':
    report()
