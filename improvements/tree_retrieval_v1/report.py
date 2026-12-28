"""Rebuild all tables from completed per-query outputs, with no model calls."""
from common import *
from analysis_metrics import compare,account
from collections import defaultdict,Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from assets import weights
import torch
from protocol import Evaluator,questions
from reader_protocol import score
from itertools import chain

def avg(a):
    a=[x for x in a if x is not None]
    return float(np.mean(a)) if a else None

def aggregate(items):
    def mean(k,cat=None):
        return avg(i[k] for i in items if cat is None or i['category']==cat)
    out={k:mean(k) for k in ('r1','r3','r5','r8','r10','leaf1','leaf5')}
    out.update(n=len(items),multi_r5=mean('r5',1),splits=100*avg(i['num_down_splits']/max(i['full_splits'],1) for i in items),
               down=mean('num_down_splits'))
    if 'group' not in items[0]: return out
    out.update({k:mean(k) for k in ('answer_token','f1','em','rouge_l','abstention','flow_speedup_x','num_flow_leaves')})
    out.update({k:avg(chain.from_iterable(i[k] for i in items)) for k in ('cos','rouge','number')})
    for c in range(1,5):
        for k in ('f1','em','rouge_l'): out[f'cat{c}_{k}']=mean(k,c)
    k=items[0]['K']
    out.update(k=k,recall_k=mean(f'r{k}'),multi_k=mean(f'r{k}',1),
               answer_hit=avg(i['answer_token'] for i in items if i['rouge']),
               hit_leaves=sum(len(i['rouge']) for i in items),
               flow_pct=100*avg(i['num_flow_leaves']/i['full_leaves'] for i in items),
               ms=1000*mean('seconds'))
    out['empty_memory']=sum(not i['memory'] for i in items)
    out['empty_decoded_leaves']=sum(not text for i in items for text in i['decoded'])
    out['oracle_vs_steiner_ms']=None
    return out

def save_csv(name,rows):
    with (RUN/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def ledger():
    data=Evaluator(False)
    out=[]
    for c in range(10):
        text=data.refs(c)
        n=len(text)
        raw=sum(len(t.encode()) for t in text)
        for d in [0,2,3,4]:
            m=(n+(1<<d)-1)>>d
            hdr=m*(1<<d)*2
            vector=m*8192
            if d:
                root,h=weights(RUN/f'roots/c{c}_d{d}_semantic.pt')
                assert root.shape==(m,4,1024) and root.dtype==torch.bfloat16
                assert h.dtype==torch.uint16 and h.shape==(m,1<<d)
                assert root.nbytes==vector and h.nbytes==hdr
            total=vector+hdr
            out.append(dict(conv=c,d=d,leaves=n,roots=m,vector=vector,header=hdr,total=total,
                            compression=n*8194/total,flat_bge=n*2048,raw_bytes=raw,flat_raw_total=n*2050+raw,
                            flat_sonar_total=n*2050+n*8192))
    return out

def fmt(x):
    if x is None:return '—'
    if isinstance(x,float):return f'{x:.3e}' if 0<abs(x)<.0001 else f'{x:.4f}'
    return str(x)

def table(rows,keys,headers=None):
    keys=keys.split()
    line=lambda seq:'| '+' | '.join(map(fmt,seq))+' |'
    title=headers.split() if headers else keys
    assert len(title)==len(keys),(title,keys)
    return '\n'.join([line(title),line(['---']*len(keys))]+[line(r[k] for k in keys) for r in rows])

main=[(0,'raw'),(0,'sonar0')]+[(d,g) for d in [2,3,4] for g in ['linear','base','det','flow','steiner']]
dps=[(d,g) for d in [3,4] for g in ['flow','parent','steiner','oracle']]
rout=[(3,g) for g in ['native','sonar','centroid','steiner']]
budget=[(3,g) for g in ['k3','steiner','k8']]
topos=['semantic','chrono','random']
topqa=[(d,g) for d in [3,4] for g in ['steiner','chrono','random']]
ab={'DPS':dps,'Router':rout,'K':budget,'Topology':topqa}
beams=[2,4,8,12,16,'Full']
palette=['#06756d','#c77124','#5265ae','#993859','#5a6878']

def figures(data,curves):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,
                         'axes.axisbelow':True,'axes.titleweight':'bold','lines.linewidth':2.1,'lines.markersize':5})
    def save(fig,name):
        path=RUN/'figures'/(name+'.png')
        fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white')
        plt.close(fig)
        with Image.open(path) as im:
            assert im.size[0]>2500 and im.info['dpi'][0]>299
            im.verify()
    fig,axes=plt.subplots(2,2,figsize=(12,7.6),layout='constrained')
    for row,d in enumerate([3,4]):
        for col,metric in enumerate(['r5','multi_r5']):
            ax=axes[row,col]
            for i,t in enumerate(topos):
                values=[curves[d,t,b] for b in beams]
                ax.plot([a['splits'] for a in values],[a[metric] for a in values],marker='os^'[i],color=palette[i],label=['Semantic-causal','Chronological','Random'][i])
            ax.set_xscale('log')
            ax.set_xticks([2,5,10,20,50,100],['2','5','10','20','50','100'])
            ax.set(xlabel='Down splits (% of full forest, log scale)',ylabel='Sentence recall @ 5',title=f'D = {d}   /   '+['All categories','Multi-hop'][col])
            if row==0 and col==0: ax.legend(frameon=False)
    fig.suptitle('LoCoMo test   •   Beam widths 2, 4, 8, 12, 16 and full',fontsize=15)
    save(fig,'fig1_topology_beam_pareto')
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    for ax,metric,title in zip(axes,['r5','answer_token','f1'],['Sentence recall @ 5','Answer token recall','QA token F1']):
        for i,g in enumerate(['steiner','linear','det','base','flow']):
            y=[data[0,'sonar0'][metric]]+[data[d,g][metric] for d in (2,3,4)]
            ax.plot(range(4),y,marker='os^Dv'[i],color=palette[i],label=['Steiner','Linear PCA','Det12','Base','No DPS'][i],ls=['-','--','-.',':','--'][i],zorder=6-i)
        ax.scatter([0],[data[0,'raw'][metric]],marker='*',s=95,color='#1f2433',label='Raw')
        ax.set_xticks(range(4),['1×','4×','8×','16×'])
        ax.set(title=title,xlabel='Nominal compression')
    axes[2].legend(frameon=False,ncol=2,fontsize=8)
    fig.suptitle('LoCoMo test   •   Memory depth and reader performance',fontsize=15)
    save(fig,'fig2_compression_qa_tradeoff')
    fig,axes=plt.subplots(1,2,figsize=(13.5,5),layout='constrained')
    for i,g in enumerate(['flow','parent','steiner','oracle']):
        item=data[3,g]
        label=['No DPS','Parent','Steiner','Full tree'][i]
        x=item['flow_speedup_x']
        axes[0].plot([x,x],[item['rouge'],item['f1']],color=palette[i],ls=':',alpha=.4)
        for metric,marker in [('rouge','o'),('f1','s')]:
            axes[0].scatter(x,item[metric],marker=marker,s=115-i*25,facecolors='none',edgecolors=palette[i],linewidths=1.7,label=label if metric=='rouge' else None)
        axes[1].bar(np.arange(4)+(i-1.5)*.2,[item[f'cat{c}_f1'] for c in range(1,5)],width=.19,color=palette[i],label=label)
    axes[0].set(title='○  Hit ROUGE-L      □  QA F1',xlabel='Flow speedup vs. full forest (×)',ylabel='Score')
    axes[0].legend(frameon=False,ncol=2)
    axes[1].set_xticks(range(4),['Multi-hop','Temporal','Inference','Single-hop'])
    axes[1].set(title='Reader performance by category',ylabel='QA token F1')
    axes[1].legend(frameon=False,ncol=2)
    fig.suptitle('LoCoMo test   •   D = 3   /   B = 8   /   K = 5',fontsize=15)
    save(fig,'fig3_steiner_dps_and_category_f1')

def samples(lookup,qs):
    cases=[]
    for cat in (1,2,4):
        pool=[j for j,q in enumerate(qs) if q['conv']>=5 and q['sent_ids'] and q['category']==cat]
        def gap(j):return lookup[3,'steiner',j]['r5']-lookup[3,'chrono',j]['r5']
        for key in [gap,lambda j:-gap(j),lambda j:lookup[3,'steiner',j]['f1'],lambda j:lookup[4,'steiner',j]['r5']-lookup[4,'steiner',j]['f1']]:
            cases.append(max((j for j in pool if j not in cases),key=key))
    lines=['# LoCoMo 独立测试问答追踪','按题型选语义树优势、时间树优势、正确回答和命中后失分案例。坐标从零起算，路径位 0 左 1 右。']
    for i,j in enumerate(cases):
        q=qs[j]
        lines+= [f"## {i+1} · Cat {q['category']} · {q['qa_id']}",q['question'],f"标准答案　{q.get('answer')}"]
        for d,g in [(3,'chrono'),(3,'linear'),(3,'det'),(3,'steiner'),(4,'steiner')]:
            row=lookup[d,g,j]
            path=', '.join(f'{x>>d} / {x%(1<<d):0{d}b}' for x in row['coords'][:5])
            lines+=[f"### D{d} · {g} · 证据召回 {row['r5']:.3f}",
                    '根号与路径　'+path,'各层展开坐标　'+str(row['trace']),
                    f"分裂 {row['num_down_splits']} 次，跳过 {row['full_splits']-row['num_down_splits']} 次分裂。",
                    '```text\n'+row['memory']+'\n```',f"Llama　{row['prediction']}　F1 {row['f1']:.3f}"]
    (RUN/'retrieved_qa_samples.md').write_text('\n\n'.join(lines)+'\n')
    return cases

def build():
    account()
    qs=questions(False)
    by=defaultdict(list); curves=defaultdict(list); lookup={}
    with (RUN/'per_query_predictions.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            key=r['d'],r['group']
            assert (*key,r['qi']) not in lookup
            lookup[key+(r['qi'],)]=r
            by[key].append(r)
            if r['d']:
                assert r['routing_splits']==8*r['d']
                assert len(r['decoded'])==r['K'] and len(r['trace'])==r['d']
                if r['method'] in ('steiner','flow','parent'): assert r['num_flow_leaves']==r['K']
                if r['method']=='oracle': assert r['num_flow_leaves']==len({ix>>r['d'] for ix in r['coords'][:5]})*(1<<r['d'])
            assert all(r[k]==v for k,v in score(r['prediction'],r['answer'],r['category']).items())
    assert len(by)==30 and len(lookup)==30*1974
    for file in sorted((RUN/'evaluation').glob('*.curve')):
        for line in file.read_text().splitlines():
            r=json.loads(line)
            r['category']=qs[r['qi']]['category']
            assert r['num_down_splits']==(r['full_splits'] if r['B']=='Full' else r['d']*r['B'])
            curves[r['d'],r['topology'],r['B']].append(r)
    assert len(curves)==54
    for group in list(by.values())+list(curves.values()):
        assert len(group)==len({r['qi'] for r in group})==1974
    store=ledger()
    lock=read('locked.json')
    metrics=dict(lock=lock,storage=store,router=read('router.json'),sonar=read('sonar.json'),qa=read('qa_done.json'),
                 tests=[read(s) for s in ['contracts_cpu.json','contracts_cpu_full.json','contracts_cuda_full.json']])
    lines=['# Step 2　压缩潜树选择性检索与问答',f'运行编号　{RUN.name}',
           '## 实验边界与校验',
           '仅用 MSC train 训练路由头。使用 20261224_112747 切块与归一化统计、20261224_230542 正交基、潜树和 Det12、20261226_221603 的 Flow12。主干全部冻结。',
           '由 5 棵 MSC valid D4 树检查路径。以下依次为路径与节点计数、CPU 和 GPU 全树退化误差。','```json\n'+json.dumps(metrics['tests'],indent=2)+'\n```',
           'BGE-M3 教师以 fp16 在 CPU 完成 MSC 提取，问题及 D0 基线在 GPU 同精度编码。每种头为三层、宽度 1024、八头、SwiGLU 2816，实计 40,655,872 个参数。每步 128 棵 16 叶子树，同层合并正向节点和不同深度的草稿做对称对比学习。两个路由器使用相同伪查询抽样规则。',
           'MSC valid 每段对话单独建树和检索。624 个根中，只有 9 段对话拥有超过 5 个根。选优门禁取这 9 段中的全部有效句，另列所有对话微平均与合并全部根的额外诊断。显著性由同句配对双侧二项检验计算。']
    for name in ('router','sonar'):
        m=metrics[name]
        lines.append(f"### {name}　随机 {m['random']:.4f}，原生 {m['native']:.4f}，最佳 {m['best']:.4f}，步数 {m['best_row']['step']}")
        lines.append(table([dict(**r,**r['extra']) for r in m['history']],'step recall5 all pooled p_native p_random'))
    lines+=['### LoCoMo dev 标定',f"仅用对话 0 至 4 的 995 题（执行书标注 993，实际按 conv 和非空 sent_ids 筛选为 995，不迁移题目），D3、B8、K5。选中 λ={lock['lam']}，η={lock['eta']}。下表按命中证据叶等权计算。",table([dict(lam=k,r5=v) for k,v in lock['lambda_grid'].items()],'lam r5'),table([dict(eta=k,**v) for k,v in lock['eta_grid'].items()],'eta hits cos rouge score'),
            '## 存储账本（字节）',
            '每行按单一部署配置核算。根为 bf16，日期为每个叶位置 2 字节，含补齐。总压缩比按相同 DP 槽位的 D0 向量和日期总量除以当前总量。另列 Upper-1 的原文 UTF-8 与 fp16 BGE、Upper-2 的 bf16 SONAR 与 fp16 BGE 对应总量，两者均含日期。共享字典、模型、文件封装和离线测评产物不计入向量载荷。',
            table(store,'conv d leaves roots vector header total compression flat_bge raw_bytes flat_raw_total flat_sonar_total'),
            '## 指标口径',
            '原始 1,986 题中剔除无映射证据的 12 题。原始 Cat 5 的 446 题中也有 1 条无映射，故有效事实题 1,529 道、拒答题 445 道，与执行书统计分别相差 1 题。句召回按原始证据 ID 集合逐题取平均，保留清洗损失。叶召回按可映射叶集计算。B2 最多提供 4 个草稿叶，R5 截取全部可用叶。其他宽度同样不补造候选。Full 遍历共享同批查询的整林计算，分裂数按每个查询实际覆盖的节点计。',
            'linear 使用同拓扑的固定平分线性根和线性展开，单独路由。其余压缩阶梯组使用同一 HaarTree 路径。空叶按 SlotGate 原始阈值盲判。SONAR 用双束、上限 64 token。命中叶的 ROUGE-L 按整叶文本计，数字召回按含数字的命中叶逐叶计。答案词召回在事实题中对有非停用词答案的题按集合计，另列命中题口径。Cos 对漏判有效槽计零。',
            '叶块取首个有效句的会话日期。阅读顺序只用日期微头，同一会话内按树坐标排序，跨分支无法恢复精确原始句序。所有组使用相同日期格式。冻结 Llama-3.1-8B-Instruct 使用 bf16 贪心解码，最多 32 token，相同提示复用同一次输出。F1、EM、RL 仅计 Cat 1 至 4，拒答仅计 Cat 5。速度倍数按每题全林叶数除以实际积分叶数再平均，耗时只计批量精修同步墙钟时间。整树对照另计命中根重新展开产生的分裂。局部与整树均固定 20 步、无噪声，使用相同的 η。']
    main_rows=[]; ab_rows=[]; curve_rows=[]
    for split in ['Test','All']:
        def rows(group):
            return [r for r in group if split=='All' or r['conv']>=5]
        data={k:dict(split=split,d=k[0],group=k[1],**aggregate(rows(group))) for k,group in by.items()}
        cut={k:dict(split=split,d=k[0],topology=k[1],B=k[2],**aggregate(rows(group))) for k,group in curves.items()}
        assert all(a['n']==(979 if split=='Test' else 1974) for a in [*data.values(),*cut.values()])
        if split=='Test': figures(data,cut)
        for d in (3,4):
            data[d,'oracle']['oracle_vs_steiner_ms']=data[d,'oracle']['ms']/data[d,'steiner']['ms']
        paired=compare(by,split)
        metrics[split]=dict(groups=list(data.values()),curves=list(cut.values()),paired=paired)
        core=[data[k] for k in main]
        main_rows.extend(core)
        lines+=[f"## LoCoMo {split}　"+('对话 5 至 9，按文件实计 979 题，执行书标注 981' if split=='Test' else '对话 0 至 9'),
                '### 主表　检索与还原',
                table(core,'d group r1 r3 r5 r10 leaf1 leaf5 splits flow_pct flow_speedup_x answer_token answer_hit rouge number',
                      'D 组 R1 R3 R5 R10 叶H1 叶R5 分裂% 流叶% 流倍数 答案词 命中题答案词 还原RL 数字'),
                '### 主表　冻结阅读器',
                table(core,'d group f1 em rouge_l cat1_f1 cat2_f1 cat3_f1 cat4_f1 abstention','D 组 F1 EM RL 多跳 时间 推理 单跳 拒答'),
                '### 三种拓扑的预算扫描']
        cr=[cut[d,t,b] for d in (2,3,4) for b in beams for t in topos]
        curve_rows.extend(cr)
        lines.append(table(cr,'d B topology down splits r5 multi_r5','D B 拓扑 分裂数 分裂% R5 多跳R5'))
        lines+=['### B8 拓扑配对检验','差值为语义树减对应基线。按整段对话对调两种方法，以题数加权的平均差做双侧精确置换检验。p 值未做多重比较调整。测试集仅五段对话，双侧检验最小可达 0.0625，无法据此声称显著优于时间树。',table(paired,'d other metric delta n wins convs p','D 对照 指标 差值 题数 胜出段数 段数 p')]
        for typ,keys in ab.items():
            arr=[dict(experiment=typ,**data[k]) for k in keys]
            ab_rows.extend(arr)
            lines+=['### '+typ,table(arr,'d group k recall_k multi_k cos rouge number answer_token f1 em cat1_f1 down num_flow_leaves flow_speedup_x ms','D 组 K RK 多跳RK Cos 还原RL 数字 答案词 F1 EM 多跳F1 分裂数 流叶数 流倍数 毫秒')]
        for d in (3,4):
            ours=data[d,'steiner']
            ref=data[d,'chrono']
            full=data[d,'oracle']
            lines.append(f"D{d} 语义树相对时间树的 R5 差为 {ours['r5']-ref['r5']:+.4f}，多跳 R5 差为 {ours['multi_r5']-ref['multi_r5']:+.4f}，QA F1 差为 {ours['f1']-ref['f1']:+.4f}。整树 DPS 用时为局部回压的 {full['ms']/ours['ms']:.2f} 倍，整树减局部的还原 RL 差为 {full['rouge']-ours['rouge']:+.4f}。")
    t={(r['d'],r['group']):r for r in metrics['Test']['groups']}
    s=t[3,'steiner']
    lines[2:2]=['## 独立测试集要点',
        f"在 979 道测试题上，D3 语义树的句召回为 {s['r5']:.4f}，原始 BGE 叶检索为 {t[0,'raw']['r5']:.4f}。相对时间树差 {s['r5']-t[3,'chrono']['r5']:+.4f}，相对随机树差 {s['r5']-t[3,'random']['r5']:+.4f}。三种拓扑在相同深度、相同 B 下分裂数相同，语义建树未在各设置下稳定领先。",
        f"固定 D3、B8、K5，原生 TopicHead、纯 SONAR、跨空间单中心、跨空间多切面的 R5 依次为 {t[3,'native']['r5']:.4f}、{t[3,'sonar']['r5']:.4f}、{t[3,'centroid']['r5']:.4f}、{s['r5']:.4f}。只对命中分支积分，实际叶数为整林的 {s['flow_pct']:.3f}%，逐题平均叶数比 {s['flow_speedup_x']:.2f} 倍。这个比值不代表端到端耗时加速。",
        f"相对无引导，斯坦纳回压的 D3 还原 RL 变化 {s['rouge']-t[3,'flow']['rouge']:+.4f}，QA F1 变化 {s['f1']-t[3,'flow']['f1']:+.4f}。D2、D3、D4 的 QA F1 分别为 {t[2,'steiner']['f1']:.4f}、{s['f1']:.4f}、{t[4,'steiner']['f1']:.4f}。"]
    save_csv('main_results',main_rows)
    save_csv('topology_beam_curve',curve_rows)
    save_csv('ablations',ab_rows)
    cases=samples(lookup,qs)
    lines+=['## 压缩收益和误差来源']
    for d in (2,3,4):
        subset=[v for v in store if v['conv']>=5 and v['d']==d]
        ratio=sum(v['leaves']*8194 for v in subset)/sum(v['total'] for v in subset)
        ours,linear=t[d,'steiner'],t[d,'linear']
        lines.append(f"独立测试 D{d} 含日期和对齐空位的实际压缩比为 {ratio:.3f} 倍。斯坦纳方案与线性方案的 F1 分别为 {ours['f1']:.4f} 和 {linear['f1']:.4f}，差值 {ours['f1']-linear['f1']:+.4f}。前者在 {ours['n']*5} 个返回叶中有 {ours['empty_decoded_leaves']} 个没有产生文本。")
    lines.append(f"未经压缩的原文上界 F1 为 {t[0,'raw']['f1']:.4f}，同一批检索结果经过 SONAR 往返后降至 {t[0,'sonar0']['f1']:.4f}。D2 与 D3 的线性基线 F1 均略高于完整方法。两者使用各自的压缩根和展开路径，不能把差异全部归因于解码器。")
    lines.append(f"在独立测试 D3、B8 下，语义树和时间树的多跳 R5 分别为 {s['multi_r5']:.4f} 和 {t[3,'chrono']['multi_r5']:.4f}。将 K 从 3 提到 8，语义树多跳证据召回从 {t[3,'k3']['multi_k']:.4f} 变为 {t[3,'k8']['multi_k']:.4f}，多跳问答 F1 从 {t[3,'k3']['cat1_f1']:.4f} 变为 {t[3,'k8']['cat1_f1']:.4f}。")
    lines+=['## 错误分析']
    for cat in (1,2,4):
        pool=[r for r in by[4,'steiner'] if r['category']==cat and r['conv']>=5 and r['f1']<.5]
        if not pool: continue
        row=max(pool,key=lambda r:r['r5']) if cat!=1 else min(pool,key=lambda r:r['r5'])
        lines.append(f"Cat {cat} · {row['qid']}　{row['question']}　答案 {row['answer']}，D4 输出「{row['prediction']}」。证据召回 {row['r5']:.3f}。"+('召回不完整，阅读器缺少部分原始证据。' if row['r5']<1 else '检索覆盖金标，仍有还原或阅读误差。')+f"同题 D3 输出「{lookup[3,'steiner',row['qi']]['prediction']}」。")
    lines+=['完整轨迹见 [问答案例](retrieved_qa_samples.md)。图表仅用独立测试集，All 含标定样本。']
    lines.extend('!['+p.stem+'](figures/'+p.name+')' for p in sorted((RUN/'figures').glob('fig*.png')))
    (RUN/'report.md').write_text('\n\n'.join(lines)+'\n')
    write('metrics.json',metrics)
    assert len(main_rows)==34 and len(curve_rows)==108 and len(ab_rows)==42 and len(cases)==12
    assert len(list((RUN/'figures').glob('fig*.png')))==3
    for name in ('report.md','metrics.json','retrieved_qa_samples.md','main_results.csv','topology_beam_curve.csv','ablations.csv','per_query_predictions.jsonl'):
        assert (RUN/name).stat().st_size>100
    write('verified.json',dict(run=RUN.name,rows=len(lookup),curves=54*1974,cases=len(cases),figures=3))

if __name__=='__main__': build()
