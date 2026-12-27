"""Final report built only from completed, aligned measurements."""
import re,hashlib
import numpy as np
import torch
from PIL import Image
from common import RUN,PRIOR,read,write
from linear_report import table,csv_dump,fmt,passed,describe,plt
from evaluate import grid,SPLITS,DEPTHS,STEPS
from train_stage1 import restore,stage1_gate

FIGS=('fig1_depth_limit_with_pca_yardstick.png','fig2_flow_steps_and_dps.png','fig3_topology_gain_curve.png')
LABELS={'prior':'Step 1.1 最优','linear':'线性 Haar-PCA','base':'Haar-Tree Base','det':'12L 确定性精修','flow':'12L 流扩散','full':'12L 流扩散 + DPS'}
EN=['Step 1.1','Linear PCA','Base','Det 12L','Flow 12L','Flow + DPS']
SET={'test':'LoCoMo-10','valid':'MSC Valid'}
COLORS=['#91969d','#243a58','#16877c','#b67820','#6957a4','#c14330']
KEYS=('pool_top1_acc','centered_slot_cos','sonar_rougeL','number_recall','entity_recall')

def triple(r):return ' / '.join(fmt(r[k]) for k in KEYS[:3])

def figures(db):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                         'axes.titleweight':'bold','axes.titlelocation':'left','axes.edgecolor':'#bcc6d1'})
    def finish(fig,idx,title,ncol):
        for ax in fig.axes:
            ax.grid(axis='y',color='#e0e5eb')
        fig.suptitle(title,x=.04,ha='left',fontsize=17,fontweight='bold',color='#243a58')
        if ncol:fig.legend(*fig.axes[0].get_legend_handles_labels(),loc='lower center',ncol=ncol,frameon=False)
        fig.tight_layout(rect=(.01,.07 if ncol else .01,.99,.97),w_pad=2,h_pad=2)
        fig.savefig(RUN/'figures'/FIGS[idx],dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,s in enumerate(SPLITS):
        for j,(key,label,g) in enumerate(zip(KEYS,['Global Top-1','Centered cosine','SONAR ROUGE-L'],[.85,.82,.5])):
            ax=axes[i,j]
            for q,v in enumerate(LABELS):
                ax.plot(range(1,9),[db[s,d,v][key] for d in range(1,9)],color=COLORS[q],ls=[':', '--','-.','--',':','-'][q],marker='xos^D.'[q],label=EN[q])
            ax.axhline(g,ls=':',lw=1,color='gray')
            ax.set(title=SET[s]+'   /   '+label,xticks=range(1,9),xlabel='Depth D',ylim=(-.03,1.04))
    finish(fig,0,'01    Recovery at each compression depth',6)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,s in enumerate(SPLITS):
        for d in range(1,6):
            axes[i,0].plot(range(5),[db[s,d,'flow' if k==20 else 'k'+str(k)]['sonar_rougeL'] for k in STEPS],
                           color=COLORS[d],marker='o',label='D'+str(d))
        axes[i,0].set(title=SET[s]+'   /   ROUGE-L',xlabel='Heun steps')
        axes[i,0].set_xticks(range(5),list(map(str,STEPS)))
        axes[i,0].legend(frameon=False,ncol=3,fontsize=8)
        for j,(vs,labels,n) in enumerate([(('flow','small'),('12L','6L'),5),(('flow','full'),('No guidance','Full-tree DPS'),8)],1):
            ax=axes[i,j]
            for q,v in enumerate(vs):
                ax.plot(range(1,n+1),[db[s,d,v]['sonar_rougeL'] for d in range(1,n+1)],color=COLORS[q+4],marker='o^'[q],ls=['-','--'][q],label=labels[q])
            ax.set(title=SET[s]+'   /   ROUGE-L',xlabel='Depth D',xticks=range(1,n+1))
            ax.legend(frameon=False)
    finish(fig,1,'02    Sampling steps, model depth and root guidance',0)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,s in enumerate(SPLITS):
        for j,v in enumerate(['base','full']):
            ax=axes[i,j]
            ax.axhline(0,color='gray',lw=1)
            for q,(m,label) in enumerate([('chrono','chronological'),('random','random')]):
                ax.plot(range(1,9),[db[s,d,v]['sonar_rougeL']-db[s,d,v+'_'+m]['sonar_rougeL'] for d in range(1,9)],
                        label='Semantic minus '+label,marker='os'[q],color=COLORS[2+q],ls=['-','--'][q])
            ax.set(title=SET[s]+'   /   '+['Base','Flow + DPS'][j],xlabel='Depth D',xticks=range(1,9),ylabel='ROUGE-L difference')
    finish(fig,2,'03    Does semantic matching help reconstruction?',2)

def samples():
    prior=(PRIOR/'reconstructed_samples.md').read_text()
    targets=list(map(int,re.findall(r'^## 叶子 (\d+)',prior,re.M)))
    assert len(targets)==12
    lines=['# 同一段落在不同压缩深度的盲解码','',
           '完整保留 20261224_112747 的 12 个段落及顺序。逐块先盲解码，再依照生成后的集合匹配展示。每个模型都使用自己的预测槽数。','']
    for i in targets:
        lines+=[f'## 叶子 {i}','']
        for d in (4,3,2,1):
            cells=[read(f'samples/test_D{d}_{v}.json') for v in ('linear','det','full')]
            cols=[c['decoded_slots'][c['ids'].index(i)] for c in cells]
            cols.insert(0,cells[0]['original_slots'][cells[0]['ids'].index(i)])
            lines+=[f'### D = {d}','']
            table(lines,['原文','Linear Haar-PCA','Det-Refiner','12L Flow + Full-Tree DPS'],
                  [[(c[j] or '（空文本）') if j<len(c) else '—' for c in cols] for j in range(max(map(len,cols)))])
    out='\n'.join(lines)
    assert all(t in out for t in ('Pepper','Precious','Panda','2010 in Paris','Door Dash'))
    (RUN/'reconstructed_samples.md').write_text(out)

def validate():
    for name,digest in read('assets.json').items():
        assert hashlib.sha256((PRIOR/name).read_bytes()).hexdigest()==digest
    s1=read('stage1.json')
    assert stage1_gate(s1)==read('stage1_gate.json')
    assert max(r['score'] for r in s1['history'])==s1['best']
    assert read('step0_haar.json')['thresholds'] and read('step0_haar.json')['exact'] and all(read('cpu_tests.json').values())
    for model in ('best_haar_tree','flow12','flow6','det12'):
        ck=restore(model+'.pt')
        assert all(torch.isfinite(v).all() for v in ck['ema'].values())
        if model=='best_haar_tree':
            assert ck['score']==s1['best']
        else:
            assert ck['step']==read(model+'.json')['step']==20000
    assert read('stage1_audit.json')['gate']==read('stage1_gate.json')
    runs=[read(k+'.json') for k in ('flow12','flow6','det12')]
    assert runs[0]['parameters']==runs[2]['parameters']
    assert all(t['batch']==256 and t['depths']==runs[0]['depths'] and sum(t['depths'])==20000 for t in runs)
    cal=read('calibration.json')
    scores=read('grid.json')
    assert len(scores)==32 and len(cal['grid'])==16
    assert {(v['tau'],v['eta']) for v in cal['grid']}=={(a,b) for a in (0,.25,.5,.75) for b in (0,.03,.08,.15)}
    for cell in cal['grid']:
        pair=[r for r in scores if (r['tau'],r['eta'])==(cell['tau'],cell['eta'])]
        assert {r['depth'] for r in pair}=={3,4} and len(pair)==2
        assert all(r['split']=='valid' and r['trees']==12 and r['texts']==12*2**r['depth'] for r in pair)
        assert abs(cell['score']-sum(r['pool_top1_acc']+r['sonar_rougeL'] for r in pair)/4)<1e-12
    best_cal=max(cal['grid'],key=lambda c:c['score'])
    assert best_cal==cal['best']
    rows=read('linear.json')+read('evaluation.json')
    db={(r['split'],r['depth'],r['variant']):r for r in rows}
    expected={(s,d,v) for s in SPLITS for d in DEPTHS for v in ['linear']+[a[0] for a in grid(d)]}
    assert len(db)==len(rows)==200 and set(db)==expected
    for (s,d,v),r in db.items():
        if v!='linear':
            _,kind,dps,steps,chunk,mode=next(a for a in grid(d) if a[0]==v)
            assert (r['steps'],r['chunk'],r['tree'])==(steps,chunk,mode)
            assert r['eta']==(best_cal['eta'] if dps else 0.)
            assert r['tau']==(best_cal['tau'] if kind in ('flow12','flow6') else 0.)
        f=read('samples/'+r['id']+'.json')
        old=read(PRIOR/'samples'/f"{s}_D{d}_{'fixed' if v=='fixed' else 'main'}.json")
        assert all(f[k]==old[k] for k in ('ids','original_slots','window_starts'))
        assert len(f['decoded_slots'])==200 and f['metrics']==r
        assert r['pool']==(read(PRIOR/'chunk_stats.json')[s][r['chunk']]['pool'])
        assert all(np.isfinite(r[k]) for k in KEYS[:3])
    old=read(PRIOR/'metrics.json')['measurements']
    for s in SPLITS:
        for d in DEPTHS:
            # Retrospective per-cell upper envelope. No use in calibration.
            choices=[r for r in old if r['split']==s and r['depth']==d and r['variant'] in ('det','main','small','dps')]
            best=max(choices,key=lambda r:r['pool_top1_acc']+r['sonar_rougeL'])
            item=dict(best,id=f'{s}_D{d}_prior',variant='prior',source_variant=best['variant'])
            db[s,d,'prior']=item
            rows.append(item)
    return db,rows

def report():
    db,rows=validate()
    limits={s:{v:max((d for d in DEPTHS if passed(db[s,d,v])),default=None) for v in LABELS} for s in SPLITS}
    cal=read('calibration.json')
    training={k:read(k+'.json') for k in ('stage1','flow12','flow6','det12')}
    s1=training['stage1']
    intro=read('step0_haar.json')
    write('metrics.json',dict(run_id=RUN.name,prior=PRIOR.name,limits=limits,measurements=rows,
          training=training,stage1_gate=read('stage1_gate.json'),step0=intro,basis=read('basis.json'),calibration=cal,scales=read('flow_residual_scales.json')))
    csv_dump('depth_curve.csv',rows)
    figures(db)
    samples()
    lines=['# Haar 潜树与条件流扩散的可恢复深度','',f"运行编号 `{RUN.name}`，对比基准 `{PRIOR.name}`。在两套数据上按 D8 → D1 测试。",'',
           '## 深度结论','',
           '沿用上轮联合门槛，全库 Top-1 ≥ 0.85，真实槽中心化余弦 ≥ 0.82，SONAR ROUGE-L ≥ 0.50。Dmax 是同时满足三项的最大实测深度。覆盖句数按每个根实际包含的有效句计。','']
    for s in SPLITS:
        lines+=[f"### {SET[s]}",'']
        table(lines,['方法','Dmax','叶块 / 根','平均句数 / 根','D3 Top-1','D3 中心余弦','D3 R-L'],
            [(LABELS[v],d or '未达标',2**d if d else '—',fmt(db[s,d,v]['sentences_mean']) if d else '—',
            *[fmt(db[s,3,v][k]) for k in KEYS[:3]]) for v,d in limits[s].items()])
        dmax=limits[s]['full']
        near=1 if dmax is None else dmax+1
        if near<=8:
            r=db[s,near,'full']
            missing=[f'{label} {r[k]:.4f} < {bound:.2f}' for k,label,bound in zip(KEYS[:3],('Top-1','中心余弦','ROUGE-L'),(.85,.82,.5)) if r[k]<bound]
            lines+=[f"完整方法在 D{near} 的每个根平均覆盖 {r['sentences_mean']:.2f} 句。该深度未达标的指标为"+'、'.join(missing)+'。','']
        for v in ('base','det','flow'):
            change=[db[s,d,'full']['sonar_rougeL']-db[s,d,v]['sonar_rougeL'] for d in range(1,6)]
            lines+=[f"完整方法相对{LABELS[v]}的 D1～D5 平均 ROUGE-L 差为 {np.mean(change):+.4f}，其中 {sum(x>0 for x in change)} 个深度有提升。",'']
    lines+=describe()
    fixed=np.mean([db['valid',d,'linear']['centered_slot_cos'] for d in [2,3,4]])
    lines+=['## Stage 1 训练和验证','',
        '压缩和展开各 6 层。每次更新均纳入 D1～D5 的 64、32、16、12、8 棵完整树，同层合批计算后按深度加权。仅 TopicHead 的输入截断梯度。SlotGate 对还原槽判空，整块预测为空时仅保留最大 logit 对应的槽。','',
        f"零步均值为 {intro['score']:.5f}，全周期最优 EMA 为 {s1['best']:.5f}，提高 {s1['gain']:.5f}。固定 Haar-PCA 的 MSC D2～D4 平均余弦为 {fixed:.5f}，最优 EMA 与它的差为 {s1['best']-fixed:+.5f}。两种基准分别报告。",'']
    gate=read('stage1_gate.json')
    g=gate['gains']
    lines+=[f"按实验期间更新的 §3.2 复核，复用第 {gate['selected_step']:,} 步的最佳 EMA。均值增益 {g['mean']:+.6f}、D3 增益 {g['D3']:+.6f}、D4 增益 {g['D4']:+.6f}，分别严格超过 0.03、0.02 和 0.07。旧版单项增益 > 0.04 的条件未达到。Stage 1 未重训。",'']
    table(lines,['步数','D1','D2','D3','D4','选模均值'],[(r['step'],*[fmt(r['cos'][str(d)]) for d in range(1,5)],fmt(r['score'])) for r in s1['history']])
    lines+=['## Stage 2 条件流和整树引导','',
        '冻结最优潜树。残差尺度仅由训练树得到，按每个活跃槽的 1024 维残差平方和取平均再开方。每次均匀抽取深度 1～6，以 256 个叶子训练。流模型只拟合直线速度，确定性对照的条件分支只输入深度。每种模型训练 20,000 步，评测使用最后一步 EMA。','']
    table(lines,['模型','参数量','D1～D6 步数','显存峰值 GiB'],[(k,v['parameters'],str(v['depths']),fmt(v['peak_gib'])) for k,v in training.items() if k!='stage1'])
    table(lines,['D','训练活跃槽残差尺度'],[(d,fmt(v)) for d,v in read('flow_residual_scales.json')['sigma'].items()])
    best=cal['best']
    lines+=[f"MSC valid D3、D4 各取前 12 棵固定树，按两深度等权，最大化 0.5 × Top-1 + 0.5 × ROUGE-L。锁定 τ = {best['tau']}，η = {best['eta']}。采样种子 42。",'']
    if not best['eta']:lines+=['标定选中了零引导步长，因此完整方法和无引导同参，不能据此判断非零引导的效果。','']
    table(lines,['τ','η','验证分数'],[(r['tau'],r['eta'],fmt(r['score'])) for r in cal['grid']])
    lines+=['唯一传给还原器的样本信息为根张量与深度。初稿、父节点及根条件均由此构造。每步 Heun 更新后，用当前干净估计沿天然二叉位置重新压到根，按整棵树的梯度 RMS 归一化并校正流状态。检索先查全库，再做树内匈牙利匹配。文本指标在同一批 200 个叶子上计算，数字、专名采用上轮正则近似。','',
            'Tier 0 是上轮语义树四个主模型按每格 Top-1 和 ROUGE-L 均值取优的回顾性对照，未用于调参。三指标列按 Top-1 / 中心余弦 / ROUGE-L 排列。','']
    lines+=['MSC Valid 参与选模和超参标定，LoCoMo-10 为独立测试集。DP 候选库分别为 4,228 和 4,294 个块。对照实验 C 沿用上轮 Fixed-4 独立候选库和窗口，切块方式改变后，各树覆盖句数和候选难度也会变化。数字召回按原文中数字字符串的集合统计，专名召回沿用大写词启发式规则。','',
            'D6～D8 的潜树层级超过 Stage 1 训练深度，额外层级的门控保持零初始化。D7～D8 也超出 Stage 2 的训练深度，结果应视为深度外推。','']
    for s in SPLITS:
        lines+=[f'## {SET[s]} 五级阶梯','']
        table(lines,['D','旧模型']+list(LABELS.values()),[(d,db[s,d,'prior']['source_variant'],*[triple(db[s,d,v]) for v in LABELS]) for d in DEPTHS])
        lines+=['### D1～D5 相对增益','']
        def diff(r,b,k):
            return '—' if r[k] is None or b[k] is None else f'{r[k]-b[k]:+.4f}'
        table(lines,['D','口径','Top-1','中心余弦','R-L','数字召回','专名召回'],[
            (d,label,*[fmt(r[k]) if v=='full' else diff(r,db[s,d,v],k) for k in KEYS])
            for d in range(1,6) for r in [db[s,d,'full']] for v,label in [('full','完整方法'),('prior','减上轮'),('linear','减线性')]])
        lines+=['### 实验 A · 拓扑','', 'D1 仅有一对子节点，时间定向使三种拓扑相同。D2 起才有不同的匹配选择。','']
        for v in ('base','full'):
            table(lines,[LABELS[v]+' 深度','语义','时间','随机'],[(d,*[triple(db[s,d,v+m]) for m in ('','_chrono','_random')]) for d in DEPTHS])
            deltas=[np.mean([db[s,d,v]['sonar_rougeL']-db[s,d,v+m]['sonar_rougeL'] for d in (2,3,4)]) for m in ('_chrono','_random')]
            lines+=[f"{LABELS[v]} 在 D2～D4 的平均 ROUGE-L，语义树减时间树为 {deltas[0]:+.4f}，语义树减随机树为 {deltas[1]:+.4f}。",'']
        lines+=['### 实验 B · 无引导 Heun 步数和网络层数','']
        table(lines,['D']+[f'12L K{k}' for k in STEPS]+['6L K20'],[(d,*[triple(db[s,d,'flow' if k==20 else 'k'+str(k)]) for k in STEPS],triple(db[s,d,'small'])) for d in range(1,6)])
        lines+=['各深度的最优步数按 ROUGE-L 回顾性列出，正式主表固定 K = 20。','']
        def step_summary(d):
            score=[db[s,d,'flow' if k==20 else 'k'+str(k)]['sonar_rougeL'] for k in STEPS]
            return d,STEPS[int(np.argmax(score))],f'{score[3]-score[0]:+.4f}',f"{score[3]-db[s,d,'small']['sonar_rougeL']:+.4f}",'是' if min(np.diff(score))>=0 else '否'
        table(lines,['D','最高 R-L 的 K','K20 减 K1','K20 下 12L 减 6L','单调不降'],[step_summary(d) for d in range(1,6)])
        lines+=['### 实验 C · 完整方法的切块对照','']
        table(lines,['D','同主题 DP','平均句数','Fixed-4','平均句数'],[(d,*[x for v in ('full','fixed') for x in (triple(db[s,d,v]),fmt(db[s,d,v]['sentences_mean']))]) for d in (2,3,4)])
    lines+=['## 图表','']+[f'![图 {i}](figures/{name})\n' for i,name in enumerate(FIGS,1)]
    (RUN/'report.md').write_text('\n'.join(lines))
    for name in FIGS:
        with Image.open(RUN/'figures'/name) as im:
            assert min(im.info['dpi'])>=299.9 and min(im.size)>=2000
            im.verify()
    assert len(read('metrics.json')['measurements'])==216
    assert (RUN/'reconstructed_samples.md').read_text().count('### D = ')==48
    write('verified.json',dict(run=RUN.name,rows=216,new=200,imported=16,limits=limits,figures=FIGS))
if __name__=='__main__': report()
