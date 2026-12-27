"""Final report built only from completed, aligned measurements."""
import re,hashlib
import numpy as np
import torch
from PIL import Image
from common import OLD,RUN,PRIOR,read,write
from linear_report import table,csv_dump,fmt,passed,plt
from evaluate import grid,SPLITS,DEPTHS,STEPS
from train_stage1 import restore,stage1_gate

FIGS=('fig1_depth_limit_with_pca_yardstick.png','fig2_flow_steps_and_dps.png','fig3_topology_gain_curve.png')
LABELS={'prior':'Step 1.1 最优','linear':'线性 Haar-PCA','base':'Haar-Tree Base','det':'12L 确定性精修','flow':'12L 流扩散','full':'12L 流扩散 + DPS'}
LABELS.update(old_flow='修复前流扩散',old_full='修复前流扩散 + DPS')
EN=['Step 1.1','Linear PCA','Base','Det 12L','Flow 12L','Flow + DPS','Old flow','Old flow + DPS']
SET={'test':'LoCoMo-10','valid':'MSC Valid'}
COLORS=['#91969d','#243a58','#16877c','#b67820','#6957a4','#c14330','#7c8898','#885349']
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
        fig.tight_layout(rect=(.01,.10 if ncol else .01,.99,.97),w_pad=2,h_pad=2)
        fig.savefig(RUN/'figures'/FIGS[idx],dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,s in enumerate(SPLITS):
        for j,(key,label,g) in enumerate(zip(KEYS,['Global Top-1','Centered cosine','SONAR ROUGE-L'],[.85,.82,.5])):
            ax=axes[i,j]
            for q,v in enumerate(LABELS):
                ax.plot(range(1,9),[db[s,d,v][key] for d in range(1,9)],color=COLORS[q],ls=[':', '--','-.','--',':','-',':','--'][q],marker='xos^D.+v'[q],ms=4,alpha=.75 if q>=6 else 1,label=EN[q])
            ax.axhline(g,ls=':',lw=1,color='gray')
            ax.set(title=SET[s]+'   /   '+label,xticks=range(1,9),xlabel='Depth D',ylim=(-.03,1.04))
    finish(fig,0,'01    Recovery at each compression depth',4)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for i,s in enumerate(SPLITS):
        for d in range(1,6):
            axes[i,0].plot(range(5),[db[s,d,'flow' if k==20 else 'k'+str(k)]['sonar_rougeL'] for k in STEPS],
                           color=COLORS[d],marker='o',label='D'+str(d))
        axes[i,0].set(title=SET[s]+'   /   ROUGE-L',xlabel='Heun steps')
        axes[i,0].set_xticks(range(5),list(map(str,STEPS)))
        lo,hi=axes[i,0].get_ylim()
        axes[i,0].set_ylim(lo,hi+.18*(hi-lo))
        axes[i,0].legend(frameon=False,ncol=5,fontsize=8,loc='upper center',columnspacing=.9)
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
            ax.set(title=SET[s]+'   /   '+['Base','Flow + DPS','Old flow','Old flow + DPS'][j],xlabel='Depth D',xticks=range(1,9),ylabel='ROUGE-L difference')
    finish(fig,2,'03    Does semantic matching help reconstruction?',2)

def samples():
    prior=(OLD/'reconstructed_samples.md').read_text()
    targets=list(map(int,re.findall(r'^## 叶子 (\d+)',prior,re.M)))
    assert len(targets)==12
    lines=['# 同一段落在不同压缩深度的盲解码','',
           '完整保留 20261224_230542 的 12 个段落及顺序。模型从唯一根张量盲展开，随后按窗口内匹配的叶子展示 SONAR 文本。每个模型都使用自己的预测槽数。','']
    for i in targets:
        lines+=[f'## 叶子 {i}','']
        for d in (4,3,2,1):
            cells=[read(f'samples/test_D{d}_{v}.json') for v in ('linear','det','full')]
            cells.insert(2,read(OLD/f'samples/test_D{d}_full.json'))
            cols=[c['decoded_slots'][c['ids'].index(i)] for c in cells]
            cols.insert(0,cells[0]['original_slots'][cells[0]['ids'].index(i)])
            lines+=[f'### D = {d}','']
            table(lines,['原文','Linear Haar-PCA','Det-Refiner','修复前 Flow + DPS','修复后 Flow + DPS'],
                  [[(c[j] or '（空文本）') if j<len(c) else '—' for c in cols] for j in range(max(map(len,cols)))])
    out='\n'.join(lines)
    assert all(t in out for t in ('Pepper','Precious','Panda','2010 in Paris','Door Dash'))
    (RUN/'reconstructed_samples.md').write_text(out)

def validate():
    from assets import link_references
    from train_stage2 import check_scales
    link_references()
    check_scales(read('flow_residual_scales.json')['sigma'])
    assert read('det_check.json')['passed']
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
    assert len(scores)==40 and len(cal['grid'])==20
    assert {(v['tau'],v['eta']) for v in cal['grid']}=={(a,b) for a in (0,.15,.35,.60) for b in (0,.05,.15,.30,.50)}
    for cell in cal['grid']:
        pair=[r for r in scores if (r['tau'],r['eta'])==(cell['tau'],cell['eta'])]
        assert {r['depth'] for r in pair}=={3,4} and len(pair)==2
        assert all(r['split']=='valid' and r['trees']==12 and r['texts']==12*2**r['depth'] for r in pair)
        assert abs(cell['score']-sum((r['pool_top1_acc']+r['centered_slot_cos'])/2+r['sonar_rougeL'] for r in pair)/4)<1e-12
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
    for (s,d,v),r in db.items():
        r['source_run']=OLD.name if v in ('base','linear','base_chrono','base_random','det') else RUN.name
    assert sum(r['source_run']==RUN.name for r in rows)==120
    old=read(PRIOR/'metrics.json')['measurements']
    for s in SPLITS:
        for d in DEPTHS:
            # Retrospective per-cell upper envelope. No use in calibration.
            choices=[r for r in old if r['split']==s and r['depth']==d and r['variant'] in ('det','main','small','dps')]
            best=max(choices,key=lambda r:r['pool_top1_acc']+r['sonar_rougeL'])
            item=dict(best,id=f'{s}_D{d}_prior',variant='prior',source_variant=best['variant'],source_run=PRIOR.name)
            db[s,d,'prior']=item
            rows.append(item)
            for v in ('flow','full'):
                previous=read(OLD/f'samples/{s}_D{d}_{v}.json')
                current=read(f'samples/{s}_D{d}_{v}.json')
                assert all(current[k]==previous[k] for k in ('ids','window_starts','original_slots'))
                item=dict(previous['metrics'],variant='old_'+v,id=f'{s}_D{d}_old_{v}',source_run=OLD.name)
                db[s,d,'old_'+v]=item
                rows.append(item)
    return db,rows

def report():
    db,rows=validate()
    limits={s:{v:max((d for d in DEPTHS if passed(db[s,d,v])),default=None) for v in LABELS} for s in SPLITS}
    cal=read('calibration.json')
    training={k:read(k+'.json') for k in ('stage1','flow12','flow6','det12')}
    s1=training['stage1']
    intro=read('step0_haar.json')
    write('metrics.json',dict(run_id=RUN.name,prior=OLD.name,step1_1=PRIOR.name,det_check=read('det_check.json'),old_scales=read(OLD/'flow_residual_scales.json'),limits=limits,measurements=rows,
          training=training,stage1_gate=read('stage1_gate.json'),step0=intro,basis=read('basis.json'),calibration=cal,scales=read('flow_residual_scales.json')))
    csv_dump('depth_curve.csv',rows)
    figures(db)
    samples()
    lines=['# Step 1.2b · 单维残差尺度与干净端点精修','',f"运行编号 `{RUN.name}`，对比基准 `{OLD.name}`。在两套数据上按 D8 → D1 测试。",'',
           '## 深度结论','',
           '沿用上轮联合门槛，全库 Top-1 ≥ 0.85，真实槽中心化余弦 ≥ 0.82，SONAR ROUGE-L ≥ 0.50。Dmax 是同时满足三项的最大实测深度。覆盖句数按每个根实际包含的有效句计。','']
    lines+=['本轮重新计算 120 组流模型指标。另列出 Step 1.2 中 80 组未受改动影响的对照、32 组旧流模型结果及 Step 1.1 的 16 组对照，共 248 行。40 组 MSC 标定结果单列于 grid.json。','']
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
        r=db[s,3,'full']
        lines+=[f"D3 每根合并 8 个块，平均覆盖 {r['sentences_mean']:.2f} 句。完整方法的中心余弦为 {r['centered_slot_cos']:.6f}，相对 0.82 门槛的余量为 {r['centered_slot_cos']-.82:+.6f}。此判定限于本次固定窗口和随机种子。",'']
        table(lines,['D3 参照','完整方法减参照 · Top-1','中心余弦差','ROUGE-L 差'],[(LABELS[v],*[f'{r[k]-db[s,3,v][k]:+.5f}' for k in KEYS[:3]]) for v in ('linear','det','old_full','flow')])
        for v in ('base','det','flow','old_full'):
            change=[db[s,d,'full']['sonar_rougeL']-db[s,d,v]['sonar_rougeL'] for d in range(1,6)]
            lines+=[f"完整方法相对 {LABELS[v]} 的 D1～D5 平均 ROUGE-L 差为 {np.mean(change):+.4f}，其中 {sum(x>0 for x in change)} 个深度有提升。",'']
    lines+=['## 复用与对齐','',
        '复用 20261224_230542 的 PCA 基、正交跳连、静态树、潜树、确定性精修器、线性标尺与不受改动影响的对照。逐格检查窗口、叶子编号和原句。只训练 flow12 和 flow6。','',
        f"通过严格加载 det12.pt，在相同的 100 棵 MSC valid D3 树上复现中心余弦 {read('det_check.json')['centered_slot_cos']:.9f}，原值 {read('det_check.json')['reference']:.9f}。",'']
    fixed=np.mean([db['valid',d,'linear']['centered_slot_cos'] for d in [2,3,4]])
    lines+=['## Stage 1 训练和验证','',
        '压缩和展开各 6 层。每次更新均纳入 D1～D5 的 64、32、16、12、8 棵完整树，同层合批计算后按深度加权。仅 TopicHead 的输入截断梯度。SlotGate 对还原槽判空，整块预测为空时仅保留最大 logit 对应的槽。','',
        f"零步均值为 {intro['score']:.5f}，全周期最优 EMA 为 {s1['best']:.5f}，提高 {s1['gain']:.5f}。固定 Haar-PCA 的 MSC D2～D4 平均余弦为 {fixed:.5f}，最优 EMA 与它的差为 {s1['best']-fixed:+.5f}。两种基准分别报告。",'']
    gate=read('stage1_gate.json')
    g=gate['gains']
    lines+=[f"按 Step 1.2 原训练记录复核，复用第 {gate['selected_step']:,} 步的最佳 EMA。均值增益 {g['mean']:+.6f}、D3 增益 {g['D3']:+.6f}、D4 增益 {g['D4']:+.6f}，分别严格超过 0.03、0.02 和 0.07。Stage 1 未重训。",'']
    table(lines,['步数','D1','D2','D3','D4','选模均值'],[(r['step'],*[fmt(r['cos'][str(d)]) for d in range(1,5)],fmt(r['score'])) for r in s1['history']])
    lines+=['## Stage 2 条件流和整树引导','',
        '在每个深度抽取 4,096 个训练叶块。只计入真实槽的所有元素，残差平方和除以有效槽数与 1,024 的乘积再开方。旧版按槽计数，单维噪声标准差放大了 32 倍。','',
        '流模型每步在 D1～D6 均匀抽取深度，使用 256 个叶子。20% 的样本取 s = 0，其余在 [0, 0.96) 均匀抽样。网络预测初稿加残差，直接用干净目标的 MSE 加 0.5 倍余弦损失训练，评测采用最后一步 EMA。12 层确定性对照与 12 层流模型参数量相同，权重独立。','']
    table(lines,['模型','参数量','本轮训练步','D1～D6 原训练步数','显存峰值 GiB'],[(k,v['parameters'],0 if k=='det12' else v['step'],str(v['depths']),fmt(v['peak_gib'])) for k,v in training.items() if k!='stage1'])
    sig=read('flow_residual_scales.json')
    oldsig=read(OLD/'flow_residual_scales.json')
    table(lines,['D','有效元素数','修复前尺度','单维尺度','倍率'],[(d,sig['counts'][d],f"{oldsig['sigma'][d]:.6f}",f"{v:.6f}",fmt(oldsig['sigma'][d]/v)) for d,v in sig['sigma'].items()])
    best=cal['best']
    lines+=[f"MSC valid D3、D4 各取前 12 棵固定树，按两深度等权，最大化 0.25 × Top-1 + 0.25 × 中心余弦 + 0.5 × ROUGE-L。锁定 τ = {best['tau']}，η = {best['eta']}。采样种子 42。",'']
    if best['tau']==0:
        lines+=['最优温度为零，正式推理从初稿直接起步。训练阶段仍按修复后的单维尺度加噪。总引导强度位于搜索网格上界，最优性仅限于所测组合。K = 20 时，每步的引导系数为 %.4f。'%(best['eta']/20),'']
    if not best['eta']:lines+=['标定选中了零引导步长，因此完整方法和无引导同参，不能据此判断非零引导的效果。','']
    table(lines,['τ','η','验证分数'],[(r['tau'],r['eta'],fmt(r['score'])) for r in cal['grid']])
    lines+=['唯一传给还原器的样本信息为根张量与深度。初稿、父节点及根条件均由此构造。K = 1 时直接预测干净端点。多步时按执行书由端点导出速度，采用二阶 Heun 预测与校正，末步直接取端点。每步以干净估计沿自然叶序重压到根，按整树梯度 RMS 归一化，以 η / K 校正流状态。检索先查全库，再做树内匈牙利匹配。文本指标在同一批 200 个叶子上计算，数字、专名采用上轮正则近似。','',
            'Tier 0 是 Step 1.1 的语义树四个主模型按每格 Top-1 和 ROUGE-L 均值取优的回顾性对照，未用于调参。旧流模型沿用其原标定值 τ = 0.25、η = 0.08。两轮同时改变了噪声尺度、预测目标、积分与引导方式以及标定目标，差值反映整套修复效果。三指标列按 Top-1 / 中心余弦 / ROUGE-L 排列。','']
    lines+=['MSC Valid 参与选模和超参标定，LoCoMo-10 为独立测试集。DP 候选库分别为 4,228 和 4,294 个块。对照实验 C 沿用上轮 Fixed-4 独立候选库和窗口，切块方式改变后，各树覆盖句数和候选难度也会变化。数字召回按原文中数字字符串的集合统计，专名召回沿用大写词启发式规则。','',
            'D6～D8 的潜树层级超过 Stage 1 训练深度，额外层级的门控保持零初始化。D7～D8 也超出 Stage 2 的训练深度，结果应视为深度外推。','']
    for s in SPLITS:
        lines+=[f'## {SET[s]} 五级阶梯','']
        table(lines,['D','旧模型']+list(LABELS.values()),[(d,db[s,d,'prior']['source_variant'],*[triple(db[s,d,v]) for v in LABELS]) for d in DEPTHS])
        lines+=['### 修复前后同窗对比','', '各列均为修复后减修复前的绝对差。最后一列列出修复后引导流相对确定性对照的文本差值。','']
        def delta(d,v,k):
            return f"{db[s,d,v][k]-db[s,d,'old_'+v][k]:+.4f}"
        table(lines,['D','流 ΔTop-1','流 ΔCos','流 ΔR-L','+DPS ΔTop-1','+DPS ΔCos','+DPS ΔR-L','+DPS 减 Det R-L'],[
            (d,*[delta(d,v,k) for v in ('flow','full') for k in KEYS[:3]],f"{db[s,d,'full']['sonar_rougeL']-db[s,d,'det']['sonar_rougeL']:+.4f}") for d in DEPTHS])
        lines+=['### D1～D5 相对增益','']
        def diff(r,b,k):
            return '—' if r[k] is None or b[k] is None else f'{r[k]-b[k]:+.4f}'
        table(lines,['D','口径','Top-1','中心余弦','R-L','数字召回','专名召回'],[
            (d,label,*[fmt(r[k]) if v=='full' else diff(r,db[s,d,v],k) for k in KEYS])
            for d in range(1,6) for r in [db[s,d,'full']] for v,label in [('full','完整方法'),('old_full','减修复前 DPS'),('det','减 Det'),('prior','减 Step 1.1'),('linear','减线性')]])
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
        best_k1=sum(step_summary(d)[1]==1 for d in range(1,6))
        lines+=[f'在 D1～D5 的五个深度中，无引导 12L 流模型有 {best_k1} 个深度以 K = 1 取得最高 ROUGE-L。步数对照只覆盖无引导模型，无法据此确定带 DPS 时的最优步数。','']
        lines+=['### 实验 C · 完整方法的切块对照','']
        table(lines,['D','同主题 DP','平均句数','Fixed-4','平均句数'],[(d,*[x for v in ('full','fixed') for x in (triple(db[s,d,v]),fmt(db[s,d,v]['sentences_mean']))]) for d in (2,3,4)])
    lines+=['## 解码局限','',
            '高检索分数不能保证盲解码保留年份、地点和专名。以同一条吊坠记忆为例，LoCoMo 原句写明 2010 年在巴黎收到礼物，D3 的修复后模型生成了 2007 年并遗漏巴黎。完整的 12 组段落见 [逐句盲解码样例](reconstructed_samples.md)。','']
    lines+=['## 图表','']+[f'![图 {i}](figures/{name})\n' for i,name in enumerate(FIGS,1)]
    (RUN/'report.md').write_text('\n'.join(lines))
    for name in FIGS:
        with Image.open(RUN/'figures'/name) as im:
            assert min(im.info['dpi'])>=299.9 and min(im.size)>=2000
            im.verify()
    assert len(read('metrics.json')['measurements'])==248
    assert (RUN/'reconstructed_samples.md').read_text().count('### D = ')==48
    import csv
    with (RUN/'depth_curve.csv').open() as f:
        assert len(list(csv.DictReader(f)))==len(rows)==248
    assert len(set(r['id'] for r in rows))==248
    assert all((RUN/'report.md').read_text().count('### 实验 '+c)==2 for c in 'ABC')
    write('verified.json',dict(run=RUN.name,rows=248,new=120,imported=128,calibration_rows=40,limits=limits,figures=FIGS))
if __name__=='__main__': report()
