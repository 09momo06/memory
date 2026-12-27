"""Independent §2 deliverables, also used by the final report."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import RUN,read,write

def table(lines,headers,rows):
    def row(v):
        assert len(v)==len(headers)
        return '| '+' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in v)+' |'
    lines.extend([row(headers),row(['---']*len(headers))])
    lines.extend(row(v) for v in rows)
    lines.append('')

def csv_dump(file,rows):
    with (RUN/file).open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        c.writeheader()
        c.writerows(rows)

def fmt(v):
    return '—' if v is None else f'{v:.4f}'

def passed(v):
    return v['pool_top1_acc']>=.85 and v['centered_slot_cos']>=.82 and v['sonar_rougeL']>=.50

def describe():
    basis=read('basis.json')
    rows=read('linear.json')
    check=read('basis_crosscheck.json')['valid']
    init=read('step0_haar.json')
    lines=['## 正交基、静态树与零参数标尺','',
           '沿用 20261224_112747 的切块、候选库和每棵树的原句。以全部 454,144 条训练句用双精度分块求二阶矩，并进行对称特征分解。训练树为 581 个 256 叶窗口，尾部不足一窗时向前补足。各层均用精确 Blossom 最大权完美匹配，父话题为左右单位话题之和再归一化，较早节点居左。','',
           f"正交性最大误差 {basis['orthogonality_max']:.3g}。KL 跳连逐层右逆最大误差 {max(basis['right_inverse_max']['kl']):.3g}。8 层级联与固定折叠逐叶 PCA 等价性测试通过。NumPy 独立重算的 8,192 个 KL 索引全部一致。",'']
    lines+=['只在统计训练集和差通道能量时将空槽置零。按每层能量最大的 1,024 个通道递推排序，再在固定抽样的 64 棵训练树上恢复实际空槽值，比较两套索引。Active-KL 在 D1～D3 略低于固定平分，D4～D8 更高。依据 §2.3，采用整套固定平分跳连。两套索引与逐层能量均保存在 kl.pt。','']
    table(lines,['深度','逐句保留维数','训练方差保留率','Active-KL 和 / 差','固定和 / 差','训练 Active-KL 余弦','训练固定余弦'],
          [(d,1024//2**d,f"{basis['variance'][str(1024//2**d)]:.2%}",f"{m} / {1024-m}","512 / 512",*[f"{basis['train_cos'][k][d-1]:.6f}" for k in ('active','fixed')]) for d,m in enumerate(basis['active_m_channels'],1)])
    lines+=['### MSC valid 零步校验','',
            '零门控神经树与所选正交展开逐元素相等。按更新后的 §3.1，对 D1～D4 分别检查有效槽余弦至少为同集固定标尺减 0.0001。验证期按天然树位置比较，正式评测在生成后做窗口内一一匹配。','']
    table(lines,['D','修正前 KL','Active-KL','固定有效槽','零步模型','零步减固定','通过'],
          [(d,fmt(read('pre_active_kl/step0_haar.json')['cos'][d]) if (RUN/'pre_active_kl/step0_haar.json').exists() else '—',
            fmt(r['active']['active']),fmt(init['linear'][d]),fmt(init['cos'][d]),f"{init['margin'][d]:+.6f}",'是' if init['margin'][d]>=-1e-4 else '否') for d,r in check.items()])
    lines+=['### Linear Haar-PCA 全深度基线','',
            '有效槽中心余弦、全库 Top-1 和 SONAR ROUGE-L 的联合门槛依次为 0.82、0.85 和 0.50。每格解码与上轮一致的 200 个块，零参数模型沿用上轮的盲判空槽规则。','']
    for s in ('test','valid'):
        rr=[r for r in rows if r['split']==s]
        d=max((r['depth'] for r in rr if passed(r)),default=None)
        lines+=[f"**{'LoCoMo-10' if s=='test' else 'MSC Valid'}** 的线性标尺 Dmax = {d}。",'']
        table(lines,['D','根数','均句 / 根','Top-1','Top-5','中心余弦','原始余弦','MSE','槽数准确率','ROUGE-L','BLEU-4','数字召回','专名召回'],[
            (r['depth'],r['trees'],round(r['sentences_mean'],2),*[fmt(r[k]) for k in ('pool_top1_acc','pool_top5_acc','centered_slot_cos','raw_sonar_cos','norm_mse','slot_count_acc','sonar_rougeL','sonar_bleu4','number_recall','entity_recall')]) for r in rr])
    return lines

if __name__=='__main__':
    rows=read('linear.json')
    assert len(rows)==16
    csv_dump('linear.csv',rows)
    lines=['# Step 1.2 线性标尺与初始化实测','',*describe()]
    (RUN/'linear_report.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,k,label,gate in zip(axes,['pool_top1_acc','centered_slot_cos','sonar_rougeL'],['Global Top-1','Centered cosine','SONAR ROUGE-L'],[.85,.82,.5]):
        for s,name,color,m in [('test','LoCoMo-10','#006f78','o'),('valid','MSC Valid','#c85925','^')]:
            rr=[r for r in rows if r['split']==s]
            ax.plot([r['depth'] for r in rr],[r[k] for r in rr],label=name,marker=m,color=color)
        ax.set(xticks=range(1,9),ylim=(0,1.05),title=label,xlabel='Depth D')
        ax.axhline(gate,color='gray',ls=':')
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(RUN/'figures/linear_yardstick.png',dpi=300)
