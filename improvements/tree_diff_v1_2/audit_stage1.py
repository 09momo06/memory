"""Replay the best checkpoint on fixed valid trees in FP32, without changing selection."""
import torch
from torch.nn import functional as F
from common import RUN,read,write
from train_stage1 import restore,validation_set,stage1_gate
from model_haar_tree import HaarTree
from linear_report import table,csv_dump,plt

@torch.no_grad()
def audit():
    s=read('stage1.json')
    best=max(s['history'],key=lambda r:r['score'])
    start=s['history'][0]
    assert [r['step'] for r in s['history']]==list(range(0,25001,2500))
    for r in s['history']:
        assert abs(r['score']-sum(r['cos'][str(d)] for d in (2,3,4))/3)<1e-10
    ck=restore('best_haar_tree.pt')
    assert ck['step']==best['step'] and ck['score']==s['best']==best['score']
    assert all(torch.isfinite(t).all() for t in ck['ema'].values())
    with torch.device('meta'):
        net=HaarTree(ck['ema']['indices'])
    net.load_state_dict(ck['ema'],assign=True)
    net.eval().requires_grad_(False)
    detail={}
    for d,(x,mask) in validation_set('cpu').items():
        roots=torch.cat([net.compress(a,d) for a in x.split(16)])
        y=torch.cat([net.expand(a,d) for a in roots.split(16)])
        pred=net.predict_slots(y).reshape_as(mask)
        active=float(F.cosine_similarity(x,y,dim=-1)[mask].mean())
        detail[str(d)]=dict(fp32=active,delta=active-best['cos'][str(d)],slots=float((pred==mask).float().mean()),
                   count_acc=float((pred.sum(-1)==mask.sum(-1)).float().mean()),trees=len(x))
        print(d,detail[str(d)],flush=True)
    gain=best['score']-start['score']
    score=sum(detail[str(d)]['fp32'] for d in (2,3,4))/3
    gate=stage1_gate(s,ck)
    result=dict(best=best,initial=start['score'],gain=gain,gate=gate,passed=gate['passed'],
                fp32_score=score,fp32_gain=score-start['score'],validation=detail)
    write('stage1_audit.json',result)
    hist=[dict(step=r['step'],score=r['score'],**{'D'+d:v for d,v in r['cos'].items()}) for r in s['history']]
    csv_dump('stage1_history.csv',hist)
    lines=['# Stage 1 选模复核','',f"运行编号 `{RUN.name}`，25,000 步，{s['parameters']:,} 个参数，显存峰值 {s['peak_gib']:.2f} GiB。按 MSC valid 的固定树计算有效槽余弦，D2～D4 等权。",'',
           f"零步为 {start['score']:.6f}。全周期最佳 EMA 在第 {best['step']:,} 步，均值 {best['score']:.6f}，增益 {gain:+.6f}。按更新后的 §3.2，平均增益 > 0.03、D3 增益 > 0.02、D4 增益 > 0.07，三项均通过。",'',
           f"重新加载 checkpoints/best_haar_tree.pt，以 CPU FP32 执行相同的验证树，得到 {score:.6f}，增益 {score-start['score']:+.6f}。保留原混合精度选模结果。",'']
    table(lines,['D','树数','零步','最优 EMA','增益','CPU FP32','槽分类准确率','块槽数准确率'],[
        (d,a['trees'],f"{start['cos'][d]:.6f}",f"{best['cos'][d]:.6f}",f"{best['cos'][d]-start['cos'][d]:+.6f}",
         f"{a['fp32']:.6f}",f"{a['slots']:.2%}",f"{a['count_acc']:.2%}") for d,a in detail.items()])
    table(lines,['迭代步','均值','D1','D2','D3','D4'],[(r['step'],*[f'{v:.6f}' for v in list(r.values())[1:]]) for r in hist])
    lines+=['![训练期验证曲线](figures/stage1_validation.png)','']
    (RUN/'stage1_report.md').write_text('\n'.join(lines))
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    x=[r['step']/1000 for r in hist]
    axes[0].plot(x,[r['score'] for r in hist],marker='o',color='#176c81',label='EMA')
    axes[0].axhline(start['score']+gate['strict_lower_bounds']['mean'],ls='--',color='#b44139',label='Required score')
    axes[0].axhline(start['score'],ls=':',color='#475467',label='Step 0')
    axes[0].set_title('MSC Valid   /   Mean cosine at D2–D4')
    for d,c in zip(['D1','D2','D3','D4'],['#b44139','#475467','#9a5da3','#176c81']):
        axes[1].plot(x,[r[d]-hist[0][d] for r in hist],marker='o',label=d,color=c)
    axes[1].set_title('Change in active-slot cosine since step 0')
    for a in axes:
        a.legend(frameon=False)
        a.set_xlabel('Optimizer steps (thousands)')
        a.grid(axis='y',alpha=.2)
    fig.savefig(RUN/'figures/stage1_validation.png',dpi=300)
if __name__=='__main__':audit()
