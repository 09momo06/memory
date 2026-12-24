"""Read-only experiment checks; new reports only under results/ops_tree."""
import datetime, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch
from ops import OPS
from ops_model import RestorerP
R=Path('results/ops_tree')
LOG=R/'RUNLOG_TREE_OPS.md'
def record(text):
    with LOG.open('a') as f:f.write('\n'+text+'\n')
def save(name,d):
    (R/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def stamp():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def protected():
    old=json.loads((R/'protected_manifest.json').read_text()); changed=[]
    for name,meta in old.items():
        p=Path(name); h=hashlib.sha256()
        with p.open('rb') as f:
            for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
        if p.stat().st_size!=meta['size'] or h.hexdigest()!=meta['sha256']:changed.append(name)
    assert not changed,changed
    return len(old)
def source_ok():
    for n,h in json.loads((R/'source_manifest.json').read_text()).items():
        assert hashlib.sha256(Path(n).read_bytes()).hexdigest()==h,n
step=sys.argv[1]
source_ok()
if step=='1':
    assert 'all ops ok' in Path('logs/tree_test_ops.log').read_text()
    assert 'all tree ops ok' in Path('logs/tree_test_tree_ops.log').read_text()
    assert 'TREE OPS SMOKE TEST PASSED' in Path('logs/tree_smoke.log').read_text()
    d=json.load(open('results/ops/e1_dct_cold.json'))
    print('dct 单层还原 top1 =',d['top1'],flush=True)
    save('step1_validation.json',{'passed':True,'timestamp':stamp(),'dct_single_cold_top1':d['top1'],'experimental_source_unchanged':True})
    record('### [步骤1] 验收通过（'+stamp()+'）\n\nall ops ok；all tree ops ok；TREE OPS SMOKE TEST PASSED。假数据数值不用于实验结论。只读核对 dct 单层还原 top1 = '+str(d['top1'])+'。实验源码无改动。新增 logs/tree_run.sh、logs/tree_validate.py、logs/tree_hold.py 仅负责既定命令编排、验收、保护核对及空闲占卡；不改算子、网络、采样或训练。辅助脚本创建后重跑上述三项测试。')
elif step=='2':
    n=len(np.load('data/train_x_lv1.npy',mmap_mode='r')); out={}
    assert n==14641
    for op in OPS:
        out[op]={}
        for lv in (1,2):
            for kind,tail,dtype in [('x',(16,1024),np.float16),('P',(9,16,16),np.float32)]:
                p=Path(f'data/ops/train_{kind}_lv{lv}_{op}.npy');a=np.load(p,mmap_mode='r')
                assert a.shape==(n,*tail) and a.dtype==dtype,(p,a.shape,a.dtype)
                for i in range(0,n,512):assert np.isfinite(a[i:i+512]).all(),p
                out[op][f'{kind}_lv{lv}']={'n':n,'shape':list(a.shape),'dtype':str(a.dtype)}
    save('step2_validation.json',{'passed':True,'operators':out})
    record('### [步骤2] 验收通过（'+stamp()+'）\n\n命令：依次 python make_tree_ops.py --op OP。每个算子4个文件均存在、形状/类型正确且有限。主实验 n='+str(n)+'；各算子 n：'+', '.join(f'{op}={n}' for op in OPS)+'。实验代码改动：无。')
elif step=='3':
    out={}; lines=[]
    for op in OPS:
        p=Path(f'ckpt/ops_tree/{op}.pt');ck=torch.load(p,map_location='cpu',weights_only=True)
        a=ck['args'];assert (a['steps'],a['bs'],a['lr'],a['multilevel'])==(30000,256,0.0003,True)
        assert ck['op']==op and ck['levels']==3 and ck['K']==8
        model=RestorerP(levels=3);model.load_state_dict(ck['model'],strict=True)
        assert all(torch.isfinite(v).all() for v in model.parameters())
        log=json.load(open(f'ckpt/ops_tree/{op}_log.json'))
        assert len(log)==61 and log[-1]['step']==29999
        assert all(math.isfinite(r[k]) for r in log for k in ('val','train','val_base'))
        best=min(log,key=lambda r:r['val']);assert ck['step']==best['step'] and ck['val']==best['val']
        text=Path(f'logs/tree_{op}.log').read_text();assert 'samples per level [28384, 14641, 14641]' in text
        line=text.strip().splitlines()[-1];assert line.startswith('saved best ckpt')
        lines.append(line);out[op]={'best_step':best['step'],'val':best['val'],'no_restore':best['val_base'],'reduction_pct':100*(best['val_base']-best['val'])/best['val_base'],'final_line':line}
        del model,ck
    save('step3_validation.json',{'passed':True,'operators':out,'steps':30000,'bs':256,'lr':0.0003})
    record('### [步骤3] 验收通过（'+stamp()+'）\n\n7个算子统一 steps=30000、bs=256、lr=0.0003。日志层级样本数均为[28384,14641,14641]，61次验证记录，checkpoint严格加载、权重有限且对应日志最优值。X≥Y按指南原样保留。\n\n```text\n'+'\n'.join(lines)+'\n```\n\n实验代码改动：无。')
elif step=='4one':
    op,mode=sys.argv[2:];d=json.load(open(R/f'e3_{op}_{mode}.json'))
    assert d['n_groups']==208,f'STOP n_groups {op} {mode}: {d["n_groups"]}'
    assert all(math.isfinite(v) and v>0 for v in d['leaf_min_pairwise_diff'].values()),f'STOP leaf diff {op} {mode}'
    if mode=='cold':assert math.isfinite(d['consistency_err']) and d['consistency_err']<1e-3,f'STOP consistency_err {op}: {d["consistency_err"]}'
    if op=='merge_adj' and mode=='none':
        old=json.load(open('results/e3_none.json'));delta={s:{f'm{k}':(d[s][f'm{k}'][1]-old[s][f'm{k}'][1])*100 for k in range(1,5)} for s in ('single','balanced','chain')}
        save('merge_adj_main_comparison.json',{'main':old,'ops_tree':d,'difference_percentage_points':delta})
        assert max(abs(v) for v in delta['single'].values())<=0.10000001,f'STOP single difference: {delta["single"]}'
        record('步骤4 merge_adj不还原与主实验各叶子Top-1比较（新−主实验，百分点）：\n```json\n'+json.dumps(delta,ensure_ascii=False,indent=2)+'\n```\n单层差异验收通过；平衡树与不平衡树上层节点采用√组大小×组均值，允许与主实验数值不同。两者原始数值保存在merge_adj_main_comparison.json。')
    record('步骤4 '+op+' '+mode+'：'+json.dumps(d,ensure_ascii=False))
    print(op,mode,'PASSED',flush=True)
elif step=='4':
    for op in OPS:
        for mode in ('none','cold'):assert (R/f'e3_{op}_{mode}.json').exists()
    save('step4_validation.json',{'passed':True,'operators':OPS,'n_groups':208,'files':14})
    record('### [步骤4] 14组树评测验收通过（'+stamp()+'）\n\n组数均208，一致性误差均<1e-3，各结构不同叶子差异均>0，merge_adj单层与主实验差异≤0.1个百分点。未触发停止条件。')
elif step=='5one':
    op=sys.argv[2];d=json.load(open(R/f'dec_tree_{op}_cold_chain_m1.json'))
    assert d['n_sent']==208*16
    assert all(math.isfinite(d[k]) for k in ('BLEU4','name_recall','speaker_swap'))
    record('步骤5 不平衡树最旧叶子m1 '+op+'：'+json.dumps(d,ensure_ascii=False))
elif step=='6':
    rows=[]
    for op in OPS:
        n=json.load(open(R/f'e3_{op}_none.json'));c=json.load(open(R/f'e3_{op}_cold.json'));dec=json.load(open(R/f'dec_tree_{op}_cold_chain_m1.json'))
        rows.append({'op':op,'single':c['single_mean_top1'],'balanced':c['balanced_mean_top1'],'chain':c['chain_mean_top1'],'by_depth':c['top1_by_times_compressed'],'gains_pp':{s:round(100*(c[s+'_mean_top1']-n[s+'_mean_top1']),4) for s in ('single','balanced','chain')},'m1':c['chain']['m1'][1],'m2':c['chain']['m2'][1],'m2_minus_m1_pp':round(100*(c['chain']['m2'][1]-c['chain']['m1'][1]),4),'BLEU4':dec['BLEU4'],'name_recall':dec['name_recall'],'speaker_swap':dec['speaker_swap']})
    count=protected();source_ok();rank=sorted(rows,key=lambda r:r['chain'],reverse=True)
    for r in rows:r['drop_1_to_3_pp']=round((r['by_depth']['1']-r['by_depth']['3'])*100,4)
    slow=min(rows,key=lambda r:r['drop_1_to_3_pp'])
    save('final_validation.json',{'passed':True,'timestamp':stamp(),'ranked':rank,'smallest_1_to_3_drop':slow['op'],'protected_files_unchanged':count,'source_unchanged':True,'optional_decodes_executed':False})
    lines=['## 结果摘要','','1. 按不平衡树还原后的平均 Top-1 排序：','','| 算子 | 不平衡树 | 单层 | 平衡树 |','|---|---:|---:|---:|']
    lines += [f"| {r['op']} | {r['chain']:.4f} | {r['single']:.4f} | {r['balanced']:.4f} |" for r in rank]
    lines += ['','2. 被压缩1→2→3次时还原后的Top-1（三种结构合并统计）：','','| 算子 | 1次 | 2次 | 3次 | 1→3下降（百分点） |','|---|---:|---:|---:|---:|']
    lines += [f"| {r['op']} | {r['by_depth']['1']:.4f} | {r['by_depth']['2']:.4f} | {r['by_depth']['3']:.4f} | {r['drop_1_to_3_pp']:.2f} |" for r in rows]
    lines += ['',f"以1次到3次Top-1的绝对降幅衡量，下降最慢的是 {slow['op']}（{slow['drop_1_to_3_pp']:.2f} 个百分点）。",'','3. 还原增益（还原−不还原，百分点）：','','| 算子 | 单层 | 平衡树 | 不平衡树 | 趋势（单层→平衡→不平衡） |','|---|---:|---:|---:|---|']
    for r in rows:
        v=[r['gains_pp'][s] for s in ('single','balanced','chain')];trend='增大' if v[0]<=v[1]<=v[2] else '减小' if v[0]>=v[1]>=v[2] else '非单调'
        lines.append(f"| {r['op']} | {v[0]:+.2f} | {v[1]:+.2f} | {v[2]:+.2f} | {trend} |")
    lines += ['','4. 不平衡树m1和m2（均压3次）：','','| 算子 | m1 | m2 | m2−m1（百分点） |','|---|---:|---:|---:|---:|']
    lines += [f"| {r['op']} | {r['m1']:.4f} | {r['m2']:.4f} | {r['m2_minus_m1_pp']:+.2f} |" for r in rows]
    d=next(r for r in rows if r['op']=='dct');lines += ['',f"DCT：m1={d['m1']:.4f}，m2={d['m2']:.4f}，m2−m1={d['m2_minus_m1_pp']:+.2f} 个百分点。此处仅记录实测差异，不据此判定机制。",'','5. 不平衡树m1解码（每算子208组×16句=3328句）：','','| 算子 | BLEU-4 | 专名召回 | 换人率 |','|---|---:|---:|---:|']
    lines += [f"| {r['op']} | {r['BLEU4']:.2f} | {r['name_recall']:.2%} | {r['speaker_swap']:.2%} |" for r in rows]
    lines += ['',f'验收：{count}个已有保护文件SHA256未改变；实验源码未改动。可选不平衡树m4和平衡树m1文本解码未运行，优先完成7组必做m1解码。']
    summary='\n'.join(lines)+'\n';record(summary)
    with (R/'summary_tree_ops.md').open('a') as f:f.write('\n'+summary)
    (R/'TREE_OPS_COMPLETE').write_text(stamp()+'\n')
    print(json.dumps({'passed':True,'ranked':rank},ensure_ascii=False),flush=True)
else:raise ValueError(step)
