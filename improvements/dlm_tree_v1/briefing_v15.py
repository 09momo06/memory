"""Build the December 17 v1.5 briefing offline. Run with system Python and Pillow."""
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from statistics import mean
from html import escape
import base64, csv, json, hashlib, io, re, sys, datetime, math, zipfile

root = Path(__file__).resolve().parents[2] / 'runs/dlm_tree'
src = root/'20261217_164150'
old = root/'20261217_112202'
name = sys.argv[1] if len(sys.argv)>1 else datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
assert re.fullmatch(r'\d{8}_\d{6}',name) and name>src.name
out = root/name
out.mkdir(exist_ok=False)
def read(file):
    return json.loads(file.read_text())
def rows(file):
    with file.open(newline='') as f:
        return list(csv.DictReader(f))
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def verified(folder,files):
    s = read(folder/'status.json')
    stages = [v for k,v in s.items() if k.startswith('stage')]
    assert len(stages)==7 and all(v['status']=='PASS' for v in stages)
    sums = {k:v for st in stages for k,v in st['sha256'].items()}
    assert all(digest(folder/f)==sums[f] for f in files)
    return {f:sums[f] for f in files}

inputs = verified(src,['per_query.csv','stream.csv','curves.csv','version_comparison.csv','paired.csv',
 'tree_validation.json','canvas_comparison.csv','recalled_memories/5.jsonl','incremental_cost.csv',
 'readout_diagnostics.csv','chitchat_suppression_audit.json','filter_audit.json','generation_diagnostics.csv',
 'scientific_acceptance.json','subspace.json','protocol.json','training_gate.json','splitter_ablation.json'])
previous = verified(old,['per_query.csv','readout_diagnostics.csv','validation_2400.json'])
qs = rows(src/'per_query.csv')
groups = {g:{r['qid']:r for r in qs if r['group']==g} for g in ('4','5','Oracle')}
case = next(r for r in map(json.loads,(src/'recalled_memories/5.jsonl').read_text().splitlines()) if r['qid']=='c02_q143')
trace = next(t for t in case['leaf_steps'] if 'Coco' in t[-1])
assert len(trace)==8 and groups['4'][case['qid']]['prediction']=='Shadow' and groups['5'][case['qid']]['prediction']=='Coco'
assert len(qs)==33558 and len(rows(src/'stream.csv'))==3948
facts = [r for r in groups['5'].values() if r['f1']]
miss = [r for r in facts if float(r['recall'])==0]
hits = [r for r in facts if float(r['recall'])>0]
assert (len(facts),len(miss),len(hits))==(1529,1179,350)
def pct(v):
    return f'{float(v)*100:.2f}%'
def f1(group):
    return pct(mean(float(r['f1']) for r in group))
def uri(b):
    return 'data:image/png;base64,'+base64.b64encode(b).decode()
def png(im):
    data=io.BytesIO()
    im.save(data,format='PNG')
    return uri(data.getvalue())

W,H=1280,660
ink='#142F37'
dark='#102E36'
teal='#087A70'
mint='#87E1CB'
snow='#F6FBF9'
fog='#B2C8CA'
gold='#FFC27C'
gray='#53747B'
white='#FFFFFF'
@lru_cache(None)
def font(size,bold=False,mono=False):
    if mono:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',size)
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size,index=2)
def txt(d,x,y,t,size,c=white,b=False,a='lm',mono=False):
    f=font(size,b,mono)
    box=d.textbbox((x,y),t,font=f,anchor=a)
    assert box[0]>=0 and box[2]<=W,(t,box)
    d.text((x,y),t,font=f,fill=c,anchor=a)
def rect(d,x,y,w,h,fill,stroke=None,r=12):
    d.rounded_rectangle((x,y,x+w,y+h),r,fill,outline=stroke,width=2)
def draw_base(k,n,tag,title,detail):
    im=Image.new('RGB',(W,H),dark)
    d=ImageDraw.Draw(im)
    txt(d,46,42,tag,21,mint,True)
    txt(d,1232,42,f'{k+1:02}  /  {n:02}',22,fog,True,'rm')
    txt(d,46,101,title,38,white,True)
    for j in range(n):
        w=1188/n
        rect(d,46+j*w,151,w-8,5,mint if j<=k else '#34535B',r=2)
    rect(d,40,555,1200,76,'#1C4048')
    txt(d,65,592,detail,25,white)
    return im,d
stages=[
 ('把长对话切成短块','每一块沿用自己的会话日期。图中用八段简写的对话演示一棵满树。'),
 ('每块写入 24 个记忆槽','每个槽是一串数字。编码器降低寒暄的影响，保留可供以后还原的线索。'),
 ('让谈论相近事情的片段成为兄弟','编号代表原来的先后次序。先按语义配对，每一对中较早的放左边。'),
 ('把四个父节点继续合并','两路信息按重要方向交错写入。每次合并后，父节点仍只有 24 个槽。'),
 ('只留下根向量和树的结构信息','轮廓表示保留的分支关系。底层向量已释放，日后只能估计还原。'),
 ('带着问题，从根向下找线索','例题问 Maria 在 8 月 11 日提到的幼犬叫什么。展开时，中间层最多保留四路。'),
 ('先取两片叶子，必要时补读兄弟','绿色代表直接取回，橙色代表额外补读。日期和“两周前”这条线索支持 Coco。')]
labels=['① 幼犬','⑤ 新狗','③ 小狗','⑦ 收养','② 旅行','⑥ 海边','④ 晚餐','⑧ 披萨']
order=[0,4,2,6,1,5,3,7]
def pos(level,i):
    return 80+(i+.5)*140*2**level,485-91*level
def tree(k,t=1):
    im,d=draw_base(k,7,'01    /    记忆树  ·  原理示意',*stages[k])
    if k<2:
        txt(d,640,229,'同一段对话，不同时间的八条记录',27,fog,True,'mm')
        for i in range(8):
            x,y=pos(0,i)
            rect(d,x-63,289,126,93,'#1D444B','#37616A')
            txt(d,x,317,labels[order[i]],23,white,True,'mm')
            for j,w in enumerate([84,62,70]):
                d.line((x-42,343+j*9,x-42+w,343+j*9),fill=gray,width=3)
            if k==1:
                d.line((x,382,x,438),fill=gray,width=3)
                d.ellipse((x-5,382+t*55-5,x+5,382+t*55+5),fill=mint)
                rect(d,x-57,y-40,114,80,'#204E52')
                for j in range(24):
                    a,b=x-44+(j%6)*16,y-28+(j//6)*15
                    rect(d,a,b,10,10,mint if (j+i)%4 else '#4AAB9C',r=3)
        if k==0:
            txt(d,640,470,'早     ────────────────────────────     晚',24,mint,False,'mm')
        return im
    if k==2:
        txt(d,640,239,'八个对话块   →   四对兄弟',28,mint,True,'mm')
    if k==3:
        txt(d,640,211,'四个父节点   →   两个上层节点',24,mint,True,'mm')
    paths={0:[1,2],1:[0,1],2:[0],3:[0]}
    for lev in (1,2,3):
        if k<lev+1:continue
        for i in range(8//2**lev):
            x,y=pos(lev,i)
            for child in [2*i,2*i+1]:
                u,v=pos(lev-1,child)
                c=('#40636B' if k==4 else '#53747B')
                if k>=5 and i in paths[lev]:
                    if lev>1 or k==6:c=mint if child in paths[lev-1] else (gold if lev==1 else c)
                if k<4:c='#63BBAF'
                pts=[(x,y),(x,y+45),(u,y+45),(u,v)]
                d.line(pts,fill=c,width=4)
                if (k in (2,3,4) and lev==k-1) or (k==5 and lev>1 and c==mint) or (k==6 and lev==1 and c in (gold,mint)):
                    if k<5:pts=pts[::-1]
                    j=min(2,int(t*3));f=t*3-j
                    a,b=[pts[j][q]*(1-f)+pts[j+1][q]*f for q in (0,1)]
                    d.ellipse((a-7,b-7,a+7,b+7),fill=gold if k<5 else c)
    for lev in range(min(3,k-1)+1):
        for i in range(8//2**lev):
            x,y=pos(lev,i)
            text=labels[i] if not lev else (['宠物 A','宠物 B','出游','美食'][i] if lev==1 else (['宠物','生活'][i] if lev==2 else '记忆根'))
            if k==6 and lev==0 and i<4:text=['Coco','Shadow','收养记录','帮助幼犬'][i]
            w=126 if not lev else (166 if lev<3 else 200)
            active=(k in (2,3) and lev==k-1) or (k>=4 and lev==3) or (k>=5 and lev>0 and i in paths[lev]) or (k==6 and not lev and i in paths[0])
            added=(k==6 and lev==0 and i in (0,3))
            ghost=(k==4 and lev!=3) or (k==5 and not lev)
            color=gold if added else mint if active else '#1C424B'
            rect(d,x-w/2,y-28,w,56,dark if ghost else color,gray if ghost else None,11)
            txt(d,x,y-1,'·  ·  ·' if ghost else text,22,ink if added or active else (fog if ghost else white),True,'mm')
    if k>=4:
        txt(d,46,210,('只存根特征' if k==4 else '提问  →  向下展开'),21,fog,True)
        txt(d,1234,210,('24 × 4,096' if k==4 else '四路搜索  /  两片入选'),21,fog,True,'rm')
    return im

def reveal(k):
    s=trace[k]
    sub=['画面中的下划线代表尚未填入的词元。','先出现 “puppy”，名字仍然空缺。','“ago” 提示这句话包含时间信息。','逐步补全说话人和句子结构。','“Her name” 出现了，仍没有足够信息回答。','模型还原出 “weeks ago”，继续补全时间。','已看见 “2 weeks ago”，名字仍留空。','最后一步补出 Coco，日期与问题中的“两周前”相符。'][k]
    im,d=draw_base(k,8,'02    /    真实回忆  ·  LoCoMo  c02_q143','八步解码中，小狗的名字何时出现？',sub)
    txt(d,52,206,'2023 年 8 月 11 日  ·  Maria 提到两周前得到的小狗',24,fog,True)
    rect(d,44,249,1192,256,'#0E262F','#30525C')
    lines=[]
    for line in s.splitlines():
        while len(line)>74:
            split=line.rfind(' ',35,74)
            if split<0:split=74
            lines.append(line[:split]);line=line[split:].lstrip()
        lines.append(line)
    for j,line in enumerate(lines):
        x=70
        for part in re.split('(_+|Coco|2 weeks ago|puppy)',line):
            c=gray if '_' in part else gold if part=='Coco' else mint if part in ('2 weeks ago','puppy') else white
            if part:txt(d,x,376+46*(j-(len(lines)-1)/2),part,25,c,mono=True)
            x+=font(25,mono=True).getlength(part)
    return im
frames=[]
for k in range(7):
    if k:
        for j in range(1,10):frames.append((tree(k,j/10),75))
    frames.append((tree(k),3000 if k!=6 else 4500))
def gif(name,seq):
    imgs=[im.quantize(colors=128,method=Image.MEDIANCUT) for im,ms in seq]
    imgs[0].save(out/name,save_all=True,append_images=imgs[1:],duration=[ms for im,ms in seq],loop=0,disposal=1,optimize=True)
gif('memory-tree.gif',frames)
del frames
gif('coco-recall.gif',[(reveal(k),1450 if k<7 else 4100) for k in range(8)])

def paper(h,title,subtitle):
    im=Image.new('RGB',(W,h),'#F0F5F3')
    d=ImageDraw.Draw(im)
    txt(d,42,54,title,34,ink,True)
    txt(d,44,106,subtitle,23,gray)
    return im,d
def savechart(key,im):
    im.save(out/(key+'.png'),optimize=True)
    charts[key]=png(im)
charts={}
im,d=paper(392,'合并的关键是交错保留两边的信息','示意中每个槽只有四个位置。浅灰色表示没有直接进入父节点的部分。')
for j,(label,yy) in enumerate([('较早的记忆',205),('较晚的记忆',305)]):
    txt(d,46,yy,label,25,ink,True)
    for i in range(4):
        fill=('#BEEADE' if j==0 else '#FFD8AF') if i<2 else '#DFE7E5'
        x=212+i*77
        rect(d,x,yy-32,68,64,fill,r=9)
        txt(d,x+34,yy,('A','B')[j]+str(i+1),26,ink if i<2 else '#728282',True,'mm')
for i in range(4):
    x=817+i*98
    rect(d,x,220,87,76,'#BEEADE' if i%2==0 else '#FFD8AF',r=10)
    txt(d,x+43,258,('A','B')[i%2]+str(1+i//2),28,ink,True,'mm')
txt(d,1006,175,'合并后的父节点',24,ink,True,'mm')
txt(d,1006,335,'按奇偶位置分开，即可取回两路主成分',21,gray,False,'mm')
d.line((556,256,754,256),fill=teal,width=4)
d.polygon([(754,246),(770,256),(754,266)],fill=teal)
txt(d,664,213,'各取前两项',23,teal,True,'mm')
savechart('pack',im)
im,d=paper(432,'第一轮填空时，模型能看见多少位置？','以有效长度 44 为例。下图只画前 48 个位置，余下 48 个填充位也会被屏蔽。')
for j in range(3):
    txt(d,220+328*j+152,169,['第 1–16 位','第 17–32 位','第 33–48 位'][j],22,gray,True,'mm')
for i,title in enumerate(['旧版首轮','新版首轮']):
    y=229+i*79
    txt(d,45,y,title,24,ink,True)
    for j in range(48):
        x=220+20*j+(j//16)*8
        col=teal if j<16 else ('#F0F5F3' if i==0 else ('#87D4BE' if j<44 else '#CBD6D3'))
        rect(d,x,y-22,15,44,col,'#D1DCD9' if i==0 and j>=16 else None,3)
for j,(t,c) in enumerate([('正在填空',teal),('后续待填位置','#87D4BE'),('屏蔽位置','#CBD6D3'),('未送入模型','#F0F5F3')]):
    x=68+j*303
    rect(d,x,373,22,22,c,gray if j==3 else None,4)
    txt(d,x+35,383,t,22,gray)
savechart('canvas',im)
def compare(key,title,subtitle,data,maximum,lab1,lab2,format_value):
    im,d=paper(208+105*len(data),title,subtitle)
    for j,(c,t) in enumerate([('#94A9AF',lab1),(teal,lab2)]):
        x=272+j*340
        rect(d,x,148,22,22,c,r=5)
        txt(d,x+38,158,t,22,gray,True)
    for j,(label,a,b) in enumerate(data):
        y=232+j*105
        txt(d,44,y+14,label,25,ink,True)
        for n,val in enumerate((a,b)):
            w=795*val/maximum
            rect(d,272,y-15+n*36,795,25,'#E2EAE8',r=5)
            rect(d,272,y-15+n*36,w,25,(teal if n else '#94A9AF'),r=5)
            txt(d,288+w,y-4+n*36,format_value(val),23,teal if n else gray,True)
    savechart(key,im)
compare('length','原块越长，改版后找回的内容越多','MSC 验证集 200 块  /  ROUGE-L，取值 0 至 1',
        [(r['tokens']+' 词元',float(r['old_rouge_l']),float(r['new_rouge_l'])) for r in rows(src/'canvas_comparison.csv')[1:]],1,'v1.4  截短输入','v1.5  全长输入',lambda v:f'{v:.3f}')
versions={r['group']:r for r in rows(src/'version_comparison.csv')}
compare('qa','同一套问答题，静态与流式得分都提高了','LoCoMo 事实题 1,529 道  /  回答与参考答案的词级 F1，横轴上限为 10%',
        [(name,float(versions[k]['old_f1']),float(versions[k]['new_f1'])) for k,name in
        [('4','静态 · 两片叶子'),('5','静态 · 联合回忆'),('stream4','流式 · 两片叶子'),('stream5','流式 · 联合回忆')]],.10,'v1.4','v1.5',pct)
im,d=paper(455,'从一步到八步，联合回忆的 F1 逐步上升','同一组叶子，改变每个 16 词元子块的填空次数。横向按步数翻倍排列。')
curves={r['group']:r for r in rows(src/'curves.csv')}
for y in [0,5,10]:
    h=376-20*y
    txt(d,110,h,str(y)+'%',22,gray,False,'rm')
    d.line((137,h,1205,h),fill='#CCDAD6',width=2)
points=[]
for n,key in enumerate(('5_k1','5_k2','5_k4','5')):
    val=float(curves[key]['f1'])
    points.append((207+304*n,376-val*2000))
d.line(points,fill=teal,width=5)
for i,(x,y) in enumerate(points):
    d.ellipse((x-10,y-10,x+10,y+10),fill=white,outline=teal,width=5)
    txt(d,x,y-33,pct((376-y)/2000),26,teal,True,'mm')
    txt(d,x,410,str(2**i)+' 步',23,ink,True,'mm')
savechart('steps',im)
im,d=paper(415,'每 100 道事实题，约 77 道没取回标注证据','按是否命中至少一句标注证据分组。组内平均 F1 仅用于诊断。')
x=48+1184*len(miss)/len(facts)
rect(d,48,160,x-52,66,'#98492D',r=9)
rect(d,x+4,160,1228-x-4,66,teal,r=9)
txt(d,75,192,'无命中    1,179 题   /   77.1%',25,white,True)
txt(d,(x+1228)/2,192,'有命中   350 题',24,white,True,'mm')
for j,grp in enumerate((miss,hits)):
    x=48+620*j
    txt(d,x,281,['无命中组 · 平均 F1','有命中组 · 平均 F1'][j],24,gray,True)
    txt(d,x,349,f1(grp),52,['#98492D',teal][j],True)
savechart('gap',im)

content=r'''# 对话压缩以后，模型还能答对吗？
@面向首次接触项目的读者 · 对话记忆树 v1.5 · 2026 年 12 月 17 日

Maria 在 8 月 11 日说，自己两周前得到了一只小狗。两天后的对话又提到了另一只小狗的名字。现在有人问，**她在 8 月 11 日提到的小狗叫什么？**

如果每次提问都让模型重读几个月的聊天记录，读入的文字会越来越多。我们尝试让模型平时把对话压成一组数字，等提问时只展开相关的几段。要答对这道题，系统得先找对日期，再把名字准确还原。

## 01 / 方法　把一段对话写进树，再把证据找回来

### 写入时，保留哪些内容？

**先切块。** 同一天的几句对话组成一个短块，分块上限是 96 个词元。词元是模型处理文字的单位，可能是一个单词、一部分单词，也可能是标点。遇到说话日期变化就另起一块，避免日后把不同日期的事情混在一起。

**再压缩。** 为给结束符留一个位置，编码和还原目标最多使用块内前 95 个正文词元。编码器把每个短块写成 24 个“记忆槽”。每个槽是一个包含 4,096 个数的向量，多个槽一起表示这段话。一个槽不固定对应某个词或某个人。系统先清除单独出现的纯寒暄，再让一个可学习的门控给其他词分配权重。例如，“谢谢，我上周收养了小狗”会保留整句，模型可以对“谢谢”少分配一些权重。

**最后配对。** 每个块都是一片叶子。系统优先把语义相关的块配成兄弟，距离很远会稍微扣分。同一对里面，先发生的放在左边，后发生的放在右边。两片叶子合并成一个父节点，再把父节点两两合并。长会话会留下多个根，组成一片小树林。

!tree

> 图中的八个短块和分支位置用于解释算法。真实案例的原文、生成轨迹和问答记录来自同一道题。整棵示意树的拓扑没有从该题反推。

### 两份记忆怎样放进一个同样大的节点？

先想象每个槽里只有四个位置。左边的记忆按重要方向排成 A₁、A₂、A₃、A₄，右边排成 B₁、B₂、B₃、B₄。父节点把两边最主要的两项交错放入四个位置。读出时，隔一个位置取一个，就能分别拿回两边的主要部分。

!pack

真实模型从训练数据学习一组共同的坐标轴，把变化较大的方向排在前面。这一步叫主成分分析。上面的“重要”指这些方向能解释更多数值变化，**关键的人名和日期不一定恰好在前面**。每合并一层，直接保留的主方向就减半。到第三层，每片叶子还直接保留 512 个方向。在本次训练抽样中，这些方向承载约 83.92% 的平方能量。合并网络还会学习额外的修正量，分裂网络则做四轮修正，估计被舍弃的细节。这个过程有损，可能把相似经历混在一起。

一棵填满的三层树可以将 8 块、每块最多 96 个词元的内容写入 24 个根槽。按位置数量换算，768 ÷ 24 = **32 倍**。建树后只保留根特征以及树的结构、日期等元数据。一个槽包含大量浮点数，因此 32 倍描述的是满树的位置比，不能据此宣称磁盘占用减少了 32 倍。

### 提问时，为什么多读一段会改变答案？

问题和记忆要能放在一起比较。系统从两者的语义向量中减去同一个训练集平均值，削弱许多句子共有的背景特征。每个节点有九种语义表示，包括一个整体表示和八个分组表示。问题与其中最相关的一种匹配，就有机会沿这条分支继续找。

**检索**从根向下，逐层估计子节点，途中最多保留四个候选，最后选两片叶子。**联合回忆**还会补读它们各自的兄弟，去重后最多读四块。每块带自己的日期。问答模型只读这些恢复的文字。根和父节点的摘要仅供人查看。

| 实测案例 c02_q143 | 只读两片叶子 | 再补读兄弟 |
| 关键线索 | 8 月 13 日的片段提到 Shadow | 新增 8 月 11 日的片段，含“两周前”和 Coco |
| 标注证据覆盖 | 0 / 3 句 | 3 / 3 句 |
| 模型作答 | Shadow | Coco，与标准答案一致 |

### 文字怎样从数字中逐步显现？

**分裂树和恢复文字是两步不同的计算。** 前面的四轮修正作用在向量上。拿到叶子向量后，语言模型还要把它还原成文字。它先看到一排待填的空位，每次确定部分把握较大的词，再用已经填好的内容推断剩余部分。这里把每个子块的填空次数记作 K。

!reveal

> 这是同一次 K = 8 解码的八个真实中间状态。下划线是尚未填入的词元。图中按相同的块内步数拼接各子块，方便观察。第 1 帧与独立运行 K = 1 的结果含义不同。

### v1.5 为什么要让模型看见整段空位？

以一段目标长度为 44 个词元的对话为例。旧版先送入 16 个位置，下一块才扩展到 32 个位置。双向模型会利用左右两侧的上下文，首块看不见后面的空位时，可能在第一句话结束就给出结束符，导致后几句没有机会生成。

!canvas

新版先根据叶子预测有效长度，范围为 12 至 96，包含一个结束符。模型每次都看到完整的 96 个位置，超出预计长度的位置会屏蔽。每次仍只处理当前 16 个位置，最后一块按实际余量分配填空次数。正文在预计长度的前约 80% 禁止结束。上例中，前 35 个位置不能提前停止。

这种设计也有风险。长度估短可能漏掉结尾，估长则可能迫使模型补出原文里没有的话。所以实验同时看生成长度、内容重合度和最终问答。

## 02 / 实验　从短块还原到长对话问答

### 用哪些数据，训练了什么？

训练用 MSC 多轮对话，评测用另一套英文长对话数据 LoCoMo。两套数据分工不同。训练阶段只从 MSC 训练集学习参数、语义均值、压缩坐标轴和寒暄词统计。LoCoMo 用来检查模型在新对话上能否直接工作。

| 环节 | 实际操作 | 检查结果 |
| 离线学会压缩 | 复用上一版已训练 2,400 步的编码器，核对权重和冻结底座指纹 | 本轮没有重新训练编码器 |
| 离线学会建树 | 在 119,020 个冻结训练块上拟合坐标轴，用同会话八叶树训练 2,000 步 | 训练长度预测、合并、分裂、导航和摘要读出模块 |
| 独立验证 | 在 MSC 的 253 段验证对话中检查长度和检索，固定 200 块比较新旧还原 | 原块长度平均误差 1.22 个词元，分裂后为 1.34 |
| 静态问答 | 一次建好 10 段 LoCoMo 对话的树，冻结参数进行 17 组评测 | 每组 1,974 题，共 33,558 条评分 |
| 流式问答 | 逐块写入，沿受影响路径重新合并，完成两组评测 | 3,682 次写入，共 3,948 条评分 |

**训练时如何知道记住了什么？** 第一阶段把原文的一部分或全部遮住，让模型仅凭记忆和剩余文字补全，重要实词猜错时惩罚更大。第二阶段把八片叶子合并再拆开，比较恢复的向量与原向量，教模型从正确的节点找到对应内容。同时用真实长度监督长度预测器。摘要模块单独训练，以免写摘要的误差改变树的压缩方式。

**两个模型分工。** LLaDA-8B-Instruct 负责编码和填空，只在编码时启用训练过的附加参数。Qwen2.5-7B-Instruct 在另一个进程里根据恢复的文字回答问题，采用贪心解码。评测时所有模型参数都冻结。新增一条对话只改变记忆状态，无需重新训练。

### 先分清三个分数

| 指标 | 它回答的问题 | 它没有证明什么 |
| 还原 ROUGE-L | 生成内容与原文中，有多少词按相同顺序出现？ | 高分也可能写错一个关键名字 |
| 证据覆盖率 | 被选中块的原始句子编号，覆盖了多少人工标注证据？ | 选中原块不保证文字还原准确 |
| 问答 F1 | 模型答案与参考答案的词有多少重合，同时考虑漏答和多答？ | 8.64% 的 F1 不等于答对了 8.64% 的题 |

原始 1,986 题中有 12 题没有可映射的证据，排除后剩 1,974 题。覆盖率逐题求比例再平均。问答 F1 只汇总其中 1,529 道事实类问题，另 445 道对抗题单独评估是否拒答。下文的“百分点”指两个百分数直接相减。

### 实验一　后半段内容回来了吗？

两版使用相同的冻结叶子编码器和同一批 200 个 MSC 验证块，每个子块都做八步填空。旧版平均只生成 17.77 个词，新版为 39.03 个，原文平均 40.50 个。长块受益尤其明显。

!length

| 原块长度 | 样本数 | 原文词数 | 生成词数，旧 → 新 | ROUGE-L，旧 → 新 |
| 1–32 词元 | 21 | 16.86 | 14.43 → 17.24 | 0.636 → 0.880 |
| 33–64 词元 | 112 | 34.18 | 18.01 → 33.41 | 0.449 → 0.806 |
| 65–96 词元 | 67 | 58.48 | 18.42 → 55.24 | 0.255 → 0.587 |
| 全部 | 200 | 40.50 | 17.77 → 39.03 | 0.404 → 0.740 |

同一条验证对话里，Maria 先说自己尝了钓到的鱼，下一句 Jerry 问她湖里有什么鱼。旧版只生成了询问鱼种的句子。新版恢复了前三句的主要内容，不过“还是不喜欢吃鱼”被改成了“还是不太吃鱼”。这说明长度恢复后，细节仍可能偏移。

### 实验二　还原得更完整，问答有没有变好？

在同一批 LoCoMo 问题上，静态联合回忆的问答 F1 从 **3.32% 升到 8.64%**，提升 5.32 个百分点。以整段对话为单位重复抽样 10,000 次，估计增益的 95% 区间为 +4.45 至 +6.19 个百分点。与此同时，联合组的证据覆盖率从 17.00% 降至 14.90%。

!qa

| 方法 | 读到的材料 | 证据覆盖率 | 问答 F1 |
| 闭卷 | 不给对话记忆 | — | 1.22% |
| 机械相邻树 | 时间相邻配对，八步生成 | 11.89% | 5.98% |
| 关联树，一步 | 两片叶子，一步生成 | 11.97% | 4.20% |
| 关联树，八步 | 同样两片叶子，八步生成 | 11.97% | 6.74% |
| 关联树，联合回忆 | 再补读兄弟，八步生成 | 14.90% | 8.64% |
| 原文检索参照 | 按语义取两个未压缩的原文块 | 30.49% | 18.14% |

原文检索组在实验文件中称为 Oracle。它也需要检索，可能选错，并且按每 16 句组成原文块，阅读量与压缩组不同。它是一个实际参照，不能当作给出标准证据后的理论上限。新旧版本同时改了长度控制、搜索和树训练，端到端提升不能全部归功于单一改动。

### 实验三　拆开来比较，哪些改动有支持？

**更多填空步数有帮助。** 在完全相同的基础叶子上，八步相对一步的 F1 提升 2.53 个百分点，95% 区间为 +1.68 至 +3.41。联合组从一步增加到八步，分数逐级上升，后几步的收益逐渐变小。

!steps

**补读兄弟有帮助，但多读了文字。** 静态联合组比只读两片叶子高 1.91 个百分点，95% 区间为 +0.96 至 +2.80。当前设计尚无法区分“同父关系有用”和“多给了两片叶子”的贡献。

**关联配对的优势还不确定。** 相同步数下，关联树比机械相邻树高 0.76 个百分点，95% 区间为 −0.03 至 +1.76，包含零。四轮分裂也只是把叶子向量余弦从 0.9547 提高到 0.9586，问答 F1 反而从 6.89% 变为 6.74%。向量相近不保证事实准确。

### 实验四　可否边聊边写入？

| 写入方式 | 两片叶子 F1 | 联合回忆 F1 |
| 先读完整段会话再建树 | 6.74% | 8.64% |
| 每来一个块就更新一次 | 5.85% | 6.98% |

流式实验共写入 3,682 块，每次最多重新合并三层。平均耗时 **47.11 毫秒**，95% 的写入在约 67.52 毫秒内完成。计时包含新块编码和树更新，不包含后续文字生成与问答。流式联合组仍比两片叶子组高 1.14 个百分点，但与静态联合组还有差距。

### 两项辅助检查

**去寒暄。** 分别对 MSC 和 LoCoMo 的 200 个块各插入两句寒暄，比较插入前后的记忆向量。减去同一个训练集槽均值后，开启门控使余弦相似度分别从 0.552 升到 0.566、从 0.541 升到 0.552。效果较小，在原有未中心化指标上仍低于简单平均基线。清理阶段保留了 8,065 次标注证据中的 8,063 次，说明切块丢失的证据很少。

**宏观摘要。** 上一版直接读根，新版先分裂出估计叶子，对相同位置的槽求平均后再生成摘要。组 5 的根摘要从 33 种增至 323 种，最常见一句的占比从 39.38% 降到 2.44%。本轮根和父摘要均未出现跨会话完全相同的句子。摘要仍可能重复用词或写错事实，因此只用于观察，不交给问答模型。

## 03 / 不足与下一步　先查清证据在哪里丢失

### 最大的落差出现在真实问题检索

在 MSC 上拿一整段原文的语义向量去找它自己，前两项命中率达到 99.08%。实际用户提出的问题往往很短，还会换一种说法。在 LoCoMo 上，用问题去找带答案的证据，联合组的平均证据覆盖率只有 14.90%。两者的查询、数据集和评分方式都不同，不能直接相减。

!gap

按联合组的 1,529 道事实题重新分组，有 1,179 题没有取回任何标注证据，另外 350 题至少取回一句。两组平均 F1 分别为 **1.99% 和 31.04%**。“至少命中一句”的题目比例是 22.89%，而平均证据覆盖率是 14.90%。一道题若命中三句中的一句，前者记一次命中，后者只记三分之一。这个分组揭示了相关性，问题本身的难度也可能不同，不能把差值当作改善检索后必然得到的收益。

例如，问 Caroline 何时参加互助小组，参考答案是 2023 年 5 月 7 日。两种读法都没取回该题的标注证据，模型两次都说信息不足。再多做几步填空，也很难从无关材料中找回那个日期。

### 下一轮实验，按什么顺序做？

**第一，分开测“没找到”和“找到了却没写对”。** 对同一批题依次提供标注原文、对应叶子的还原文字、实际检索的还原文字，固定问答模型和阅读预算。第一处落差估计还原损失，第二处落差帮助定位检索问题。单独统计姓名、数字、日期的保真度。

**第二，把检索优化目标换成真实的问法。** 从训练对话构造“短问题—证据块”配对，把同一人物在不同日期的相似事件作为容易混淆的负例。先在独立验证集比较实体、时间约束和语义重排，冻结方案后再做留出测试。观察前两片叶子的证据覆盖、问答 F1 和额外耗时。

**第三，在同样的阅读量下验证兄弟关系。** 固定总词元预算，比较按分数直接取四片、取两片再补兄弟、取两片再补时间邻居。用相同问题做配对比较，报告增益区间，避免把多读文字带来的收益算在树结构上。

**第四，把压缩收益和代价同时量出来。** 分别关闭长度预测、全长画布和最短生成限制，检查长块漏句、错误补写和端到端延迟。再对不同合并深度记录根向量与元数据的真实字节数。当前联合组在一、二、三层的 F1 依次为 9.90%、9.29%、8.64%，选择深度时需要同时考虑存储与质量。

> 目前可以确认，完整画布配合长度控制后，长块还原和最终问答都有改善。只有 10 段测试会话，关联配对相对机械相邻树的优势仍不确定。下一阶段最值得先回答的问题是，固定阅读量以后，能否更稳定地找到包含答案的那句话？

### 数据与复核

本报告使用 2026 年 12 月 17 日的两轮存档。新版本为 20261217_164150，基线为 20261217_112202。正文中的百分数由原始分数换算，按显示精度四舍五入。示例题为 c02_q143 与 c00_q000，按解释需要选取，不能代表全部样本。

!sources'''
skin=r'''<!DOCTYPE html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>对话压缩以后，模型还能答对吗？｜对话记忆树 v1.5</title>
<style>
:root{--fg:#15333a;--accent:#06796c;--muted:#536d73;--paper:#fcfbf6;--line:#d9e3df;--sand:#f3eee1;--dark:#102e36}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:72px}body{margin:0;background:var(--paper);color:var(--fg);font:18px/1.92 "Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
nav{display:flex;height:64px;align-items:center;justify-content:space-between;background:var(--paper);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:9;padding:0 max(calc((100vw - 1120px)/2),5vw);font-size:15px}
nav b{letter-spacing:.08em}nav a{margin-left:25px;text-decoration:none;color:var(--muted)}nav a:hover,nav a.active{color:var(--accent);box-shadow:0 3px var(--accent)}nav i{height:3px;background:var(--accent);position:absolute;bottom:-1px;left:0}
header{display:grid;grid-template-columns:1.55fr 1fr;gap:2%;align-items:center;max-width:1160px;margin:0 auto;padding:72px 22px 58px}header svg{width:100%;overflow:visible}
header small{color:var(--accent);font-size:15px;letter-spacing:.07em;font-weight:700}h1,h2,h3{line-height:1.4;text-wrap:balance}h1{font-family:"Noto Serif CJK SC","Songti SC","STSong",serif;font-size:clamp(44px,5.15vw,70px);font-weight:800;margin:19px 0 25px;letter-spacing:-.04em;line-height:1.32}header p{max-width:610px;margin:0;font-size:19px}header em{color:var(--accent);font-style:normal}
main{max-width:990px;margin:auto;padding:0 24px 80px}main>p,main>h3,main>blockquote,main>details{max-width:820px;margin-left:auto;margin-right:auto}
.headnote{font-size:21px;line-height:1.85;border-left:4px solid var(--accent);padding:6px 24px;margin-bottom:45px}
h2{padding-top:36px;border-top:2px solid var(--fg);font-size:clamp(30px,3vw,40px);margin:80px 0 34px}h2 span{font-weight:700;letter-spacing:.09em;font-size:16px;color:var(--accent);display:block;margin-bottom:14px}
h3{font-size:26px;margin-top:50px;margin-bottom:19px}p{margin-top:15px;margin-bottom:15px}strong{color:#05695f}a{color:var(--accent)}figure{margin:32px auto 26px;break-inside:avoid}figure img{width:100%;height:auto;display:block;border-radius:16px}
figcaption,blockquote{font-size:15px;line-height:1.75;color:var(--muted)}blockquote{border-left:3px solid #c7a168;padding:9px 20px;background:var(--sand);margin-top:26px;margin-bottom:26px}
.scroll{overflow-x:auto;max-width:100%;margin:28px auto;border-top:2px solid var(--accent)}table{border-collapse:collapse;width:100%;font-size:16px;line-height:1.65;text-align:left}th,td{padding:14px 17px;border-bottom:1px solid var(--line)}th{background:#e9f2ee;white-space:nowrap;color:#195e57}td:first-child{font-weight:700;min-width:145px}tr:hover td{background:#eef6f3}.numbers td:not(:first-child){text-align:right}.numbers th:not(:first-child){text-align:right}
.player{background:var(--dark);border-radius:16px;overflow:hidden;box-shadow:0 14px 32px #12333712}.player img{border-radius:0;aspect-ratio:1280/660}.controls{display:flex;gap:10px;align-items:center;padding:7px 3.2% 24px;color:#e5f5ef}button{cursor:pointer;font:inherit;font-size:15px;white-space:nowrap;padding:7px 16px;border:1px solid #61858b;border-radius:9px;background:none;color:inherit}button.play{background:#87e1cb;color:#133e3e;border-color:transparent;font-weight:bold}.player:fullscreen{display:flex;flex-direction:column;justify-content:center;width:100vw;height:100vh;margin:0;background:var(--dark)}.player:fullscreen img{object-fit:contain;max-height:calc(100vh - 90px);border-radius:0}.player:fullscreen .controls{width:min(100%,1200px);margin:0 auto}.player:fullscreen::backdrop{background:var(--dark)}button:hover{border-color:#fff}input{width:0;accent-color:#85d6c3;flex:1;min-width:35px;cursor:pointer}
output{font-size:15px;white-space:nowrap}details{margin-top:16px}summary{cursor:pointer;color:var(--accent)}pre{font:15px/1.7 monospace;white-space:pre-wrap;overflow-wrap:anywhere}
footer{font-size:14px;color:var(--muted);padding:20px 0;border-top:1px solid var(--line);display:flex;justify-content:space-between;margin-top:48px}
@media(max-width:800px){body{font-size:17px}header{display:block;padding:34px 22px 20px}header svg{display:none}header small{font-size:12px}header p{font-size:17px}h1{font-size:clamp(31px,10vw,43px)}nav{height:54px;font-size:13px}nav a{margin-left:12px}main{padding:0 17px 40px}.headnote{font-size:18px;padding-left:15px}h2{margin-top:52px}h3{font-size:23px}td,th{font-size:14px;padding:10px;min-width:105px}.controls{padding-bottom:13px;gap:6px}button{font-size:13px;padding:6px 9px}output{font-size:12px}figure{margin:24px -5px}.scroll{margin-right:-8px}header small{letter-spacing:0}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{nav,.controls,details{display:none}header{padding:0;display:block}header svg{display:none}body{background:#fff;font-size:11pt}main{padding:0}h1{font-size:29pt}h2,h3{break-after:avoid;margin-top:22px}figure{max-width:93%}.scroll{overflow:visible}th,td{min-width:0!important;font-size:9pt;white-space:normal;padding:7px}tr{break-inside:avoid}*{print-color-adjust:exact}}
</style>
<nav><b>对话记忆树 <span style="color:#087a70">v1.5</span></b><div><a href="#method">方法</a><a href="#evidence">实验</a><a href="#next">不足与计划</a></div><i></i></nav>
<header id="top"><div><small>研究汇报　 /　2026.12.17　 /　长对话记忆</small>
<h1>对话压缩以后，<br>模型<em>还能答对吗？</em></h1><p>INTRO_HERE</p></div>
<svg viewBox="0 0 430 330" role="img" aria-label="一棵八叶记忆树，突出显示两片相关叶子">
<defs><pattern id="points" width="19" height="19" patternUnits="userSpaceOnUse"><circle cx="5" cy="5" r="1.15" fill="#d0dfd9"/></pattern></defs>
<rect width="430" height="330" fill="url(#points)"/>
<g stroke="#8cafaa" stroke-width="3" fill="none" stroke-linejoin="round">
<path d="M215 49V86H113V132M215 86H317V132 M113 132V168H62V208M113 168H164V208M317 132V168H266V208M317 168H368V208"/>
<path d="M62 208V245H36V280M62 245H88V280M164 208V245H138V280M164 245H190V280M266 208V245H240V280M266 245H292V280M368 208V245H342V280M368 245H394V280"/>
<path stroke="#087a70" stroke-width="5" d="M215 49V86H113V168H164V245H190V280"/><path stroke="#c05b31" stroke-width="5" d="M164 245H138V280"/></g>
<g fill="#fcfbf6" stroke="#7fa59d" stroke-width="3"><circle cx="317" cy="132" r="18"/><circle cx="62" cy="208" r="15"/><circle cx="266" cy="208" r="15"/><circle cx="368" cy="208" r="15"/>
<path stroke-width="16" stroke-linecap="round" d="M36 275v14M88 275v14M240 275v14M292 275v14M342 275v14M394 275v14"/></g>
<g fill="#087a70"><circle cx="113" cy="132" r="19"/><circle cx="164" cy="208" r="16"/><rect x="178" y="265" width="24" height="38" rx="10"/><rect x="126" y="265" width="24" height="38" rx="10" fill="#bd5a32"/></g>
<rect x="156" y="21" width="118" height="54" rx="16" fill="#132f37"/><path d="M177 41h76M177 54h76" stroke="#83d7be" stroke-width="6" stroke-dasharray="5 4"/></svg></header><main>'''
script=r'''</main>
<script>
const players = [];
document.querySelectorAll('.player').forEach((p,i)=>{
 const image=p.querySelector('img'), range=p.querySelector('input'), label=p.querySelector('output'), play=p.querySelector('.play'), frames=JSON.parse(p.querySelector('script').textContent);
 let at=0, timer=0, running=false, used=false;
 const n=frames.length;
 function show(index){at=(index+n)%n;range.value=at+1;label.textContent=(at+1)+' / '+n;image.src=frames[at];}
 function pause(){clearTimeout(timer);running=false;play.textContent=at===n-1?'重播':'播放';}
 function tick(){clearTimeout(timer); if(at===n-1){pause();return} timer=setTimeout(()=>{show(at+1);tick()},i?1550:3300);}
 function start(){players.forEach(x=>x.pause());if(at===n-1)show(0);running=true;play.textContent='暂停';tick()}
 function move(step){used=true;show(step);pause()}
 play.onclick=()=>{used=true;running?pause():start()};
 p.querySelector('.prev').onclick=()=>move(at-1);
 p.querySelector('.next').onclick=()=>move(at+1);
 range.oninput=()=>move(Number(range.value)-1);
 const full=p.querySelector('.full');
 if(!p.requestFullscreen)full.hidden=true;
 full.onclick=()=>document.fullscreenElement?document.exitFullscreen():p.requestFullscreen();
 document.addEventListener('fullscreenchange',()=>{full.textContent=document.fullscreenElement===p?'退出':'放大'});
 players.push({pause,show});
 if('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches){
 new IntersectionObserver(entries=>{for(let e of entries){if(e.intersectionRatio>=.55 && !used){used=true;start()}else if(!e.isIntersecting)pause()}},{threshold:[0,.55]}).observe(p)}
});
window.onbeforeprint=()=>players.forEach(p=>{p.pause();p.show(-1)});
const nav=[...document.querySelectorAll('nav a')];
function update(){document.querySelector('nav i').style.width=100*scrollY/Math.max(document.documentElement.scrollHeight-innerHeight,1)+'%';
 let ix=nav.filter(a=>document.querySelector(a.hash).getBoundingClientRect().top<=120).length-1;
 nav.forEach((a,i)=>a.classList.toggle('active',ix===i))}
window.addEventListener('scroll',update,{passive:true});update();
</script></html>'''

def rich(s):
    return re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',escape(s))
pics={'tree':'记忆树的写入、配对、压缩与查询','reveal':'同一条真实对话的八步填空过程',
      'canvas':'新旧首块画布对比','pack':'两路记忆如何交错合并','length':'分长度区间的还原效果',
      'qa':'两版问答 F1 对照','steps':'扩散步数与问答 F1','gap':'证据命中与问答表现'}
filenames={'tree':'memory-tree.gif','reveal':'coco-recall.gif'}
def player(key):
    series=[png(tree(i)) for i in range(7)] if key=='tree' else [png(reveal(i)) for i in range(8)]
    result=f'''<figure class="player"><img width="1280" height="660" alt="{pics[key]}" src="{series[0]}">
<div class="controls"><button class="play" type="button">播放</button><button class="prev" type="button">上一步</button>
<input type="range" min="1" max="{len(series)}" value="1" aria-label="{pics[key]}进度">
<output>1 / {len(series)}</output><button class="next" type="button">下一步</button><button class="full" type="button">放大</button></div>
<script type="application/json">{json.dumps(series)}</script></figure>'''
    if key=='reveal':
        result+='<details><summary>查看英文原句与还原文字</summary><b>原文</b><pre>'+escape(case['trajectories'][0]['early_late'][0])+'</pre><b>第八步输出</b><pre>'+escape(trace[-1])+'</pre></details>'
    return result
html=[]
md=[]
ids=iter(['method','evidence','next'])
for k,block in enumerate(content.strip().split('\n\n')):
    block=block.strip()
    if block.startswith('# '):
        md.append(block.replace('\n@','\n\n'))
        continue
    if k==1:
        html.append(skin.replace('INTRO_HERE',rich(block)))
    elif block.startswith('## '):
        a,b=block[3:].split('　',1)
        html.append(f'<h2 id="{next(ids)}"><span>{a}</span>{b}</h2>')
    elif block.startswith('### '):
        html.append('<h3>'+rich(block[4:])+'</h3>')
    elif block.startswith('|'):
        data=[[s.strip() for s in r.strip('|').split('|')] for r in block.splitlines()]
        assert len(set(map(len,data)))==1
        attr=' numbers' if data[0][0] in ('原块长度','写入方式') else ''
        html.append(f'<div class="scroll{attr}"><table>')
        for index,row in enumerate(data):
            tag='td' if index else 'th'
            html.append('<tr>'+''.join(f'<{tag}>{rich(v)}</{tag}>' for v in row)+'</tr>')
        html.append('</table></div>')
        ls=block.splitlines()
        ls.insert(1,'|'+'---|'*len(data[0]))
        block='\n'.join(ls)
    elif block.startswith('>'):
        html.append('<blockquote>'+rich(block[1:].strip())+'</blockquote>')
    elif block=='!sources':
        refs='核验文件包括 tree_validation.json（树与长度）、canvas_comparison.csv（新旧还原）、per_query.csv（逐题评分）、paired.csv 和 version_comparison.csv（配对区间）、readout_diagnostics.csv（摘要重复）、incremental_cost.csv（写入耗时）。原始实验报告位于项目 runs/dlm_tree/ 对应日期目录。'
        html.append('<details><summary>核验依据与统计口径</summary><p>'+refs+'</p><p>事实题按题目编号匹配，证据覆盖率大于零计入有命中组。英文词数按空白分隔。插入耗时在共享服务器上测得，机器负载会影响结果。</p></details><footer><span>对话记忆树　/　研究汇报　v1.5</span><a href="#top">回到开头 ↑</a></footer>')
        block=refs
    elif block.startswith('!'):
        name=block[1:]
        if name in filenames:
            html.append(player(name))
        else:
            html.append(f'<figure><img src="{charts[name]}" alt="{pics[name]}"></figure>')
        block=f'![{pics[name]}]({filenames.get(name,name+".png")})'
    else:
        html.append('<p'+(' class="headnote"' if k==2 else '')+'>'+rich(block)+'</p>')
    md.append(block)
(out/'report.html').write_text('\n'.join(html)+script)
(out/'report.md').write_text('\n\n'.join(md)+'\n')
with (out/'evidence_split.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['group','any_gold_sentence','n','mean_f1'])
    for key,group in groups.items():
        for yn in (False,True):
            subset=[r for r in group.values() if r['f1'] and (float(r['recall'])>0)==yn]
            w.writerow([key,yn,len(subset),mean(float(r['f1']) for r in subset)])
manifest=dict(kind='briefing',experiment=src.name,baseline=old.name,source_hashes=inputs,prior_hashes=previous,
              trace_qid=case['qid'],artifacts={f.name:digest(f) for f in out.iterdir() if f.is_file()})
(out/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(out/'briefing.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):
        if f.name!='briefing.zip':
            z.write(f,arcname=f.name)
print(out)

