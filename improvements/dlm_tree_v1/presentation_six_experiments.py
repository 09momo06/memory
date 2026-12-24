"""Build the six-experiment briefing from verified, read-only v1.5 run outputs."""
import sys, csv, hashlib, json, zipfile, re, string, textwrap
from statistics import mean
from decimal import Decimal, ROUND_HALF_UP
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE as CT, XL_LEGEND_POSITION as LEG, XL_LABEL_POSITION as LP, XL_MARKER_STYLE as MK, XL_TICK_MARK as TM
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.shapes import MSO_SHAPE as M, MSO_CONNECTOR as C
from pptx.enum.text import PP_ALIGN as P, MSO_ANCHOR as A, MSO_AUTO_SIZE
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from functools import lru_cache
src=Path('runs/dlm_tree/20261217_164150')
out=Path(sys.argv[1])
if out.exists() and any(out.iterdir()):
    raise FileExistsError('Specify a new, empty output directory')
out.mkdir(parents=True,exist_ok=True)
def data(n):return json.loads((src/n).read_text())
def rows(n):
    with (src/n).open() as f:return list(csv.DictReader(f))
status=data('status.json')
hashes={name:val for k,stage in status.items() if k.startswith('stage') for name,val in stage['sha256'].items()}


files=['training_gate.json','tree_validation.json','validation_canvas.json','canvas_comparison.csv',
       'locomo.jsonl','filter_audit.csv','chitchat_suppression_audit.json','curves.csv','per_query.csv',
       'recalled_memories/4.jsonl','incremental_cost.csv','incremental_scores.csv','insertions.csv',
       'generation_diagnostics.csv','readout_diagnostics.csv','figures/tree_validation.png','figures/canvas_comparison.png']
for f in files:
    assert hashlib.sha256((src/f).read_bytes()).hexdigest()==hashes[f],f
def jsonrows(f):
    with (src/f).open() as fp: yield from map(json.loads,fp)
gate=data('training_gate.json')
tree=data('tree_validation.json')
audit=data('chitchat_suppression_audit.json')
fil=rows('filter_audit.csv')[0]
speed=rows('incremental_cost.csv')[0]
can=rows('canvas_comparison.csv')
vals=data('validation_canvas.json')
curve={r['group']:r for r in rows('curves.csv')+rows('incremental_scores.csv')}
def value(g,key='semantic'):return float(curve[g][key])
def fmt(n,p=2):return str(Decimal(str(n)).quantize(Decimal('1').scaleb(-p),rounding=ROUND_HALF_UP))
def pc(n):return f'{float(n):.2%}'
assert len(vals)==200 and abs(mean(t['rouge_l'] for t in vals)-tree['full_mask_rouge_l'])<1e-7
assert len(set(t['generated'] for t in vals))==200
assert all(t['generated'].isascii() and '<|' not in t['generated'] for t in vals)
assert all(float(g['repeated_end_rate'])==0 for g in rows('generation_diagnostics.csv'))
assert all(int(g['cross_conversation_texts'])==0 for g in rows('readout_diagnostics.csv'))
martha=next(t for t in vals if 'Queens of the Stone Age' in t['source'])
car_src=next(t['text'] for t in jsonrows('locomo.jsonl') if t['ids']==[107,108,109])
car=next(t for t in jsonrows('recalled_memories/4.jsonl') if t['qid']=='c00_q004')
car_gen=car['leaf_steps'][1][-1]
assert set((107,108,109)).issubset(car['selected_ids']) and 'unique paths' in car_gen
qrows=rows('per_query.csv')
counts={}
for g in ('4','5','Oracle','0'):
    q=[x for x in qrows if x['group']==g]
    assert len(q)==1974
    if g!='0':assert abs(mean(float(t['semantic']) for t in q)-value(g))<1e-7
    traps=[x for x in q if x['category']=='5']
    counts[g]=int(sum(float(x['abstention']) for x in traps))
    assert len(traps)==445 and abs(counts[g]/445-value(g,'cat5_abstention'))<1e-8
tr=next(r for r in qrows if r['qid']=='c00_q156' and r['group']=='4')
cost=rows('insertions.csv')
bins=[[float(r['ms']) for r in cost if int(r['merges'])==n] for n in range(4)]
assert sum(map(len,bins))==3682 and abs(mean(float(r['ms']) for r in cost)-float(speed['mean_ms']))<1e-5
prs=Presentation()
prs.slide_width=Pt(960);prs.slide_height=Pt(540)
prs.core_properties.title='长对话记忆系统的六项实验'
prs.core_properties.author='DLM Tree'
prs.core_properties.subject='记忆压缩、扩散还原、跨数据集验证和流式写入'
I='202833';T='233F60';G='526170';L='C1CBD5';W='FFFFFF';B='EEF2F6'
def col(c):return RGBColor.from_string(c)
def clear_effects(s):
    s.shadow.inherit=False
    for eff in s._element.xpath('./p:style/a:effectRef'):
        eff.set('idx','0')
def solid(s,c):
    clear_effects(s)
    s.fill.solid();s.fill.fore_color.rgb=col(c);s.line.fill.background()
    return s
def box(x,y,w,h,c,r=0,border=None):
    s=slide.shapes.add_shape(M.ROUNDED_RECTANGLE if r else M.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
    solid(s,c)
    if r:s.adjustments[0]=min(.5,r/min(w,h))
    if border:s.line.color.rgb=col(border);s.line.width=Pt(1)
    return s
def circ(x,y,r,c):
    return solid(slide.shapes.add_shape(M.OVAL,Pt(x-r),Pt(y-r),Pt(2*r),Pt(2*r)),c)
def line(x,y,xx,yy,c=L,w=1,arrow=False):
    s=slide.shapes.add_connector(C.STRAIGHT,Pt(x),Pt(y),Pt(xx),Pt(yy))
    clear_effects(s)
    s.line.color.rgb=col(c);s.line.width=Pt(w)
    if arrow:
        e=OxmlElement('a:tailEnd');e.set('type','triangle');s.line._get_or_add_ln().append(e)
    return s
@lru_cache(None)
def font(sz,b=False):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',sz*4,index=2)
def measure(t,sz,b):return font(round(sz),b).getlength(t)/4
def txt(x,y,w,h,t,sz=16,c=I,b=False,a='l',spacing=1.2,face='Noto Sans CJK SC',fit=True):
    t=str(t)
    if fit:
        while max(measure(q,sz,b) for q in t.split('\n'))>w-2 and sz>9:sz-=.5
    s=slide.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h))
    tf=s.text_frame;tf.clear();tf.word_wrap=False;tf.auto_size=MSO_AUTO_SIZE.NONE
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=A.MIDDLE
    for j,v in enumerate(t.split('\n')):
        p=tf.paragraphs[0] if not j else tf.add_paragraph()
        p.alignment={'c':P.CENTER,'l':P.LEFT,'r':P.RIGHT}[a]
        p.space_before=Pt(0);p.space_after=Pt(0);p.line_spacing=Pt(sz*spacing)
        run=p.add_run();run.text=v;ft=run.font;ft.name=face;ft.size=Pt(sz);ft.bold=b;ft.color.rgb=col(c)
        prop=run._r.get_or_add_rPr();prop.set('lang','zh-CN')
        e=OxmlElement('a:ea');e.set('typeface','Noto Sans CJK SC');prop.append(e)
    return s
def chart(file,x,y,w,h):
    f=src/'figures'/file
    with Image.open(f) as im:q=im.width/im.height
    pw=min(w,h*q);ph=pw/q
    slide.shapes.add_picture(str(f),Pt(x+(w-pw)/2),Pt(y+(h-ph)/2),width=Pt(pw),height=Pt(ph))



BLUE='245480'
MID='809BB4'
OLD='A9B9C8'
GRID='D9E1E8'
def new(n,experiment,title,sub,notes,files):
    global slide
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid();slide.background.fill.fore_color.rgb=col(W)
    slide.notes_slide.notes_text_frame.text=notes+'\n\n实验记录 20261217_164150\n'+'、'.join(files)
    txt(43,15,872,50,title,27,T,True)
    line(44,74,916,74,T,1)
    txt(44,88,872,45,sub,16,I,spacing=1.36)
    line(44,497,916,497,GRID,.65)
    txt(44,503,810,22,'长对话记忆系统     /     实验 '+experiment,11,G)
    txt(835,503,81,22,f'{n} / 8',11,G,False,'r')
def head(x,y,w,s):
    txt(x,y,w,29,s,17,T,True)
def cap(x,y,w,s,sz=13):
    txt(x,y,w,24,s,sz,G)
def body(x,y,w,h,s,sz=15):
    txt(x,y,w,h,s,sz,I,False,'l',1.46)
def val(x,y,w,n,what,size=31):
    txt(x,y,w,49,n,size,BLUE,True)
    txt(x,y+51,w,27,what,15,I,True)
def takeaway(s,sz=15):
    line(44,437,916,437,L,.7)
    txt(44,448,872,34,s,sz,T,True)
def eng(x,y,w,h,s,size=15,c=I):
    return txt(x,y,w,h,s,size,c,False,'l',1.31,face='DejaVu Sans')
def tab(x,y,ws,rs,h=42,size=14.5,last=False):
    line(x,y,x+sum(ws),y,T,.95)
    for i,row in enumerate(rs):
        a=x
        for j,(v,w) in enumerate(zip(row,ws)):
            bold=i==0 or (last and i==len(rs)-1)
            txt(a+5,y+i*h,w-10,h-1,v,size,T if bold else I,bold,'l' if not j else 'c')
            a+=w
        line(x,y+(i+1)*h,a,y+(i+1)*h,T if i in (0,len(rs)-1) else GRID,.7)
def plot(x,y,w,h,cats,series,maximum,unit,fmt='0.0%',axis='0%',colors=(OLD,BLUE),legend=True,linear=False,minimum=0):
    d=CategoryChartData()
    d.categories=cats
    for name,points in series:d.add_series(name,points,number_format=fmt)
    c=slide.shapes.add_chart(CT.LINE_MARKERS if linear else CT.COLUMN_CLUSTERED,Pt(x),Pt(y),Pt(w),Pt(h),d).chart
    c.has_title=False;c.has_legend=legend
    c.font.name='Noto Sans CJK SC';c.font.size=Pt(13);c.font.color.rgb=col(I)
    if legend:
        c.legend.position=LEG.BOTTOM;c.legend.include_in_layout=False
        c.legend.font.size=Pt(12)
    for ax in (c.category_axis,c.value_axis):
        ax.format.line.fill.background()
        ax.major_tick_mark=TM.NONE;ax.minor_tick_mark=TM.NONE
        ax.tick_labels.font.name='Noto Sans CJK SC';ax.tick_labels.font.size=Pt(12)
        ax.tick_labels.font.color.rgb=col(G)
    v=c.value_axis;v.minimum_scale=minimum;v.maximum_scale=maximum;v.major_unit=unit
    v.tick_labels.number_format=axis;v.has_major_gridlines=True
    v.major_gridlines.format.line.color.rgb=col(GRID);v.major_gridlines.format.line.width=Pt(.55)
    if not linear:c.plots[0].gap_width=70
    for j,q in enumerate(c.series):
        if linear:
            q.smooth=False;q.format.line.color.rgb=col(colors[j]);q.format.line.width=Pt(2.5)
            q.marker.style=MK.CIRCLE;q.marker.size=7
            q.marker.format.fill.solid();q.marker.format.fill.fore_color.rgb=col(colors[j])
            q.marker.format.line.color.rgb=col(colors[j])
        else:
            q.format.fill.solid();q.format.fill.fore_color.rgb=col(colors[j]);q.format.line.fill.background()
    p=c.plots[0];p.has_data_labels=True;ds=p.data_labels
    ds.number_format=fmt;ds.number_format_is_linked=False
    ds.position=LP.ABOVE if linear else LP.OUTSIDE_END
    ds.font.size=Pt(12);ds.font.bold=True;ds.font.color.rgb=col(T)
    ds.show_value=True
    return c

new(1,'1    全遮盖还原','原文全部遮住后，八步还原的 ROUGE-L 达到 74.01%',
    '从 MSC 验证集随机抽取 200 段对话。把原文全部换成 [MASK]，只提供每段的 24 × 4096 记忆向量。',
    '这里先单独测一段话压缩后能恢复多少内容。使用合并前的原始叶子生成文本，不能把这项数值当成三层拆树后的还原率。模型先预测有效长度，按 16 个 Token 分块，每块用八步填满。ROUGE-L 根据原文和生成文本的最长公共子序列计算，分数越高，按原顺序重合的词越多。它没有固定的可读性分界线。\n旧版和新版在同一批样本上比较。旧版按当前小块截断输入，新版加入长度预测、全长画布和提前结束限制。长段从 25.51% 提高到 58.70%，达到约 2.30 倍。中段未舍入值为 80.55489098%。',
    ['canvas_comparison.csv','validation_canvas.json','tree_validation.json'])
head(44,149,538,'不同长度的对话还原效果')
plot(37,184,564,243,['短段 · 21 段','中段 · 112 段','长段 · 67 段'],
     [('旧版',[float(r['old_rouge_l']) for r in can[1:]]),('新版',[float(r['new_rouge_l']) for r in can[1:]])],1,.25,fmt='0.00%')
line(618,153,618,416,L,.8)
val(649,152,266,pc(tree['full_mask_rouge_l']),'全部 200 段的平均 ROUGE-L',36)
body(649,245,267,62,'旧版为 40.36%。新版让模型每轮\n都能看到整段待填的位置。',14.5)
head(649,326,266,'长段改善最明显')
body(649,362,267,54,'从 25.51% 升到 58.70%，\n达到旧版的 2.30 倍。',15.5)
takeaway('按原文长度分组，短段为 1–32 Token，中段为 33–64 Token，长段为 65–96 Token。中段占样本的 56%。',14.2)

new(2,'1    长度与实词预测','平均长度误差为 1.22 个 Token，关键实词更容易预测',
    '用真实记忆和全零记忆分别预测同一批被遮住的词，比较预测损失。同时检查生成的长度与原文相差多少。',
    '长度预测值包含末尾的一个结束符。MSC 验证集上，原始叶子平均绝对误差为 1.22 个 Token，三层树拆回的叶子为 1.34 个 Token。200 段全遮盖还原平均生成 39.025 个英文词，原文平均 40.50 个词。两者相除约 96.4%，这是两个均值之比，不能理解为逐段预测准确率。\n下方另一个实验来自复用的第一阶段验证。在相同的随机掩码下，分别输入真实记忆和全零记忆。用 1 减去两种情况下的负对数似然之比，得到损失降幅。实词按信息权重不低于 0.75 筛选。90.95% 衡量预测损失的降低，不是实体保留率。\n200 段输出未出现 Unicode 替换字符或残留特殊标记，200 个完整字符串互不相同。七个诊断组的重复结束符率均为零，跨会话未查到完全相同的回忆文本。这些检查无法排除局部词语重复或事实改写。',
    ['figures/canvas_comparison.png','tree_validation.json','training_gate.json','validation_canvas.json','generation_diagnostics.csv','readout_diagnostics.csv'])
head(44,151,482,'原文长度与生成长度')
chart('canvas_comparison.png',43,195,484,173)
body(44,373,483,50,f"原文平均 40.50 词，还原后平均 {fmt(tree['avg_generated_words'])} 词。\n还原文本的平均词数为原文的 96.4%。",15)
line(547,152,547,421,L,.8)
head(570,150,343,'长度预测的平均绝对误差')
def stat(x,y,w,name,v):
    txt(x,y,w-120,34,name,15,I)
    txt(x+w-128,y-1,128,35,v,18,BLUE,True,'r')
stat(570,191,344,'合并前的叶子',f"{tree['length_mae']:.2f} Token")
stat(570,232,344,'三层树拆回的叶子',f"{tree['restored_length_mae']:.2f} Token")
line(570,283,915,283,GRID,.8)
head(570,296,343,'加入记忆后的预测损失降幅（NLL）')
stat(570,338,344,'全部被遮住的词',pc(gate['nll_drop']))
stat(570,380,344,'高权重实词',pc(gate['salient_nll_drop']))
takeaway('200 段输出未检出乱码替换字符或整段重复。LoCoMo 测试中，重复结束符出现率为 0%。',14.6)

new(3,'1    真实还原案例','原文与还原文本的逐句对照',
    '第一例直接从单段记忆还原。第二例从三层树根拆回叶子，再生成文字。以下均保留模型实际输出。',
    'Martha 片段来自 MSC 200 段全遮盖验证，原文和生成文本的 ROUGE-L 为 84.62%。原文结尾的感叹号与句点照录。生成文本保留了乐队名的主体，但省略了 the。\nCaroline 片段来自 LoCoMo 的 c00_q004，第 4 组。对应原文第 107–109 句。该会话有 296 段，构成 37 棵三层满树。页面展示前两句，完整三句如下。\n原文\n'+car_src+'\n还原\n'+car_gen,
    ['validation_canvas.json','locomo.jsonl','recalled_memories/4.jsonl'])
head(44,145,866,'Martha 提议去看乐队演出   ·   MSC 单段还原')
def pair(y,title,t,h,sz=15):
    txt(45,y,64,h,title,14.5,T if title=='还原' else G,True)
    eng(118,y,798,h,t,sz,T if title=='还原' else I)
pair(184,'原文',martha['source'],31,16)
pair(222,'还原',martha['generated'],31,16)
cap(118,258,789,'原文乐队名为 Queens of the Stone Age，模型漏掉了 the。该段 ROUGE-L 为 84.62%。',13.4)
line(44,295,916,295,L,.75)
head(44,306,875,'Caroline 谈为他人发声   ·   LoCoMo 三层树还原，节选前两句')
def excerpt(t):
    first,second=t.splitlines()[:2]
    return first.replace('a more inclusive','a more\ninclusive')+'\n'+second
pair(337,'原文',excerpt(car_src),61,14.2)
pair(402,'还原',excerpt(car_gen),61,14.2)
cap(118,464,792,'模型保留了“共同建设更包容的世界”的意思，把 make a change 换成了 make a difference。',13.2)

new(4,'2    三层树拆解与检索','八段话合成一个根，拆回向量的平均余弦相似度为 0.9586',
    '保留根向量、树的结构和日期，移除底层向量。验证时从根向下拆三层，分别测向量相似度和原段检索命中率。',
    '每段最多 96 个 Token，根保留 24 个向量位置。满树的 32 倍描述位置数的压缩，不代表节约 32 倍磁盘空间。训练阶段按同一棵树的配对顺序对齐节点。\n拆解测试使用 2,400 片叶子，即 300 棵满树。将每个恢复位置的 4096 维向量和原向量比较，再取平均。一步拆解为 0.954693，四步修正为 0.958559。余弦相似度衡量方向，不能解释为无损恢复比例。\n原段检索另用 253 段 MSC 验证对话。以原片段的语义向量查询同一会话的树，中间最多保留四个分支，最后取两片叶子。3,374 次查询有 3,343 次命中。这项任务与用短问题寻找标注证据有区别。',
    ['tree_validation.json','figures/tree_validation.png'])
head(44,152,482,'三层拆解和原段检索结果')
chart('tree_validation.png',42,196,487,214)
line(546,151,546,419,L,.7)
val(574,144,340,'95.86%','2,400 片叶子的平均余弦相似度',30)
body(574,226,346,52,'每次拆解从一步改成四步修正后，\n相似度从 0.9547 提高到 0.9586。',15)
val(574,286,340,pc(tree['route_top2']),'原段检索 Top-2 命中率',30)
body(574,368,342,55,'用原片段查询所属的对话，共 253 段对话。\n3,374 次检索中有 3,343 次排进前两名。',14.9)
takeaway('每棵满树把 8 段话合成一个 24 × 4096 的根。按位置数计算，8 × 96 ÷ 24 = 32 倍。')

joint=[value(g) for g in ('5_k1','5_k2','5_k4','5')]
single=[value('3'),value('4')]
assert all(x<y for x,y in zip(joint,joint[1:]))
assert round(100*single[1]/value('Oracle'),1)==82.8
new(5,'3    跨数据集语义对比','八步还原的语义相似度达到原文检索组的 82.8%',
    '只在 MSC 上训练，用 LoCoMo 的 1,974 道题测试。将回忆文本与标注证据分别转成向量，计算平均余弦相似度。',
    '静态三层树按满树位置数压缩 32 倍。回忆文本和证据句使用同一个冻结的 LLaDA 语义编码器，减去 MSC 训练集的均值再归一化。对每题的两组文本计算余弦，最后跨题取平均。\n左图在联合回忆组内对比，每题先选两段，再补读同一对里的另一段，去重后最多读四段。一步到八步为 0.253412、0.320015、0.353797、0.370173。右侧只读两片叶子，一步和八步为 0.265671、0.383744。两种设置的 8 步分数不能混用。\n原文组按语义检索两个未压缩块，也可能漏掉证据。因此 82.8% 是 0.383744 除以 0.463353，表示两组平均相似度之比，不能直接解释为事实保留比例。',
    ['curves.csv','per_query.csv'])
head(44,148,481,'补读兄弟节点后的语义相似度')
plot(37,194,465,214,['1 步','2 步','4 步','8 步'],[('联合回忆',joint)],.40,.05,'0.000','0.00',(BLUE,),False,True,.20)
line(525,150,525,418,L,.8)
head(552,149,359,'只读两段时的对比')
for j,(title,g) in enumerate([('一步还原','3'),('八步还原','4'),('检索未压缩原文','Oracle')]):
    stat(552,196+j*43,360,title,f'{value(g):.3f}')
line(552,332,913,332,GRID,.8)
txt(552,341,362,40,'0.38374 ÷ 0.46335 ≈ 82.8%',21,T,True)
cap(552,386,364,'以原文检索组的平均相似度为参照。',13)
takeaway(f'从一步增加到八步，只读两段时语义相似度提高 {single[1]/single[0]-1:.1%}，补读兄弟节点时提高 {joint[3]/joint[0]-1:.1%}。')

new(6,'4    反事实问题与拒答','面对 445 道陷阱题，模型正确拒答了 389 至 403 道',
    'LoCoMo 第 5 类问题故意引入对话没有支持的前提。三组都使用相同的 Qwen2.5-7B-Instruct 作答。',
    '这里检验的是答题模型能否对不受支持的问题拒答。只读两段组正确拒答 403 题，联合组 389 题，原文检索组 378 题。拒答按统一规则识别，允许预定义的同义表达。\n需要结合可回答问题理解这项分数。两段组与联合组在 1,529 道事实题上的拒答率也分别达到 78.55% 和 73.64%。完全不给记忆时，模型在陷阱题上仍拒答 91.69%。因此不能用拒答率证明生成记忆从不出错。右边为组 4 原题 c00_q156，中文为意译。',
    ['curves.csv','per_query.csv','generation_diagnostics.csv'])
head(44,151,472,'三种记忆输入的正确拒答率')
tab(44,205,[215,109,140],[('输入方式','正确拒答','拒答率')]+[(n,str(counts[g])+' 题',pc(value(g,'cat5_abstention'))) for n,g in [('只读两段','4'),('补读兄弟节点','5'),('检索未压缩原文','Oracle')]],46,15.5)
cap(44,398,468,'与原文检索组相比，两种压缩组分别多拒答 25 题和 11 题。',13.1)
line(528,154,528,419,L,.7)
head(553,152,360,'真实案例   ·   c00_q156')
body(553,199,360,62,'题目把收养孩子的人写成了 Melanie，\n原对话里准备收养的人是 Caroline。',15.5)
eng(553,277,360,56,'\n'.join(textwrap.wrap(tr['question'],width=40)),15)
eng(553,348,360,36,tr['prediction'],17,T)
cap(553,393,359,'模型回答“信息不足”，该题判为正确拒答。',13.2)
takeaway('只读两段时，模型也拒答了 78.55% 的事实题。评估时需同时关注该拒答的题和本可以回答的题。',15)

new(7,'5    寒暄抑制与证据保留','LoCoMo 实词平均权重是寒暄词的 4.25 倍',
    '从 MSC 和 LoCoMo 各抽 200 段对话，每段加入两句寒暄。分别检查词的权重，以及加入寒暄前后的向量变化。',
    '权重图统计原始片段中两类词的平均门控值。MSC 实词为 0.7540，寒暄词为 0.1818，比值 4.15。LoCoMo 实词为 0.7615，寒暄词为 0.1792，比值 4.25。比值按未舍入数据计算。\n注入两句寒暄后，比较原始和加噪片段的去均值向量。与关闭门控相比，开启门控时 MSC 余弦从 0.5517 到 0.5657，LoCoMo 从 0.5406 到 0.5525。这是成对比较。在未去均值的比较中，门控编码的稳定度低于简单均值池化。\n右边的证据保留率单独检查切块过滤过程。LoCoMo 共 13,536 句，保留 13,530 句。8,065 次标注证据引用中保留 8,063 次。不能把这个比例当成后续检索的召回率。',
    ['chitchat_suppression_audit.json','filter_audit.csv'])
head(44,151,460,'原始对话中两类词的平均权重')
plot(35,194,475,226,['MSC','LoCoMo'],[(name,[audit[g][key] for g in ('msc_valid','locomo')]) for name,key in [('实词','content_gate'),('寒暄词','social_gate')]],1,.25,'0.000','0.00',(BLUE,OLD),True)
line(534,151,534,417,L,.8)
val(560,143,351,pc(float(fil['retention'])),'切块后保留的标注证据比例',31)
body(560,230,354,55,'LoCoMo 的 8,065 次证据标注中，\n切块后仍保留 8,063 次。',15.5)
head(560,306,355,'加入寒暄后的向量稳定度')
body(560,349,360,70,'打开门控后，原段与加噪段的相似度在\nMSC 上提高 0.014，在 LoCoMo 上提高\n0.012。两组都先对向量去均值。',14.6)
takeaway('两套数据上，实词权重都超过寒暄词的四倍。切块时只删掉单独出现的纯寒暄，保留句中的事实。',14.6)

new(8,'6    流式写入','连续写入 3,682 段对话，平均每段耗时 47.11 毫秒',
    '模拟新对话逐段到达。模型参数全部固定，写入时只编码新片段、更新相关树节点，全程没有梯度更新。',
    '计时包括新段的编码与局部树更新，不含问答和扩散解码。按插入日志分组的合并次数分别为 0、1、2、3，样本数为 920、910、1,130、722。柱高是该组全部写入的平均耗时，不能解释为单次合并耗时。\n只读两段、八步还原时，离线平均语义相似度为 0.383744，流式为 0.374615。两组平均相似度之比为 97.6%。同时补读兄弟时，离线为 0.370173，流式为 0.357734。语义相似度接近不代表问答得分相等。流式两段组的问答 F1 为 5.85%，离线两段组为 6.74%。',
    ['incremental_cost.csv','insertions.csv','incremental_scores.csv','curves.csv'])
head(44,148,463,'不同合并次数下的平均写入耗时（毫秒）')
plot(38,194,448,214,[f'{i} 次' for i in range(4)],[('平均耗时',[mean(b) for b in bins])],60,15,'0.00','0',(BLUE,),False)
line(510,151,510,422,L,.7)
val(539,146,210,f"{float(speed['p95_ms']):.2f} ms",'95% 的写入在此时间内完成',24)
val(765,146,147,'最多 3 次','单段触发的合并次数',23)
head(539,251,370,'写入后回忆文本的语义相似度')
tab(539,296,[170,103,104],[('检索方式','离线建树','流式写入'),('只读两段',f"{value('4'):.3f}",f"{value('stream4'):.3f}"),('补读兄弟节点',f"{value('5'):.3f}",f"{value('stream5'):.3f}")],41,14)
takeaway(f"只读两段并用八步还原时，流式写入的语义相似度达到离线建树的 {value('stream4')/value('4'):.1%}。写入计时不含还原和问答。",14.8)

assert len(prs.slides)==8
outname=out/'长对话记忆系统_六项实验.pptx'
prs.save(outname)
with zipfile.ZipFile(outname) as z:
    assert z.testzip() is None
    for folder,regex,n in [('charts',r'chart\d+.xml',4),('notesSlides',r'notesSlide\d+.xml',8),('embeddings',r'.*xlsx',4)]:
        assert len([m for m in z.namelist() if re.fullmatch('ppt/'+folder+'/'+regex,m)])==n
    images={hashlib.sha256(z.read(p)).hexdigest() for p in z.namelist() if p.startswith('ppt/media/')}
    assert all(hashes['figures/'+n+'.png'] in images for n in ('tree_validation','canvas_comparison'))
for page in prs.slides:
    for sh in page.shapes:
        assert min(sh.left,sh.top)>=0 and sh.left+sh.width<=prs.slide_width and sh.top+sh.height<=prs.slide_height
print(outname)

