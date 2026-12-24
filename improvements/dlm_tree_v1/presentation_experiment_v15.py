"""Produce slides 10–12 and the real eight-step diffusion trace using the v1.5 results."""
import sys, csv, hashlib, json, zipfile, re, string, textwrap
from collections import Counter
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

files=['training_gate.json','tree_validation.json','canvas_comparison.csv','incremental_cost.csv',
       'locomo.jsonl','filter_audit.csv','chitchat_suppression_audit.json','curves.csv',
       'recalled_memories/5.jsonl','recalled_memories/stream4.jsonl','stream.csv',
       'figures/tree_validation.png','figures/canvas_comparison.png']
for f in files:
    assert hashlib.sha256((src/f).read_bytes()).hexdigest()==hashes[f],f
def jsonrows(f):
    with (src/f).open() as fp: yield from map(json.loads,fp)
def recall(g,q):
    return next(r for r in jsonrows('recalled_memories/'+g+'.jsonl') if r['qid']==q)
gates=data('training_gate.json')
tree=data('tree_validation.json')
audit=data('chitchat_suppression_audit.json')['locomo']
fil=rows('filter_audit.csv')[0]
speed=rows('incremental_cost.csv')[0]
can=rows('canvas_comparison.csv')
curve={r['group']:r for r in rows('curves.csv')}
def metric(g,key='f1'):return float(curve[g][key])
def relative(g,h,key='f1'):return metric(g,key)/metric(h,key)
def norm(g):return metric(g)/metric(g,'recall')
ev=[r for r in jsonrows('locomo.jsonl') if r['conv']==8]
assert len(ev)==320
example=recall('5','c08_q094')
trace=example['leaf_steps'][0]
orig=next(r['text'] for r in ev if r['ids']==[10868,10869,10870])
assert trace[-1]==orig and len(trace)==8 and set([10868,10869,10870])<=set(example['selected_ids'])
stream=recall('stream4','c08_q019')
qa=next(r for r in rows('stream.csv') if r['group']=='stream4' and r['qid']==stream['qid'])
linecopy=next(e['text'].splitlines()[e['ids'].index(11082)] for e in ev if 11082 in e['ids'])
assert linecopy in stream['memory'].splitlines()
def tokens(v):return re.sub(r'\b(a|an|the)\b',' ',v.casefold().translate(str.maketrans('','',string.punctuation))).split()
ref=tokens(qa['answer']); pred=tokens(qa['prediction'])
overlap=sum((Counter(ref)&Counter(pred)).values())
assert (len(pred),len(ref),overlap)==(16,28,5) and abs(float(qa['f1'])-2*overlap/44)<1e-8
prs=Presentation()
prs.slide_width=Pt(960);prs.slide_height=Pt(540)
prs.core_properties.title='长对话记忆系统 · 实验结果'
prs.core_properties.author='DLM Tree'
prs.core_properties.subject='三层记忆树、扩散还原与跨数据集问答'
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


def new(n,title,notes):
    global slide
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid();slide.background.fill.fore_color.rgb=col(W)
    slide.notes_slide.notes_text_frame.text=notes
    txt(43,15,873,53,title,27,T,True)
    line(44,75,916,75,T,1)
    txt(840,504,76,22,f'{n} / 13',11,G,False,'r')
def head(x,y,w,s):
    txt(x,y,w,29,s,17,T,True)
def small(x,y,w,s,sz=13):
    txt(x,y,w,25,s,sz,G)
def netval(x,y,w,v,label):
    txt(x,y,w,58,v,34,T,True,'c')
    txt(x,y+59,w,26,label,15,I,True,'c')
def us(x,y,w,h,s,sz=15,b=False,c=I):
    txt(x,y,w,h,s,sz,c,b,'l',1.35,face='DejaVu Sans')
def pct(v):return f'{v:.2%}'
new(10,'三层树压缩 32 倍后，拆回向量的相似度为 95.86%',
    '这页分开看树的压缩与单段文字还原。每棵满树共 8 段，每段最多 96 个 Token，根保留 24 个向量位置。32 倍是满树的位置数比，实际存储还取决于向量维度、精度和元数据。\n'
    '左图来自 MSC 验证集。2,400 片叶子经过三层合并、分裂后，四步拆解的平均余弦相似度为 0.9586。用原片段的语义向量在同一会话中检索，3,374 次中有 99.08% 在前两名找到自己。这个任务比根据自然语言问题找证据容易。\n'
    '右图用同一批 200 个 MSC 原始叶子做全遮盖生成。ROUGE-L 衡量还原文字与原文的顺序重合程度。短段 1–32 Token、中段 33–64、长段 65–96，分数分别为 87.99%、80.55%、58.70%。1.22 Token 是原始叶子的长度平均绝对误差，三层拆回的叶子为 1.34 Token。\n'
    '90.95% 指第一阶段验证时，高权重 Token 的负对数似然相对全零记忆下降的比例。它衡量给定记忆后预测变容易的程度，不能读成实词保留率。LoCoMo 切块保留 8,063 / 8,065 次标注证据，门控平均实词权重 0.7615，寒暄词 0.1792。流式写入含新段编码和树更新。\n'
    '数据来自 20261217_164150 的 training_gate.json、tree_validation.json、filter_audit.csv、chitchat_suppression_audit.json、incremental_cost.csv 和 canvas_comparison.csv。两图为该次实验原图。')
head(44,88,411,'三层树拆解与检索')
head(484,88,432,'单段全遮盖还原')
netval(39,121,210,pct(tree['split_leaf_cos']),'拆回叶子的余弦相似度')
netval(250,121,209,pct(tree['route_top2']),'原段检索 Top-2 命中率')
netval(473,121,225,pct(tree['full_mask_rouge_l']),'文字重合度 ROUGE-L')
netval(699,121,217,f"{tree['length_mae']:.2f} Token",'平均长度误差')
line(467,95,467,397,L,.7)
chart('tree_validation.png',45,218,405,170)
chart('canvas_comparison.png',482,218,434,170)
small(44,381,413,'MSC 验证集 · 2,400 片叶子，3,374 次原段检索',12.7)
small(484,381,432,f"200 个原始叶子 · 短段 {float(can[1]['new_rouge_l']):.1%}，中段 {float(can[2]['new_rouge_l']):.1%}，长段 {float(can[3]['new_rouge_l']):.1%}",12.7)
line(44,418,916,418,L,.8)
for x,w,label,v in [(44,197,'关键实词预测损失降幅',pct(gates['salient_nll_drop'])),(269,190,'实词与寒暄词的权重比',f"{audit['suppression_ratio']:.2f} 倍"),(505,168,'切块后的证据保留率',pct(float(fil['retention']))),(718,195,'流式写入平均耗时',f"{float(speed['mean_ms']):.1f} ms/段")]:
    txt(x,427,w,35,v,21,T,True)
    txt(x,465,w,22,label,14,I)
small(44,500,792,'满树按位置数计算为 8 × 96 ÷ 24 = 32 倍。右图使用合并前的叶子，实词预测损失与全零记忆对比。',11.7)

new(11,'32 倍位置压缩后的八步还原实例',
    '示例来自 LoCoMo 的 c08_q094，联合回忆组。当前会话有 320 个片段，构成 40 棵三层满树。原段编号 10868–10870，来自 2023 年 5 月 18 日。还原文本与原始三行逐字符相同。这是完整还原的个例，展示的是其中一段的还原能力，不能据此推断整题的检索或问答效果。\n'
    '右边展示一次八步生成的四个中间状态，按相同的块内步数拼接。每串下划线在页面上合为一个省略号。首轮只出现 E 和 tried 等词片段，第二轮出现 Sam，第四轮出现 Evan。单独运行一步生成与这里的第一轮状态不同。\n原段\n'+orig+'\n\n'+'\n\n'.join(f'第 {i+1} 轮\n'+v for i,v in enumerate(trace))+'\n来源为 locomo.jsonl 和 recalled_memories/5.jsonl。')
txt(44,88,869,36,'Evan 和 Sam 的这段对话共三句。第 8 步还原出的说话人、用词和标点都与原文一致。',17,I)
line(483,143,483,462,L,.7)
head(44,141,408,'原文与还原结果逐句对照')
head(509,141,397,'同一次生成的四个阶段')
def wrap(v,width):
    return '\n'.join('\n'.join(textwrap.wrap(par,width=width,break_long_words=False,break_on_hyphens=False)) for par in v.splitlines())
for j,(a,b) in enumerate(zip(orig.splitlines(),trace[-1].splitlines())):
    y=[192,269,350][j]
    for k,t in enumerate((a,b)):
        span=35 if j<2 else 55
        yy=y+k*span
        txt(44,yy,46,span,'原文' if k==0 else '还原',13.5,G if k==0 else T,bool(k))
        us(98,yy,369,span,wrap(t,46),14.6,False,I if k==0 else T)
    if j<2:line(44,y+2*span+3,464,y+2*span+3,L,.6)
for n,y,h0 in [(1,189,41),(2,235,58),(4,297,79),(8,382,87)]:
    t=re.sub('_+','…',trace[n-1])
    txt(508,y,61,h0,f'Step {n}',13.8,T,True)
    us(578,y,341,h0,wrap(t,38 if n==2 else 43),14,False,I if n<8 else T)
small(44,491,802,'LoCoMo  ·  c08_q094  ·  右侧省略号表示尚未填入的连续位置。第 1 步出现 tried，第 2 步出现 Sam。',12.3)

sratio=relative('4','Oracle','semantic')
semantic_gain=relative('4','3','semantic')-1
multi=norm('5')/norm('Oracle')
reason=relative('5','Oracle','cat3_f1')
temporal=relative('5','Oracle','cat2_f1')
new(12,'LoCoMo 跨数据集验证与消融对比',
    '训练只用 MSC。LoCoMo 的 1,974 道题由同一个冻结的 Qwen2.5-7B-Instruct 作答。1,529 道事实题计入问答 F1，445 道对抗题单独看正确拒答率。\n'
    '原文组是用语义检索取两个未压缩的大块，阅读量和压缩组不同。它仍可能取错证据。下列比例的分母是实际原文检索结果。\n'
    '只读两段时，回忆文本与标注证据之间的平均语义相似度为 0.38374，原文检索组为 0.46335。相除得到 82.8%。一步还原为 0.26567，八步相对提高 44.4%。八步只读两段和补读兄弟时，正确拒答率为 90.6% 和 87.4%，这项指标仅针对对抗题。\n'
    '补读兄弟时，推理题的 F1 为 5.07%，原文组为 5.71%。时间题分别为 4.10% 和 4.81%。以未四舍五入的结果计算，分别达到原文组的 88.8% 和 85.2%。联合回忆的总体问答 F1 为 8.64%，原文检索为 18.14%。证据召回率分别为 14.90% 和 30.49%。\n'
    '把各组平均 F1 除以各自平均证据召回率，得到 0.580 和 0.595。两个比值相除为 97.5%。这是对组均值的描述，不能解释为每次命中后的准确率或整体 F1 保留率。\n'
    '消融对照中，组 3 与组 4 采用完全相同的两片叶子，问答 F1 从 4.20% 到 6.74%。按时间配对的组 2 与话题配对并补读兄弟的组 5 从 5.98% 到 8.64%，这个比较同时改变配对和阅读量。\n'
    '下面的案例来自流式两段组 c08_q019，对应原文第 11082 句。该句逐字还原，但该题检索未命中标注的证据编号。模型给出了小步前进和绘画的建议，漏了朋友支持等要点。词级 F1 也会受同义改写和回答长短影响，这个案例展示两种指标衡量不同对象。\n原题\n'+qa['question']+'\n参考答案\n'+qa['answer']+'\n实际回答\n'+qa['prediction']+'\n重合词为 and 两次、activities、like、painting 各一次。记录见 curves.csv、stream.csv、recalled_memories/stream4.jsonl 和 locomo.jsonl。')
txt(44,85,870,35,'MSC 训练，LoCoMo 测试。1,529 道事实题计算问答 F1，445 道对抗题单独看拒答率。',16,I)
head(44,132,421,'与未压缩原文检索组相比')
head(508,132,411,'更换还原步数和检索方法')
line(485,135,485,346,L,.8)
def compare(x,y,w,label,v):
    txt(x,y,w-100,35,label,15,I)
    txt(x+w-101,y-2,101,39,v,19,T,True,'r')
for j,(k,v) in enumerate([('两段回忆的语义相似度',sratio),('联合回忆的推理题 F1',reason),('联合回忆的时间题 F1',temporal),('联合回忆的 F1 ÷ 证据召回率',multi)]):
    compare(44,171+j*37,417,k,f'{v:.1%}')
small(44,321,423,'最后一项用两组的比值相除，0.580 ÷ 0.595。',12.7)
for j,(k,v) in enumerate([('同样两段，八步比一步的语义相似度',semantic_gain),('同样两段，八步比一步的问答 F1',relative('4','3')-1),('话题配对并补读兄弟，较顺序配对的 F1',relative('5','2')-1)]):
    compare(508,171+j*37,408,k,f'+{v:.1%}')
txt(508,281,408,35,'对抗题正确拒答率',15,I)
txt(720,279,196,39,f"{metric('5','cat5_abstention'):.1%}–{metric('4','cat5_abstention'):.1%}",18,T,True,'r')
small(508,321,406,'补读兄弟节点时为 87.4%，只读两段时为 90.6%。',12.6)
line(44,358,916,358,L,.8)
head(44,367,872,'一句话逐字还原，整道题的词级 F1 仍为 0.23')
us(44,407,869,27,linecopy,15,False,T)
txt(44,439,873,52,'这道题要求综合多段对话给出建议。模型提到了循序渐进和画画，漏了朋友的支持等要点。\n回答有 16 个词，参考答案有 28 个词，只重合 5 个。词级 F1 = 2 × 5 ÷ (16 + 28) ≈ 0.23。',15,I,False,'l',1.46)
small(44,497,785,'案例来自流式检索组 c08_q019。原文检索组也可能漏掉证据，这里用它作对照。',11.5)
target=out/'长对话记忆系统_实验部分_第10–12页.pptx'
prs.save(target)
assert len(prs.slides)==3
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    media={hashlib.sha256(z.read(m)).hexdigest() for m in z.namelist() if m.startswith('ppt/media/')}
    assert all(hashes['figures/'+n+'.png'] in media for n in ('tree_validation','canvas_comparison'))
    assert len([m for m in z.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',m)])==3
for page in prs.slides:
    for sh in page.shapes:
        assert min(sh.left,sh.top)>=0 and sh.left+sh.width<=prs.slide_width and sh.top+sh.height<=prs.slide_height
print(target)

