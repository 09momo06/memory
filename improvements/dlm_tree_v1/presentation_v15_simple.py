"""Create the understated, editable, 13-slide DLM memory briefing from the frozen v1.5 run."""
import sys, csv, hashlib, json, zipfile, re, statistics, textwrap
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
who=sys.argv[2] if len(sys.argv)>2 else '____________'
def data(n):return json.loads((src/n).read_text())
def rows(n):
    with (src/n).open() as f:return list(csv.DictReader(f))
status=data('status.json')
hashes={name:val for k,stage in status.items() if k.startswith('stage') for name,val in stage['sha256'].items()}
for file in ['cases.csv','curves.csv','per_query.csv','tree_validation.json','incremental_cost.csv','subspace.json','chitchat_suppression_audit.json','recalled_memories/5.jsonl','recalled_memories/Oracle.jsonl']+['figures/'+f.name for f in (src/'figures').glob('*.png')]:
    assert hashlib.sha256((src/file).read_bytes()).hexdigest()==hashes[file]
case=next(x for x in rows('cases.csv') if x['qid']=='c00_q089')
curve={x['group']:x for x in rows('curves.csv')}
f1=lambda g:float(curve[g]['f1'])
ratio=lambda g:f1(g)/float(curve[g]['recall'])
facts=[x for x in rows('per_query.csv') if x['group']=='5' and x['f1']]
miss=sum(float(x['recall'])==0 for x in facts)
assert len(facts)==1529 and miss==1179
def words(g):
    with (src/'recalled_memories'/(g+'.jsonl')).open() as f:return statistics.mean(len(json.loads(l)['memory'].split()) for l in f)
assert round(words('Oracle'))==384 and round(words('5'))==166
prs=Presentation()
prs.slide_width=Pt(960);prs.slide_height=Pt(540)
prs.core_properties.title='基于树状向量压缩与文本扩散还原的长对话记忆系统'
prs.core_properties.author=who if '_' not in who else 'DLM Tree'
prs.core_properties.subject='长对话记忆系统 · 方法与实验汇报'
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

notes=[
'我们关心一个很实际的问题。如果智能体已经陪人聊了几个月，能不能只查相关的几段记忆，就答出谁在什么时候说了什么？下面依次讲方法、验证和还没有解决的问题。',
'原文检索和摘要树的代价不同。保留原文可以回查，仅读摘要时可能遗漏细节。这里列出的是设计上的风险，没有在同一套数据上复现这些论文。\n相关工作包括 MemTree，https://arxiv.org/abs/2410.14052 。R³Mem 研究可逆压缩，采用参数高效微调，不能据此推断所有模式都需要逐条在线训练。https://aclanthology.org/2025.findings-acl.235/ 。',
'每棵满树有八个叶子，一段很长的对话会形成多棵树。32 倍只比较位置数。向量有 4,096 维，位置减少多少不能直接换算成节约多少存储空间。\n写入耗时包括编码和树更新，不含问答。数据见 incremental_cost.csv。',
'按箭头从上往下看。写入时，第一步、第二步把八段话压成一个根。读取时，第三步同时接收根和问题，第四步把估计的向量还原成可读文字。只把具体片段和各自的日期交给答题模型。接下来四页分别放大这四个步骤。',
'切块上限为 96 个 Token，为结束符预留一个位置后，编码与还原目标最多含 95 个正文 Token。门控先读取由 MSC 训练集统计的词频信息，再在段内标准化，使用可学习的缩放和偏置，经 Sigmoid 得到 0 到 1 的门值。门值决定保留多少词向量，其余部分由可学习的空白向量补足。\n实现见 filter_chunk.py、models.py、locomo.jsonl，使用 LLaDA 本地分词器复核平均长度。',
'先用 MSC 训练集的 119,020 片冻结叶子估计每个位置的均值，再随机抽取 16,384 个中心化槽做 SVD。按方差从大到小排列主方向。每个节点先投影，交错存储，再投回原坐标。交错主干上，8 × 512 = 4096。每段都有位置，但高频信息仍有损失，不能保证每个名字都保留。\n实测前 512 维能量占比 83.9199%。来自 subspace.json 及 models.py。',
'问题语义和训练时的路由目标都减去同一个 MSC 训练均值再归一化。节点先把 24 个槽按位置去均值，再池化、投影；整体加八组分量一共得到九个单位向量。每层的分裂器有四步独立参数，生成的是估计值。联合回忆有可能增加提供给答题模型的文字量。',
'放映时左侧动画循环展示 44 个有效位置。每个子块里出现的顺序是示意。模型每轮实际输入包含 96 个目标位置，图中省略后面未使用的 48 个。前两个子块各 16 个，末块只有 12 个，八轮配额按有效长度分。预测头为 4096 → 256 → 1，含归一化和偏置共 1,057,281 个参数。\n生成从高置信度位置开始，具体先出现什么词由模型决定。没有单独做逐词生成模型的对照。',
'第一阶段还会给同一段话加上寒暄，鼓励两次编码结果接近。训练中 Token 的原始权重范围为 0.05 至 2.00，40 倍是极值比，并非所有人名都固定加权 40 倍。\n第二阶段树模块只用向量误差和余弦距离，长度头用真实有效长度监督。第二阶段的 2,000 次迭代约 5.1 分钟，连同加载、预计算、拟合和验证，整个训练阶段用时约 61.7 分钟。数据见 training.csv、status.json、phaseA_reuse.json。',
'左图和右图分别是本次真实产物 tree_validation.png、canvas_comparison.png。左图使用 MSC 验证集。完整八叶树共 2,400 片叶子，单步与四步余弦分别为 0.9547 与 0.9586。原块自检索覆盖 253 段会话、3,374 个查询，不同于用户拿短问题找证据。\n右图比较同一批 MSC 原叶子的旧版与新版。短、中、长三组的还原 ROUGE-L 为 87.99%、80.55%、58.70%。恢复叶子长度误差 1.34。LoCoMo 过滤保留 8,063 / 8,065 次标注证据，实词与寒暄门控均值分别为 0.7615 与 0.1792。',
'F1 看的是回答与参考答案重合了多少词，同时考虑答多与答漏。只读两段时比较组 3 和组 4，只改生成步数，1,974 题的基础叶子向量逐题一致。提升 2.53 个百分点，相对提升 60.2%。左图则是组 5 的步数对比，蓝线为语义相似度，橙线为问答 F1。右图分别显示联合回忆、话题树与时间树。\n组 4 对组 2 的 95% 区间为 −0.03 至 +1.76 个百分点，尚不能确认单独换成话题配对就有提升。组 5 对组 4 提升 1.91 个百分点。未压缩原文检索 F1 为 18.14%。另一次流式实验共 3,682 次写入，均值 47.1 ms，P95 为 67.5 ms。\n原图见 fig1_diffusion_steps_curve.png、fig2_compression_depth_tradeoff.png。',
'这道题来自 cases.csv 的 c00_q089。左边是实际词片段，右边保留生成时的语法和标点错误。该题词级 F1 为 24.24%，不能算完整答对。\n原问题\n'+case['question']+'\n对应的原始对话\n'+json.loads(case['original'])[1]+'\n'+'\n'.join('第 '+str(i)+' 轮\n'+case['step'+str(i)] for i in (1,2,4,8))+'\n实际回答\n'+case['prediction']+'\n参考答案\n'+case['gold'],
'对 per_query.csv 的组 5 统计，1,529 道事实题中有 1,179 道证据召回为 0。两组平均词数按回忆文本含日期、按空白分词计算。原文检索组用语义匹配选未压缩的片段，仍有可能找错。召回率与 F1 汇总口径有差异，这两个均值的比值不等同于找对证据后的条件正确率。\n计划先固定解码器和阅读字数，比较检索方法，再分别验证说话人位置和根摘要的效果。这里是后续实验计划，尚无结果。'
]
links=[]
def start(n,title='',step=0):
    global slide
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb=col(W)
    slide.notes_slide.notes_text_frame.text=notes[n-1]
    if n==1:return
    assert not set('?？').intersection(title)
    txt(47,22,770 if step else 866,49,title,28,T,True)
    line(48,83,912,83,T,1)
    if step:
        links.append((txt(796,32,116,30,f'步骤 {step} / 4',14,G,False,'r'),4))
    txt(840,501,72,22,f'{n} / 13',11,G,False,'r')
def heading(x,y,w,t):
    return txt(x,y,w,32,t,18,T,True)
def body(x,y,w,h,t,sz=16):
    return txt(x,y,w,h,t,sz,I,False,spacing=1.52)
def intro(t):
    body(48,102,864,40,t,18)
def small(t,y=457):
    txt(48,y,864,37,t,14,G)
def rows3(rows,y=157,dy=95,x=296):
    for i,(a,b) in enumerate(rows):
        yy=y+dy*i
        if i:line(48,yy-7,912,yy-7,L,.65)
        heading(48,yy+16,x-62,a)
        body(x,yy,912-x,65,b,16.5)
def table(x,y,widths,rows,h=46,sz=15):
    line(x,y,x+sum(widths),y,T,1)
    for i,row in enumerate(rows):
        ix=x
        for j,(v,w) in enumerate(zip(row,widths)):
            txt(ix+6,y+i*h,w-12,h-2,v,sz,T if not i else I,not i,'l' if j==0 else 'c')
            ix+=w
        line(x,y+(i+1)*h,ix,y+(i+1)*h,T if i in (0,len(rows)-1) else L,.8 if i in (0,len(rows)-1) else .5)
start(1)
txt(54,142,852,117,'基于树状向量压缩与文本扩散还原的\n长对话记忆系统',36,T,True,'c',1.4)
txt(54,282,852,45,'离线训练一次、上线免微调的智能体长期记忆方案',19,G,False,'c')
txt(54,407,852,32,'汇报人  '+who+'             2026 年 12 月 18 日',15,I,False,'c')
start(2,'长对话记忆的难点')
intro('几个月的聊天记录可能有几十万 Token。每次都重读，既慢又占显存，还可能超出输入上限。')
rows3([
('保留原文或逐层写摘要','检索原文需要保存整份聊天记录。逐层写摘要要反复调用模型，\n一旦遗漏人名和日期，只靠摘要就很难找回。'),
('把记忆写进模型参数','如果每次写入都要微调 LoRA，新消息就得等训练结束。\n更新多了，还要检查模型有没有忘掉旧内容。'),
('向量求平均后逐词生成','把多段话反复平均，不同事件的细节容易混在一起。\n再从左往右逐词还原，开头写错的名字还会影响后文。')],163,100,290)
small('本项目希望降低新对话的写入成本，同时保留回答问题需要的细节。')
start(3,'写入时压缩对话，提问时还原文字')
intro('模型在离线阶段学会压缩和拆解。上线后固定所有参数，只更新记忆树。')
rows3([
('每段压成 24 个向量','每段最多 96 个 Token，压缩后得到 24 个 4096 维向量。\n八段话合成一个同样大小的根，长对话可以存成多棵树。'),
('平均写入耗时 47.1 毫秒','连续写入 3,682 段对话。每次只更新受影响的分支，\n不用重新训练模型。'),
('回答前再还原成文字','根据问题找到相关片段。LLaDA 分步填词，把向量还原成文字，\n再连同每段的日期一起交给 Qwen 回答。')],161,98,300)
small('满树把 8 × 96 个 Token 位置压到 24 个向量位置。32 倍指位置数之比，不能直接换算成存储字节数。')
start(4,'记忆树的写入与读取流程')
def stage(x,y,n,title,bodytext):
    box(x,y,270,94,W,border='9BAAB9')
    links.append((txt(x+4,y+8,262,30,f'{n}   '+title,18,T,True,'c'),4+n))
    txt(x+6,y+42,258,42,bodytext,14.5,I,False,'c',1.4)
def arrow(x,y,u,v):
    line(x,y,u,v,'53697F',1.4,True)
heading(48,119,142,'写入记忆')
body(48,158,137,34,'多轮对话文本')
arrow(164,162,216,162)
stage(226,115,1,'单段压缩','降低寒暄词的权重\n每段压成 24 个向量')
arrow(500,162,608,162)
stage(618,115,2,'合并存根','相近话题两两合并\n8 段 → 4 对 → 2 组 → 1 个根')
arrow(753,210,753,239)
box(226,245,662,62,B)
txt(232,249,650,28,'每棵树保存一个 24 × 4096 的根向量矩阵',17,T,True,'c')
txt(232,277,650,23,'另存树的结构和日期。检索时不读取原文或底层向量。',14,G,False,'c')
arrow(361,307,361,337)
heading(48,348,140,'读取记忆')
body(48,387,137,34,'用户的问题')
arrow(164,391,216,391)
stage(226,344,3,'检索拆解','根据问题选分支\n从根逐层拆回相关片段的向量')
arrow(500,391,608,391)
stage(618,344,4,'扩散还原','先估计长度，再分块填词\n还原出带日期的对话文字')
line(753,438,753,472,'53697F',1.4)
arrow(753,472,518,472)
txt(220,454,290,36,'Qwen2.5-7B 根据文字回答问题',16,T,True,'c')
start(5,'单段压缩保留关键信息',1)
intro('按完整句子和话题分段，不混合不同日期的对话。每段最多 96 个 Token。')
txt(48,165,864,46,'“哈哈，谢谢！我周五领养了小狗。”',24,T,True,'c')
txt(48,217,864,35,'这句话里的“哈哈”和“谢谢”是寒暄。整句删掉，会同时丢掉时间和事件。',16,G,False,'c')
line(48,277,912,277,L,.7)
heading(48,300,390,'先给每个词打分')
body(48,340,394,93,'给每个词打 0 到 1 分。分数越低，词向量\n越接近模型学到的空白向量。这样可以减轻\n寒暄的影响，同时保留后半句的事实。')
heading(486,300,426,'再把整段话压成 24 个向量')
body(486,340,426,93,'在句尾加 24 个可学习的向量，编码时打开 LoRA。\n经过 LLaDA 的 32 层双向 Attention，取最后\n24 个位置的输出，作为这段话的记忆。')
small('上面的中文句子仅作示意。LoCoMo 中每段实际平均有 3.7 句、56.4 个 Token。')
start(6,'八段对话合并成一个根节点',2)
intro('先把话题相近的两段话配成一对。时间近的略微优先，早发生的放在左边。')
heading(49,171,385,'三层合并过程')
for dep in range(3):
    count=2**dep
    for j in range(count):
        x=48+343*(j+.5)/count
        dx=343/(4*count)
        y=242+51*dep
        line(x,y,x,y+24,G,1.2)
        line(x-dx,y+24,x+dx,y+24,G,1.2)
        for u in (x-dx,x+dx):line(u,y+24,u,y+51,G,1.2)
for dep,name in enumerate(['1 个根','2 组','4 对','8 段']):
    y=242+51*dep
    for j in range(2**dep):
        x=48+343*(j+.5)/2**dep
        circ(x,y,6,T if dep==0 else '657E98')
    txt(395,y-15,60,29,name,14,G)
heading(484,171,428,'左右两边各取前 2048 维，交替存放')
table(484,220,[100,82,82,82,82],[('位置','0','1','2','3'),('左边','A₁','A₂','A₃','A₄'),('右边','B₁','B₂','B₃','B₄'),('合并后','A₁','B₁','A₂','B₂')],37,14.5)
body(484,382,428,51,'用 4 个位置示意。左边存偶数位，右边存奇数位。\n两层 MLP 再根据两段话的共同信息修正结果。',14.5)
small('用 SVD 排序后，前 512 维占总能量的 83.92%。经过三层合并，每段话在根里仍有 512 个位置。')
start(7,'根据问题检索并拆回相关片段',3)
intro('以收养话题为例，要找的是 Melanie 对 Caroline 收养孩子的看法。')
rows3([
('比较九个主题向量','每个节点有一个整体向量，另有八组各 512 维的分量。\n分别和问题比较，取最高分，避免小话题被平均掉。'),
('沿高分分支向下拆','从奇偶位置分别取出左右两段的主要信息，空缺位置先填零。\n再用四轮 Attention 和 MLP，结合两段话的内容补充细节。'),
('选出得分最高的两段','中间层最多保留四个候选。到最底层再选两段。\n需要上下文时，补读同一对中的另一段，去重后最多读四段。')],162,101,281)
small('后面的实验把补读同一对中另一段的做法称为“联合回忆”。每段只带自己的日期。')
def canvas_gif():
    frames=[];dur=[]
    def draw(t):
        im=Image.new('RGB',(1092,588),'#'+W)
        d=ImageDraw.Draw(im)
        def words(x,y,text,size,color='FFFFFF',bold=False):
            d.text((x,y),text,font=font(size//4,bold),fill='#'+color,anchor='lm')
        words(48,58,'每轮都能看到整段，每次只填一块',40,T,True)
        words(48,121,'示例中预计共 44 个 Token，含结束符',28,G)
        filled=(min(t,8)*2,min(8,max(0,t-8))*2,max(0,t-16)*12//8)
        for j in range(3):
            y=169+j*86
            words(48,y+27,'第 '+str(j+1)+' 块',28,I,True)
            order = ((1,11,5,14,7,3,12,9,2,6,8,0,13,4,10,15),
                     (12,4,7,10,3,1,14,6,9,11,5,8,0,13,2,15),
                     (4,9,1,6,2,8,0,10,5,7,3,11))[j]
            done = set(order[:filled[j]])
            for i in range(16):
                x=199+52*i
                colr='FFFFFF' if 16*j+i>=44 else T if i in done else 'E2E8EF'
                d.rectangle((x,y,x+42,y+53),fill='#'+colr)
                if 16*j+i==43 and t==24:words(x+4,y+26,'止',28,W,True)
                elif i in done:d.line((x+11,y+26,x+30,y+26),fill='#'+W,width=4)
                elif 16*j+i<44:d.ellipse((x+17,y+23,x+25,y+31),fill='#'+G)
        words(49,461,'已填 '+str(sum(filled))+' / 44',32,T,True)
        words(350,461,'深色表示已填，浅色表示待填。',28,G)
        words(48,530,'预计长度的前 80% 禁止结束，本例前 35 个位置都不能停。',28,I)
        return im
    for j in [24]+list(range(24)):
        frames.append(draw(j));dur.append(2400 if j==24 else 1000 if j in (0,8,16) else 240)
    p=out/'全长画布演示.gif'
    frames[0].save(p,save_all=True,append_images=frames[1:],loop=0,duration=dur,disposal=1)
    return p

start(8,'先预测长度，再分块还原文字',4)
intro('只给模型看前 16 个空位，它可能写完第一句就停。现在每轮都让模型看到整段需要填的位置。')
slide.shapes.add_picture(str(canvas_gif()),Pt(31),Pt(174),width=Pt(462),height=Pt(249))
heading(518,163,396,'预测原文的 Token 数')
body(518,200,396,60,'小网络根据恢复出的向量预测长度。模型每轮\n都看完整的 96 个位置，多余部分不参与填词。',15.5)
heading(518,279,396,'每 16 个位置分八轮填完')
body(518,321,396,104,'关闭编码用的 LoRA。LLaDA-8B 同时参考\n左右两边，先填把握最大的词，再补空位。\n最后把生成的文字和日期交给 Qwen 作答。',15.5)
small('模型从左到右处理各个小块。每个小块里，先填的词可以出现在任意位置。')
start(9,'离线训练与上线写入')
intro('训练只用 MSC 对话集。两个阶段都不修改 LLaDA 的解码参数。')
table(48,162,[214,201,449],[('阶段','训练步数','主要任务')],43,16)
for j,(a,b,c) in enumerate([
('第一阶段','2,400 步','训练编码 LoRA 和词权重。遮住部分或全部原文，\n让模型根据压缩后的向量还原被遮住的词。'),
('第二阶段','2,000 步','固定第一阶段的参数。把八段话合并再拆回，比较\n前后的向量，同时训练检索和长度预测模块。'),
('上线写入','不再微调','所有参数固定。新对话只做前向计算，只更新受影响\n的分支，当前树存满后再建新树。')]):
    y=205+j*78
    txt(54,y,200,76,a,17,I,True)
    txt(262,y,201,76,b,17,I,False,'c')
    body(470,y,442,76,c,15.5)
    line(48,y+78,912,y+78,L if j!=2 else T,.8)
small('本轮复用第一阶段已训练好的权重，重新训练第二阶段。第一阶段的词权重最高与最低相差 40 倍。')
start(10,'实验设置与模块验证结果')
body(48,98,864,62,'训练用 MSC 的 11.9 万个片段。测试用 LoCoMo 的 10 段长对话，共 13,536 句、3,682 个片段。\n全部 1,974 道题都用固定的 Qwen2.5-7B-Instruct 作答，温度设为 0。',16)
body(48,156,864,42,'切块后保留了 99.98% 的标注证据。LoCoMo 上，实词的平均权重是寒暄词的 4.25 倍。',16)
heading(48,210,337,'拆回的向量与原向量的相似度')
heading(411,210,499,'预测长度和文字还原效果')
chart('tree_validation.png',48,249,342,158)
chart('canvas_comparison.png',410,249,502,158)
body(48,416,342,74,'从一轮改为四轮，向量相似度由 0.9547\n升至 0.9586。用原段落检索时，前两名\n命中率为 99.08%。',14.5)
body(411,416,501,74,'用原始叶子预测长度，平均差 1.22 个 Token。在 200 段验证\n文本上，每段平均生成词数由 17.77 增至 39.03，文字重合度\nROUGE-L 从 40.36% 提高到 74.01%。',14.5)
start(11,'扩散步数和压缩倍数对问答得分的影响')
body(48,95,864,58,'只读同样的两段话时，从一步改为八步，问答 F1 由 4.20% 升到 6.74%，相对提高 60.2%。\nF1 只统计 1,529 道事实题。另 445 道题单独评估模型能否拒答。',16)
heading(48,166,420,'联合回忆下的扩散步数对比')
heading(494,166,417,'固定八步还原后的压缩倍数对比')
chart('fig1_diffusion_steps_curve.png',48,206,414,190)
chart('fig2_compression_depth_tradeoff.png',494,206,418,190)
body(48,400,422,51,'每块分别填 1、2、4、8 步。联合回忆的 F1\n依次为 5.09%、7.92%、8.36%、8.64%。',14.5)
body(494,400,418,51,'位置压缩比从 8 倍增到 16 倍、32 倍，联合回忆\n的 F1 从 9.90% 降到 9.29%、8.64%。',14.5)
small('按时间配对得 5.98%，按话题配对得 6.74%，补读兄弟节点后达 8.64%。比第一组相对提高 44.5%，也读了更多文字。',462)
start(12,'收养话题的对话还原案例')
body(48,98,864,42,'LoCoMo 题目 c00_q089 要求回答 Melanie 对 Caroline 决定收养孩子的看法。',17)
heading(48,156,292,'第 1、2、4 轮摘录')
heading(370,156,542,'第 8 轮的完整输出')
line(349,159,349,379,L,.75)
for i,(step,t) in enumerate([(1,'Caroline … child … Mel …\nCaroline … step'),(2,'Melanie … group … attended …\nCaroline … this step'),(4,'a big decision … a child.\n… /assistance group I attended …')]):
    y=202+i*61
    txt(48,y,35,49,str(step),15,T,True)
    txt(82,y,257,49,t,14,I,False,'l',1.45,'DejaVu Sans')
for i,para in enumerate(case['step8'].splitlines()):
    text='\n'.join(textwrap.wrap(para,width=64,break_long_words=False,break_on_hyphens=False))
    txt(370,200+61*i,542,52,text,14,I,False,'l',1.42,'DejaVu Sans')
line(48,391,912,391,L,.7)
txt(48,406,864,32,'Qwen 答出了 Melanie 支持这个决定、为 Caroline 的勇气感到骄傲，但漏了“她会是个好妈妈”。',15.5,T,True)
body(48,445,864,36,'第二句的说话人也写反了。原文中，参加收养互助小组的是 Caroline，模型却写成了 Melanie。',15.5)
start(13,'当前不足与改进计划')
intro('联合回忆在 1,529 道事实题中，有 1,179 道没有找到任何标注证据，占 77.1%。')
heading(48,166,408,'检索与问答结果')
table(48,218,[122,138,125],[('方法','证据召回率','问答 F1'),('联合回忆','14.90%','8.64%'),('检索原文','30.49%','18.14%')],49,15.5)
body(48,379,394,61,'答题模型每题平均读到 166 个英文词。\n直接检索原文时，平均读到 384 个词。',15.5)
heading(474,166,437,'提高证据召回率')
body(474,206,437,90,'用 BGE-M3 教模型选分支。按题目需要取 2 到 6 段，\n先去掉重复内容，再限制两组读到的总词数相同，\n检验检索方法本身有没有改进。',15.5)
heading(474,310,437,'减少说话人混淆')
body(474,351,437,90,'给说话人留固定位置，单独统计名字写反的比例。\n再试着把树根摘要和详细对话一起交给答题模型，\n检查能否补上分散在不同日期的线索。',15.5)
small('两组 F1 与证据召回率的比值分别为 0.580 和 0.595。前者是后者的 97.5%，这个数字不能当作原文还原率。')
for shape,dest in links:
    shape.click_action.target_slide=prs.slides[dest-1]
for s in prs.slides:
    for shape in s.shapes:
        if shape.has_text_frame:
            assert not set('?？').intersection(shape.text)
assert len(prs.slides)==13
target=out/'长对话记忆系统_简洁版.pptx'
prs.save(target)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    media={hashlib.sha256(z.read(m)).hexdigest() for m in z.namelist() if m.startswith('ppt/media/')}
    for n in ('tree_validation','canvas_comparison','fig1_diffusion_steps_curve','fig2_compression_depth_tradeoff'):
        assert hashes['figures/'+n+'.png'] in media
    assert len([m for m in z.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',m)])==13
    assert hashlib.sha256((out/'全长画布演示.gif').read_bytes()).hexdigest() in media
print(target)

