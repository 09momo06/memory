"""Create the editable, 13-slide DLM memory briefing from the frozen v1.5 run."""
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
D='102F39';I='16333B';T='087868';MINT='84E1C6';B='E1F3EC';S='F6F8F5';W='FFFFFF';G='536E75';L='D5E2DE';O='AC4924';PALE='FCE8D9';OR='FFB47C';COLD='B1C9CC';DK='1C434C';BG='F8FAF7'
def col(c):return RGBColor.from_string(c)
def solid(s,c):
    s.shadow.inherit=False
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
    s.shadow.inherit=False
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
def label(x,y,w,h,t,sz=15,fill=B,color=T):
    box(x,y,w,h,fill,6)
    return txt(x+4,y-1,w-8,h,t,sz,color,True,'c')
def note(t):
    slide.notes_slide.notes_text_frame.text=t
def base(page,title=None,section='',step=None,dark=False):
    global slide
    slide=prs.slides.add_slide(prs.slide_layouts[6]);fill=slide.background.fill;fill.solid();fill.fore_color.rgb=col(D if dark else BG)
    if title:
        txt(44,16,460,20,section,12,MINT if dark else T,True)
        if step:
            for i,word in enumerate(['压缩','合并存根','检索拆解','扩散还原']):
                fg=W if step==i+1 else G
                if step==i+1:box(574+i*87,12,82,26,T,5)
                txt(574+i*87,11,82,26,str(i+1)+'  '+word,11.5,fg,True,'c')
        txt(43,43,884,51,title,29,W if dark else I,True)
        line(44,103,916,103,'436069' if dark else L,1.2)
    if page!=1:
        line(44,504,916,504,'436069' if dark else L,1)
        txt(44,510,710,17,'长对话记忆系统    /    v1.5                                      '+('实验记录   20261217_164150' if page>=9 else '方法与实验汇报'),10,COLD if dark else G)
        txt(838,508,78,20,f'{page:02d}   /   13',11,MINT if dark else T,True,'r')
def bottom(t):
    box(44,447,872,43,B,5);txt(60,446,840,43,t,16,T,True,'c')
def metric(x,y,w,n,cap,sub=None,sz=33,c=T):
    txt(x,y,w,49,n,sz,c,True)
    txt(x,y+53,w,26,cap,16,I,True)
    if sub:txt(x,y+84,w,48,sub,14,G,False,spacing=1.42)
def point(x,y,w,head,body,no=None):
    if no:
        circ(x+14,y+15,14,T);txt(x,y-1,28,30,no,15,W,True,'c')
        x+=42;w-=42
    txt(x,y,w,28,head,18,I,True)
    txt(x,y+34,w,23*len(body.split('\n')),body,15,G,spacing=1.42)
def chart(file,x,y,w,h):
    f=src/'figures'/file
    with Image.open(f) as im:q=im.width/im.height
    pw=min(w,h*q);ph=pw/q
    slide.shapes.add_picture(str(f),Pt(x+(w-pw)/2),Pt(y+(h-ph)/2),width=Pt(pw),height=Pt(ph))
def tree(x,y,w,h,decor=False):
    coords={}
    for depth in range(4):
        for j in range(2**depth):
            coords[depth,j]=(x+w*(j+.5)/(2**depth), y+h*depth/3)
    for (dep,j),(a,b) in coords.items():
        if not dep:continue
        u,v=coords[dep-1,j//2]
        color=(MINT if decor else T) if (dep,j) in ((1,0),(2,1),(3,2)) else (OR if decor else O) if dep==3 and j==3 else ('52717A' if decor else 'A5BFBA')
        m=(b+v)/2
        line(u,v,u,m,color,2);line(u,m,a,m,color,2);line(a,m,a,b,color,2)
    for (dep,j),(a,b) in coords.items():
        color=(MINT if decor else T) if (dep,j) in ((0,0),(1,0),(2,1),(3,2)) else (OR if decor else O) if dep==3 and j==3 else ('648991' if decor else '8EB0AA')
        if dep==3:
            box(a-10,b-15,20,30,color,5)
            for q in range(3):box(a-6,b-8+q*7,12,2,D if decor else W,1)
        elif dep:
            circ(a,b,12 if not decor else 15,color)
        else:
            box(a-54,b-21,108,42,color,7)
            for i in range(12):
                for k in range(2):box(a-43+i*7.3,b-9+k*11,5,7,D if decor else W,1)
base(1,dark=True)
txt(53,42,590,24,'研究汇报     /     智能体长期记忆                                           v1.5',14,MINT,True)
line(53,85,903,85,'41616A')
txt(52,132,860,57,'基于树状向量压缩与文本扩散还原的',37,W,True)
txt(50,196,535,81,'长对话记忆系统',54,MINT,True)
txt(53,312,535,38,'离线训练一次、上线免微调的智能体长期记忆方案',19,W)
tree(578,229,340,175,True)
txt(53,446,480,32,'汇报人  '+who+'       /       2026 年 12 月 18 日',15,COLD)
note('我们关心一个很实际的问题。如果智能体已经陪人聊了几个月，能不能只查相关的几段记忆，就答出谁在什么时候说了什么？下面依次讲方法、验证和还没有解决的问题。')
base(2,'聊了几个月，每次都要重读全部记录吗？','01    /    研究背景')
txt(45,121,867,38,'几万到几十万 Token 的聊天记录，读起来慢、占显存，还可能超出模型的输入上限。',19,I,True)
for j,(a,b,c) in enumerate([
('存原文，或逐层写摘要','检索原文要保留整份聊天记录。\n逐层写摘要，又要反复调用模型。','摘要漏掉日期后，只读摘要就很难补回来。'),
('把新内容写进模型参数','如果每次写入都微调 LoRA，\n新消息到达时就要做训练。','更新得越频繁，越要检查旧记忆有没有受影响。'),
('合并向量后逐词生成','反复求平均会混合不同事件。\n逐词生成时，前面的错词会影响后文。','比如两个人先后领养了狗，模型可能把名字记混。')]):
    y=179+j*88
    line(44,y,916,y,L)
    txt(45,y+20,52,42,'0'+str(j+1),23,T,True)
    txt(105,y+18,260,46,a,18,I,True)
    txt(365,y+10,550,25,b.replace('\n',''),15,I)
    txt(365,y+39,550,27,c,14,G)
bottom('希望写入时不用更新参数，回答时还能找回人名、日期和具体事件。')
note('原文检索和摘要树的代价不同。保留原文可以回查，仅读摘要时可能遗漏细节。这里列出的是设计上的风险，没有在同一套数据上复现这些论文。\n相关工作包括 MemTree，https://arxiv.org/abs/2410.14052 。R³Mem 研究可逆压缩，采用参数高效微调，不能据此推断所有模式都需要逐条在线训练。https://aclanthology.org/2025.findings-acl.235/ 。')
base(3,'平时只更新记忆，提问时再还原文字','01    /    核心思路')
txt(44,125,872,50,'先离线学会压缩与拆解。上线后锁住模型参数，每次写入只做前向计算。',21,I,True)
for i,(v,title,t) in enumerate([('24 × 4096','每段话写成 24 个向量','每个向量含 4,096 个数。\n八段话合成一个同样大小的根，\n再从根里按需拆回相关片段。'),('47.1 ms','写入一段的平均耗时','实际连续写入 3,682 段对话。\n只更新受影响的分支，\n不用反向传播。'),('8 步','逐步填出对话文字','LLaDA 在每个子块里分轮填词。\n还原出的文字带有日期，\n可以交给 Qwen 等模型阅读。')]):
    x=44+298*i
    if i:line(x-17,209,x-17,397,L)
    txt(x,194,265,65,v,35,T if i!=1 else O,True)
    txt(x,270,267,36,title,18,I,True)
    txt(x,319,271,85,t,15,G,spacing=1.55)
bottom('满树最多把 8 × 96 个 Token 位置压到 24 个向量位置，位置数之比为 32 倍。')
note('每棵满树有八个叶子，一段很长的对话会形成多棵树。32 倍只比较位置数。向量有 4,096 维，位置减少多少不能直接换算成节约多少存储空间。\n写入耗时包括编码和树更新，不含问答。数据见 incremental_cost.csv。')

base(4,'一段话怎样存进树，又怎样变回答案？','02    /    方法总览',dark=True)
def panel(x,y,num,head,body,read=False):
    box(x,y,259,97,DK,9)
    circ(x+28,y+28,15,OR if read else MINT)
    txt(x+13,y+12,30,30,num,16,D,True,'c')
    txt(x+55,y+10,191,33,head,19,W,True)
    txt(x+15,y+50,232,36,body,14.5,COLD,spacing=1.32)
txt(44,130,150,29,'写入记忆',19,MINT,True)
txt(44,165,169,29,'多轮对话文本',16,W)
panel(229,122,'1','单段压缩','降低寒暄权重。每段话变成\n24 个 4096 维向量。')
panel(600,122,'2','合并存根','相近话题两两合并，连续三层。\n8 段 → 4 对 → 2 组 → 1 个根')
line(166,170,215,170,MINT,2.3,True);line(497,170,585,170,MINT,2.3,True)
line(729,219,729,247,MINT,2.3,True)
box(229,252,630,67,MINT,8)
txt(247,256,597,30,'每棵树只保存一个根向量矩阵    24 × 4096',19,D,True,'c')
txt(247,287,597,22,'另保留树的结构与日期。检索时不读取原文、叶子或中间层的旧向量。',13,D,False,'c')
txt(44,343,142,29,'取回记忆',19,OR,True)
txt(44,377,153,28,'用户提出问题',16,W)
line(165,391,217,391,OR,2.3,True)
line(355,319,355,339,OR,2.3,True)
panel(229,345,'3','检索拆解','按问题选分支，逐层拆回叶子。\n需要时补读同一对的另一段。',True)
line(499,394,587,394,OR,2.3,True)
panel(600,345,'4','扩散还原','先预测长度，再分 8 步填词。\n输出带日期的对话文字。',True)
line(729,442,729,473,OR,2.3);line(729,473,486,473,OR,2.3,True)
txt(229,454,244,34,'Qwen2.5-7B 根据文字回答',16,OR,True)
note('按箭头从上往下看。写入时，第一步、第二步把八段话压成一个根。读取时，第三步同时接收根和问题，第四步把估计的向量还原成可读文字。只把具体片段和各自的日期交给答题模型。接下来四页分别放大这四个步骤。')
base(5,'一句话里既有寒暄也有事实，怎么压缩？','02    /    方法',1)
txt(44,118,875,37,'按句子和话题分段，每段最多 96 个 Token，不把不同日期的对话拼在一起。',18,I,True)
box(44,174,432,251,D,10)
txt(66,191,380,28,'示例  /  同一句话里，不同词的作用不同',13,MINT,True)
txt(65,232,385,39,'“哈哈，谢谢！我周五领养了小狗。”',21,W,True)
for j,(word,wid,c) in enumerate([('哈哈',36,'658890'),('谢谢',52,'658890'),('周五',94,MINT),('领养',83,MINT),('小狗',92,MINT)]):
    x=69+j*79
    box(x,359-wid*.82,53,wid*.82,c,4)
    txt(x-3,366,60,28,word,15,W,True,'c')
txt(65,394,384,20,'柱高只表示相对权重，未对这句中文做实测。',11.5,COLD)
point(501,175,416,'给每个词打 0 到 1 分','只删单独出现的纯寒暄。其他词按重要性打分，\n分数越低，词向量越接近学到的空白向量。')
point(501,267,416,'在句尾加 24 个可学习的向量','编码时打开 LoRA。通过 32 层双向 Attention，\n这 24 个位置都能读到整段对话。')
point(501,360,416,'留下最后 24 个位置','取出这 24 个向量就得到一片叶子。\n每个向量都有 4,096 个数。')
bottom('LoCoMo 实测每段平均 3.7 句、56.4 个 Token。满长时，96 个位置压成 24 个。')
note('切块上限为 96 个 Token，为结束符预留一个位置后，编码与还原目标最多含 95 个正文 Token。门控先读取由 MSC 训练集统计的词频信息，再在段内标准化，使用可学习的缩放和偏置，经 Sigmoid 得到 0 到 1 的门值。门值决定保留多少词向量，其余部分由可学习的空白向量补足。\n实现见 filter_chunk.py、models.py、locomo.jsonl，使用 LLaDA 本地分词器复核平均长度。')
base(6,'把八段话合成一个根，怎样给每段都留位置？','02    /    方法',2)
txt(44,120,876,31,'先按话题相似度配对，时间近的略微优先。每一对里，早发生的放左边。',18,I,True)
txt(45,169,398,27,'三次合并，每层的向量大小不变',16,T,True)
tree(47,236,373,157)
for i,(txtv,y) in enumerate([('1 个根',235),('2 组',286),('4 对',340),('8 段',393)]):txt(417,y-10,51,21,txtv,12,G,True)
line(476,171,476,426,L)
txt(504,167,400,32,'每次合并，左右两边各取前 2048 维',17,T,True)
for j,(tag,items,colours) in enumerate([('左边',['A₁','A₂','A₃','A₄'],[B,B,S,S]),('右边',['B₁','B₂','B₃','B₄'],[PALE,PALE,S,S]),('父节点',['A₁','B₁','A₂','B₂'],[B,PALE,B,PALE])]):
    y=210+j*44
    txt(505,y,68,33,tag,14,I,True)
    for m,(v,fill) in enumerate(zip(items,colours)):
        label(576+m*81,y,73,34,v,17,fill, T if fill==B else O if fill==PALE else '9BABAE')
txt(504,348,413,26,'图里用 4 个位置示意。左边写偶数位，右边写奇数位。',13,G)
txt(504,379,415,49,'再用两层 MLP 学习修正量，叠加到合并结果上。\n输入 8192 维，中间 1024 维，输出 4096 维。',14,I,spacing=1.43)
bottom('SVD 按能量排序后，前 512 维占 83.92%。三层交错合并后，每段保留 512 个主方向。')
note('先用 MSC 训练集的 119,020 片冻结叶子估计每个位置的均值，再随机抽取 16,384 个中心化槽做 SVD。按方差从大到小排列主方向。每个节点先投影，交错存储，再投回原坐标。交错主干上，8 × 512 = 4096。每段都有位置，但高频信息仍有损失，不能保证每个名字都保留。\n实测前 512 维能量占比 83.9199%。来自 subspace.json 及 models.py。')
base(7,'问题来了，先选分支，再拆回相关的两段话','02    /    方法',3)
txt(44,119,866,34,'例题    Melanie 怎么看 Caroline 决定收养孩子这件事？',19,I,True)
box(44,169,416,257,D,9)
txt(66,186,361,25,'一个节点，九个角度看主题',16,W,True)
label(68,229,365,33,'整体主题向量',15,MINT,D)
for i in range(8):
    label(68+46*i,274,42,35,str(i+1),14,OR if i==4 else DK,D if i==4 else W)
txt(68,320,365,23,'8 组分量，每组 512 维',14,COLD,False,'c')
line(250,349,250,369,OR,2,True)
txt(61,375,382,32,'问题与哪个主题最像，就用哪个分数',16,OR,True,'c')
point(487,167,430,'先比较九个主题','整体向量加上按固定间隔抽出的八组分量，\n分别与问题比较，取最高分。','1')
point(487,258,430,'沿高分分支往下拆','按奇偶位置分开，缺少的维度先填零。\n再用四轮 Attention 和 MLP 补细节。','2')
point(487,350,430,'最多向下拆三层','中间层最多保留四个候选，最后选两片叶子。\n联合回忆时，再取同一个父节点下的另一片。','3')
bottom('基础检索读两段，联合回忆去重后最多读四段。每段只带自己的日期。')
note('问题语义和训练时的路由目标都减去同一个 MSC 训练均值再归一化。节点先把 24 个槽按位置去均值，再池化、投影；整体加八组分量一共得到九个单位向量。图中橙色只表示一次示例匹配。每层的分裂器有四步独立参数，生成的是估计值。联合回忆有可能增加提供给答题模型的文字量。')

def canvas_gif():
    frames=[];dur=[]
    def draw(t):
        im=Image.new('RGB',(1092,588),'#'+D)
        d=ImageDraw.Draw(im)
        def words(x,y,text,size,color='FFFFFF',bold=False):
            d.text((x,y),text,font=font(size//4,bold),fill='#'+color,anchor='lm')
        words(48,58,'整段能看见，每次只填一小块',40,MINT,True)
        words(48,121,'示例   /   预计长度 44 个 Token，含结束符',28,COLD)
        filled=(min(t,8)*2,min(8,max(0,t-8))*2,max(0,t-16)*12//8)
        for j in range(3):
            y=169+j*86
            words(48,y+27,'第 '+str(j+1)+' 块',28,W,True)
            order = ((1,11,5,14,7,3,12,9,2,6,8,0,13,4,10,15),
                     (12,4,7,10,3,1,14,6,9,11,5,8,0,13,2,15),
                     (4,9,1,6,2,8,0,10,5,7,3,11))[j]
            done = set(order[:filled[j]])
            for i in range(16):
                x=199+52*i
                colr='34545D' if 16*j+i>=44 else MINT if i in done else '446B74'
                d.rounded_rectangle((x,y,x+42,y+53),7,fill='#'+colr)
                if 16*j+i==43 and t==24:words(x+4,y+26,'止',28,D,True)
                elif i in done:d.line((x+11,y+26,x+30,y+26),fill='#'+T,width=5)
                elif 16*j+i<44:d.ellipse((x+17,y+23,x+25,y+31),fill='#'+COLD)
        words(49,461,'已填 '+str(sum(filled))+' / 44',32,MINT,True)
        words(350,461,'浅绿表示已填。块内先填最有把握的位置。',28,COLD)
        words(48,530,'预计长度的前 80% 禁止结束，本例前 35 个位置都不能停。',28,W)
        return im
    for j in [24]+list(range(24)):
        frames.append(draw(j));dur.append(2400 if j==24 else 1000 if j in (0,8,16) else 240)
    p=out/'全长画布演示.gif'
    frames[0].save(p,save_all=True,append_images=frames[1:],loop=0,duration=dur,disposal=1)
    return p
base(8,'先估计整段长度，再分八步填词','02    /    方法',4)
txt(44,119,877,34,'如果只给模型看前 16 个空位，它可能写完第一句就停，漏掉后面的事实。',18,I,True)
slide.shapes.add_picture(str(canvas_gif()),Pt(44),Pt(174),width=Pt(454),height=Pt(245))
point(522,168,396,'先估长度，给后半段留好位置','用约 106 万个参数的小网络预测长度。\n每轮看完整的 96 个位置，遮住多余部分。')
point(522,257,396,'每 16 个位置分八轮填完','冻结的 LLaDA-8B 同时参考左右两边。\n每轮先填把握大的词，再补剩下的空位。')
point(522,345,396,'关掉编码用的 LoRA','还原时只用原来的扩散模型。把生成的文字\n和各段日期交给 Qwen2.5-7B 回答。')
bottom('子块按从左到右的顺序处理。每个子块里，词可以从不同位置开始填。')
note('放映时左侧动画循环展示 44 个有效位置。每个子块里出现的顺序是示意。模型每轮实际输入包含 96 个目标位置，图中省略后面未使用的 48 个。前两个子块各 16 个，末块只有 12 个，八轮配额按有效长度分。预测头为 4096 → 256 → 1，含归一化和偏置共 1,057,281 个参数。\n生成从高置信度位置开始，具体先出现什么词由模型决定。没有单独做逐词生成模型的对照。')
base(9,'离线分两阶段训练，上线后只更新记忆','02    /    训练与写入')
for i,(n,tag,sub,body) in enumerate([
('2,400 步','第一阶段','学会压缩一段话','遮住部分或全部原文，让模型\n根据记忆向量把词猜回来。\n\n训练编码 LoRA 和词权重。\n实词与寒暄词的训练权重\n最大相差 40 倍。'),
('2,000 步','第二阶段','学会合并、拆解和检索','固定编码器。八段话合三层，\n再拆三层，对比前后的向量。\n\n让问题和相关片段更匹配，\n同时学习预测长度。\n摘要单独训练。'),
('0 次微调','上线后','来一段，写一段','模型参数全部锁住。\n新对话只做前向计算。\n\n找到有空间的相近分支，\n只重算受影响的节点。\n需要时新建一棵树。')]):
    x=44+i*299
    if i==2:box(x-9,127,284,301,D,9)
    txt(x+10,142,251,23,tag,14,T if i!=2 else MINT,True)
    txt(x+10,175,249,47,n,29,I if i!=2 else W,True)
    txt(x+10,230,253,29,sub,17,T if i!=2 else MINT,True)
    txt(x+10,268,255,145,body,15,I if i!=2 else W,spacing=1.44)
    if i==0:line(326,141,326,418,L)
bottom('两阶段都只用 MSC 训练。本轮直接复用第一阶段权重，重新训练第二阶段。')
note('第一阶段还会给同一段话加上寒暄，鼓励两次编码结果接近。训练中 Token 的原始权重范围为 0.05 至 2.00，40 倍是极值比，并非所有人名都固定加权 40 倍。\n第二阶段树模块只用向量误差和余弦距离，长度头用真实有效长度监督。第二阶段的 2,000 次迭代约 5.1 分钟，连同加载、预计算、拟合和验证，整个训练阶段用时约 61.7 分钟。数据见 training.csv、status.json、phaseA_reuse.json。')
base(10,'从压缩到还原，三项检查分别测什么？','03    /    实验设置与模块验证')
txt(45,113,871,28,'训练用 MSC 的 11.9 万段对话。测试用 LoCoMo 的 10 段长对话，共 13,536 句、3,682 个片段。',15.5,I,True)
txt(45,141,874,25,'1,974 道有效题统一由冻结的 Qwen2.5-7B-Instruct 作答，温度为 0。训练不使用 LoCoMo。',14,G)
line(44,176,916,176,L)
txt(46,185,862,28,'①  切块后保留 99.98% 的标注证据。LoCoMo 上，实词的平均权重是寒暄词的 4.25 倍。',16,T,True)
txt(44,228,340,28,'②  从树根拆回叶子',17,I,True)
txt(409,228,507,28,'③  根据叶子向量还原文字',17,I,True)
chart('tree_validation.png',44,265,347,158)
chart('canvas_comparison.png',409,265,507,158)
txt(44,430,351,54,'从一轮改为四轮，相似度从 0.9547 升到 0.9586。\n用原段落检索，前两名命中率为 99.08%。',14,I,True,spacing=1.44)
txt(409,430,506,54,'预测长度平均差 1.22 个 Token。在 200 段验证文本上，\n文字重合度 ROUGE-L 从 40.36% 提高到 74.01%。',14,I,True,spacing=1.44)
note('左图和右图分别是本次真实产物 tree_validation.png、canvas_comparison.png。左图使用 MSC 验证集。完整八叶树共 2,400 片叶子，单步与四步余弦分别为 0.9547 与 0.9586。原块自检索覆盖 253 段会话、3,374 个查询，不同于用户拿短问题找证据。\n右图比较同一批 MSC 原叶子的旧版与新版。短、中、长三组的还原 ROUGE-L 为 87.99%、80.55%、58.70%。恢复叶子长度误差 1.34。LoCoMo 过滤保留 8,063 / 8,065 次标注证据，实词与寒暄门控均值分别为 0.7615 与 0.1792。')
base(11,'只读两段，八步比一步的问答 F1 相对提高 60.2%','03    /    LoCoMo 问答对比')
txt(44,113,874,27,'同一批记忆的 F1 从 4.20% 升到 6.74%。分数只算 1,529 道事实题，另 445 道题单独评估拒答。',14.5,G)
txt(44,153,412,28,'补读兄弟节点后，比较 1、2、4、8 步',16,T,True)
txt(502,153,415,28,'固定八步还原，增加合并深度',16,T,True)
chart('fig1_diffusion_steps_curve.png',44,189,422,196)
chart('fig2_compression_depth_tradeoff.png',494,189,422,196)
txt(45,385,433,45,'看橙线，联合回忆的 F1 逐步提高。\n5.09%  →  7.92%  →  8.36%  →  8.64%',14,I,True,spacing=1.42)
txt(499,385,417,45,'位置压缩比从 8 倍增到 16 倍、32 倍。\n联合回忆 F1 从 9.90% 降到 9.29%、8.64%。',14,I,True,spacing=1.42)
box(44,439,872,52,B,5)
txt(56,440,850,48,'三层树下，按时间配对得 5.98%，按话题配对得 6.74%，再补读兄弟得 8.64%。\n相比按时间配对，完整方案相对提高 44.5%，但也多读了文字。',14,T,True,'c',1.43)
note('F1 看的是回答与参考答案重合了多少词，同时考虑答多与答漏。标题比较组 3 和组 4，只改生成步数，1,974 题的基础叶子向量逐题一致。提升 2.53 个百分点，相对提升 60.2%。左图则是组 5 的步数对比，蓝线为语义相似度，橙线为问答 F1。右图分别显示联合回忆、话题树与时间树。\n组 4 对组 2 的 95% 区间为 −0.03 至 +1.76 个百分点，尚不能确认单独换成话题配对就有提升。组 5 对组 4 提升 1.91 个百分点。未压缩原文检索 F1 为 18.14%。另一次流式实验共 3,682 次写入，均值 47.1 ms，P95 为 67.5 ms。\n原图见 fig1_diffusion_steps_curve.png、fig2_compression_depth_tradeoff.png。')

base(12,'Melanie 怎么看 Caroline 决定收养孩子这件事？','03    /    真实案例     ·     LoCoMo   c00_q089')
txt(45,113,870,33,'把各小块同一轮填出的词放在一起看。先出现人名和几个词，随后才出现完整的短语。',16,I,True)
txt(45,159,310,26,'前几轮摘录   ·   省略号代表未填或省去的词',12,G,True)
line(64,208,64,353,L,2)
for i,(step,t) in enumerate([(1,'Caroline … child … Mel …\nCaroline … step'),(2,'Melanie … group … attended …\nCaroline … this step'),(4,'a big decision … a child.\n… /assistance group I attended …')]):
    y=199+i*67
    circ(64,y+15,16,T);txt(48,y-2,32,31,str(step),15,W,True,'c')
    txt(92,y-6,253,51,t,14,I,False,'l',1.45,face='DejaVu Sans')
box(358,155,558,234,D,8)
txt(378,166,518,26,'第 8 轮   /   模型还原的整段文字，保留原样',14,MINT,True)
for i,para in enumerate(case['step8'].splitlines()):
    text='\n'.join(textwrap.wrap(para,width=64,break_long_words=False,break_on_hyphens=False))
    txt(378,196+59*i,520,54,text,14,OR if i==1 else W,False,'l',1.36,'DejaVu Sans')
txt(44,405,870,32,'Qwen 的回答大意是，Melanie 支持这个决定，也为 Caroline 的勇气感到骄傲。',16,T,True)
txt(44,441,870,45,'回答抓住了态度，但漏了“她会是个好妈妈”。橙色这句也认错了人。原文里，去过收养互助小组的\n是 Caroline，模型却把这句话放在了 Melanie 名下。',14.5,I,spacing=1.41)
note('这道题来自 cases.csv 的 c00_q089。左边是实际词片段，右边保留生成时的语法和标点错误。该题词级 F1 为 24.24%，不能算完整答对。\n原问题\n'+case['question']+'\n对应的原始对话\n'+json.loads(case['original'])[1]+'\n'+'\n'.join('第 '+str(i)+' 轮\n'+case['step'+str(i)] for i in (1,2,4,8))+'\n实际回答\n'+case['prediction']+'\n参考答案\n'+case['gold'])
base(13,'下一步，先找全证据，再分清谁说了什么','04    /    不足与下一步工作')
box(44,128,370,310,D,10)
txt(65,146,333,31,'联合回忆   /   1,529 道事实题',15,MINT,True)
txt(62,181,330,68,f'{miss/len(facts):.1%}',44,W,True)
txt(65,254,326,28,'有 1,179 道题没找到任何标注证据',17,W,True)
line(65,301,392,301,'51717A')
for i,(a,b,c) in enumerate([('','证据召回率','问答 F1'),('联合回忆','14.90%','8.64%'),('检索原文','30.49%','18.14%')]):
    y=311+i*37
    for j,(v,x,w) in enumerate([(a,65,94),(b,162,115),(c,286,104)]):
        txt(x,y,w,30,v,13.5 if not i else 16,COLD if not i else MINT if i==1 else W,True,'l' if j==0 else 'r')
point(440,132,476,'漏掉了哪几段？','现在先找两段，再补读同一对里的另一段。平均给答题模型\n166 个英文词，原文检索组有 384 个词。','1')
txt(482,222,435,56,'用 BGE-M3 教模型找相关分支。按题目选 2 到 6 段，\n先去重，再用相同的总词数比较两种方法。',14.5,T,True,spacing=1.43)
line(441,291,916,291,L)
point(440,303,476,'谁说了这句话？','两个人轮流插话时，模型有时会把一句话记到对方名下。','2')
txt(482,372,435,57,'给说话人留固定位置，单独统计名字写反的比例。\n再试着把根摘要和详细对话一起交给答题模型。',14.5,T,True,spacing=1.43)
txt(44,451,874,43,'两组的 F1 ÷ 证据召回率分别为 0.580 和 0.595。前者是后者的 97.5%，这个比值不能当作原文还原率。',14,G,True)
note('对 per_query.csv 的组 5 统计，1,529 道事实题中有 1,179 道证据召回为 0。两组平均词数按回忆文本含日期、按空白分词计算。原文检索组用语义匹配选未压缩的片段，仍有可能找错。召回率与 F1 汇总口径有差异，这两个均值的比值不等同于找对证据后的条件正确率。\n计划先固定解码器和阅读字数，比较检索方法，再分别验证说话人位置和根摘要的效果。这里是后续实验计划，尚无结果。')
for k in range(3,8):
    for shape in prs.slides[k].shapes:
        if not shape.has_text_frame:continue
        name=shape.text
        for m,term in enumerate(['单段压缩','合并存根','检索拆解','扩散还原']):
            if (k==3 and name==term) or (k>3 and name==str(m+1)+'  '+('压缩' if m==0 else term)):
                shape.click_action.target_slide=prs.slides[m+4] if k!=m+4 else prs.slides[3]
assert len(prs.slides)==13
target=out/'长对话记忆系统_研究汇报.pptx'
prs.save(target)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    media={hashlib.sha256(z.read(m)).hexdigest() for m in z.namelist() if m.startswith('ppt/media/')}
    for n in ('tree_validation','canvas_comparison','fig1_diffusion_steps_curve','fig2_compression_depth_tradeoff'):
        assert hashes['figures/'+n+'.png'] in media
    assert len([m for m in z.namelist() if re.fullmatch(r'ppt/notesSlides/notesSlide\d+\.xml',m)])==13
    assert hashlib.sha256((out/'全长画布演示.gif').read_bytes()).hexdigest() in media
print(target)

