# 多句叶子的逐槽盲解码

LoCoMo，语义树，Cold-Diff 12L，K = 20，无引导。每种块长按原文是否含数字、专名数、文本长度依次排序，取前四块。仅在生成后做一对一匹配。槽位由模型输出与空向量的相似度判断。空白输出及多生成的句子均保留。

## 叶子 3842 · 2 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | Matthew: I'm good. You know? |
| 2 | Dave: That's great, can't wait for you to return from your trip. | Stephen: I am. |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | Kathryn: I'm fine; so are you? |
| 2 | Dave: That's great, can't wait for you to return from your trip. | Stephen: I am |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | It's been cranky now. |
| 2 | Dave: That's great, can't wait for you to return from your trip. | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | Annie: You can get some shit up in the air! |
| 2 | Dave: That's great, can't wait for you to return from your trip. | ER: Yeah. They've got it and I've got it and I've got it and I've got it and I've got it and I've got it and I've got it and I've got it and I've got it and I've got it |
| 3 | （额外输出） | Jerry: Yeah . I 'm good you 've got to be |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | We're gonna get to go off for a good time when it's gone! |
| 2 | Dave: That's great, can't wait for you to return from your trip. | Harvey: I've been wanting that since you can't wait to get to work. |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | Kevin: I'm going to be on a nice trip for the weekend. |
| 2 | Dave: That's great, can't wait for you to return from your trip. | （未生成） |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | Kevin: I'm going to be in some place for the next one. |
| 2 | Dave: That's great, can't wait for you to return from your trip. | （未生成） |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | I'll be in Japan for a few months and then go for Boston! I can't wait! |
| 2 | Dave: That's great, can't wait for you to return from your trip. | Kevin: I'm looking forward to seeing your. |

## 叶子 1126 · 2 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | Patrick: I'm cool too. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Stephen: I am. |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | Kathryn: It's fine, so are you. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Stephen: I am |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | TED: I'm kidding it is sad now. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Stephen: I'm pretty cool now |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | Annie: It's gonna be good to get a lot of fun. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Carrie: Yeah. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry |
| 3 | （额外输出） | Andrea: Yeah. It's good to be here. |
| 4 | （额外输出） | I 'm: well I 'm seeing |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | ANNA: It's easy to be mad. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Jerry: Yeah. You know, I'm gonna be in the same boat as you and I'm gonna be in the same boat as you and I'm gonna be in the same boat as you and I'm gonna be in the same boat as you and I'm gonna be in the same |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | Nate: You're gonna like to be in the middle of it. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Yeah! Don't expect me to have any. |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | Nate: I like the little ones to be so they're important. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Yeah! Nate: Thank you. I've got to be able to get my hands on a few of them. |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I really reccomend having something like these little guys for times of stress. | Nate: Thank you. I'd recommend these are like little ones but they both have great stresses. |
| 2 | Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Nice idea, Nate. I'll think about it and maybe get my own pets soon if I can find one that I'm not allergic to. |

## 叶子 3036 · 2 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Matthew: I'm happy. How are you? |
| 2 | Jolene: Sorry about your loss, Deb. | Stephen: I am. |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Kathryn: It's fine. So are you? |
| 2 | Jolene: Sorry about your loss, Deb. | Stephen: I am |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Katherine: I'm thrilled. It's all right. |
| 2 | Jolene: Sorry about your loss, Deb. | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | JOHN: I'm working in a store nearby. |
| 2 | Jolene: Sorry about your loss, Deb. | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Deborah: I'm able to one day be happy. |
| 2 | Jolene: Sorry about your loss, Deb. | Debra: I'm gonna like my mom and I'm gonna like my mom and I'm gonna like my mom and I'm gonna like my mom and I'm gonna like my mom and I'm gonna like my mom and I'm gonna like my mom and I'm gonna |
| 3 | （额外输出） | Julie: Yeah? You know, I'm gonna be in here for a week. |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Deborah: It's my home and it's my home. |
| 2 | Jolene: Sorry about your loss, Deb. | Deborah: It's my home and I love it. |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Deborah: Our last week was one fun event. |
| 2 | Jolene: Sorry about your loss, Deb. | Deborah: It was my life. |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: This is our last photo together. | Deborah: We're the last week we saw together. |
| 2 | Jolene: Sorry about your loss, Deb. | Debrie: Sorry for your loss, Deb. |

## 叶子 601 · 2 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | Stephen: I am. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | I'm fine. That's cool, so how are you? |
| 2 | Maria: Wow John, it really made a difference for schools and students! | Stephen: I am |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | Katherine: I'm kidding it's pretty rough as hell. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | Joseph: I'm working in a department store at a nearby. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: I'm gonna do some work for me. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | Jerry: Yeah. You know? |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: Yeah. It's fun to have, it makes for a nice environment. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | John: I like to use science and it helps me. |
| 3 | （额外输出） | Wow, wow that's really wow wow wow wow, wow wow, wow wow, wow wow, wow wow, wow wow, wow wow, wow Wow, wow Wow, wow Wow, wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow Wow |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: I did develop and improve education and social infrastructure in our community. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | John: I love people doing this. I love people doing this. I love people doing this. |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: I saw, it enabled needed improvements and learning, the unsafe environment and infrastructure became more dangerous for our neighbors. |
| 2 | Maria: Wow John, it really made a difference for schools and students! | John: I don't want future generations John to go through this, so I think school and institutions and schools should be properly funded. |

## 叶子 336 · 3 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Patrick: I'm cool. You know? |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | Stephen: I am. |
| 3 | Gina: What business are you thinking of? | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | I'm okay. It's cool, so are you. |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | Stephen: I am |
| 3 | Gina: What business are you thinking of? | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | ME: It's been crappy. |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | （未生成） |
| 3 | Gina: What business are you thinking of? | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | ! I should be able to do it!!!!!!!!!!!! |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | Andrew: It's I can't wait to be with me and I'm able to be here and I'm able to be here and I'm able to be here and I'm able to be here and I'm able to be here and I'm able to be here and |
| 3 | Gina: What business are you thinking of? | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | John: I'm a going to be in a job store that's open. |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | JK: Yeah. I'm having it out for me. |
| 3 | Gina: What business are you thinking of? | ♪ I 'm gonna have to do something |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | John: You know what! I wish I could do it! I wish I could do it! I wish I could do it! |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | （未生成） |
| 3 | Gina: What business are you thinking of? | （未生成） |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Jon: I lost my job as a dancer Jon, but, I mean it's great to start something similar. |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | Gee, unfortunately, did I get you into this job? |
| 3 | Gina: What business are you thinking of? | （未生成） |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Jon: Sorry about your job, Jon, but starting your own business sounds like a great job! |
| 2 | Gina: Unfortunately, I also lost my job at Door Dash this month. | Gina: Unfortunately, I also lost my job at Door Dash this month. |
| 3 | Gina: What business are you thinking of? | Gina: What business are you thinking of? |

## 叶子 1122 · 3 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Patrick: I'm cool. You know? |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | Stephen: I am. |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Anna: I'm fine it's okay. How about you are. |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | Stephen: I am |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Katherine: I'm thrilled. It's all right. |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | （未生成） |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Anne: It's gonna be good to get it all done. |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | Carrie: Yeah. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | Andrea: Yeah. It's good to be here. |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Joe: It's been put in a few blocks of shit that's gonna be pretty much off. |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | # I 'm |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | ♪ I like ♪ ♪ I like ♪ |
| 4 | （额外输出） | ♪ I 'm |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Joe: It's awesome I got it! |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | I love it! classic! |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | （未生成） |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Nate: It's going crazy nervous, for me about it. |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | ! I'm getting it! They're happy! |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | （未生成） |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Nate! Are you having any new emotions for, excitement for this project? |
| 2 | Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | Now I'm gonna submit it to some film festivals and hopefully (make) producers and directors check it out: here's hope! |
| 3 | Nate: Congrats, Joanna! That sounds like a wild experience. | Congratulations, Joanna! That sounds like a wild experience. |

## 叶子 3843 · 3 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | Matthew: I'm cool. |
| 2 | Dave: Have you been there before? | Stephen: I am. |
| 3 | Calvin: No, I've never been in that park. | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | Stephen: I am in pain? |
| 2 | Dave: Have you been there before? | Stephen: You |
| 3 | Calvin: No, I've never been in that park. | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | I'm: is cool. I'm: is cool. |
| 2 | Dave: Have you been there before? | （未生成） |
| 3 | Calvin: No, I've never been in that park. | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | I: Work in a department store in a downtown mall. |
| 2 | Dave: Have you been there before? | （未生成） |
| 3 | Calvin: No, I've never been in that park. | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | KEVIN: I'm going to go see a lot of people. |
| 2 | Dave: Have you been there before? | Jerry: Yeah. You know, I'm gonna be in the middle of it. |
| 3 | Calvin: No, I've never been in that park. | Carrie: Yeah. It's not like I'm gonna be able |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | Kevin: I'm going to be on a good trip for the weekend. |
| 2 | Dave: Have you been there before? | （未生成） |
| 3 | Calvin: No, I've never been in that park. | （未生成） |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | Calvin: I'm gonna take a break in a cool place. A cool down. |
| 2 | Dave: Have you been there before? | Have you ever been there? |
| 3 | Calvin: No, I've never been in that park. | Kevin: No, I haven't ever been to that. |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Dave: I've been spending lots of time at this beautiful park lately - so calming. | Dave: I've been spending a lot of time at this cool spot. Soothing. |
| 2 | Dave: Have you been there before? | Dave: Have you been there before? |
| 3 | Calvin: No, I've never been in that park. | Calvin: No, I've never been in that park. |

## 叶子 344 · 3 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Matthew: I'm cool too. |
| 2 | Gina: It was an awesome feeling of accomplishment! | Stephen: I am. |
| 3 | Jon: Wow! Winning first place is amazing! | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Kathryn: It's fine. So are you? |
| 2 | Gina: It was an awesome feeling of accomplishment! | Stephen: I am |
| 3 | Jon: Wow! Winning first place is amazing! | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Angela: It's been a bit of a mess. |
| 2 | Gina: It was an awesome feeling of accomplishment! | （未生成） |
| 3 | Jon: Wow! Winning first place is amazing! | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | JW: I'm working in a department store at a townhouse. |
| 2 | Gina: It was an awesome feeling of accomplishment! | （未生成） |
| 3 | Jon: Wow! Winning first place is amazing! | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | ! I must be doing it!!!!!!!!!!!! |
| 2 | Gina: It was an awesome feeling of accomplishment! | Christine: Oh! I like it, I am happy! |
| 3 | Jon: Wow! Winning first place is amazing! | Anthony: Yes, that is a good thing! |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Jean: I did dance dancing at my dance. |
| 2 | Gina: It was an awesome feeling of accomplishment! | Christina: It's a show. You know, it's a show. |
| 3 | Jon: Wow! Winning first place is amazing! | Jon: You have any project in mind? |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Dan: I dance dance dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance dancers dance |
| 2 | Gina: It was an awesome feeling of accomplishment! | Gene! It was an amazing show! |
| 3 | Jon: Wow! Winning first place is amazing! | Megan: It's very exciting. |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Gina: Yeah. I'm in some dance and those are pictures. When my dancing group got first place at a regional competition in a year ago. |
| 2 | Gina: It was an awesome feeling of accomplishment! | Jon: It was an amazing feeling on the stage of accomplishment! |
| 3 | Jon: Wow! Winning first place is amazing! | Jon: I'm-I'm eager to share the first tier in other people. |

## 叶子 2045 · 4 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Stephen: I am. |
| 2 | Audrey: I've had them for 3 years! | （未生成） |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | （未生成） |
| 4 | Audrey: I can't live without my little ones! | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Patrick: It's cool; I'm all right. |
| 2 | Audrey: I've had them for 3 years! | Stephen: I am |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | （未生成） |
| 4 | Audrey: I can't live without my little ones! | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | ME: It's been a little messy. |
| 2 | Audrey: I've had them for 3 years! | （未生成） |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | （未生成） |
| 4 | Audrey: I can't live without my little ones! | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Eve: I live in a store in a town nearby. |
| 2 | Audrey: I've had them for 3 years! | （未生成） |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | （未生成） |
| 4 | Audrey: I can't live without my little ones! | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: You know? You know? |
| 2 | Audrey: I've had them for 3 years! | （未生成） |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | （未生成） |
| 4 | Audrey: I can't live without my little ones! | （未生成） |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: You're cool they're like dogs! |
| 2 | Audrey: I've had them for 3 years! | Andrew: I'm dogs all over the place. |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | Andrew: It's nice to have great things. |
| 4 | Audrey: I can't live without my little ones! | Audrey: We are lovers!! |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: Nice. What's your name? |
| 2 | Audrey: I've had them for 3 years! | Andrew: It's been for what? 3 years? |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | Uh. hello. my name is pete andrew. my name is freddy. |
| 4 | Audrey: I can't live without my little ones! | Audrey! I can see them with the new ones!!!! |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: How cute. What are your names, and how long have you had them? |
| 2 | Audrey: I've had them for 3 years! | Audrey: I've had them for 3 years! |
| 3 | Audrey: Their names are Pepper, Precious and Panda. | Their names are: Pepper, Precious and Panda. |
| 4 | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! |

## 叶子 1124 · 4 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Stephen: I am. |
| 2 | Joanna: Awww! How long have you had them? | （未生成） |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | （未生成） |
| 4 | Joanna: They sure lookl like they do! Adorable! | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Stephen: You're in a lot of pain? |
| 2 | Joanna: Awww! How long have you had them? | Stephen: I am |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | （未生成） |
| 4 | Joanna: They sure lookl like they do! Adorable! | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Matthew: I'm kidding. It's all right. I'm kidding. It's all right. |
| 2 | Joanna: Awww! How long have you had them? | （未生成） |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | （未生成） |
| 4 | Joanna: They sure lookl like they do! Adorable! | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Joe: I'm working in a department store in a nearby mall. |
| 2 | Joanna: Awww! How long have you had them? | （未生成） |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | （未生成） |
| 4 | Joanna: They sure lookl like they do! Adorable! | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | NAY: It's easy to be crazy. It's easy to be crazy. |
| 2 | Joanna: Awww! How long have you had them? | （未生成） |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | （未生成） |
| 4 | Joanna: They sure lookl like they do! Adorable! | （未生成） |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nathan: Yeah. You know, I like to be around kids. |
| 2 | Joanna: Awww! How long have you had them? | Wow! Right! I like it! I have to say I love it! |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | Yeah. It's that bad, because it's taking them as a chance and different values. |
| 4 | Joanna: They sure lookl like they do! Adorable! | Yeah. Definitely they do. Looking for the nicest |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nate: I like the little ones to be that little ones when they're really nervous. |
| 2 | Joanna: Awww! How long have you had them? | Wow! Nice how you have some pets? |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | Joan: I've got it for three years and it brings me positive feedback and new opportunities! |
| 4 | Joanna: They sure lookl like they do! Adorable! | Yeah they sure do! Hope for the best! |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nate: Love nuts around and I want to keep them happy when things are important and I hate! |
| 2 | Joanna: Awww! How long have you had them? | How long have you gotten them mixed up? |
| 3 | Nate: I've had them for 3 years now and they bring me tons of joy! | JONA: I've got them for 3 years now and they lead to positive feedback and tons of new opportunities! |
| 4 | Joanna: They sure lookl like they do! Adorable! | Yeah, they certainly do hope for the best! |

## 叶子 3040 · 4 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Patrick: I'm cool with that. |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Stephen: I am. |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | （未生成） |
| 4 | Deborah: And what is special for you about your jewelry? | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Kathryn: It's fine. So are you? |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Stephen: I am |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | （未生成） |
| 4 | Deborah: And what is special for you about your jewelry? | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Anna: It's been pretty messy. |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | （未生成） |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | （未生成） |
| 4 | Deborah: And what is special for you about your jewelry? | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | JOHN: I'm working in a store at a neighborhood. |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Carrie: Yeah. It's having a little bit of a baby. |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | Jenny: Yeah. It's just that I have to |
| 4 | Deborah: And what is special for you about your jewelry? | ! I 'm good |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Jackie: It's a good one. It's a good one. |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Jerry: Yeah. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry. I'm sorry |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | （未生成） |
| 4 | Deborah: And what is special for you about your jewelry? | （未生成） |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Deborah: I have a good one. |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | JT: Yeah. It's my mom's house. |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | Jolena: It does have a special place in it that reminds me of you. |
| 4 | Deborah: And what is special for you about your jewelry? | DB: What's new for you? |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Jolene: There is a place close to the earth. |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Jolene: It's her I love to my mother, she loved it there. |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: I do have some here that reminds me of her. |
| 4 | Deborah: And what is special for you about your jewelry? | （未生成） |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Jolene: Do you have something to remember her by? | Do you have any to connect with her about? |
| 2 | Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Jolene: This pendant reminds me of my mother, she gave me it in 2010 in Paris. |
| 3 | Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. |
| 4 | Deborah: And what is special for you about your jewelry? | Deborah: And what is special for you about your jewelry? |

## 叶子 3046 · 4 句

### D = 8

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Patrick: I'm cool. You know? |
| 2 | Deborah: We looked at the family album. | Stephen: I am. |
| 3 | Deborah: Photos give me peace during difficult times. | （未生成） |
| 4 | Deborah: This is my parents' wedding in 1993. | （未生成） |

### D = 7

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Kathryn: It's okay. It's okay for me. It's okay for me. |
| 2 | Deborah: We looked at the family album. | Stephen: You |
| 3 | Deborah: Photos give me peace during difficult times. | （未生成） |
| 4 | Deborah: This is my parents' wedding in 1993. | （未生成） |

### D = 6

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Kathleen: I'm all right it's pretty rough. |
| 2 | Deborah: We looked at the family album. | （未生成） |
| 3 | Deborah: Photos give me peace during difficult times. | （未生成） |
| 4 | Deborah: This is my parents' wedding in 1993. | （未生成） |

### D = 5

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | ! I should be able to do it!!!!!!!! |
| 2 | Deborah: We looked at the family album. | （未生成） |
| 3 | Deborah: Photos give me peace during difficult times. | （未生成） |
| 4 | Deborah: This is my parents' wedding in 1993. | （未生成） |

### D = 4

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: You could've put on a cell phone to call anyone in Deborah's cell to tell them that Deborah's cell phone is in Deborah's cell to tell them that Deborah's cell is in Deborah's cell to tell them that Deborah's cell |
| 2 | Deborah: We looked at the family album. | I 'm: you like me to |
| 3 | Deborah: Photos give me peace during difficult times. | ♪ I 'm that for you |
| 4 | Deborah: This is my parents' wedding in 1993. | ♪ I 'm |

### D = 3

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: It's a good one to have. It's a good one to have. It's a good one to have. |
| 2 | Deborah: We looked at the family album. | Deborah: I'm trying to take with me the family. |
| 3 | Deborah: Photos give me peace during difficult times. | Deborah: What do you enjoy for the way? |
| 4 | Deborah: This is my parents' wedding in 1993. | Deborah: I'm happy with my life. |

### D = 2

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: It was happy to be together. It was great. |
| 2 | Deborah: We looked at the family album. | Deborah: It's the love and our parents were together for these years. |
| 3 | Deborah: Photos give me peace during difficult times. | （未生成） |
| 4 | Deborah: This is my parents' wedding in 1993. | （未生成） |

### D = 1

| 句序 | 原文 | SONAR 盲解码 |
| --- | --- | --- |
| 1 | Deborah: Even though it's hard, it's comforting to look back on the great memories. | Jolene: Though it is hard to lose a parent, it is comforting - it's back on the eyes on your own lives and the great ones. |
| 2 | Deborah: We looked at the family album. | Deborah: We looked at the family album. |
| 3 | Deborah: Photos give me peace during difficult times. | Deborah: Pictures give me peace in during difficult times. |
| 4 | Deborah: This is my parents' wedding in 1993. | Deborah: This is my parents' wedding in 1993. |
