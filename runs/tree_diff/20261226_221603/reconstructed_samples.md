# 同一段落在不同压缩深度的盲解码

完整保留 20261224_230542 的 12 个段落及顺序。模型从唯一根张量盲展开，随后按窗口内匹配的叶子展示 SONAR 文本。每个模型都使用自己的预测槽数。

## 叶子 3842

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | ! I'm gonna go to Boston for a couple of weeks! I'm gonna go to Boston and I'm gonna go to Boston and I'm gonna go to Boston and I'm gonna go to Boston and I'm gonna go to Boston and I'm gonna go to Boston and I | I'm gonna be in Boston for a few months to Jason and then I'm gonna be in Seattle! | I'm going to go to japan for a week and I'm going to go to james! i'm going to go to james! | I'll be in Boston for a couple of weeks in a few months and I'm going to Boston! |
| Dave: That's great, can't wait for you to return from your trip. | TED: It's awesome. I'm glad to be going for the trip. | That's awesome. I can't wait to see you off to your trip. | THAT'S great. Glad I'm waiting to go on your trip. | That's great, I can't wait to wait for you to come on your trip. |
| — | Carrie: | — | — | — |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | I'm gonna be going for a few months in Boston, so I'm gonna go to California! | I'm gonna be in Boston in a few months to go to Boston! Wait for me! | I'm going to be in Boston for a few months and I'm going to be in Boston for a few months and I'm going to be in Boston for a few months and I'm going to be in Boston for a few months and I'm going to be in Boston for a few | I'm going to be in Boston for a few months and then to Boston! I can't wait! |
| Dave: That's great, can't wait for you to return from your trip. | Dave: It's awesome, I'm glad to be off your trip. | That's great, I'm not looking forward to hearing you get back on your trip. | I'm great, it's great I'm excited to see you off to your trip. | Uh, it's great, I can't wait to hear about your return to your trip. |
| — | Marie: | — | — | — |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | I'm gonna be in Japan for a few months and then off to Boston! I can't wait! | I'm gonna be in Japan for a few months and then go to Boston! I can't wait! | I'm gonna be in Japan for a few months and then to Boston! I can't wait! | I'm gonna be in Japan for a few months and then on to Boston! I can't wait! |
| Dave: That's great, can't wait for you to return from your trip. | Dave: That's great, I can't wait to get off your trip. | That's great. I can't wait to wait for your trip back. | That's great, I can't wait to get off your trip. | That's great, I can't wait to get you off your trip. |
| — | Peter: | — | — | — |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Calvin: I'm gonna be in Japan for a few months then off to Boston! I can't wait! | I'm gonna be in Japan for a few months then on to Boston! I can't wait! | I'm gonna be in Japan for a few months then go to Boston! I can't wait! | I'm gonna be in Japan for a few months then on to Boston! I can't wait! | I'm gonna be in Japan for a few months then go to Boston! I can't wait! |
| Dave: That's great, can't wait for you to return from your trip. | Dave: That's great, can't wait for you to come back from your trip. | Dave: That's great, can't wait to hear you get back from your trip. | Dave: That's great, can't wait for you to come back from your trip. | Dave: That's great, can't wait for you to come back from your trip. |
| — | （空文本） | — | — | — |
| — | （空文本） | — | — | — |

## 叶子 1126

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I really reccomend having something like these little guys for times of stress. | NN: I'd like to have some cool things for people in the middle of the day. | I'm gonna need I need some for some crazy-assers in their time zone. | I'd like to think I could do some shit for them in the middle of the day. | I'd really need something for some nuts during the hectic times. |
| Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | NN: Yeah I hope not, I might get me some animal I'll have some more of this. | I'm thinking, if I could get myself some animal maybe I'll have some pets, though I can't get any. | Hey, that's awesome! I hope I can find some animal for me if I can get some new ones. | That's sweet. I'm gonna find if I have to find another pet if, if I ever find any hippie. |
| — | Carrie: | — | — | — |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I really reccomend having something like these little guys for times of stress. | Nate: I'd really like to take some forties on in a time-sensitive way. | I'm sure I'd really like something for guys in a bit of a stress period. | I'm sure I'd like a few things for kids in times of stress. | I really recommend this for kids to have moments of stress. |
| Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | NN: Yeah I'm gonna try it, I'll get me some animal sooner or later I can't get any more of it. | Yeah, I'll think if I can get some pet if I don't have any yet I can get some. | Hey! Nice. I'll think of getting some pets if I can't get any more. | Hey, I'll think about it if I can get some pet that I think I can get some pet that I think I can get some pet that I think I can get some pet that I think I can get some pet that I think I can get some pet that I think I can get some pet that |
| — | Marie: | — | — | — |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I really reccomend having something like these little guys for times of stress. | Nate: I really do recommend something like those for times of stress. | I'd really recommend getting something for guys like that for stress times. | I'm gonna really recommend something for those kind of times of stress. | I really recommend to have something like these guys for times of stress. |
| Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Gee, I'm thinking it, and I'll probably get myself some pets if I can't get any allergens. | Gee think about it, I'll maybe think of having some pet if I ever get any that I can't get jealous of. | Yeah, I'm thinking, and I'll maybe get myself some pets if I can't get any allergens for it. | Hey, I'm thinking, and I'll probably think about it and maybe get some pets if I'm not allergic to them. |
| — | Peter: | — | — | — |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I really reccomend having something like these little guys for times of stress. | Nate: I really recommend having something like these little guys for times of stress. | I really recommend having something like these little guys for times of stress. | Nate: I really recommend having something like these little guys for times of stress. | Nate: I really recommend having something like these little guys for times of stress. |
| Joanna: Good idea, Nate! I'll think about it and maybe get pets of my own soon if I can find any I'm not allergic to. | Gee, I'm thinking it and maybe get myself some pets soon if I can't have any that's allergic to. | Gee think about it and I'll maybe get myself some pets soon if I can't have any that's allergic to. | Gee, I'm thinking it and maybe get myself some pets soon if I can't have any that's allergic to. | Gee, I'm thinking it and maybe I'll get my own pets soon if I can find one that I'm not allergic to. |
| — | （空文本） | — | — | — |
| — | （空文本） | — | — | — |

## 叶子 3036

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: This is our last photo together. | Deborah: It's our first time. | Deborah: This is our first second photo together. | Deborah: That's the one our newest picture. | Deborah: This is our first single photo with us. |
| Jolene: Sorry about your loss, Deb. | I'm glad of your sorry. | Debbie: Sorry about your loss, Doe. | Deborah: Sorry about your. | — |
| — | Carrie: | — | — | — |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: This is our last photo together. | Deborah: That's our only photo together. | Deborah: This is our first photo together. | Deborah: That's our only picture together. | Deborah: This is our first photo together. |
| Jolene: Sorry about your loss, Deb. | Deb: I'm sorry about your, Deb. | I'm sorry about your loss, Deb. | Sorry for your loss, Deb. | I'm sorry about your loss, Deb. |
| — | Marie: | — | — | — |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: This is our last photo together. | Deborah: This is our last photo together. | Deborah: This is our last photo together. | Deborah: This is our last photo together. | Deborah: This is our last photo together. |
| Jolene: Sorry about your loss, Deb. | Deb: Sorry for your loss, Deb. | Depressed about your loss, Deb. | Debbie: Sorry for your loss, Deb. | Depressed for your loss, Deb. |
| — | Peter: | — | — | — |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: This is our last photo together. | Deborah: This is our last photo together. | Deborah: This is our last photo together. | Deborah: This is our last photo together. | Deborah: This is our last photo together. |
| Jolene: Sorry about your loss, Deb. | Deb: Sorry for your loss, Deb. | Apologies for your loss, Deb. | Sorry for your loss, Deb. | Deb: Sorry for your loss, Deb. |
| — | （空文本） | — | — | — |
| — | （空文本） | — | — | — |

## 叶子 601

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | George: Yes. You had to prepare for the day. | John: They had to well prepare the schools to give them better experience for the future. | John: You: It was making training in the field that became important and made it easier for the students to get a good education. | John: They had to in school to make to make more beautiful possibilities to make the environment safer in the course. |
| Maria: Wow John, it really made a difference for schools and students! | Maria: Wow! It was great that you were able to do it! | Maria: Wow, wow was great and made relations with the schools! | Maria: Wow, wow was great and about students to school! | Maria: Wow, it was and was really about things for the schools! |
| — | Carrie: | — | — | — |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: It did save preparation and make it easier and more reliable. | John: It's given them more time to refurbish and to make the learning and education more beneficial for the future. | John: They made it easy to prepare and it made the schooling and the environment safer for the students. | John: They made a costly repair of planning and made the studies more accessible and more innovative in the school. |
| Maria: Wow John, it really made a difference for schools and students! | Maria: Wow! It really was rewarding to schools and students! | Maria: Wow! wow really made a difference to schools and schools! | Maria: Wow! wow it was really helped schools of students! | Maria: Wow, Wow really made a difference to schools! |
| — | Marie: | — | — | — |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: It did repair the necessary improvements, it made learning and schooling safer and more modern for the student. | John: It allowed to make repairs and maintenance, to make the learning more modern and safe for students. | John: They made it possible to repair improvements, and it made learning and environment more secure for students. | John: It did repair possible repairs, make the study more modern and safe for students to be. |
| Maria: Wow John, it really made a difference for schools and students! | Maria: Wow Wow, it really did make for schools and students! | Maria: Wow, wow! Really made a difference to schools and students! | Maria: Wow wow, it really did make for schools and students! | Maria: Wow, John, it really made a difference for schools and students! |
| — | Peter: | — | — | — |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| John: It enabled needed repairs and renovations, making the learning environment safer and more modern for students. | John: It made possible the necessary repairs and renovations, making the learning environment safer and more modern for the students. | John: It allowed necessary repairs and renovations, making the learning environment safer and more modern for the students. | John: It did enable necessary repairs and renovations, making the learning environment safer and more modern for the students. | John: It allowed necessary repairs and renovations, making the learning environment safer and more modern for the students. |
| Maria: Wow John, it really made a difference for schools and students! | Maria: Wow John, it really made a difference for schools and students! | Maria: Wow John, it really made a difference for schools and students! | Maria: Wow John, it really made a difference for schools and students! | Maria: Wow John, it really made a difference for schools and students! |
| — | （空文本） | — | — | — |
| — | （空文本） | — | — | — |

## 叶子 336

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Jenna: Hey! Love your job sounds like it's not a problem! | Lisa: Sorry about your job doing, but it would look like a business! | Lisa: Hey, sorry your job sounds like it's a messy job. | Lisa: Sorry about your job as my friend, but starting business sounds great! |
| Gina: Unfortunately, I also lost my job at Door Dash this month. | Jenna: Yeah. Luckily I've got my job at the break bank already. | Lynda: Actually, I've sadly lost my job from the Dawn Baser in the end. | Lisa: Yeah, well, I finally had my job from the Mortgage on Tuesday as well. | Lisa: Well, I also, I actually lost my job from the Lancear on Saturday as well. |
| Gina: What business are you thinking of? | Jenna: What's a thing you're doing? | Lisa: What kind of business are you on? | Lisa: What kind of job are you thinking? | Lisa: What kind of business are you thinking? |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Gina: Glad about your job, but saying my job sounds great! | Lisa: Sorry about your job, but starting your own business sounds awesome! | Lisa: Glad about your job, but my job sounds great! | Lisa: What kind of business are you thinking of? |
| Gina: Unfortunately, I also lost my job at Door Dash this month. | Gina: Well, I unfortunately also lost my job at the Dawn Bar this afternoon. | Linda: Well, unfortunately I also lost my job at the Door Mash in June. | Linda: Well, unfortunately I also lost my job at the Dawn Dar on this day. | — |
| Gina: What business are you thinking of? | Gina: What kind of job are you thinking? | Lisa: What kind of business are you thinking of? | Lisa: What kind of business are you thinking about? | — |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Gina: Sorry about your job, but starting your own business sounds awesome! | Lisa: Sorry about your job, but starting your own business sounds awesome! | Lisa: Sorry about your job, but starting your own business sounds awesome! | Linda: Uh, unfortunately, I also lost my job at Door Dash this month. |
| Gina: Unfortunately, I also lost my job at Door Dash this month. | Gina: Well, unfortunately I also lost my job at the Door Dash this month. | Lina: Well, unfortunately I also lost my job at the Door Dash this summer. | Linda: Well, unfortunately I also lost my job at the Door Dash this month. | Lisa: What kind of business are you thinking of? |
| Gina: What business are you thinking of? | Gina: What kind of business are you thinking? | Lisa: What kind of business are you thinking of? | Lisa: What kind of business are you thinking? | — |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Gina: Sorry about your job Jon, but starting your own business sounds awesome! | Lisa: Sorry about your job Jon, but starting your own business sounds awesome! | Lisa: Sorry about your job Jon, but starting your own business sounds awesome! | Gina: Sorry about your job Jon, but starting your own business sounds awesome! |
| Gina: Unfortunately, I also lost my job at Door Dash this month. | Gina: Unfortunately, I also lost my job at Door Dash this month. | Gina: Unfortunately, I also lost my job at Door Darm this month. | Gina: Yeah, unfortunately, I also lost my job at Door Dash this month. | Gina: Unfortunately, I also lost my job at Door Dash this month. |
| Gina: What business are you thinking of? | Gina: What business are you thinking of? | Gina: What kind of business are you thinking of? | Gina: What kind of business are you thinking of? | Gina: What business are you thinking of? |
| — | （空文本） | — | — | — |

## 叶子 1122

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Jenny: I'm hollying up a lot of tension and I'm getting nervous. | Joan: I'm! Hunyane I've had the horrors of hunting and feel excited for life is on! | Joan: Hi! I have a thrill-filled feeling for time and I'm worried about it! | Joan: Hohly nugget! Excited about excitement and stress I'm alive. |
| Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | Joan: I'm gonna have to search for programs and see if they're worth it. | Joan: I'll get to go in for some reports and of course the research filmmakers and we'll let them check it out! | Joan: I'm gonna have to go check out a festival and they're gonna check out the show and I'm gonna check out the show and I'm gonna check out the show and I'm gonna check out the show and I'm gonna check out the show and I'm gonna | Joan: We'll go do a screening and and then we'll watch shows of the producers and we'll hope we'll get it! |
| Nate: Congrats, Joanna! That sounds like a wild experience. | Wow! Sounds like it's been a hell of a ride! | Joan: Yo, congratulations! That sounds like a wild adventure. | Wow! That sounds, you know? Seems like a wonderful thing. | Joan! Congratulations! That sounds like an adventurous thing. |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Natalie: I'm having a wow-full of nervousness and excitement for a while and worrying about it. | Joan: I'm feeling! a horny and nervous frenzy, of excitement over preparing for life is done. | Joan: I'm; I've got a frenzy-full feeling of some excitement over the years, I'm relieved about the process! | Joan: Uh! I feel a nervous and jittery and excitement of relief from the effort. I've done it. |
| Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | JO: I'm gonna go check out some festivals and get the producers to show up and hopefully they'll check it out! | Joan: I'll go put in to some newscast and hopefully producers will test it and they'll check it! | Joan: I'm gonna go check out a movie at the festival and see if the producers can get it and they'll be able to see it. | Io: I'll go get her to a filmcase and hopefully the producers and directors get to see them let's hope! |
| Nate: Congrats, Joanna! That sounds like a wild experience. | Wow! Sweetheart: That sounds like an awesome thing. | Joanne: Congratulations, that sounds like an wild experience. | Joanna: Gee, sounds like a wild thing. | Congratulations! Haha, that sounds like a wild adventure. |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Nate: I'm yow: I'm getting a nervousness, relief, excitement for the job, after the project. | Joan: I'm saying! I'm having a nervousness, anxiety, relief after the whole thing. I'm done for this. | Joan: I've got some nervousness and excitement, relief and a rush to finish this project. | Joan: I got a nervous feeling nervousness, relief, excitement after solving for this! |
| Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | Jo: I'm gonna go check out some film festivals and hope it gets producers and directors to watch! | Joan: I'm going to go get it to some festivals and hope the producers and the directors will check it out; let's check it out! | Io: I'm gonna go check it out for some film festivals and I'll be hoping producers and directors to check it out and he'll be seeing it! | Joan: I'll go see it at some film festivals and hopefully get producers and directors to watch it; I guarantee it! |
| Nate: Congrats, Joanna! That sounds like a wild experience. | Jabba! Congratulations! That sounds like a wild experience. | Joanne: Congratulations! That sounds like a wild experience. | Jowan! Congratulations! That sounds like a wild experience. | Congratulations, Joan! That sounds like a wild experience. |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Joanna: Woohoo, Nate! I'm feeling a rollercoaster of emotions - relief, excitement, some anxiety - over finishing this project. | Nate: I'm feeling a roller coaster of emotions, relief, excitement, over the end of this project. | Nina: I'm feeling like a roller coaster of emotions, ease, anxiety about this project. | Nina: Yo, Nate! I'm feeling a wave of emotions- relief, excitement, a relief after ending this project. | Yeah, I'm feeling a nervous rollercoaster of emotions - relief, excitement, a bit of anxiety after finishing this project. |
| Joanna: Now I'm gonna submit it to some film festivals and (hopefully) get producers and directors to check it out. Here's hoping! | JOBA: I'm going to submit it to some film festivals and hopefully producers and directors get to see it! Hopefully! | Joanna: Now I'm going to submit it to some film festivals and hopefully producers and directors get to check it! Let's hope! | Joanna: Now I'm going to submit it to some film festivals and hopefully producers and directors get to see it! Hopefully! | JOHNA: I'm going to submit it to some film festivals and hopefully get producers and directors to check it out: I'll expect it! |
| Nate: Congrats, Joanna! That sounds like a wild experience. | JOHN: Congratulations, Joanna! That sounds like a wild experience. | Congratulations, Joanna! That sounds like a wild experience. | Congratulations, Joanna! That sounds like a wild experience. | Congratulations, Joanna! That sounds like a wild experience. |
| — | （空文本） | — | — | — |

## 叶子 3843

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Dave: I've been spending lots of time at this beautiful park lately - so calming. | PD: I've been doing a lot of walking in a cool place lately. It's very fun. | Daniel: I've been taking a lot of time in the park lately, it's so cool. | Daniel: I've been getting a lot of recent space on tour, it's awfully cool. | Daniel: I've been seeing so much park recently, it's so relaxing. |
| Dave: Have you been there before? | You've ever been there? | You've been there before? | You've ever been there? | You've been there before? |
| Calvin: No, I've never been in that park. | HERON: No. I've never been to the park. | Kevin: No, I've never been to that park. | Kevin: No, I haven't been to that park. | Kevin: No. I've never been to that park. |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Dave: I've been spending lots of time at this beautiful park lately - so calming. | Dave: I've been spending a lot of time in this cool park lately. It's pretty relaxing. | Andrew: I've been spending a lot of good time in the park lately, it's so calm. | Andrew: I've been going a lot of the recent time in this park, it's very soothing. | Andrew: I've been going to such a nice park lately, it's so soothing. |
| Dave: Have you been there before? | You've been there before? | You've been there before? | Have you been there before? | Dave: Have you been there before? |
| Calvin: No, I've never been in that park. | Calvin: No. I've never been to that park. | Kevin: No, I've never been to that park. | Kevin: No, I've never been to that park. | Kevin: No. I've never been to that park. |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Dave: I've been spending lots of time at this beautiful park lately - so calming. | Dave: I've been spending a lot of time in this beautiful park lately, it's so calm. | Andrew: I've been spending a lot of time in a beautiful park lately. It's so relaxing. | Andrew: I've been going to a lot of this beautiful park lately, it's so calming. | Andrew: I've been spending a lot of time in this beautiful park lately, so calming. |
| Dave: Have you been there before? | Dave: Have you been there before? | Andrew: Have you been there before? | You've been there before? | Dave: Have you been there before? |
| Calvin: No, I've never been in that park. | Calvin: No, I've never been to that park. | Kevin: No, I've never been to that park. | Kevin: No, I've never been to that park. | Kevin: No, I've never been to that park. |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Dave: I've been spending lots of time at this beautiful park lately - so calming. | Dave: I've been spending a lot of time in this beautiful park lately. So calming. | Dave: I've been spending a lot of time in this beautiful park lately. So calming. | Dave: I've been spending a lot of time in this beautiful park lately. So calming. | Dave: I've been spending a lot of time in this beautiful park lately. So calming. |
| Dave: Have you been there before? | Dave: Have you been there before? | Dave: Have you been there before? | Dave: Have you been there before? | Dave: Have you been there before? |
| Calvin: No, I've never been in that park. | Calvin: No, I've never been to that park. | Calvin: No, I've never been to that park. | Calvin: No, I've never been to that park. | Calvin: No, I've never been to that park. |
| — | （空文本） | — | — | — |

## 叶子 344

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Gina: I used to like my favorite bands. I loved my favorite bands. I loved my favorite bands. | Lisa: It was a wonderful feeling accomplished! | Lisa: I liked to play some talented dance classes like the ones I had in my youth. When I was in my teens, I was in my teens and I was in my teens. | Lisa: It was a feel-good experience! |
| Gina: It was an awesome feeling of accomplishment! | Jenny: It was an awesome feeling to have done! | Jon: Wow! Winning is a great place! | Lisa: It was a wonderful feeling and accomplishment! | Jon: Wow! Winning a first place is awesome! |
| Jon: Wow! Winning first place is amazing! | John: Wow! It was great to be running! | — | John: Wow! A wonderful day! | — |
| — | Carrie: | — | — | — |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Gina: I used to enjoy some dance competitions at my favorite, but my favorite is the one I had in the first year of my life. | Lisa: I do like to organize some competitive dance competitions as well as junior ones. When I was in my teens, one of my favorites competitions was at the age of seven. | Lisa: I enjoyed some dance training at favorite competitions. When I was a kid, my favorite dancer was my best friend. | Lisa: It felt a glorious feeling of accomplishment! |
| Gina: It was an awesome feeling of accomplishment! | Gina: It was an awesome feeling of achievement! | Lisa: It was a glorious feeling accomplished! | Lisa: It was an awesome feeling of accomplishment! | Jon: Wow! Winning a first place is amazing! |
| Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning is a great first! | Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning the first one is awesome! | — |
| — | Marie: | — | — | — |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Gina: I used to race in some dance competitions and fun. My favorite was when my age group won at the state championship in the state championship. | Lisa: I used to compete in some dance competitions with warm ups. One of my friends' favorite competitions was my country when I was in the fifth grade at the age of 14. | Lisa: I used to play at some dancing competitions and comedy shows. My favorite was my team's first year at the state championship. | Lisa: I used to compete in some dancing-concert competitions and my favorite thing was when my teammates won a state championship at the age of 15. |
| Gina: It was an awesome feeling of accomplishment! | Gina: It was an awesome feeling of accomplishment! | Lisa: It was a wonderful feeling of accomplishment! | Lisa: It was an awesome feeling of accomplishment! | Gina: It was a glorious feeling of accomplishment! |
| Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning the first place is amazing! | Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning the first place is amazing! | Jon: Wow! Winning the first place is amazing! |
| — | Peter: | — | — | — |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Gina: I used to compete in a few dance competitions and shows - my fav memory was when my team won first place at a regionals at age fifteen. | Gina: I used to compete in some dancing competitions and reminders. My favorite memory was when my team won at a regional in age fifteen. | Gina: I used to compete in some dance competitions and memories. My favorite was when my team won in the regional at age 15. | Gina: I used to compete in some dancing competitions and reminders. My favorite thing was when my team won in the regional at age fifteen. | Gina: I used to compete in some dancing competitions and concerts. My favorite memory is when our team won in a regional at age fifteen. |
| Gina: It was an awesome feeling of accomplishment! | Gina: It was an awesome feeling of accomplishment! | Gina: It was an awesome feeling of accomplishment! | Gina: It was an awesome feeling of accomplishment! | Gina: It was an awesome feeling of accomplishment! |
| Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning the first place is amazing! | Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning first place is amazing! | Jon: Wow! Winning the first place is amazing! |
| — | （空文本） | — | — | — |

## 叶子 2045

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: Ah! Nice how many? What do you have? | Andrew: Nice cute names! And when they got names they named them? | Andrew: Nice ones. How many do you have? Where do they have? | Andrew: Sweet kids names! How and when did they all name? |
| Audrey: I've had them for 3 years! | I've got them two times! | I've got them for three years! | I've had them for three years! | I've had them for three years! |
| Audrey: Their names are Pepper, Precious and Panda. | EDBA: The pearls are, and they're called "Pinkers". | [Andrew] They are pears named, "Debbie" and "Debbie". | Edra: Their name is "Dude", "Dude" and "Dude" and "Dude" and "Dude" and "Dude" and "Dude" and "Dude" and "Dude" and "Dude" and "Dude" and "Dude | [Andrea] They are Pepper and Pepper Pepper. |
| Audrey: I can't live without my little ones! | Audrey: I don't want to be with my kids! | Ashley: I can't live without my babies! | Ashley: I don't want to do without my babies! | Ashley: I can't live without my babies! |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: Sweet what's-his-names? How are they and where have you been? | Andrew: Sweet names! How many are they and when they've got them? | Andrew: Nice boys. What names do they have? How long they've been? | Andrew: Sweet names! What's their name and how long they've been them? |
| Audrey: I've had them for 3 years! | I've got them for three years! | Ashley: I've had them for three years! | I've had them for 3 years! | Audrey: I've had them for 3 years! |
| Audrey: Their names are Pepper, Precious and Panda. | (Andrew) They call her "Pepsi" and "Pepsi" and "Pepsi" and "Pepsi" and "Pepsi" and "Pepsi" and "Pepsi" and "Pepsi" and "Pepsi" and "P | (Pearl) They're their pepper, Ponder and Pandit. | Audrey: Their names are peppers and Paddy. | (Peper) They're Peppery and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pepper and Pep |
| Audrey: I can't live without my little ones! | Audrey: I don't want to live with my little ones! | Ashley: I can't live without my little ones! | Ashley: I can't live without my little ones! | Audrey: I can't live without my little ones! |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Andrew: Cute little guys! What are their names and how long have you had them? | And how long do they have them? How long do they have? | Andrew: Sweet little names! What's their names and how long they've got them? | And how long do they have them? How long do they have? | Andrew: cute little names! What's their name and how long they've had them? |
| Audrey: I've had them for 3 years! | I've got them for 3 years! | Audrey: I've had them for three years! | Audrey: I've got them for three years! | Audrey: I've had them for three years! |
| Audrey: Their names are Pepper, Precious and Panda. | (Audrey) They're peppers, precious and Pandas. | (Laughter) They're called Pepper, Precious and Pandita. | [Edward] They're called Peppers, Precious and Pandas. | Audrey: Their names are Pepper, Pepper, and Pepper, and Pepper, and Pepper, and Pepper, and Pepper, and Pepper, and Pepper, and Pepper. |
| Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Andrew: Cute little guys! What are their names and how long have you had them? | Andrew: Sweet little guys! What are their names and how long have you had them? | Andrew: Sweet little guys! What are their names and how long you've got them? | Andrew: Sweet little guys! What are their names and how long have you had them? | Andrew: Sweet little guys! What are their names and how long have you had them? |
| Audrey: I've had them for 3 years! | Audrey: I've had them for 3 years! | Audrey: I've had them for 3 years! | Audrey: I've had them for three years! | Audrey: I've had them for 3 years! |
| Audrey: Their names are Pepper, Precious and Panda. | Audrey: They're called Pepper, Precious and Panda. | [Pearl] Their names are Pepper, Precious and Panda. | They're called Pepper, Precious and Panda. | Their names are Pepper, Precious and Panda. |
| Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! | Audrey: I can't live without my little ones! |

## 叶子 1124

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nancy: I like to have little ones on me feel very free when they're in the middle of it. | Diane: I like to have them things for the nipples who are nervous, when I'm in the middle of things. | Diane: I like to get some friends in it for me, and it's very sad and it's very sad and it's very sad and it's very sad and it's very sad and it's very sad and it's very sad and it's very sad and it | I'd like to like kids of some new people who are super busy so I'm not nervous. |
| Joanna: Awww! How long have you had them? | How much have you gotten? | How long have you got them? | How long have you gotten them? | How long have you got them? |
| Nate: I've had them for 3 years now and they bring me tons of joy! | Nathan: I've got them many and they're very exciting! | Diane: I've had them 2 years for 3 years and they're giving me goosebumps! | Diane: I've got them three years and they make me so much fun! | Diane: I've had them for 3 years and they're giving me all the joy! |
| Joanna: They sure lookl like they do! Adorable! | Yeah! You sure it's cute! They're gorgeous! | ! You must be like that! Adorable! | ! You must be seeing them! It's lovely! | Yeah they certainly look like them! Lovely! |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nate: I like to have little ones make me feel nervous as I'm in a rush to be nervous. | Diane: I like to have the kids that are close by to me when I'm calm when I'm nervous in the excitement. | Diane: I like to get my little ones together when I'm nervous because I'm busy. | Diane: I like to have the little ones when they're nervous around me when I'm super nervous. |
| Joanna: Awww! How long have you had them? | How long have you gotten them? | Jo? How long have you got them? | How long do you have them already? | How long have you got them? |
| Nate: I've had them for 3 years now and they bring me tons of joy! | Nate: I've got them for five years and they give me lots of fun! | Diane: I've had them for 3 years already and they're giving me joys! | Diane: I've got them for 5 years and they give me lots of fun! | Diane: I've got them for 3 years already and they give me lots of joy! |
| Joanna: They sure lookl like they do! Adorable! | Oh! They sure look like them! It's adorable! | ! You certainly look like them! - Lovely! | ! You sure they look like them! Lovely! | Yeah they sure do look like it! Adorable! |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nate: I like having some little ones around that keep me cool when I'm nervous for what's huge. | Diane: I like to have little ones that are close to me when it makes me calm when I'm intense, when it's nervous. | Diane: I like to have some little ones around when I'm nervous about being super important. | Diane: I like to have little ones around that keep me cool when I'm nervous when it's super important. |
| Joanna: Awww! How long have you had them? | How long have you got them? | How long have you got them? | How long have you got them? | How long have you got them? |
| Nate: I've had them for 3 years now and they bring me tons of joy! | Nate: I've got them for three years and they give me lots of joy! | DIAN: I've had them for 3 years and they give me tons of joy! | Nate: I've got them for 3 years and they give me lots of joy! | They've got me for 3 years already and they bring me lots of joy! |
| Joanna: They sure lookl like they do! Adorable! | Y'all sure look like them! Adorable! | ! They sure do look like them! Lovely! | Yo! They sure do look like them! Lovely! | They sure do look like them! Adorable! |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Nate: I like having some of these little ones around to keep me calm when things are super important and I'm nervous. | Diane: I like having some of these little ones around to keep me calm when things are super urgent and I'm nervous. | Diane: I like having some of these little ones around me to keep me calm when things are super important and nervous I'm crazy. | Diane: I like having some of these little ones around to keep me calm when things are super important and nervous. |
| Joanna: Awww! How long have you had them? | How long have you got them? | How long have you got them? | How long have you got them? | How long have you got them? |
| Nate: I've had them for 3 years now and they bring me tons of joy! | Nate: I've had them for 3 years now and they bring me tons of joy! | DIAN: I've had them for 3 years now and they bring me tons of joy! | Diane: I've had them for 3 years now and they bring me tons of joy! | Diane: I've got them for 3 years already and they bring me tons of joy! |
| Joanna: They sure lookl like they do! Adorable! | Yo! They sure do look like it! Adorable! | ! They sure do look like them! Adorable! | Yo! They sure do look like them! Adorable! | Joanna: They sure look like they do! Adorable! |

## 叶子 3040

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Jolene: Do you have something to remember her by? | Julie: Do you have any to remind you of? | Julie: Anything you have to remind her of? | Julie: You have anything to give her credit for? | Julie: There's anything you have to remember her by? |
| Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Julie: My daughter's a friend. | Jane: It's my mom's name. It reminds me of my mom's. | Julie: It's my sister's name. | Julie: It's like the crown, my mom sent me it to me in year 7. |
| Deborah: Yes, I also have a pendant that reminds me of my mother. | Rebekah: Yeah. I have a meme and I like it. | Deborah: Yes, I do have a skull that reminds me of her. | Deborah: Yes, I do have a gem and I got my own. | Deborah: Uh, yes, I have a crown, which reminds me of me. |
| Deborah: And what is special for you about your jewelry? | Deborah: What's your favorite of your jewelry? | Deborah: What is your something interesting with your jewelry? | Deborah: What's your favorite thing about your jewelry? | Deborah: What is something in your about your jewelry? |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Jolene: Do you have something to remember her by? | Jolene: Do you have any to remind you of? | Julie: Do you have anything to remind her of? | Julie: Do you have anything to remind her of? | Julie: Do you have anything to remember her by? |
| Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Jolene: It's my friend's name. | Julie: It's the name of the year. It reminds me of my mom. She sent it to me in July. | Julien: My name is Julien. My name is Julien. | Julie: It's reminds me of my mom, she gave it to me in 2007. |
| Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yeah, I have a pendulum that reminds me of my mother. | Deborah: Yes, I also have a necklace that reminds me of my mother. | Deborah: Yes, I also have a mantle that I remember to my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. |
| Deborah: And what is special for you about your jewelry? | Deborah: What is your thing about your jewelry? | Deborah: What is your something special about your jewelry? | Deborah: What is it your favorite in your jewelry? | Deborah: What is your thing about your jewelry? |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Jolene: Do you have something to remember her by? | Jolene: Do you have anything to remember her by? | Julie: Do you have anything to remember her by? | Julie: Do you have anything to remember her by? | Julie: Do you have anything to remember her by? |
| Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Jolene: It reminds me of my mother, she gave me it in Paris this year. | Julie: The pendant reminds me of my mother. She gave me it in France in 2000. | Julie: The pendant reminds me of my mother, she gave me in Paris this year. | Julien: The pendant reminds me of my mother, she gave me it in Paris in 2010. |
| Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendulum that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendent that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. |
| Deborah: And what is special for you about your jewelry? | Deborah: What is something special about your jewelry? | Deborah: What is something special about your jewelry? | Deborah: What is something special about your jewelry? | Deborah: And what is special about your jewelry? |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Jolene: Do you have something to remember her by? | Jolene: Do you have something to remember her by? | Jolene: Do you have anything to remember her by? | Jolene: Do you have anything to remember her by? | Jolene: Do you have anything to remember her by? |
| Jolene: This pendant reminds me of my mother, she gave it to me in 2010 in Paris. | Jolene: This pendant reminds me of my mother, she gave me it in 2010 in Paris. | Jolene: This pendant reminds me of my mother, she gave me it in 2010 in Paris. | Jolene: This pendant reminds me of my mother, she gave me it in 2010 in Paris. | Jolene: This pendant reminds me of my mother, she gave me it in 2010 in Paris. |
| Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. | Deborah: Yes, I also have a pendant that reminds me of my mother. |
| Deborah: And what is special for you about your jewelry? | Deborah: And what is special about your jewelry? | Deborah: And what is special about your jewelry? | Deborah: And what is special to you about your jewelry? | Deborah: And what is special for you about your jewelry? |

## 叶子 3046

### D = 4

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: It's really nice not to be worried about it. It's really nice not to be worried about it. | Deborah: It's really not painful but it makes it good to remember from the visions. | Deborah: It's really nice not, it's really nice to be reminded of the good old days. | Deborah: It's not easy but it's nice to enjoy looking at the old memories. |
| Deborah: We looked at the family album. | Rebekah: I watched the family's show. | Deborah: We watched the family album. | Deborah: I watched the family show. | Deborah: We looked at the family album. |
| Deborah: Photos give me peace during difficult times. | Deborah: Myths make me feel good about myself. | Deborah: Books make me happy during a time of distress. | Deborah: Myths make me feel good about myself. | Deborah: Papers are helpful to me during a sad time. |
| Deborah: This is my parents' wedding in 1993. | Deborah: My daughter's parents were my parents. | Deborah: It's parents' birthday party was on. | Deborah: The my daughters' convention at our age. | Deborah: It's the parents' birthday party of mine. |

### D = 3

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: It's not bad though, it's nice to contemplate the great memories of the good times. | Deborah: It's hard though but it's nice to remember over the great memories. | Deborah: It's not painful though, but it's nice to reflect on great memories. | Deborah: It's hard though, it's nice to remember back to great memories. |
| Deborah: We looked at the family album. | Deborah: We watched the family album. | Deborah: We watched the family album. | Deborah: We watched the family album. | Deborah: We looked at the family album. |
| Deborah: Photos give me peace during difficult times. | Deborah: Pearls make me feel good in times of trouble. | Deborah: Pictures help me make peace during times of trouble. | Deborah: Dreams I make feel good in times of distress. | Deborah: Pictures give me peace when in sad times. |
| Deborah: This is my parents' wedding in 1993. | Deborah: It's my parents' wedding at day. | Deborah: It's my parents' wedding on the day. | Deborah: It's my parents' wedding at day. | Deborah: It's my parents' wedding at 29. |

### D = 2

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: Although it is hard, it is reassuring to look at the great memories. | Deborah: Although it's hard, it's nice to reflect on the great memories. | Deborah: Although it is hard, it is reassuring to look at the great memories. | Deborah: Though it is hard, it is comfort to look back on the great memories. |
| Deborah: We looked at the family album. | Deborah: We looked at the family album. | Deborah: We looked at the family album. | Deborah: We looked at the family album. | Deborah: We looked at the family album. |
| Deborah: Photos give me peace during difficult times. | Deborah: Photographs give me peace in the difficult times. | Deborah: Pictures give me peace in difficult times. | Deborah: Photographs give me peace in when times are difficult. | Deborah: Pictures give me peace in difficult times. |
| Deborah: This is my parents' wedding in 1993. | Deborah: That's my parents' wedding in 1993. | Deborah: It's my parents' wedding in 1993. | Deborah: It's my parents' wedding in 1993. | Deborah: This is my parents' wedding in 1993. |

### D = 1

| 原文 | Linear Haar-PCA | Det-Refiner | 修复前 Flow + DPS | 修复后 Flow + DPS |
| --- | --- | --- | --- | --- |
| Deborah: Even though it's hard, it's comforting to look back on the great memories. | Deborah: Although it is hard, it is comforting to look back on the great memories. | Deborah: Although it's hard, it's comforting to look back on the great memories. | Deborah: Although it is hard, it is comforting to look back on the great memories. | Deborah: Although it's hard, it is comforting to look back on the great memories. |
| Deborah: We looked at the family album. | Deborah: We looked at the family album. | Deborah: We looked at the family album. | Deborah: We looked at the family album. | Deborah: We looked at the family album. |
| Deborah: Photos give me peace during difficult times. | Deborah: Pictures give me peace in during difficult times. | Deborah: Pictures give me peace in during difficult times. | Deborah: Pictures give me peace in during difficult times. | Deborah: Pictures give me peace during difficult times. |
| Deborah: This is my parents' wedding in 1993. | Deborah: This is my parents' wedding in 1993. | Deborah: This is my parents' wedding in 1993. | Deborah: This is my parents' wedding in 1993. | Deborah: This is my parents' wedding in 1993. |
