# LoCoMo真实文本：原文、压缩表示解码、网络还原解码

压缩存储的是数值向量，不是自然语言短句。“压缩表示解码”指补零展开回1024维，再经SONAR解码器得到的文字。

本页英文REF/HYP均逐字取自实际输出。单层使用single.pt，多层使用multi.pt；两者不只是深度不同，模型权重也不同。无压缩SONAR编解码一栏用于区分编解码自身产生的改写。

为展示三次压缩的直接展开，额外解码6个已有m1块，共96句。选例用于观察现象，不替代全测试集汇总；未经手工改写或纠错。

## 选例（位置从0开始）

### block 122，position 2，sentence_index 1954

原句：
```text
John: Family time means a lot to me.
```

无压缩SONAR编解码：
```text
John: Family time means a lot to me.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Family time is very important to me.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Family time means a lot to me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Family time is very much for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Family time is very much for me.
```


### block 146，position 15，sentence_index 2351

原句：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

无压缩SONAR编解码：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: I did a walk-a-thon for a saving house for disabled people.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: I did a walk-a-thon for a saving house for disabled.
```


### block 369，position 15，sentence_index 5919

原句：
```text
John: I typically hold it for 30-60 seconds.
```

无压缩SONAR编解码：
```text
John: I typically hold it for 30-60 seconds.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I typically hold it for 30-60 seconds.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I typically hold it for 30-60 seconds.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I'm usually hold it by 30 seconds.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I'm usually I hold for seconds.
```


### block 497，position 6，sentence_index 7958

原句：
```text
James: I'm totally into The Witcher 3 right now.
```

无压缩SONAR编解码：
```text
James: I'm totally into The Witcher 3 right now.
```

单次PCA压缩，512维，直接展开解码：
```text
James: I'm totally into The Witcher 3 right now.
```

单次PCA压缩，single.pt还原后解码：
```text
James: I'm totally into The Witcher 3 right now.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
I'm: I'm really into the Vampire now.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
I'm: I'm really into the Vampire now.
```


### block 501，position 1，sentence_index 8017

原句：
```text
James: By the way, yesterday I went bowling and got 2 strikes. I love bowling!
```

无压缩SONAR编解码：
```text
James: By the way, yesterday I went bowling and got 2 strikes! I love bowling!
```

单次PCA压缩，512维，直接展开解码：
```text
James: By the way, yesterday I went bowling and got two strikes! I love bowling!
```

单次PCA压缩，single.pt还原后解码：
```text
James: By the way, yesterday I went bowling and got 2 strikes! I love bowling!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Yeah, I went to bowling last week and I played Tennis! I love it!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Yeah, I went on break yesterday and I played bowling! I liked it!
```


### block 665，position 6，sentence_index 10646

原句：
```text
Jolene: How about Wednesday at 4?
```

无压缩SONAR编解码：
```text
How about Wednesday at 4?
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: How about Wednesday at 4?
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: How about Wednesday at 4?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Julie: How about on Wednesday at 4?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Julie: How about on Wednesday at four?
```


### block 665，position 14，sentence_index 10654

原句：
```text
Jolene: How about Friday at 5?
```

无压缩SONAR编解码：
```text
Jolene: How about Friday at 5?
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: How about Friday at 5?
```

单次PCA压缩，single.pt还原后解码：
```text
How about Friday at 5?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Julie: How about Friday at 7?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Julie: How about Friday at 7?
```

## 全部96句对照

### block 122，position 0

原句：
```text
John: Yeah, they are my rock in tough times and always cheer me on.
```

无压缩SONAR编解码：
```text
John: Yeah, they're my rock in difficult times and always cheer me up.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Yeah, they're my rock in difficult times and always cheer me up.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Yeah, they're my rock in difficult times and always cheer me up.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
JOHN: Yes, they are my strong in times, and I am always encouraged.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Yeah, they're my heroes in my strengths and they make me happy.
```

### block 122，position 1

原句：
```text
John: I'm really thankful for their love.
```

无压缩SONAR编解码：
```text
John: I'm really thankful for their love.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I'm really thankful for their love.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I'm really thankful for their love.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I'm really thankful for their love.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I'm really thankful for their love.
```

### block 122，position 2

原句：
```text
John: Family time means a lot to me.
```

无压缩SONAR编解码：
```text
John: Family time means a lot to me.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Family time is very important to me.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Family time means a lot to me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Family time is very much for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Family time is very much for me.
```

### block 122，position 3

原句：
```text
Maria: Wow, John, that playground looks cool!
```

无压缩SONAR编解码：
```text
Maria: Wow, John, that playground looks cool!
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: Wow, John, that playground looks cool!
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Wow, John, that playground looks cool!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Mary: Wow, the boy's playground looks cool!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: Wow, that boy's playground looks cool!
```

### block 122，position 4

原句：
```text
Maria: What kind of stuff do you and your family do there?
```

无压缩SONAR编解码：
```text
Maria: What kind of things do you and your family do there?
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: What kind of things do you and your family do there?
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: What kind of things do you and your family do there?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: What kind of things do you and your family do there?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: What kind of things do you and your family do there?
```

### block 122，position 5

原句：
```text
John: Thanks, Maria! We love climbing, sliding, and playing games.
```

无压缩SONAR编解码：
```text
John: Thank you, Maria! We like climbing, sliding, and playing games.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Thank you! Maria: We like climbing, sliding and playing games.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Thank you! Maria: We like climbing, sliding and playing games.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jim: I like it. You like jumping and skiing. Playing.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jim: I like it. You like jumping and skiing. Playing.
```

### block 122，position 6

原句：
```text
John: It's an awesome way to connect and have a blast.
```

无压缩SONAR编解码：
```text
John: It's an awesome way to connect and have a blast.
```

单次PCA压缩，512维，直接展开解码：
```text
John: It's a great way to connect and have a fun.
```

单次PCA压缩，single.pt还原后解码：
```text
John: It's a terrific way to connect and have a fun.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It's a fantastic to have a connection and have fun.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It's a fantastic to have a connection and have fun.
```

### block 122，position 7

原句：
```text
John: What do you enjoy doing with your family?
```

无压缩SONAR编解码：
```text
John: What do you enjoy doing with your family?
```

单次PCA压缩，512维，直接展开解码：
```text
John: What do you enjoy doing with your family?
```

单次PCA压缩，single.pt还原后解码：
```text
John: What do you enjoy doing with your family?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: What do you like to do with your family?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: What do you like to do with your family?
```

### block 122，position 8

原句：
```text
Maria: My fam's small, but I love spending time with the friends I have.
```

无压缩SONAR编解码：
```text
Maria: My family's small, but I like to spend time with the friends I have.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: My family is small, but I like to spend time with the friends I have.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: My family's small, but I like to spend time with the friends I have.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: My house is poor but I like having my friends with me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: My house is poor but I like having my friends to spend time with.
```

### block 122，position 9

原句：
```text
Maria: We usually watch movies, hike, and have game nights at my place.
```

无压缩SONAR编解码：
```text
Maria: We usually watch movies, hike, and have game nights at my place.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: We usually watch movies, go hiking, and have game nights at my house.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: We usually watch movies, go hiking, and have game nights at my house.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: I usually play games and watch movies and go to my house on the beach.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: I usually play games and watch movies and go to my house on the beach.
```

### block 122，position 10

原句：
```text
Maria: Quality connections matter most to me.
```

无压缩SONAR编解码：
```text
Maria: Quality connections are most important to me.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: Quality connections are most important to me.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Quality connections are most important to me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: Quality contacts are best for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: Quality contacts are best for me.
```

### block 122，position 11

原句：
```text
John: Sounds nice, Maria! Spending time with loved ones is important.
```

无压缩SONAR编解码：
```text
John: Sounds good, Maria! Spending time with those we love is important.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Sounds good, Maria! Spending time with loved ones is important.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Sounds good, Maria! Spending time with loved ones is important.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jim: It sounds nice. It's fun to have time with our loved ones.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jim: That sounds good. It's nice to have time with our loved ones.
```

### block 122，position 12

原句：
```text
Maria: Definitely, John. They bring us joy, support, and a feeling of being part of something special.
```

无压缩SONAR编解码：
```text
Maria: Certainly, John, they bring us joy, support, and feel that we are part of something special.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: Certainly. John, they bring us joy, support, and feel like a part of something special.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Yes, John: They bring us joy, give us support, and make us feel like a part of something special.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: Yes. They are welcome, they bring you to life and make you a part of a wonderful family.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: Yes. They are welcome, they bring you to life and make you a joy and a delight.
```

### block 122，position 13

原句：
```text
Maria: We should cherish every moment with them.
```

无压缩SONAR编解码：
```text
Maria: We should cherish every moment with them.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: We should cherish every moment with them.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: We should cherish every moment with them.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: We'd like to enjoy together for them.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: We'd like to enjoy together for them.
```

### block 122，position 14

原句：
```text
John: Yeah Maria, making memories with family is priceless!
```

无压缩SONAR编解码：
```text
John: Yes Maria, making memories with family is priceless!
```

单次PCA压缩，512维，直接展开解码：
```text
John: Yeah, Maria, making memories with family is priceless!
```

单次PCA压缩，single.pt还原后解码：
```text
John: Yeah, Maria, making memories with family is priceless!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Yeah! Yeah, having Christmases for mom and dad is awesome!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jerry: Yeah, yes, having families for a lifetime is wonderful!
```

### block 122，position 15

原句：
```text
John: Life is so much more meaningful when we spend time together.
```

无压缩SONAR编解码：
```text
John: Life becomes much more meaningful when we spend time together.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Life becomes much more meaningful when we spend time together.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Life becomes much more meaningful when we spend time together.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: The life is very much enjoyed when we have time with each other.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: The life is very much enjoyed when we have time with each other.
```

### block 146，position 0

原句：
```text
John: It's a beginner yoga class, focusing on fundamentals like poses and breathing.
```

无压缩SONAR编解码：
```text
John: It's a beginner yoga class, focusing on basics like poses and breathing.
```

单次PCA压缩，512维，直接展开解码：
```text
John: It's a beginner yoga class, focusing on basics like poses and breathing.
```

单次PCA压缩，single.pt还原后解码：
```text
John: It's a beginner yoga class, focusing on basics like poses and breathing.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It's a yoga class for basic, to the practice of ones nerves for styles.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It's a yoga class for basic, for practice of the joints for stuttering.
```

### block 146，position 1

原句：
```text
John: I find it helps me relax and increase my flexibility.
```

无压缩SONAR编解码：
```text
John: I find it helps me relax and increase my flexibility.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I find it helps me relax and increase my flexibility.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I find it helps me relax and increase my flexibility.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I guess it helps me to be relaxed and makes me more flexible.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I think it helps me to be relaxed and makes me more relaxed.
```

### block 146，position 2

原句：
```text
Maria: Nice one, John! Glad you're finding some chill with that.
```

无压缩SONAR编解码：
```text
Good one, John! Glad you're finding some chill with that.
```

单次PCA压缩，512维，直接展开解码：
```text
Good one, John! Glad you're finding some chill with that.
```

单次PCA压缩，single.pt还原后解码：
```text
Nice one, John! Glad you're finding some chill with that.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Yeah. Nice one. Yeah I'm glad you got to chill that out.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Yeah. Nice one. That's glad you got to chill out that.
```

### block 146，position 3

原句：
```text
Maria: How are you feeling afterwards?
```

无压缩SONAR编解码：
```text
Maria: How do you feel afterwards?
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: How are you feeling afterwards?
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: How do you feel afterwards?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: How are you feeling afterwards?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: How are you feeling afterwards?
```

### block 146，position 4

原句：
```text
John: I feel great. It really helps me relax and feel more connected.
```

无压缩SONAR编解码：
```text
Jon: I feel great. It really helps me relax and feel more connected.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I feel great. It really helps me relax and feel more connected.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I feel great. It really helps me relax and feel more connected.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It's great. It really makes me feel comfortable and make me feel better about myself.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It's great. It really does make me feel better and make me feel more alone.
```

### block 146，position 5

原句：
```text
John: It's been a great way to improve my mind and body.
```

无压缩SONAR编解码：
```text
John: It's been a great way to improve my mind and body.
```

单次PCA压缩，512维，直接展开解码：
```text
John: It's been a great way to improve my mind and body.
```

单次PCA压缩，single.pt还原后解码：
```text
John: It's been a great way to improve my mind and body.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
George: It's been a great way to improve my mind and my body.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It's been a great way to improve my mind and body.
```

### block 146，position 6

原句：
```text
Maria: Awesome John! Glad it's chillin' and connecting you.
```

无压缩SONAR编解码：
```text
Awesome John! Glad it's chilling and connecting you.
```

单次PCA压缩，512维，直接展开解码：
```text
Great John! Glad it's chilling and connecting you.
```

单次PCA压缩，single.pt还原后解码：
```text
Great John! Glad it's chilling and connecting you.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Yeah. Glad it's cooling off with you.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
JOHN: Yeah. Glad it's cooling off with you.
```

### block 146，position 7

原句：
```text
Maria: Stretching and breathing are such powerful tools for wellbeing.
```

无压缩SONAR编解码：
```text
Maria: Stretching and breathing are such powerful tools for well-being.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: Stretching and breathing are such powerful tools for wellbeing.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Stretching and breathing are such powerful tools for wellbeing.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: Butterflies and breathing are a great comfort for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: Butterflies and breathing are great comfort for you.
```

### block 146，position 8

原句：
```text
Maria: So cool you found a beginner class to help you flex up.
```

无压缩SONAR编解码：
```text
Maria: So cool you found a beginner's class to help you flex up.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: So cool you found a beginner's class to help you flex.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Wow so cool you found a beginner's class to help you flex.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: It's nice that you got a freshman set to help you up.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: It's nice that you got a freshman set to help you up.
```

### block 146，position 9

原句：
```text
Maria: Keep it up! 🧘‍♀️
```

无压缩SONAR编解码：
```text
Maria: Keep it up!  ?? ♀️
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: Keep it up! ♀️
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Keep it up!  ?? ♀️
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: Let it go! t0n!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: Let it go! t0n!
```

### block 146，position 10

原句：
```text
John: Thanks, Maria! I'm gonna keep it up.
```

无压缩SONAR编解码：
```text
John: Thank you, Maria! I will keep it that way.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Thank you, Maria! I will keep it up.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Thank you, Maria! I will keep it that way.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jerry: Thank you. Maria: Thank you. I'll do it again.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Mary: Thank you. Maria: Thank you. I'll do it again.
```

### block 146，position 11

原句：
```text
John: Not only for the physical benefits, but also for the peace of mind and mindfulness it brings.
```

无压缩SONAR编解码：
```text
John: Not only for the physical benefits, but also for the peace of mind and mindfulness it brings.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Not only for the physical benefits, but also for the peace of mind and mindfulness it brings.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Not only for the physical benefits, but also for the peace of mind and mindfulness it brings.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
George: No. Not only the health, but the soulfulness and comfort of minding it.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Well, not just any kind of health, but the soulfulness and comfort of mindfulness.
```

### block 146，position 12

原句：
```text
John: It's part of my daily routine now.
```

无压缩SONAR编解码：
```text
John: It's become part of my daily routine now.
```

单次PCA压缩，512维，直接展开解码：
```text
John: It's become part of my daily routine now.
```

单次PCA压缩，single.pt还原后解码：
```text
John: It's become part of my daily routine now.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It's been an everyday routine of mine.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It's been my daily routine ever since.
```

### block 146，position 13

原句：
```text
John: Have you tried anything new lately that's had an impact on you?
```

无压缩SONAR编解码：
```text
John: Have you tried anything new lately that has had an impact on you?
```

单次PCA压缩，512维，直接展开解码：
```text
John: Have you tried anything new lately that has had an impact on you?
```

单次PCA压缩，single.pt还原后解码：
```text
John: Have you tried anything new lately that has had an impact on you?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Have you done any new something in the past that was interesting to you?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Have you done any new something recently that was interesting on you?
```

### block 146，position 14

原句：
```text
Maria: Last weekend I did something new that had an impact on me.
```

无压缩SONAR编解码：
```text
Maria: Last weekend I did something new that had an impact on me.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: Last weekend I did something new that had an impact on me.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: Last weekend I did something new that had an impact on me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: One last weekend I did something that surprised me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: Last week I did one incident that made me feel good.
```

### block 146，position 15

原句：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

无压缩SONAR编解码：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

单次PCA压缩，512维，直接展开解码：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

单次PCA压缩，single.pt还原后解码：
```text
Maria: I participated in a 5K charity run for a homeless shelter.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Maria: I did a walk-a-thon for a saving house for disabled people.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Maria: I did a walk-a-thon for a saving house for disabled.
```

### block 369，position 0

原句：
```text
John: Yoga's been really awesome for me.
```

无压缩SONAR编解码：
```text
John: Yoga has been really awesome for me.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Yoga has been really awesome for me.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Yoga has been really awesome for me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Yoga has been really awesome for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Yoga has been really awesome for me.
```

### block 369，position 1

原句：
```text
John: It's helped me improve in terms of strength and flexibility, as well as focus and balance during my workouts. It's been great!
```

无压缩SONAR编解码：
```text
John: It has helped me to improve in strength and flexibility, as well as to focus and balance during my workouts. It has been great!
```

单次PCA压缩，512维，直接展开解码：
```text
John: It has helped me to increase in strength and flexibility, as well as to focus and balance during training. It has been great!
```

单次PCA压缩，single.pt还原后解码：
```text
John: It has helped me to improve in strength and flexibility, as well as to focus and balance during training. It has been great!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It has helped me get fitter and more focused and better at my routine!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I've been able to get fit and focused, and I've been able to work out and stay in shape!
```

### block 369，position 2

原句：
```text
Tim: Great news! Yoga is indeed amazing for your body and mind.
```

无压缩SONAR编解码：
```text
Tim: Great news! Yoga really does work wonders for your body and mind.
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: Good news! Yoga really does work for your body and mind.
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: Good news! Yoga really does work for your body and mind.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Tim: Great. Yoga is really good for you and your body.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: Great. Yoga is really good for you and for your body.
```

### block 369，position 3

原句：
```text
Tim: Are there any specific poses that you enjoy practicing?
```

无压缩SONAR编解码：
```text
Tim: Is there any specific poses you enjoy practicing?
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: Is there any specific poses you like to practice?
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: Is there any specific poses you like to practice?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Tim: Do you have any particular avenues you like to practice?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: Do you have any particular stance you like to practice?
```

### block 369，position 4

原句：
```text
John: Yeah, there are a couple of poses I really enjoy.
```

无压缩SONAR编解码：
```text
John: Yeah, there's a couple poses that I really enjoy.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Yeah, there's a few poses I really enjoy.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Yeah, there's a couple of poses I really enjoy.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Yeah, I have some joints I like very much.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Yeah, I have some joints I like very much.
```

### block 369，position 5

原句：
```text
John: Warrior II makes me feel strong and there's one that helps with balance and stability.
```

无压缩SONAR编解码：
```text
John: Warrior II makes me feel strong and there's one that helps with balance and stability.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Warrior II makes me feel strong and there's one that helps with balance and stability.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Warrior Two makes me feel strong and there's one that helps with balance and stability.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
George: I have the void loves me and it makes me feel better and it makes me feel better.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
George: I've the void loves me and it's got to be good and it's got to be good.
```

### block 369，position 6

原句：
```text
John: I love how these poses challenge my body and mind!
```

无压缩SONAR编解码：
```text
John: I love how these poses challenge my body and mind!
```

单次PCA压缩，512维，直接展开解码：
```text
John: I love how these poses challenge my body and mind!
```

单次PCA压缩，single.pt还原后解码：
```text
John: I love how these poses challenge my body and mind!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
George: I like the impressions to my attitude and to my body!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I love the impressions my actions make to my body!
```

### block 369，position 7

原句：
```text
Tim: Woohoo! Congrats on finding poses that suit you.
```

无压缩SONAR编解码：
```text
Tim: Woohoo! Congratulations on finding poses that fit you.
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: Woohoo! Congratulations on finding poses that fit you.
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: Woohoo! Congratulations on finding poses that fit you.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Terry: Wow. Glad you found suits for you that are.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: Wow. Glad you got suits for you like that.
```

### block 369，position 8

原句：
```text
Tim: Yoga is so cool for showing us what we can really do.
```

无压缩SONAR编解码：
```text
Tim: Yoga is so cool for showing us what we can really do.
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: Yoga is so cool for showing us what we can really do.
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: Yoga is so cool for showing us what we can really do.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Tim: Wow. Yoga is so awesome that you can do everything for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: Wow. Yoga is so cool that you can do everything I know.
```

### block 369，position 9

原句：
```text
Tim: Maybe you could share a pic so I can try it too?
```

无压缩SONAR编解码：
```text
Tim: Maybe you could share a picture so I can try it too?
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: Maybe you could share a picture so I can also try it?
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: Maybe you could share a picture so I can also try it?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Tim: Maybe you can get a picture of me too, so I can try it?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: Maybe you can make a picture of it too so I can try it?
```

### block 369，position 10

原句：
```text
John: Here's a photo of me in this pose.
```

无压缩SONAR编解码：
```text
John: Here's a photo of me in this pose.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Here's a photo of me in this pose.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Here's a photo of me in this pose.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
JOHN: I have a picture of me on my taunt.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
JOHN: I have a picture of me on my taunt.
```

### block 369，position 11

原句：
```text
John: It's a good way to work out your legs and core.
```

无压缩SONAR编解码：
```text
John: It's a good way to work out your legs and core.
```

单次PCA压缩，512维，直接展开解码：
```text
John: It's a good way to work out your legs and core.
```

单次PCA压缩，single.pt还原后解码：
```text
John: It's a good way to work out your legs and core.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It's good to work out your feet and your legs.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It's good to work out your legs and your hips.
```

### block 369，position 12

原句：
```text
John: Give it a shot!
```

无压缩SONAR编解码：
```text
John: Give it a try!
```

单次PCA压缩，512维，直接展开解码：
```text
John: Give it a try!
```

单次PCA压缩，single.pt还原后解码：
```text
John: Give it a try!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Try it!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Give it a try!
```

### block 369，position 13

原句：
```text
Tim: That's a tough one!
```

无压缩SONAR编解码：
```text
Tim: That's a tough one!
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: That is a hard one!
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: That is a hard one!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Tim: That is an awkward one!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: That is an awkward one!
```

### block 369，position 14

原句：
```text
Tim: How long do you usually hold that pose?
```

无压缩SONAR编解码：
```text
Tim: How long do you usually hold that pose?
```

单次PCA压缩，512维，直接展开解码：
```text
Tim: How long do you usually hold that pose?
```

单次PCA压缩，single.pt还原后解码：
```text
Tim: How long do you usually hold that pose?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Tim: So how often do you do that pose?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Tim: So how often do you do that pose?
```

### block 369，position 15

原句：
```text
John: I typically hold it for 30-60 seconds.
```

无压缩SONAR编解码：
```text
John: I typically hold it for 30-60 seconds.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I typically hold it for 30-60 seconds.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I typically hold it for 30-60 seconds.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I'm usually hold it by 30 seconds.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I'm usually I hold for seconds.
```

### block 497，position 0

原句：
```text
John: Hey! Glad to finally talk to you.
```

无压缩SONAR编解码：
```text
John: Hey! Glad to finally talk to you.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Hey! Glad to finally talk to you.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Hey! Glad to finally talk to you.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Hey. Glad to be talking to you finally.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Hey. Glad to be talking to you finally.
```

### block 497，position 1

原句：
```text
John: I want to ask you, what motivates you?
```

无压缩SONAR编解码：
```text
Jon: I want to ask you, what motivates you?
```

单次PCA压缩，512维，直接展开解码：
```text
Jon: I want to ask you, what motivates you?
```

单次PCA压缩，single.pt还原后解码：
```text
Jon: I want to ask you, what motivates you?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I want to ask, what do you motivate?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I want to ask, what do you motivate?
```

### block 497，position 2

原句：
```text
James: Hey John! Video games give me tons of joy and excitement, so they keep me motivated!
```

无压缩SONAR编解码：
```text
James: Hey John! Video games give me a lot of joy and excitement, so they keep me motivated!
```

单次PCA压缩，512维，直接展开解码：
```text
James: Hey John! Video games give me a lot of fun and excitement, so they keep me motivated!
```

单次PCA压缩，single.pt还原后解码：
```text
James: Hey! Video games give me a lot of fun and excitement, so they keep me motivated!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Hey! Games and video games give me a lot of excitement! I can get excited!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Hey! Games and video games give me a lot of excitement! I can get excited!
```

### block 497，position 3

原句：
```text
John: Cool, James! I'm a big video game fan too.
```

无压缩SONAR编解码：
```text
John: Cool, James! I'm also a big fan of video games.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Cool, James! I'm also a big fan of video games.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Cool, James! I'm also a big fan of video games.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Great! I'm also a big fan of video games.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Cool. I'm also a big fan of video games.
```

### block 497，position 4

原句：
```text
John: They help me relax after a long day.
```

无压缩SONAR编解码：
```text
John: They help me to relax after a long day.
```

单次PCA压缩，512维，直接展开解码：
```text
John: They help me to relax after a long day.
```

单次PCA压缩，single.pt还原后解码：
```text
John: They help me to relax after a long day.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: It helps me to chill out after a long day of work.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: It helps me to chill out after a long day of work.
```

### block 497，position 5

原句：
```text
John: What game are you currently enjoying the most?
```

无压缩SONAR编解码：
```text
John: What game are you currently enjoying most?
```

单次PCA压缩，512维，直接展开解码：
```text
John: What game are you currently enjoying most?
```

单次PCA压缩，single.pt还原后解码：
```text
John: What game are you currently enjoying most?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: What game are you most enjoying right now?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: What game are you most enjoying right now?
```

### block 497，position 6

原句：
```text
James: I'm totally into The Witcher 3 right now.
```

无压缩SONAR编解码：
```text
James: I'm totally into The Witcher 3 right now.
```

单次PCA压缩，512维，直接展开解码：
```text
James: I'm totally into The Witcher 3 right now.
```

单次PCA压缩，single.pt还原后解码：
```text
James: I'm totally into The Witcher 3 right now.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
I'm: I'm really into the Vampire now.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
I'm: I'm really into the Vampire now.
```

### block 497，position 7

原句：
```text
James: The story and atmosphere are amazing.
```

无压缩SONAR编解码：
```text
James: The story and the atmosphere are amazing.
```

单次PCA压缩，512维，直接展开解码：
```text
James: The story and the atmosphere are amazing.
```

单次PCA压缩，single.pt还原后解码：
```text
James: The story and the atmosphere are amazing.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: The scene and culture is amazing.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: The scene and culture is amazing.
```

### block 497，position 8

原句：
```text
James: Have you tried it yet?
```

无压缩SONAR编解码：
```text
James: Have you tried it already?
```

单次PCA压缩，512维，直接展开解码：
```text
James: Have you tried it already?
```

单次PCA压缩，single.pt还原后解码：
```text
James: Have you tried it already?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Have you tried it yet?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Have you tried it yet?
```

### block 497，position 9

原句：
```text
John: Haven't played it yet, but I hear it's awesome.
```

无压缩SONAR编解码：
```text
John: Haven't played it yet, but I heard it's awesome.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Haven't played it yet, but I heard it's awesome.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Haven't played it yet, but I heard it's awesome.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I haven't played yet, but I heard it's awesome.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I haven't played yet, but I heard it's awesome.
```

### block 497，position 10

原句：
```text
John: Gonna give it a go.
```

无压缩SONAR编解码：
```text
John: Gonna give it a try.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Gonna give it a try.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Gonna give it a try.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I'm going to try it.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I'm gonna try it.
```

### block 497，position 11

原句：
```text
John: BTW, just signed up for a programming class.
```

无压缩SONAR编解码：
```text
J: By the way, just signed up for a programming class.
```

单次PCA压缩，512维，直接展开解码：
```text
J: By the way, I just signed up for a programming class.
```

单次PCA压缩，single.pt还原后解码：
```text
John: By the way, I just signed up for a programming class.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
JW: Just, uh, I just signed up for a programming lesson.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Well, just now I've signed up for a programming lesson.
```

### block 497，position 12

原句：
```text
John: Have you ever done any programming?
```

无压缩SONAR编解码：
```text
John: Have you ever done any programming?
```

单次PCA压缩，512维，直接展开解码：
```text
John: Have you ever done any programming?
```

单次PCA压缩，single.pt还原后解码：
```text
John: Have you ever done any programming?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Have you ever done programming?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Have you ever done programming?
```

### block 497，position 13

原句：
```text
James: Programming is an awesome skill.
```

无压缩SONAR编解码：
```text
James: Programming is an awesome skill.
```

单次PCA压缩，512维，直接展开解码：
```text
James: Programming is an awesome skill.
```

单次PCA压缩，single.pt还原后解码：
```text
James: Programming is an awesome skill.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Programming is an amazing skill.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Programming is an amazing skill.
```

### block 497，position 14

原句：
```text
James: I tried it out one in college and now it`s all my life.
```

无压缩SONAR编解码：
```text
James: I tried it one out at college and now it's my whole life.
```

单次PCA压缩，512维，直接展开解码：
```text
James: I tried it one on at college and now it's all my life.
```

单次PCA压缩，single.pt还原后解码：
```text
James: I tried it one on at college and now it's all my life.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: I've tried it on a college, but it's my life.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: I've tried it on a course, but it's my life.
```

### block 497，position 15

原句：
```text
James: Good luck in the class!
```

无压缩SONAR编解码：
```text
James: Good luck in the class!
```

单次PCA压缩，512维，直接展开解码：
```text
James: Good luck in the class!
```

单次PCA压缩，single.pt还原后解码：
```text
James: Good luck in the class!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Good luck in the class!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Good luck in the class!
```

### block 501，position 0

原句：
```text
James: I'll be looking forward to it.
```

无压缩SONAR编解码：
```text
James: I'll be looking forward to it.
```

单次PCA压缩，512维，直接展开解码：
```text
James: I'll be looking forward to it.
```

单次PCA压缩，single.pt还原后解码：
```text
James: I'll be looking forward to it.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: I'm looking forward to it.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: I'm looking forward to it.
```

### block 501，position 1

原句：
```text
James: By the way, yesterday I went bowling and got 2 strikes. I love bowling!
```

无压缩SONAR编解码：
```text
James: By the way, yesterday I went bowling and got 2 strikes! I love bowling!
```

单次PCA压缩，512维，直接展开解码：
```text
James: By the way, yesterday I went bowling and got two strikes! I love bowling!
```

单次PCA压缩，single.pt还原后解码：
```text
James: By the way, yesterday I went bowling and got 2 strikes! I love bowling!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Yeah, I went to bowling last week and I played Tennis! I love it!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Yeah, I went on break yesterday and I played bowling! I liked it!
```

### block 501，position 2

原句：
```text
John: I'm sure you're very good at this.
```

无压缩SONAR编解码：
```text
John: I'm sure you're very good at this.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I'm sure you're very good at this.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I'm sure you're very good at this.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I'm sure you're very good at that.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I'm sure you're very good at that.
```

### block 501，position 3

原句：
```text
John: Unfortunately, I can’t share my love for him with you, my fingers are too big.
```

无压缩SONAR编解码：
```text
John: Unfortunately, I can't share my love for him with you, my fingers are too big.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Unfortunately, I can't share my love for him with you, my fingers are too big.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Unfortunately, I can't share my love for him with you, my fingers are too big.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Yeah. I don't wish I can't your my affects with my, I'm too much with mine.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Uh, I'm sorry I can't your my love with me, I have my fingers too.
```

### block 501，position 4

原句：
```text
John: Perhaps I should take up exercise, at least start going for a run in the morning.
```

无压缩SONAR编解码：
```text
Jon: Maybe I should start exercising, at least start going for a run in the morning.
```

单次PCA压缩，512维，直接展开解码：
```text
Jon: Maybe I should start exercising, at least start running in the morning.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Maybe I should start exercising, at least start running in the morning.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Maybe I should try running, maybe I should go jogging every day.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Maybe I should try a workout, just to go jogging sometime.
```

### block 501，position 5

原句：
```text
John: And I also don’t like bowling itself, to be honest.
```

无压缩SONAR编解码：
```text
John: And I'm also don't like the bowling itself, to be honest.
```

单次PCA压缩，512维，直接展开解码：
```text
John: And I also don't like the bowling itself, to be honest.
```

单次PCA压缩，single.pt还原后解码：
```text
John: And I also don't like the bowling itself, to be honest.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: I'm also don't like booze Courtship, actually.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: I'm also don't like booze Courtship, actually.
```

### block 501，position 6

原句：
```text
James: It's a pity, it would be nice to go play with you one day.
```

无压缩SONAR编解码：
```text
James: It's a shame, it would be nice to go play with you one day.
```

单次PCA压缩，512维，直接展开解码：
```text
James: It's a shame, it would be nice to go play with you one day.
```

单次PCA压缩，single.pt还原后解码：
```text
James: It's a shame, it would be nice to go play with you one day.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: It's nice, it would be nice to be able to play with you someday.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: It's nice, it would be nice to be able to play with you someday.
```

### block 501，position 7

原句：
```text
John: Well, I'm sure we can do something else.
```

无压缩SONAR编解码：
```text
John: Well, I'm sure we can do something else.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Well, I'm sure we can do something else.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Well, I'm sure we can do something else.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Well, I'm sure you can do something else.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Well, I'm sure you can do something else.
```

### block 501，position 8

原句：
```text
John: We can play slot machines and arcades, for example.
```

无压缩SONAR编解码：
```text
John: We can play slot machines and arcades, for example.
```

单次PCA压缩，512维，直接展开解码：
```text
John: We can play slot machines and arcades, for example.
```

单次PCA压缩，single.pt还原后解码：
```text
John: We can play slot machines and arcades, for example.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: You could play arcades and slot machines, too.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: You could play arcades and slot machines, too.
```

### block 501，position 9

原句：
```text
James: The last time I played at the slot machines, I was so engrossed in the game that I didn't notice my wallet being taken out of my pocket. Sad story.
```

无压缩SONAR编解码：
```text
James: The last time I played at slot machines, I was so wrapped up in the game that I did not notice that my wallet was taken out of my pocket. Sad story.
```

单次PCA压缩，512维，直接展开解码：
```text
James: The last time I played slot machines, I was so caught up in the game that I did not notice that I had taken my wallet out of my pocket. Sad.
```

单次PCA压缩，single.pt还原后解码：
```text
James: Last time I played slot machines, I was so caught up in the game that I did not notice that my purse had been taken out of my pocket. Sad thing.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: The last time I was playing with the computer, I hadn't noticed it and I hadn't noticed it.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: I've been playing the computer game for as long as I can remember and I didn't think I'd miss it.
```

### block 501，position 10

原句：
```text
John: I'm sorry to hear it.
```

无压缩SONAR编解码：
```text
John: I'm sorry to hear it.
```

单次PCA压缩，512维，直接展开解码：
```text
John: I'm sorry to hear that.
```

单次PCA压缩，single.pt还原后解码：
```text
John: I'm sorry to hear it.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jim: I'm sorry to hear that.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jim: I'm sorry to hear that.
```

### block 501，position 11

原句：
```text
John: Well, I'll be nearby, I'll look after your pockets.
```

无压缩SONAR编解码：
```text
John: Well, I'll be nearby, I'll watch your pockets.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Well, I'll be nearby, I'll watch your pockets.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Well, I'll be nearby, I'll watch your pockets.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: Well, I'm going to be on the side and I'll look after your pockets.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: Well, I'm going to be on the side and I'll look after your pockets.
```

### block 501，position 12

原句：
```text
James: Still, maybe we can try something different?
```

无压缩SONAR编解码：
```text
James: Still, maybe we can try something different?
```

单次PCA压缩，512维，直接展开解码：
```text
James: Yet, maybe we can try something different?
```

单次PCA压缩，single.pt还原后解码：
```text
James: Yet, maybe we can try something different?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: Maybe but we should try some other way?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: Maybe but we could try some other thing.
```

### block 501，position 13

原句：
```text
John: Heard about VR gaming? It's pretty immersive.
```

无压缩SONAR编解码：
```text
John: Have you heard about VR games? It's quite immersive.
```

单次PCA压缩，512维，直接展开解码：
```text
John: Have you heard about VR games? It's quite immersive.
```

单次PCA压缩，single.pt还原后解码：
```text
John: Have you heard of VR games? It's quite immersive.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
George: Did you ever hear video games? It's quite entertaining.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
George: Did you ever hear gameplay video games? It's quite entertaining.
```

### block 501，position 14

原句：
```text
John: We can try it together!
```

无压缩SONAR编解码：
```text
John: We can try it together!
```

单次PCA压缩，512维，直接展开解码：
```text
John: We can try it together!
```

单次PCA压缩，single.pt还原后解码：
```text
John: We can try it together!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
John: You can try it together!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
John: You can try it together!
```

### block 501，position 15

原句：
```text
James: I tried it - it's crazy how real it feels!
```

无压缩SONAR编解码：
```text
James: I tried it - it's crazy how real it feels!
```

单次PCA压缩，512维，直接展开解码：
```text
James: I tried it - it's crazy how real it feels!
```

单次PCA压缩，single.pt还原后解码：
```text
James: I tried it - it's crazy how real it feels!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
James: I've tried it; it's how awesome it is!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
James: I've tried it; it's how awesome it is!
```

### block 665，position 0

原句：
```text
Jolene: I can tell you about it if you're interested.
```

无压缩SONAR编解码：
```text
Jolene: I can tell you about it if you are interested.
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: I can tell you about it if you are interested.
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: I can tell you about it if you are interested.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolene: I can tell it to you if you are interested.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: I can tell by it if you are interested.
```

### block 665，position 1

原句：
```text
Jolene: It took a bit of experimenting, but it's really helped me.
```

无压缩SONAR编解码：
```text
Jolene: It took a little experimenting, but it really helped me.
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: It took a little experimenting, but it really helped me.
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: It took a little experimenting, but it really helped me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolene: It had to do with some experimentation, but I did it.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: It had to do with some experimentation, but I did it.
```

### block 665，position 2

原句：
```text
Deborah: Sounds great! Let's set up a coffee date and talk about it!
```

无压缩SONAR编解码：
```text
Deborah: Sounds great! Let's set up a coffee date and talk about it!
```

单次PCA压缩，512维，直接展开解码：
```text
Deborah: It sounds great! Let's set up a coffee date and talk about it!
```

单次PCA压缩，single.pt还原后解码：
```text
Deborah: It sounds great! Let's set up a coffee date and talk about it!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Deborah: That's nice! Let's get together for a coffee and talk it over!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Deborah: That's nice! Let's get together for a coffee and talk it over!
```

### block 665，position 3

原句：
```text
Jolene: Wanna meet up at that cafe next Monday?
```

无压缩SONAR编解码：
```text
Want to meet us at that cafe next Monday?
```

单次PCA压缩，512维，直接展开解码：
```text
Want to meet at that cafe next Monday?
```

单次PCA压缩，single.pt还原后解码：
```text
Want to meet me at that cafe next Monday?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Joan: Can you go to the cafe next Monday at this?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Joan: Can you go to the cafe next Monday at this?
```

### block 665，position 4

原句：
```text
Jolene: Let's try fresh pastries.
```

无压缩SONAR编解码：
```text
Let's try fresh pastry.
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: Let's try fresh pastry.
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: Let's try fresh pastry.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolene: You can try fresh pastries.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: You should try fresh pastries.
```

### block 665，position 5

原句：
```text
Deborah: Sounds good, Jolene! When did you have in mind? That cafe rocks.
```

无压缩SONAR编解码：
```text
Deborah: Sounds good, Jolene! When did you have in mind? That cafe blows.
```

单次PCA压缩，512维，直接展开解码：
```text
Deborah: That sounds good, Jolene! When did you have in mind? That cafe's awesome.
```

单次PCA压缩，single.pt还原后解码：
```text
Deborah: Sounds good, Jolene! When did you have in mind? That cafe's awesome.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolly: That sounds great! Where's the coffee?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolly: That sounds great! Where's the coffee?
```

### block 665，position 6

原句：
```text
Jolene: How about Wednesday at 4?
```

无压缩SONAR编解码：
```text
How about Wednesday at 4?
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: How about Wednesday at 4?
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: How about Wednesday at 4?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Julie: How about on Wednesday at 4?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Julie: How about on Wednesday at four?
```

### block 665，position 7

原句：
```text
Jolene: Can't wait to catch up over coffee!
```

无压缩SONAR编解码：
```text
Jolene: Can't wait to catch up over coffee!
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: Can't wait to catch up on coffee!
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: Can't wait to catch up on coffee!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolene: I can't wait to catch up with coffee!
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: I can't wait to catch up with coffee!
```

### block 665，position 8

原句：
```text
Deborah: That pic looks so peaceful.
```

无压缩SONAR编解码：
```text
Deborah: That picture looks so peaceful.
```

单次PCA压缩，512维，直接展开解码：
```text
Deborah: That picture looks so peaceful.
```

单次PCA压缩，single.pt还原后解码：
```text
Deborah: That picture looks so peaceful.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Deborah: That picture is so peaceful.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Deborah: That picture is so peaceful.
```

### block 665，position 9

原句：
```text
Deborah: Reminded me of a cool hidden coffee shop near me. Rate it!
```

无压缩SONAR编解码：
```text
Reminded me of a cool hidden coffee shop near me.Score it!
```

单次PCA压缩，512维，直接展开解码：
```text
Deborah: Reminded me of a cool hidden coffee shop near me.Count it!
```

单次PCA压缩，single.pt还原后解码：
```text
Deborah: Reminded me of a cool hidden coffee shop near me. Rank it!
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Deborah: It looked like a cool coffee shop near me, you know?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Deborah: It looked like a cool coffee shop in my neighborhood.
```

### block 665，position 10

原句：
```text
Jolene: Tell me more about it when we meet, maybe next time we’ll be there.
```

无压缩SONAR编解码：
```text
Jolene: Tell me more about it when we meet, maybe next time we'll be there.
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: Tell me more about it when we meet, maybe next time we'll be there.
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: Tell me more about it when we meet, maybe next time we'll be there.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolene: You can tell me later when we do, so I'll be there one more time.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: Maybe I'll be able to talk to you.
```

### block 665，position 11

原句：
```text
Deborah: Sorry, I remembered that I already have plans for this day.
```

无压缩SONAR编解码：
```text
Deborah: Sorry, I remembered that I already have plans for this day.
```

单次PCA压缩，512维，直接展开解码：
```text
Deborah: Sorry, I remembered I already have plans for this day.
```

单次PCA压缩，single.pt还原后解码：
```text
Deborah: Sorry, I remembered I already have plans for this day.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Deborah: I'm sorry, I remember we've got some plan for today.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Deborah: I'm sorry, I remember we had some plan for today.
```

### block 665，position 12

原句：
```text
Jolene: Now I'll see when it's more convenient for me.
```

无压缩SONAR编解码：
```text
Jolene: Now I'll see when it's more convenient for me.
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: Now I'll see when it's more convenient for me.
```

单次PCA压缩，single.pt还原后解码：
```text
Jolene: Now I'll see when it's more convenient for me.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Jolene: I'll see when it's more convenient for me.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: I'll see when it's more convenient for me.
```

### block 665，position 13

原句：
```text
Deborah: Thank you for your understanding, I'm waiting.
```

无压缩SONAR编解码：
```text
Deborah: Thank you for your understanding, I am waiting.
```

单次PCA压缩，512维，直接展开解码：
```text
Deborah: Thank you for your understanding, I am waiting.
```

单次PCA压缩，single.pt还原后解码：
```text
Deborah: Thank you for your understanding, I am waiting.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Deborah: I'm thankful your understanding, I am waiting.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Deborah: I thank you for your understanding, I am waiting.
```

### block 665，position 14

原句：
```text
Jolene: How about Friday at 5?
```

无压缩SONAR编解码：
```text
Jolene: How about Friday at 5?
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: How about Friday at 5?
```

单次PCA压缩，single.pt还原后解码：
```text
How about Friday at 5?
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Julie: How about Friday at 7?
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Julie: How about Friday at 7?
```

### block 665，position 15

原句：
```text
Jolene: I will need to sort out the books from this bookcase and I will be free.
```

无压缩SONAR编解码：
```text
Jolene: I'll need to sort the books from this bookshelf and I'll be free.
```

单次PCA压缩，512维，直接展开解码：
```text
Jolene: I'll need to sort out the books from this bookshelf and I'll be free.
```

单次PCA压缩，single.pt还原后解码：
```text
I'll need to sort out the books from this bookcase and I'll be free.
```

不平衡树m1，压3次，128维，直接展开解码：
```text
Julie: I'll be able to pick up some books for the wardrobe, I'm free.
```

不平衡树m1，压3次，multi.pt还原后解码：
```text
Jolene: I'll be able to pick up books for the bookcase, I'm free.
```

