# 实验运行记录

时间均为北京时间（Asia/Shanghai）。实验依照 `AGENT.md` 顺序执行。
用户已授权在选定空闲 GPU 后使用本任务启动的临时进程保留该卡，在正式 GPU 任务开始前释放；只能结束本任务自己启动的进程。

### [0.1] 检查 GPU（2026-11-16 23:09 → 2026-11-16 23:10）

命令：`nvidia-smi`

结果：受限执行环境内首次查询返回无法连接 NVIDIA 驱动；随后在主机执行相同只读命令成功。主机查询时间为 2026-11-16 23:09:47，驱动 590.48.01，CUDA Version 13.1。共有 5 张 NVIDIA H800 PCIe，各卡都有计算进程：

```text
GPU 0: 80615 / 81559 MiB, utilization 100%, compute PID 1792659
GPU 1: 79613 / 81559 MiB, utilization 100%, compute PID 1792660
GPU 2: 39125 / 81559 MiB, utilization  59%, compute PIDs 2530341, 2533845
GPU 3: 39125 / 81559 MiB, utilization  48%, compute PIDs 2530342, 2533846
GPU 4:  4505 / 81559 MiB, utilization  63%, compute PID 2437511
GPU 4 compute process: ...iniconda3/envs/gpu/bin/python (4482 MiB)
```

在受限执行环境中使用 `ps -p 2437511 -o user=,pid=,lstart=,args=` 查询不到对应主机进程，无法确认其所属用户和用途。

验收：未通过。未找到没有其他计算任务运行的空闲 H800，触发步骤 0.1 的停止条件。4 号卡显存占用较低，但并非空闲，不能据此选定。

改动：仅创建本运行记录；未修改实验代码，未安装依赖，未启动 GPU 占用进程，未结束任何既有进程。

后续状态：步骤 0.2 及所有实验均未运行，原因是步骤 0.1 未通过。需有空闲 H800，或由用户明确确认可使用的 GPU 与既有占用情况后再继续。

### [0.1 续] 用户指定共用 4 号卡（2026-11-16 23:12 → 2026-11-16 23:14）

用户指令："你先用四卡执行吧，我看还剩一半能用"。结合前文按物理 GPU 4 理解，仍只使用一张卡；用户明确授权共用，覆盖初次检查的空闲要求。

命令：`export CUDA_VISIBLE_DEVICES=4; nvidia-smi -i 4`。

结果：23:12:22 显示 GPU 4 使用 4505 / 81559 MiB，GPU 利用率 12%。既有 PID 2437511 属于 duyl，正在运行其训练任务，保持不动。驱动支持 CUDA 13.1，满足 cu124 要求。

改动与原因：
- 新增 `gpu_hold.py`：通过系统 Python 的 ctypes 调用 CUDA 驱动，仅在 PCI 地址 0000:d8:00.0 的指定卡分配 1 GiB，不运行计算内核；正式 GPU 工作前通过项目内停止文件释放，有 12 小时到期保护。
- 新增 `project_env.sh`、`.condarc`：环境名仍为 dmem，环境、包缓存、下载模型、临时文件全部放在本项目中。主机剩余磁盘约 38 GiB，pip 不保留下载缓存。
- `setup_env.sh` 锁定 torch/torchaudio 2.6.0、fairseq2 0.4.6、sonar-space 0.4.0，避免无版本上限安装拉入不匹配的新 fairseq2/SONAR 和 torch。官方兼容说明：https://github.com/facebookresearch/SONAR#versions ，https://github.com/facebookresearch/fairseq2/tree/v0.4.6#variants 。属于环境适配，不改变方法。
- `encode.py` 修复 E0 流程缺失文件：编码完成时同时保存对应 `*_sents.json`。原代码仅在阶段 3 标准化时生成这些文件，阶段 2 的解码器却已依赖它，导致 E0 无法独立运行。句子顺序及内容与后续标准化输出一致。

执行说明：首次仅后台启动的两个进程未能持续存活，日志为空；未选用其 PID 做任何终止操作。重新使用保留父会话的 nohup 后台启动方式。安装和 GPU 保留进程的 PID、输出位于 `logs/`。

验收：按用户覆盖后的共用要求通过。`logs/gpu_hold.log` 记录 23:13:50 已在 PCI 0000:D8:00.0 保留 1 GiB，主机 PID 2550789；未运行计算内核。

### [0.2] 建立 conda 环境（2026-11-16 23:13 → 进行中）

命令：`source project_env.sh; nohup bash setup_env.sh > logs/setup_env.log 2>&1 &`，保留父会话并等待安装退出，退出码写入 `logs/setup_env.exit`。

结果：已在 `.conda/envs/dmem` 建立 Python 3.10 环境，安装 libsndfile，开始下载 PyTorch 和相关依赖。

验收：进行中，尚未运行后续数据步骤。

改动：兼容版本固定和项目内缓存设置，详见上一节。

环境准备补充：大型依赖从官方源下载较慢。已只读检查既有用户 pip 缓存，没有找到可复用的大文件；小规模分段并行和国内镜像速度测试未见明显提升，未改变正式安装源，也未修改既有环境。

执行编排：新增 `run_to_e0.sh`，后台等待环境安装退出并重新验证版本和 CUDA，通过后才依次执行 1.1、1.2、2.1。每步失败即记录并停止，E0 完成后写入 20 对原样 REF/HYP 和全部 JSON 数值，生成 `results/E0_AWAITING_CONFIRMATION` 并暂停，绝不自行进入阶段 3。辅助脚本仅编排既定命令与验收，不改动方法；通过项目内停止文件切换本任务自己的临时 GPU 占用。

### [执行中断] 步骤 0.2（2026-11-16 23:33:18）
验收：未通过，后台执行退出码 1。须检查对应步骤日志，后续步骤未执行。

### [0.2 恢复] 下载失败后的环境适配（2026-11-17 09:06 → 进行中）

原因：前次 cuDNN 下载在 487.5 / 664.8 MB 时用尽 pip 续传次数，最后出现网络代理连接拒绝；pip 清理临时目录导致不完整文件未保留。当前只读网络检查中 PyPI 和 PyTorch 官方索引均已恢复 HTTP 200。GPU 保留进程一直存活，当前仍只占用指定 4 号卡。

改动：新增 `download_env_wheels.py`，从 PyTorch 官方索引读取 torch/torchaudio 2.6.0+cu124 的文件和 SHA256，再从 torch 官方元数据解析精确 CUDA 依赖，并从官方 PyPI 查询文件及 SHA256。下载文件保存在项目 `.wheels/`，断网后保留 partial 文件供下次续传，完整下载后必须通过 SHA256 校验；官方清单写入 `results/env_download_manifest.json`。`setup_env.sh` 改为先缓存、校验这些原版本 wheel 再本地安装，避免 pip 临时文件清理造成重下；同时在项目环境中提高 pip 网络超时和重试次数。没有改变实验方法或依赖目标版本。

后续：重新运行环境准备，成功后仍逐步验收，E0 后暂停。

恢复过程补充：第一次恢复在解析官方元数据时遇到 `Requires-Dist` 的带括号版本格式，尚未开始正式大文件下载即退出。已改用 `packaging.requirements.Requirement` 标准解析器，并根据官方元数据核对所有精确依赖；属于下载辅助程序的 bug 修复。`setup_env.sh` 还增加已安装 libsndfile 的检查，重试时跳过重复 conda 求解。第二次恢复日志显示 CUDA nvrtc/runtime/cupti 三个 wheel 已通过官方 SHA256 校验，正在下载 cuDNN。历史安装及编排输出保留在 `logs/*attempt1.log` 和 `logs/*attempt2.log`。

### [执行中断] 步骤 0.2（2026-11-17 09:20:09）
验收：未通过，后台执行退出码 1。须检查对应步骤日志，后续步骤未执行。

GPU 保留续期（2026-11-17T09:21:56.375608+08:00）：原进程 2550789 接近 12 小时期限，先启动新的 1 GiB 保留进程 3975529，核实就绪后仅结束本任务原进程，保留连续性；新进程同样最多 12 小时且正式任务前释放。未操作其他用户进程。

### [执行中断] 步骤 0.2（2026-11-17 09:27:20）
验收：未通过，后台执行退出码 1。须检查对应步骤日志，后续步骤未执行。

### [0.2 存储适配] 迁移至数据盘（2026-11-17T09:34:12.472235+08:00）

原因：系统盘账号软配额 20480 MiB、硬上限 22528 MiB，安装达到 22522 MiB 后报 Disk quota exceeded。已只删除本次完整安装的 12 个依赖对应的缓存 wheel，回收 1490964364 字节（详见 results/env_cache_cleanup.json），仍不足以容纳完整环境和 SONAR 模型。

改动：将整个项目复制至 /mnt/disk2/lj/dmem（该卷剩余约 1.7 TiB），原 /home/lj/wtr/dmem 保留为指向同一项目的符号链接；代码、独立 dmem 环境、模型、数据、日志仍全在同一个项目目录。使用 rsync -aH 保留文件、链接和内部硬链接，再用 rsync -rlHnc 校验所有源文件内容，无差异。验收日志 logs/migration_verify.log 为空。现有环境前缀保留原路径，经符号链接仍可访问，未修改其他环境和其他用户文件。GPU 保留进程在迁移期间保持运行。

迁移后验收：原路径下的环境 Python 与 packaging 可正常运行，GPU ready PID 仍为 3975529。校验通过后仅删除系统盘的本次迁移备份，项目完整副本保存在数据盘。下载辅助程序增加对“已完整安装且所有 RECORD 文件存在的相同版本依赖”的检查，跳过此前清理掉的冗余 wheel 下载，避免重复流量；尚未完整安装的依赖仍须下载并校验。

### [0.2 验收] 环境就绪（2026-11-17 09:37:56）
命令：`source project_env.sh; conda activate dmem; python`（版本及 SONAR 导入检查，输出见 logs/env_check.log）。
结果：
```text
torch 2.6.0+cu124 cuda available True
sonar import ok
device NVIDIA H800 PCIe
```
验收：通过。改动：见 0.1 续所列环境适配。

### [1.1] 下载并检查（2026-11-17 09:37:56 → 2026-11-17 09:38:22）
命令：`curl -L -o data/raw/locomo10.json https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json; python prep_data.py --inspect`，随后验证字段和样本数量。
结果：
```text
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Generating train split:   0%|          | 0/17940 [00:00<?, ? examples/s]Generating train split: 100%|██████████| 17940/17940 [00:00<00:00, 188560.01 examples/s]
Generating validation split:   0%|          | 0/3000 [00:00<?, ? examples/s]Generating validation split: 100%|██████████| 3000/3000 [00:00<00:00, 120609.16 examples/s]
Generating test split:   0%|          | 0/2505 [00:00<?, ? examples/s]Generating test split: 100%|██████████| 2505/2505 [00:00<00:00, 102242.36 examples/s]
== MSC split train 17940 rows; columns ['dataset', 'dialoug_id', 'session_id', 'persona1', 'persona2', 'dialogue', 'speaker']
{'dataset': 'MSC', 'dialoug_id': 0, 'session_id': 0, 'persona1': ['My favorite hobbies are based on old fashioned life skills.', 'I race large felines who are in captivity to remain healthy.', 'I was a really good runner when I was younger.'], 'persona2': ['I love to redesign houses.', 'Killing for sport is my hobby.', 'I shot an arrow the other day!.'], 'dialogue': ["Hi, how are you doing? I'm getting ready to do some cheetah chasing to stay in shape.", 'You must be very fast. Hunting is one of my favorite hobbies.', 'I am! For my hobby I like to do canning or some whittling.'], 'speaker': ['Speaker 1', 'Speaker 2', 'Speaker 1']}
== MSC split validation 3000 rows; columns ['dataset', 'dialoug_id', 'session_id', 'persona1', 'persona2', 'dialogue', 'speaker']
{'dataset': 'MSC', 'dialoug_id': 0, 'session_id': 0, 'persona1': ['Bride of chucky is the best film out there.', 'My wife works, so I take care of our children.', 'I dad was an employee of a big diy store.'], 'persona2': ["I've been know to finish almost two dozen novels in a twelve month period.", 'My part time gig has me doing some pretty brave things.', 'I have special dietary restrictions.'], 'dialogue': ['Hello what are doing today?', 'I am good, I just got off work and tired, I have two jobs.', 'I just got done watching a horror movie'], 'speaker': ['Speaker 1', 'Speaker 2', 'Speaker 1']}
== MSC split test 2505 rows; columns ['dataset', 'dialoug_id', 'session_id', 'persona1', 'persona2', 'dialogue', 'speaker']
{'dataset': 'MSC', 'dialoug_id': 0, 'session_id': 0, 'persona1': ['I own a Jeep.', 'I enjoy exercising at the gym.', 'I have a marketing job.'], 'persona2': ["I don't own a car. I enjoy running and walking. I live in a small town. I live semi-close towkr.", "I'm a computer programmer.", 'I like grilling steak.'], 'dialogue': ['What kind of car do you own? I have a jeep.', "I don't own my own car! I actually really enjoying walking and running, but then again, I live in a small town and semi-close to work.", 'Ah I see! I like going to the gym to work out.'], 'speaker': ['Speaker 1', 'Speaker 2', 'Speaker 1']}
== LoCoMo 10 samples; conversation keys ['speaker_a', 'speaker_b', 'session_1_date_time', 'session_1', 'session_2_date_time', 'session_2', 'session_3_date_time', 'session_3']
[{'speaker': 'Caroline', 'dia_id': 'D1:1', 'text': 'Hey Mel! Good to see you! How have you been?'}, {'speaker': 'Melanie', 'dia_id': 'D1:2', 'text': "Hey Caroline! Good to see you! I'm swamped with the kids & work. What's up with you? Anything new?"}]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Raw data schema checks passed.
```
验收：通过。改动：无。

### [1.2] 预处理（2026-11-17 09:38:22 → 2026-11-17 09:38:31）
命令：`python prep_data.py`。
结果：
```text
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
test: 10 convs (dropped 0 short), 846 blocks, 13536 sents
valid: 253 convs (dropped 47 short), 806 blocks, 12896 sents
train: 8870 convs (dropped 1270 short), 28384 blocks, 454144 sents
LoCoMo 样例：
  Caroline: Hey Mel! Good to see you!
  Caroline: How have you been?
  Melanie: Hey Caroline! Good to see you!
  Melanie: I'm swamped with the kids & work.
  Melanie: What's up with you? Anything new?
  Caroline: I went to a LGBTQ support group yesterday and it was so powerful.
MSC 样例：
  Katherine: Hello, how are you doing?
  Angela: Goood, been sober for over a year now. You?
  Katherine: Congratulations on the sobriety! I'm good.
  Katherine: What is your job?
  Angela: I own mark's mechanic and more, ever heard of it?
  Katherine: No, I haven't. I'm a beach lifeguard, so I don't know about mechanics.
```
验收：通过（训练块数至少 10000，句子带说话人前缀）。改动：无。

### [2.1 GPU 交接适配]

发现首次 SONAR 模型下载期间，encode.py 已启动但 CUDA 进程尚未出现；原编排在启动编码前释放临时占用，产生下载空档。新增 gpu_handoff.py，在编码与解码首次模型下载时保留 1 GiB，轮询 nvidia-smi 仅检查本任务已记录的主进程 PID，实际出现 CUDA 进程后才释放本任务临时占用。没有触碰其他进程；主任务异常退出则保持有 12 小时上限的保留并等待处理。日志见 logs/gpu_handoff.log 和 logs/gpu_hold_*download.log。

数据说明：验证集先划出 300 段原始 MSC 对话，按原脚本过滤短于一个块的对话后实际保留 253 段；未修改划分。LoCoMo 实际为 846 块，高于指南估计的 500–700 块，照实记录，不改变数据处理。

### [执行中断] 步骤 2.1（2026-11-17 09:43:37）
验收：未通过，后台执行退出码 1。须检查对应步骤日志，后续步骤未执行。

### [用户追加：GPU 保留量调整] 2026-11-17T09:44:37.666797+08:00

用户明确要求占用物理 GPU 4 约 40 GB，正式任务需要用卡时再释放。将 gpu_hold.py 分配量由 1 GiB 改为 40 GiB，取消原先 12 小时到期，保留 gpu_hold.stop 释放接口；增加 ready 文件所有权检查。只替换本任务的临时占用进程，未修改或终止他人的进程，也未启动或重启实验。

进程切换：新进程先分配成功，随后仅向确认归属本用户且运行 gpu_hold.py 的旧进程 4024775 发送 SIGTERM，新占用 PID 4032254。PID 与 ready 文件已同步，沿用现有 GPU 交接机制。日志：logs/gpu_hold_40g.log。

### [2.1 网络适配重试] 2026-11-17 09:46:47
前次官方编码模型下载不足预期字节数，fairseq2 默认清理了不完整文件。新增 prefetch_sonar.py，对原官方 encoder、decoder、tokenizer 进行保留 partial 的续传，按 HTTP 长度和可用 ZIP CRC 验证并记录本地 SHA256；直接预填同一 fairseq2 缓存，不修改模型和方法。下载期间保留原 GPU 占用，全部准备好后才交接给 E0 命令。

### [用户要求释放临时占用] 2026-11-17T09:52:18.150799+08:00

用户指令：先停掉占用进程。已核实 PID 4032254 属于当前用户且运行 gpu_hold.py，通过停止文件与 SIGTERM 仅结束该临时占用，并确认其已从 GPU 4 计算进程列表消失。未启动实验，未终止其他进程。

### [2.1] E0 结果

命令：`python encode.py --splits test; python decode_eval.py --src ceiling --name ceiling`。

结果（JSON 原样，全部字段）：

```json
{
  "name": "ceiling",
  "n_sent": 3200,
  "BLEU4": 77.13,
  "ROUGE_L": 91.45,
  "chrF": 87.99,
  "num_recall": 1.0,
  "n_num": 14,
  "name_recall": 0.9849,
  "n_name": 859,
  "speaker_acc": 0.9072
}
```

前 20 对 REF/HYP 原样：

```text
===== block 0 =====
REF: Caroline: Hey Mel! Good to see you!
HYP: Hey Mel! Good to see you!

REF: Caroline: How have you been?
HYP: Caroline: How have you been?

REF: Melanie: Hey Caroline! Good to see you!
HYP: Hey Caroline! Good to see you!

REF: Melanie: I'm swamped with the kids & work.
HYP: Melanie: I'm awash with the kids & work.

REF: Melanie: What's up with you? Anything new?
HYP: Melanie: What's up with you? Anything new?

REF: Caroline: I went to a LGBTQ support group yesterday and it was so powerful.
HYP: Caroline: I went to a LGBTQ support group yesterday and it was so powerful.

REF: Melanie: Wow, that's cool, Caroline!
HYP: Melanie: Wow, that is cool, Caroline!

REF: Melanie: What happened that was so awesome?
HYP: Melanie: What happened that was so awesome?

REF: Melanie: Did you hear any inspiring stories?
HYP: Melanie: Did you hear any inspiring stories?

REF: Caroline: The transgender stories were so inspiring!
HYP: Caroline: The transgender stories were so inspiring!

REF: Caroline: I was so happy and thankful for all the support.
HYP: Caroline: I was so happy and thankful for all the support.

REF: Melanie: Wow, love that painting!
HYP: Melanie: Wow, love that painting!

REF: Melanie: So cool you found such a helpful group.
HYP: Melanie: So cool you found such a helpful group.

REF: Melanie: What's it done for you?
HYP: Melanie: What's it done for you?

REF: Caroline: The support group has made me feel accepted and given me courage to embrace myself.
HYP: Caroline: The support group has made me feel accepted and given me courage to embrace myself.

REF: Melanie: That's really cool. You've got guts. What now?
HYP: Melanie: That's really cool. You got guts. What now?

===== block 1 =====
REF: Caroline: Gonna continue my edu and check out career options, which is pretty exciting!
HYP: Caroline: Gonna continue my edu and check out career options, which is pretty exciting!

REF: Melanie: Wow, Caroline! What kinda jobs are you thinkin' of?
HYP: Wow, Caroline, what kind of jobs are you thinking of?

REF: Melanie: Anything that stands out?
HYP: Melanie: Anything that stands out?

REF: Caroline: I'm keen on counseling or working in mental health - I'd love to support those with similar issues.
HYP: Caroline: I'm keen on counseling or working in mental health - I'd like to support those with similar problems.

```

验收：通过（输出文件和 20 对样例已记录）；质量须由用户审阅。改动：encode.py 提前保存原句文件，见前文。
开始时间：2026-11-17 09:58:52；结束时间：2026-11-17 10:03:11。
状态：E0 完成，按强制关卡暂停。未执行阶段 3、训练、E1/E2/E3；等待用户明确指令“继续”。

### [2.1 最终核验] E0 交付（2026-11-17T10:11:43.903365+08:00）

命令：读取 dec_ceiling.json、samples_ceiling.txt、RUNLOG.md 和 test_emb.npy 核验；通过 nvidia-smi 确认回到保留进程。

结果：test_emb.npy 为 [13536,1024]，与 test_sents.json 的 13536 句一一对应；评估 n_sent=3200；前 20 对原样 REF/HYP 与 RUNLOG 内容逐字一致；E0_AWAITING_CONFIRMATION 存在。全部指标及 20 对原样示例另整理至 results/e0_review.md。主任务结束后恢复 40 GiB 保留，PID 4078740，主机 nvidia-smi 显示约 41410 MiB（含上下文开销），其他用户原进程保持运行。

验收：通过。E0 已暂停等待用户确认，阶段 3、训练、E1/E2/E3 均未执行。改动：本次只新增复核文档并追加核验记录。

### [用户追加抽查] E0 说话人错误类型（2026-11-17T10:20:04.480841+08:00）

命令：按用户给出的 REF/HYP 正则读取已有 results/samples_ceiling.txt，以冒号前缀比较说话人。未重跑编码或解码。

结果：80 对样例中 7 对不一致，7 对全部没有说话人前缀；换成另一位说话人为 0，其他前缀格式为 0。详情保存 results/speaker_prefix_check.json。

结论：本次抽查属于用户所述第 1 种。汇报时说明“说话人指标偏严格，前缀丢失也被计为错误”；结论范围仅为前 5 块的 80 句，不将其外推为全部 3200 句的错误类型分布。

验收：完成。改动：仅新增抽查结果 JSON 和本条记录；继续停在 E0 确认关卡。

### [用户追加全量 E0] 开始（2026-11-17T10:29:24.055560+08:00）

范围：全部 10 段 LoCoMo 对话，13626 句，包含原分块时舍弃的 90 句尾部。复用已有 13536 句 SONAR 编码，仅补编码 90 句；不改变训练预处理和记忆块设计。

环境与超参数适配：新增 eval_sonar_full.py 按对话记录解码进度，保留全部 REF/HYP；解码 batch_size 从原默认 5 调到 32（允许的 bs 超参数），模型、eng_Latn、默认 beam search 和 max_seq_len=256 保持一致。原结果不覆盖；全量指标另存 dec_ceiling_full.json，原完整块范围另算 dec_ceiling_allblocks.json，以便区分数据范围。

同时按用户前次前缀规则统计全部句子的说话人不一致类型，保存全部证据，未知前缀先标记待审阅，不自动当作换人。

### [用户追加全量 E0] 结束（2026-11-17T10:35:08.404873+08:00）

命令：`python eval_sonar_full.py --bs 32`。退出码：0。

结果：
```json
{
  "name": "ceiling_full",
  "scope": "all 10 LoCoMo conversations, including incomplete-block tails",
  "n_conversations": 10,
  "n_sent": 13626,
  "BLEU4": 80.67,
  "ROUGE_L": 92.49,
  "chrF": 89.02,
  "num_recall": 0.9747,
  "n_num": 79,
  "name_recall": 0.9844,
  "n_name": 3014,
  "speaker_acc": 0.8374
}
```

验收：全量推理完成，等待产物核验及用户审阅；未进入阶段 3。全部 REF/HYP 见 results/predictions_ceiling_full.jsonl 和 results/samples_ceiling_full.txt。

### [全量 E0 最终核验] 2026-11-17T10:39:18.465810+08:00

结果：确认全部 10 段对话、13626 对 REF/HYP 与原始 LoCoMo 经既定切句后的完整句子顺序一致，包含全部 90 句尾部；完整块子集 13536 句，完整向量形状 [13626,1024]。samples_ceiling_full.txt 可按用户正则提取全部 13626 对。

说话人：2216 句不一致，其中无/非标准前缀 1942，大小写或引号 17，同对话明确换人 7，John→Jon 116，其他姓名缩写/拼写/前缀异常 134。116 处命中其他对话姓名全部只是 John→Jon，不把该自动分类视为跨对话混淆证据。7 处明确同对话串换已逐条记入 results/e0_full_review.md；其他异常的全部证据保留在 speaker_prefix_check_full.json。

数字：77/79；两个字符串未召回都为 4th→fourth，数值语义保留。专名：2967/3014。复核见 results/ceiling_full_audit.json。

按对话分布的 20 对原样示例：

```text
REF: Caroline: How have you been?
HYP: Caroline: How have you been?
```

```text
REF: Caroline: Hey Mel! Good to see you!
HYP: Hey Mel! Good to see you!
```

```text
REF: Gina: Sorry about your job Jon, but starting your own business sounds awesome!
HYP: Gina: Sorry about your job Jon, but starting your own business sounds awesome!
```

```text
REF: Gina: Hey Jon! Good to see you. What's up? Anything new?
HYP: Hey! Jon! Good to see you. What's up? Any new?
```

```text
REF: John: Anything exciting happening for you?
HYP: John: Anything exciting happening for you?
```

```text
REF: Maria: Hey John! Long time no see! What's up?
HYP: Hey John! Long time no see! What's up?
```

```text
REF: Nate: Anything fun going on?
HYP: Nate: Anything fun going on?
```

```text
REF: Nate: Hey Joanna! Long time no see! What's up?
HYP: Hey Joanna, long time no see! What's up?
```

```text
REF: Tim: Anything interesting happening for you?
HYP: Tim: Anything interesting happening for you?
```

```text
REF: Tim: Last night I joined a fantasy literature forum and had a great talk about my fave books.
HYP: T: Last night I joined a fantasy literature forum and had a great talk about my favorite books.
```

```text
REF: Audrey: So I got these new collars and tags for my dogs - so cute!
HYP: Audrey: So I got these new collars and tags for my dogs - so cute!
```

```text
REF: Audrey: Hey Andrew! Good to see ya!
HYP: Hey Andrew! Good to see you!
```

```text
REF: John: Hey! Glad to finally talk to you.
HYP: John: Hey! Glad to finally talk to you.
```

```text
REF: John: I want to ask you, what motivates you?
HYP: Jon: I want to ask you, what motivates you?
```

```text
REF: Deborah: How's your week going? Anything fun happened?
HYP: Deborah: How's your week going? Anything fun happened?
```

```text
REF: Jolene: Hi Deb! Good to meet you!
HYP: Hi Deb! Delighted to meet you!
```

```text
REF: Evan: Glad you asked, we went to Rockies, check it out.
HYP: Evan: Glad you asked, we went to Rockies, check it out.
```

```text
REF: Sam: Hey Evan, good to see you!
HYP: Hey Evan, good to see you!
```

```text
REF: Dave: I attended this awesome event recently.
HYP: Dave: I attended this awesome event recently.
```

```text
REF: Calvin: Hey Dave! Nice to meet you!
HYP: Hey Dave! Nice to meet you!
```

验收：通过；退出码 0，全部预测和指标均已保存，40 GiB 保留恢复，PID 4162087（nvidia-smi 显示 41410 MiB，含上下文开销）。未启动阶段 3 或训练。改动：只新增复核文档及审计 JSON，并追加本记录。

### [用户确认] 进入阶段 3（2026-11-17 10:52:15）
用户指令：“进入阶段3”。E0 关卡已获确认；本次按顺序执行 3.1、3.2、3.3。新增 run_stage3.sh 编排既定命令和显存交接、validate_stage3.py 核验实际数据形状/有限性/标准化/日程结构及多层节点与同对话连续块的对应关系；不修改实验方法。

### [3.1] 核心测试及冒烟测试（2026-11-17 10:52:15 → 2026-11-17 10:52:57）
命令：`python test_common.py; bash smoke_test.sh`。
结果：test_common 输出 all ok；smoke_test 输出 SMOKE TEST PASSED。冒烟结果仅来自 data_fake，不是实验数值。完整输出见 logs/test_common_stage3.log 和 logs/smoke_stage3.log。
验收：通过。改动：无。

### [阶段 3 中断] 步骤 3.2（2026-11-17 10:55:39）
验收：未通过，退出码 1。检查本步骤日志，后续步骤未执行。

### [3.2 标准化精度修复] 2026-11-17T11:00:46.003777+08:00

原因：编码已完成（train 454144 句，valid 12896 句），标准化验收发现训练标准化均值最大偏移 0.04200542361484452。以 float64 重新核算确认是 float32 在大量句向量上累加均值的精度误差，尤其维度 837 的实际标准差很小。诊断见 results/stage3_normalization_diagnostic.json，原 mu/sigma 保存在 data/*_before_precision_fix.npy。

改动：encode.py 仅将训练均值/标准差的累加改为 float64，随后转换为原有 float32 存储和计算格式；标准化公式、训练统计范围、+1e-6 稳定项、记忆块和模型设计不变，属于真正的数值 bug 修复。不会重跑 SONAR 编码，也不影响已完成的原始向量 E0。

验证适配：validate_stage3.py 校验保存的 mu/sigma 与高精度参考一致，并将标准差目标修正为 std_raw/(std_raw+1e-6)，保留原稳定项；低方差维度因该稳定项本就应略小于 1，不应被误判。仍严格检查零均值及相对参考的误差，不放宽均值标准来掩盖问题。common.py 未修改，已有单元测试和冒烟通过，无需重复。

重试：run_stage3_retry.sh 复用现有 train/valid 原始编码，仅从标准化重做 3.2，再顺序执行 3.3 和全部验收。CPU 步骤保持 40 GiB 显存保留。

### [3.2] 编码与标准化（2026-11-17 11:00:47 → 2026-11-17 11:01:19）
命令：`python encode.py --splits train valid; python encode.py --normalize; python validate_stage3.py --mode encoding`。
结果：
```text
train (28384, 16, 1024)
valid (806, 16, 1024)
test (846, 16, 1024)
```
验收：通过；数组形状、句子和块元数据对应、有限性、训练标准化均值和标准差检查已保存 results/stage3_encoding_validation.json。改动：无。编码后恢复 40 GiB 保留，CPU 步骤继续。

### [3.3] 退化日程与多层训练数据（2026-11-17 11:01:19 → 2026-11-17 11:02:07）
命令：`python make_segs.py --workers 8; python make_tree_data.py --workers 8; python validate_stage3.py --mode complete`。
结果：
```text
train sim (28384, 9, 16)
valid sim (806, 9, 16)
test sim (846, 9, 16)
lv 1 torch.Size([14641, 16, 1024])
lv 2 torch.Size([14641, 16, 1024])
```
验收：通过；全部数据形状、日程每步合并一对且不拆分、抽样最相似相邻合并一致性、多层同对话连续块对应关系，见 results/stage3_validation.json。
改动：CPU 多进程 workers 从默认 16 调至 8，与本会话可用 CPU 数一致；每个工作进程 BLAS/OMP 限为单线程，避免重复并行。未裁剪多层数据、未改变方法。

### [阶段 3 交付核验] 2026-11-17T11:03:34.427320+08:00

结果：3.1 单元测试与冒烟通过；3.2 train/valid/test 标准化形状分别 [28384,16,1024]、[806,16,1024]、[846,16,1024]；3.3 对应合并日程 [N,9,16]，两层训练数据各 [14641,16,1024]。全部验收详见 results/stage3_validation.json，最终退出码 0。

数值修复复核：标准化均值最大偏移由 0.04200542361484452 降至 4.179592232777408e-06，标准差对原有稳定项公式的最大误差为 1.8174535649784218e-06。属于统计累加精度 bug 修复，未改变方法；common.py 未修改。

验收：阶段 3 全部通过，STAGE3_COMPLETE 已写入。GPU 4 的 40 GiB 保留仍在运行，PID 26489。阶段 4 主模型训练尚未启动（ckpt/main.pt 不存在）；假数据冒烟模型仅位于 ckpt_fake。

### [阶段 4 前复核] 2026-11-17T11:08:40.912926+08:00

用户指令：“你检查一下验收结果满足要求吗，如果满足进行阶段4”。逐项对照 AGENT.md 复核阶段 3 的报告、单元/冒烟日志、实际数组的形状和类型、mu/sigma 有限性及标准化精度、数据和源码未在验收后被修改；全部满足要求。标准化最低标准差 0.9748016 与原 +1e-6 稳定项公式预期 0.9748005 一致，不是遗漏标准化。复核证据保存 results/stage4_preflight.json。

将执行一个多层主模型训练：`python train.py --multilevel --out ckpt/main.pt`，默认 steps=30000、bs=256、lr=3e-4，0/1/2 层样本数 [28384, 14641, 14641]，合计 57666。无方法改动。按指南仅在 OOM 时将 bs 降为 128；完成后若验证损失仍不低于基线，以 lr=1e-4 重训一次，仍不优则停止并附末 20 行日志。

### [阶段 4] 训练开始（2026-11-17T11:10:10.769218+08:00）

命令：`python train.py --multilevel --out ckpt/main.pt`，默认 steps=30000、bs=256、lr=3e-4。所有 GPU 命令限制 CUDA_VISIBLE_DEVICES=4。只训练本轮主模型，日志 logs/main.log，模型 ckpt/main.pt。

### [阶段 4] 训练与验收结束（2026-11-17T11:19:10.906625+08:00）

退出码：0。

结果：
```json
{
  "passed": true,
  "checkpoint_valid": true,
  "finite_parameters": true,
  "checkpoint": "ckpt/main.pt",
  "training_log": "ckpt/main_log.json",
  "completed_steps": 30000,
  "last_logged_step": 29999,
  "best_step": 4500,
  "step_indexing": "zero-based, as in train.py log",
  "best_validation_loss": 0.332338809967041,
  "no_restore_validation_loss": 0.3429650664329529,
  "absolute_loss_reduction": 0.010626256465911865,
  "relative_loss_reduction": 0.030983495130951534,
  "train_samples_total": 57666,
  "train_samples_by_level": [
    28384,
    14641,
    14641
  ],
  "train_args": {
    "data": "data",
    "sched": "sim",
    "K": 8,
    "multilevel": true,
    "only_tK": false,
    "steps": 30000,
    "bs": 256,
    "lr": 0.0003,
    "out": "ckpt/main.pt"
  },
  "log_entries": 61,
  "parameter_count": 19996160
}
```

验收：通过。

改动：只新增训练编排 run_stage4.sh 和验收脚本 validate_stage4.py，不修改训练算法、网络或损失；GPU 任务结束后恢复原 40 GiB 保留。

### [阶段 4 最终交付核验] 2026-11-17T11:20:36.153408+08:00

结果：已完成 30000 步，最佳日志步数 4500（从 0 编号），最佳验证损失 0.332338809967041，不还原基线 0.3429650664329529，验证损失相对降低 3.098350%。模型可严格加载且全部参数有限，训练日志完整（61 条验证记录）。详见 results/stage4_training.json、ckpt/main.pt、ckpt/main_log.json。

验收：通过，X<Y。保持原默认 bs=256、lr=3e-4，无需启用 OOM 或降学习率重试。GPU 4 的 40 GiB 保留已恢复，PID 92465；其他用户进程保持运行。阶段 5 尚未执行。改动：训练网络、损失、合并设计和采样方法均无改动。

### [5.1/5.2 前 GPU 交接] 2026-11-17T11:34:11.652745+08:00

用户指令：执行 5.1 和 5.2。确认阶段 4 已验收通过、主模型和测试数据存在。仅释放本任务临时占用 PID 92465，其他用户进程不动；正式评测限制 CUDA_VISIBLE_DEVICES=4。沿用用户“先停掉占用进程”的指令，本次评测结束后不自动恢复临时占用。

### [5.1] eval_none_sim（2026-11-17 11:34:15 → 2026-11-17 11:34:18）

命令：`python eval.py --mode none --tag none_sim `

结果：
```text
{"tag": "none_sim", "sched": "sim", "K": 8, "mode": "none", "project": false, "n": 846, "cos": 0.8297, "top1": 0.4834, "x_K": [0.8297, 0.4834]}

```

验收：命令退出码 0；输出内容待本轮最终核验。改动：无。

### [5.1] eval_main_cold（2026-11-17 11:34:18 → 2026-11-17 11:34:22）

命令：`python eval.py --ckpt ckpt/main.pt --mode cold --tag main_cold `

结果：
```text
/home/lj/wtr/dmem/.conda/envs/dmem/lib/python3.10/site-packages/torch/nn/modules/transformer.py:385: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  warnings.warn(
{"tag": "main_cold", "sched": "sim", "K": 8, "mode": "cold", "project": false, "n": 846, "cos": 0.8283, "top1": 0.5146, "traj": [[0.8296, 0.4883], [0.8294, 0.4903], [0.8292, 0.494], [0.8291, 0.4973], [0.8289, 0.5004], [0.8288, 0.5059], [0.8287, 0.5115], [0.8283, 0.5146]], "x_K": [0.8297, 0.4834]}

```

验收：命令退出码 0；输出内容待本轮最终核验。改动：无。

### [5.2] tree_none（2026-11-17 11:34:22 → 2026-11-17 11:34:27）

命令：`python tree_eval.py --tag none `

结果：
```text
{"tag": "none", "ckpt": null, "pairing": "same", "n": 208, "chain": {"m1": [0.6192, 0.1397], "m2": [0.5949, 0.0895], "m3": [0.6891, 0.2302], "m4": [0.8292, 0.4841]}, "chain_depth": [3, 3, 2, 1], "balanced": {"m1": [0.6895, 0.2308], "m2": [0.6953, 0.2353], "m3": [0.6919, 0.2323], "m4": [0.6893, 0.2332]}, "balanced_depth": [2, 2, 2, 2], "single": {"m1": [0.8307, 0.4853], "m2": [0.8305, 0.482], "m3": [0.8287, 0.4823], "m4": [0.8292, 0.4841]}}

```

验收：命令退出码 0；输出内容待本轮最终核验。改动：无。

### [5.2] tree_main（2026-11-17 11:34:27 → 2026-11-17 11:34:33）

命令：`python tree_eval.py --ckpt ckpt/main.pt --tag main `

结果：
```text
/home/lj/wtr/dmem/.conda/envs/dmem/lib/python3.10/site-packages/torch/nn/modules/transformer.py:385: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  warnings.warn(
{"tag": "main", "ckpt": "ckpt/main.pt", "pairing": "same", "n": 208, "chain": {"m1": [0.6131, 0.1463], "m2": [0.5897, 0.0953], "m3": [0.6856, 0.2422], "m4": [0.8279, 0.5177]}, "chain_depth": [3, 3, 2, 1], "balanced": {"m1": [0.6857, 0.2455], "m2": [0.6925, 0.2608], "m3": [0.6875, 0.2428], "m4": [0.6857, 0.2455]}, "balanced_depth": [2, 2, 2, 2], "single": {"m1": [0.829, 0.5156], "m2": [0.8295, 0.5207], "m3": [0.8271, 0.5042], "m4": [0.8279, 0.5177]}}

```

验收：命令退出码 0；输出内容待本轮最终核验。改动：无。

### [5.1/5.2 最终验收] 2026-11-17T11:35:46.912994+08:00

命令：按 AGENT.md 执行四条默认评测命令；使用项目 dmem 环境与物理 GPU 4，未修改实验源码、方法或评测参数。仅新增 run_stage5_1_2.sh 编排、日志和输出文件。

结果：
```json
{
  "passed": true,
  "timestamp": "2026-11-17T11:35:46.912994+08:00",
  "steps": [
    "5.1",
    "5.2"
  ],
  "test_blocks": 846,
  "test_sentence_pool": 13536,
  "tree_groups": 208,
  "e1": {
    "none_cos": 0.8297,
    "main_cos": 0.8283,
    "cos_change": -0.0014,
    "none_top1": 0.4834,
    "main_top1": 0.5146,
    "top1_gain_percentage_points": 3.12
  },
  "e2": {
    "trajectory_length": 8,
    "top1": [
      0.4883,
      0.4903,
      0.494,
      0.4973,
      0.5004,
      0.5059,
      0.5115,
      0.5146
    ],
    "top1_monotonic_nondecreasing": true
  },
  "e3": {
    "single": {
      "none_top1_mean": 0.483425,
      "main_top1_mean": 0.51455,
      "top1_gain_percentage_points": 3.1125
    },
    "balanced": {
      "none_top1_mean": 0.2329,
      "main_top1_mean": 0.24865,
      "top1_gain_percentage_points": 1.575
    },
    "chain": {
      "none_top1_mean": 0.235875,
      "main_top1_mean": 0.250375,
      "top1_gain_percentage_points": 1.45
    }
  },
  "chain_main_m1_top1": 0.1463,
  "chain_main_m4_top1": 0.5177,
  "chain_main_m4_minus_m1_percentage_points": 37.14,
  "validated_json_files": [
    "e1_none_sim.json",
    "e1_main_cold.json",
    "e3_none.json",
    "e3_main.json"
  ],
  "validated_tensor_files": [
    "restored_none_sim.pt",
    "restored_main_cold.pt",
    "restored_tree_none_m1.pt",
    "restored_tree_none_m2.pt",
    "restored_tree_none_m3.pt",
    "restored_tree_none_m4.pt",
    "restored_tree_main_m1.pt",
    "restored_tree_main_m2.pt",
    "restored_tree_main_m3.pt",
    "restored_tree_main_m4.pt"
  ],
  "checks": [
    "required outputs exist",
    "expected block and group counts",
    "finite metrics and tensors",
    "eight trajectory entries and final-score agreement",
    "same uncompressed baseline",
    "four same-conversation consecutive leaves",
    "matching baseline/main groups"
  ],
  "experiment_source_changes": false,
  "text_decode_executed": false,
  "pooling_control_executed": false
}
```

验收：通过。四个结果 JSON、两个单层还原张量、基线/主方法各四个树叶还原张量均已核验。E3 实际为 208 组（可用连续四块同对话组数少于默认上限 300，未截减测试数据）。E1 和 E2 使用全部 846 个测试块，检索池 13536 句。Top-1 上升、cos 略降均照实记录。阶段 5.3、5.4 和固定池化对照不在本次请求范围内，未执行；不自动恢复临时显存占用。

### [5.3/5.4 前置准备] 2026-11-17T11:38:50.685046+08:00

用户指令：继续执行。范围为 5.3 文本解码、5.4 汇总与指南要求的结果摘要和成功/失败示例；不包含可选固定池化对照。沿用物理 GPU 4 和 dmem 环境。

必要修复：decode_eval.py 在不改动模型、批量、解码参数及指标公式的前提下，保存全部带原句索引、块号及 REF/HYP 的 predictions_*.jsonl，供实体交集统计和可追溯示例使用。既有 E0 只保存少量示例，无法计算实体丢失交集，因此将备份原 ceiling_allblocks 输出后，以同样参数补跑 E0。plot.py 过滤不含顶层指标的辅助 dec_*.json（例如按对话报告），防止 KeyError；主表选择与压缩实验同为846块的 ceiling_allblocks，保留历史原始结果文件。

验收计划：单层解码各13536句，树叶各3328句；逐句预测与原句索引匹配，重新核算文本和实体指标；数值只读实际JSON。改动属于输出与报告 bug 修复，common.py 未修改。

### [5.3] decode_none_sim（2026-11-17 11:38:51 → 2026-11-17 11:44:34）

命令：`python decode_eval.py --src results/restored_none_sim.pt --name none_sim `

结果：
```text
{"name": "none_sim", "n_sent": 13536, "BLEU4": 34.0, "ROUGE_L": 50.51, "chrF": 47.71, "num_recall": 0.5696, "n_num": 79, "name_recall": 0.5102, "n_name": 2989, "speaker_acc": 0.7334, "speaker_format": 0.0014, "speaker_missing": 0.0707, "speaker_swap": 0.1642, "speaker_other": 0.0303, "n_speaker_swap": 2223}

```

验收：命令退出码0；输出内容待最终核验。改动：见前置准备。

### [5.3] decode_main_cold（2026-11-17 11:44:34 → 2026-11-17 11:50:36）

命令：`python decode_eval.py --src results/restored_main_cold.pt --name main_cold `

结果：
```text
{"name": "main_cold", "n_sent": 13536, "BLEU4": 34.93, "ROUGE_L": 51.36, "chrF": 48.44, "num_recall": 0.5823, "n_num": 79, "name_recall": 0.4918, "n_name": 2989, "speaker_acc": 0.7312, "speaker_format": 0.0018, "speaker_missing": 0.0734, "speaker_swap": 0.163, "speaker_other": 0.0307, "n_speaker_swap": 2206}

```

验收：命令退出码0；输出内容待最终核验。改动：见前置准备。

### [5.3] decode_tree_main_m1（2026-11-17 11:50:36 → 2026-11-17 11:52:07）

命令：`python decode_eval.py --src results/restored_tree_main_m1.pt --name tree_main_m1 `

结果：
```text
{"name": "tree_main_m1", "n_sent": 3328, "BLEU4": 12.03, "ROUGE_L": 23.48, "chrF": 23.43, "num_recall": 0.3333, "n_num": 21, "name_recall": 0.1911, "n_name": 738, "speaker_acc": 0.5288, "speaker_format": 0.0012, "speaker_missing": 0.0373, "speaker_swap": 0.3675, "speaker_other": 0.0652, "n_speaker_swap": 1223}

```

验收：命令退出码0；输出内容待最终核验。改动：见前置准备。

### [5.3] decode_tree_main_m4（2026-11-17 11:52:07 → 2026-11-17 11:53:45）

命令：`python decode_eval.py --src results/restored_tree_main_m4.pt --name tree_main_m4 `

结果：
```text
{"name": "tree_main_m4", "n_sent": 3328, "BLEU4": 35.04, "ROUGE_L": 51.27, "chrF": 48.65, "num_recall": 0.5556, "n_num": 18, "name_recall": 0.4973, "n_name": 740, "speaker_acc": 0.7392, "speaker_format": 0.0027, "speaker_missing": 0.0652, "speaker_swap": 0.1575, "speaker_other": 0.0355, "n_speaker_swap": 524}

```

验收：命令退出码0；输出内容待最终核验。改动：见前置准备。

### [5.4 实体对齐所需的 E0 补充] decode_ceiling_entity_alignment（2026-11-17 11:53:45 → 2026-11-17 11:59:18）

命令：`python decode_eval.py --src ceiling --name ceiling_allblocks `

结果：
```text
{"name": "ceiling_allblocks", "n_sent": 13536, "BLEU4": 80.72, "ROUGE_L": 92.51, "chrF": 89.04, "num_recall": 0.9747, "n_num": 79, "name_recall": 0.9849, "n_name": 2989, "speaker_acc": 0.8376, "speaker_format": 0.0013, "speaker_missing": 0.1424, "speaker_swap": 0.0005, "speaker_other": 0.0182, "n_speaker_swap": 7}

```

验收：命令退出码0；输出内容待最终核验。改动：见前置准备。

### [5.4] plot（2026-11-17 11:59:18 → 2026-11-17 11:59:19）

命令：`python plot.py `

结果：
```text
| main | same | chain | 0.6131 / 0.1463 | 0.5897 / 0.0953 | 0.6856 / 0.2422 | 0.8279 / 0.5177 |
| none | same | single | 0.8307 / 0.4853 | 0.8305 / 0.482 | 0.8287 / 0.4823 | 0.8292 / 0.4841 |
| none | same | balanced | 0.6895 / 0.2308 | 0.6953 / 0.2353 | 0.6919 / 0.2323 | 0.6893 / 0.2332 |
| none | same | chain | 0.6192 / 0.1397 | 0.5949 / 0.0895 | 0.6891 / 0.2302 | 0.8292 / 0.4841 |
figures saved

```

验收：命令退出码0；输出内容待最终核验。改动：见前置准备。

### [5.3/5.4 最终验收] 2026-11-17T11:59:46.812582+08:00

命令：`python finalize_results.py`。

结果：五组逐句预测均已与原句索引匹配；BLEU、ROUGE、chrF、实体和说话人统计全部从保存的 REF/HYP 重新核算，与各自 JSON 一致。所需20条E0样例沿用前文；本轮对比使用同846块E0，新增完整预测用于实际实体交集。E0重跑与原结果的变化见 final_analysis.json。

验收：解码输出、结果摘要及示例通过；两张图还需视觉检查。改动：输出与汇总修复已记录，方法、模型及 common.py 未改。

## 结果摘要

比较口径：E0 与 E1 使用同一批 846 块、13536 句；E3 为 208 组，单个叶子的文本评测为 3328 句。历史的3200句 E0 与未截断到完整块的全句 E0 不用于本轮主比较。

1. **E0**：BLEU-4 80.72，ROUGE-L 92.51，数字召回 97.47%，专名召回 98.49%。

2. **E1**：Top-1 从 48.34% 到 51.46%，提高 3.12 个百分点；BLEU-4 从 34.0 到 34.93，变化 +0.93。cos 从 0.8297 到 0.8283，变化 -0.0014。

3. **E2**：8步 Top-1 单调上升：48.83% → 49.03% → 49.40% → 49.73% → 50.04% → 50.59% → 51.15% → 51.46%。

4. **E3**：四个叶子的平均 Top-1：

| 结构 | 不还原 | 主方法 | 主方法增益（百分点） |
|---|---:|---:|---:|
| 单层 | 48.34% | 51.46% | 3.11 |
| 平衡树 | 23.29% | 24.87% | 1.58 |
| 链 | 23.59% | 25.04% | 1.45 |

主方法链结构 m1 的 Top-1 为 14.63%，m4 为 51.77%，相差 37.14 个百分点。

5. **实体召回与丢失交集**：

| 设置 | 数字召回 | 专名召回 |
|---|---:|---:|
| E0 上限 | 97.47% | 98.49% |
| 不还原 | 56.96% | 51.02% |
| 主方法 | 58.23% | 49.18% |

按原实体抽取和命中规则，逐句、逐参考实体出现位置统计：

| 实体 | 主方法丢失 | 其中 E0 也丢失 | 占主方法丢失的比例 |
|---|---:|---:|---:|
| 数字 | 33 | 2 | 6.06% |
| 专名 | 1519 | 42 | 2.76% |
| 合计 | 1552 | 44 | 2.84% |

这里统计的是与不压缩编解码上限的丢失交集，不能单独归因于编码器，也不以汇总召回率之比冒充实体交集。

## 原样示例

### main_cold：较好（block 0，位置 14）

```text
REF: Caroline: The support group has made me feel accepted and given me courage to embrace myself.
HYP: Caroline: The support group has made me feel accepted and given me courage to embrace myself.
```

### main_cold：失败（block 2，位置 9）

```text
REF: Melanie: Thanks, Caroline! The event was really thought-provoking.
HYP: Caroline: It's good to know. I'm taking care of myself. I'm taking care of myself.
```

未召回的参考实体：Caroline。

### tree_main_m1：较好（block 20，位置 2）

```text
REF: Melanie: Just got some new shoes, too!
HYP: Melanie! Just got some new shoes, too!
```

### tree_main_m1：失败（block 759，位置 6）

```text
REF: Dave: Definitely, Cal! Let's grab some food and I'll show you my favorite spots in the city.
HYP: Dave: Wow! Save it for me. Save it for me.
```

未召回的参考实体：Cal。


### [交付清单核验] 2026-11-17T12:35:41.352246+08:00

结果：全部规定的模型、训练日志、四组文本解码指标和样例、E1/E3 JSON、四个主方法树叶张量、summary.md、两张 PNG 曲线均存在且非空；PNG 可读取、图例与坐标清晰，两张图视觉检查通过。五组文本结果已从完整逐句预测重算，E0补跑指标与原全部块E0完全一致。结果摘要逐项回答指南五个问题，并从指定的两个 samples 文件各选较好与失败例子。

验收：通过，STAGE5_COMPLETE 已写入，详细清单见 results/delivery_validation.json。未执行可选固定池化对照；评测后不恢复临时显存占用。
