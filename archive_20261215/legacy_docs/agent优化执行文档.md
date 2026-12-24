# AGENT_DMEM_V3：PCA 基线、事实监督与可学习记忆压缩实验

日期：2026-11-27。服务器项目根目录：`/home/lj/wtr/dmem`。
配套研究说明：[给研究者的方案](记忆压缩优化方案_给研究者_2026-11-27.md)。

你是执行本轮实验的 coding agent。原项目已经做过主实验、七算子对比与 PCA 单层/树实验。本轮在其基础上改进语义和关键事实恢复，**不是重新执行旧指南里的全部实验，也不是重新修 DCT**。

**从步骤1到步骤7顺序执行，每一步先实现、测试，再运行；满足“验收”才能进入下一步。步骤7为条件分支，第8—11节规定预算、结果判断和交付。** 无性能收益也须交付负结果；环境、索引、梯度和预算错误未解决时，不继续堆训练。

| 本轮实验 | 回答的问题 | 默认范围 |
|---|---|---|
| E0 | 历史代码和指标能否对齐？ | 环境、数据、历史模型和同组 ceiling |
| E1 | 同一个根里的信息，简单恢复能做到什么？ | 补零、MLP、直接根恢复 |
| E2 | 文本事实监督是否有效？多步是否值得？ | A2-V、A2-T、A3-T |
| E3 | 改压缩器能否进一步保住实体？ | 仅在前置工程验收通过后试点两种方案 |

## 0. 本轮范围与硬性规则

目标：在明确的总存储预算下，让压缩记忆恢复文本接近原始语义，重要实体、数字、否定和关系准确。允许同义改写，不以逐字无损为要求。所有改进均需对照，不承诺效果。

用户已明确开放：压缩轴、树结构、叶子预算、网络层数/宽度、恢复方式均可优化。旧实验指南中要求算子和网络保持不变，是历史对比实验的要求；保留旧结果定义，新方法在独立目录实现。后续用户指令优先。

本文件写作任务不授权当前聊天直接启动训练。执行 agent 收到实施任务后按本文分阶段执行，不运行整套历史脚本替代判断。

硬性要求：

1. 阅读实际项目及父目录适用的 AGENTS.md；禁止占卡、显存预留、GPU 保活，不运行 gpu_hold.py/gpu_handoff.py 或等价代码，不终止他人进程。
2. 旧 data、ckpt、results、logs 保持只读；新代码、缓存、索引、模型和结果写入新目录。
3. 不把原文、完整叶子、测试答案、每条记忆额外训练的参数藏进压缩表示的“元数据”。所有内容相关存储计费。
4. 不用 test 选超参数。历史 LoCoMo test 已暴露于方案设计，保留作历史基准，另建新 holdout 才能作更可靠的确认。
5. 没有可用 GPU、模型权重或兼容环境时，完成可做的审计、指标和测试，明确缺项；不得编造跑通或收益。
6. 首轮以顺序执行为默认，不自动并发多个训练，不启动无界搜索。项目路径固定为用户指定的 `/home/lj/wtr/dmem`，若不存在则报告环境问题，不自行换到其他人的目录。
7. 不照抄旧指南里的 `rm -rf`、占卡、默认卡号和全量后台训练命令；不以方差阈值、旧 Top-1 单项或两种不同子集的平均分决定事实恢复成功。

## 步骤1：进入服务器项目，确认环境和历史资产（不训练）

本轮所有服务器命令都从 `/home/lj/wtr/dmem` 执行，不使用 `/home/lj/wtr/dmem/pca_project` 作为默认根，也不使用本地 Downloads 或临时审阅目录。

先只读检查主机、目录、适用 AGENTS、环境和 GPU，再执行以下现有入口。以下代码块使用 Bash；后续命令在同一会话保留变量。

```bash
set -euo pipefail
cd /home/lj/wtr/dmem
pwd
hostname
conda activate dmem
export DMEM_PROJECT=/home/lj/wtr/dmem
export DATA_ROOT="$DMEM_PROJECT/data"
export PYTHON_BIN="$(command -v python)"

mkdir -p "$DMEM_PROJECT/runs/dmem_v3"
export RUN="$DMEM_PROJECT/runs/dmem_v3/$(date +%Y%m%d_%H%M%S)_${RANDOM}"
mkdir "$RUN"
mkdir -p "$RUN/logs" "$RUN/legacy_smoke" "$RUN/cache" "$RUN/tmp"
export PYTHONPYCACHEPREFIX="$RUN/cache/pycache"
export TMPDIR="$RUN/tmp"

CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -c 'import sys,numpy,torch; print(sys.executable); print(numpy.__version__); print(torch.__version__)'
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" test_pca.py > "$RUN/logs/legacy_test_pca.log" 2>&1
nvidia-smi
```

如果 conda 未初始化，读取现有 shell 配置并定位既有环境，不重新安装/覆盖环境。历史参考版本为 Python3.10、PyTorch2.6.0+cu124、fairseq2 0.4.6、sonar-space0.4.0；以实际兼容性核验为准。

**不要直接 source `project_env.sh`：当前文件会设置 `CUDA_VISIBLE_DEVICES=4`。** 阅读后仅按需复用已有 SONAR/HF/fairseq2 缓存路径；新日志、临时文件与 Python 缓存写入 RUN。旧模型缓存只复用，不自动大批下载或重建。

确认本次实际可用卡后，显式设置 `GPU_ID`，再运行现有小批量评测。下面用 Bash `read` 输入真实卡号；自动执行 agent 应根据已确认的设备直接设置变量，不能把提示当成自动许可。

```bash
read -r -p '输入本次确认可用的物理 GPU 编号: ' GPU_ID
export GPU_ID
: "${GPU_ID:?必须明确设置可用卡号}"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" eval_tree_pca.py \
  --data "$DATA_ROOT" --mode cold --ckpt "$DMEM_PROJECT/ckpt/pca/multi.pt" \
  --n 8 --results "$RUN/legacy_smoke" > "$RUN/logs/legacy_smoke.log" 2>&1
```

指定物理卡后，新代码内部使用 `cuda:0`，不再使用物理编号作为进程内编号。没有可用卡时先完成 CPU 审计与实现，记录 GPU 部分未执行，不占卡等待。

先读实际存在的 `AGENTS.md`、`README.md`、`实验指南.md`、`AGENT_OPS.md`、`AGENT_PCA.md`；PCA 专用子目录里的 docs/MANIFEST/环境说明若存在则补读，混合根目录没有它们不算失败。原文档是历史背景，不自动触发其旧流程。

**验收**：项目根正确、环境可导入、`test_pca.py` 输出 `all pca ok`；历史模型小样本输出对齐且有限；数据、PCA、multi checkpoint 和 SONAR 权重位置清楚；RUN 为唯一新目录。

**停止条件**：根目录不存在、必要输入缺失、数学测试失败、GPU 未确认或小样本结果异常。只停止依赖该条件的计算，继续可独立完成的实现/CPU检查，不自动重跑30000步来补历史资产。

源码入口：

| 文件 | 当前职责 |
|---|---|
| prep_data.py / encode.py | 句子、说话人、数据划分、SONAR 编码、标准化 |
| pca_mem.py | 全局 PCA、白化、布局、截断与树 |
| pca_model.py | 6 层/512 骨干、掩码、8 步 Cold 恢复 |
| train_pca.py / make_tree_pca.py | 单层/独立多层节点训练 |
| common.py / eval_pca.py / eval_tree_pca.py | 向量指标与树输出 |
| decode_eval.py / entity.py | SONAR 文本生成、旧事实指标 |

历史重点数据：单层余弦 0.9458→0.9538；chain m1 余弦 0.7873、旧专名召回 18.97%；m1 旧数字召回 0/21。完整 SONAR 全量旧数字/专名召回为 97.47%/98.49%。这些是已保存结果，不是本轮新结果。

## 步骤2：新增独立模块、配置和命令入口（先实现，再执行）

新建独立命名空间，建议：

```text
improvements/dmem_v3/
  __init__.py
  configs/
  audit.py
  data.py
  transforms.py
  codecs.py
  models.py
  sampling.py
  losses.py
  sonar_bridge.py
  metrics.py
  train.py
  evaluate.py
  summarize.py
  run.py
  tests/
runs/dmem_v3/<unique_run_id>/
  config.json
  manifest.json
  splits/ groups/
  checkpoints/ logs/
  predictions/ metrics/ tables/
  report.md
```

以上为需实现的接口，不是原项目已有命令。可以调整文件拆分，但交付文档和运行命令必须跟实际实现一致。路径由 PROJECT_ROOT、DATA_ROOT、RUN_DIR 显式传入，不依赖当前目录或临时审阅路径。

配置至少包含：数据/组索引/PCA 哈希、split、seed、编码方式、布局、latent 形状/位宽、网络构造、恢复步数、loss 权重、batch/microbatch、优化器、步数与时间上限、初始化 checkpoint、选模规则、设备和输出目录。

新 checkpoint 保存全部构造参数、训练状态、优化器/调度/RNG、数据与变换版本。旧 checkpoint 只有 model/K/levels，不是完整续训断点。兼容权重只作明确的初始化；形状不匹配必须输出加载报告，禁止静默忽略。

### 必须新增的统一入口

实现 `python -m improvements.dmem_v3.run`，至少支持：

```text
--stage audit|metrics|baselines|vector-pilot|sonar-bridge|text-pilot|codec-pilot|finalize
--project-root /home/lj/wtr/dmem
--data-root /home/lj/wtr/dmem/data
--run-dir <唯一RUN目录>
--device cpu|cuda:0
--config <JSON路径，可选；训练阶段必须提供>
```

入口按 stage 检查前置产物、未知字段、输出冲突；训练配置使用步骤8的上限。新增配置 `vector_pilot.json`、`text_pilot.json`、`codec_pilot.json`，方法ID及阶段内顺序须与本文一致。首次创建骨架不得把未实现阶段返回成功：可以报清楚的“尚未实现”，完成对应步骤后才可执行。

每个 stage 创建独立输出子目录并登记 manifest；重跑必须使用新 attempt ID，不覆盖历史 stage。调用失败返回非零，后续依赖阶段不得继续；性能无收益写正常的负结果。stdout/stderr 同步记录在 RUN/logs，不以后台PID或日志中某个“saved”判断完成。

```bash
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m improvements.dmem_v3.run --help
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m unittest discover \
  -s improvements/dmem_v3/tests -p 'test_*.py'
```

**验收**：入口帮助可用，配置可验证，已有阶段的针对性测试通过；新模块不依赖服务器以外的绝对路径；未实现功能不会伪报完成。

**停止条件**：输入/输出目录混淆、代码仍写旧结果、无效配置被静默忽略。先修工程问题，不启动训练。

## 步骤3：数据、坐标、预算审计与历史同组回归（E0）

### 3.1 数据与坐标

确认形状：历史 train 28384 块、valid 806 块、test 846 块；每块 16×1024。训练 454144 句。允许新数据不同，但必须版本化，不能覆盖旧文件。

统一显式坐标：

```text
m = y * sigma_standardize + mu_standardize
z = (m - mu_pca) @ U
u = z / sqrt(lam)
m_hat = (u_hat * sqrt(lam)) @ U.T + mu_pca
```

原代码默认两套均值相同，历史验证记录为一致；本轮实际断言。新通用实现支持均值不同。测试非白化 z 与白化 u 两条路径，不在缺少逆变换时混用。

审计原 MSC split/dialogue/session 是否跨新划分、重复文本、speaker ID 跨 session 映射；原预处理以每个 session 的首位说话人决定名字，需核实身份映射是否稳定。少量相同短句不直接认定泄漏。新划分保留 provenance 和文本哈希，若变更训练数据则重新拟合 PCA/统计量、训练基线。

分组显式验证四块的 conversation_id 全相同且 block_index 连续。保存组 ID，所有方法共用；解码 reference 必须按 split 与 ID 对齐。保留原文文本与 token/span 的映射，不能只留下训练向量。

### 3.2 历史行为与预算

在已授权环境复用历史模型，先小批量恢复再做必要回归。历史平均分已四舍五入，建议余弦复现差在 5e-4 内；超出先查精度和索引，不机械放大容差。

验证两个数学等价：

- chain 无网络恢复 = 每个叶子分别保留 128/128/256/512 后补零。
- balanced 无网络恢复 = 四个叶子各保留 256 后补零。

历史单层四块各保留 512，总 payload 是根预算的两倍，只作更高预算参考。

核算 serializer 的实际 payload、元数据、共享参数大小；用编码后再读取的结果评分。原始 FP16 向量 131072 字节/64句，主比较根的内容与元数据合计不超过 32768 字节。若超出，扣减 payload 或另列实际码率，不声称等预算。固定布局可由全局配置约定，逐组变化的布局要存储。

### 3.3 输出

输出 audit.json、历史回归表、输入/代码哈希、冻结组索引和预算表。未发现错误不代表已经重训，也不把历史 PACKAGING_VALIDATION 当作本轮通过证据。

### 命令、验收与停止条件

以下及后续的 `run --stage` 均为步骤2需要实现的新入口，原包没有，不能直接照抄运行后宣称已经具备功能。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage audit --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0
```

该阶段分CPU检查与GPU回归，CPU失败不执行GPU部分。所有产物写到 RUN/audit。全208组历史回归必须分batch，避免一次搬入全部恢复中间状态。

**验收**：完整组索引、坐标往返、两种补零等价、真实字节表、原输入哈希及四叶子回归齐全。把 `single/balanced/chain` 的每叶子 cosine/Top-1 填入 RUNLOG。

**停止条件**：均值/索引/字节预算错误、真值被误当解码输入、回归偏差超过容差且无法解释。不能因未达到旧0.80方差阈值就判新方法失败；该历史阈值不适用于本轮。

## 步骤4：修正事实指标，固定验证与受控测试（E0）

保留 legacy 指标便于追溯，另建新指标：

1. 数字：完整 token/span、多重集匹配、precision/recall/F1；严格值与规范化值并列。4 不匹配 14；4/four 可按预先冻结规则处理；负号、小数、单位、金额、时间、范围、编号分别处理。有歧义日期不强行统一。
2. 专名：使用完整 span，避免 John 匹配 Johnson。若引入 NER，记录模型版本和误检范围；不能把大小写规则直接称为实体真值。关键子集提供人工/生成式结构标签。
3. 关系：主体、关系、客体、值、时间、否定/修改状态。数字出现不等于绑定正确。对受控集用结构化金标评估，真实对话使用固定盲审子集，不谎称自动抽取即可准确判断全部语义。
4. 新增错误：事实 precision 与额外实体率；speaker 严格正确、缺失、格式、换人、其他分别列出。
5. 向量与文本：SONAR 余弦、MSE、BLEU/ROUGE/chrF 作为辅助；Top-1 命名为 reconstruction_retrieval_top1，不能写成 query recall。

无实体样本的对应分数为不适用，聚合保存命中数与分母。分母为零不当作满分。相同实体多次出现不能无限重复计分。

建立固定受控事实集：未见姓名/地点、随机字母数字编号、金额/单位、否定、主体客体互换、日期修改。训练/valid/test 的模板与实体组合分开，保存生成 seed 和结构金标。检验原始 SONAR 在这些新样本上保留事实的程度；用户此前测过不代表所有新样本都通过。未压缩对照失败的样本单列，不悄悄删除。

原 LoCoMo test 只作为已暴露历史基准；至少划出一份从未用于选择配置的新对话 holdout 或引入独立数据。不得把已经用于历史checkpoint训练或PCA拟合的train切片改名为新holdout；若重新划分这批数据，相关模型、PCA与统计量必须按新train重建，不复用接触过holdout的历史权重作盲测确认。数据不足时明确没有新的自然对话盲测，仅有未见受控测试，不能夸大泛化。

先在 valid 预先固定的至多256句自然对话、另加至多128条控制样本上做文本 pilot；保持块/组来源可追踪，具体样本 ID、实体计数随报告保存。样本不足时报告计数，不追逐小分母百分比。对入围方法再全量解码，原文、ceiling 和所有方法使用同一子集。不得通过 test 输出修规则。

### 命令、验收与停止条件

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage metrics --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0
```

先对保存的 ref/hyp 重新评分，再仅对缺少的同组 ceiling 和固定子集进行必要解码。旧 decode_eval.py 硬编码 test，新增桥接必须支持 split；valid的块ID不能索引test文本。当前自然对话关系若缺少人工标签，输出标注队列与“待人工确认”，不以LLM自判冒充人工盲审。

**验收**：新旧指标并列，固定错误案例通过，输出实体命中分子/分母、错误新增、split与句子ID；valid固定子集及受控三划分可复现。

**停止条件**：`4→14`仍命中、ref/hyp错位、用test失败样例改别名规则、无法确认split。某种实体在未压缩SONAR上已失败属于结果，要单列归因，不作为工程失败抹掉样本。

## 步骤5：同根基线与直接恢复训练（E1）

首轮不要修改压缩器，先定位恢复瓶颈。

| ID | 编码 | 恢复 | 必要性 |
|---|---|---|---|
| H0 | 历史 PCA chain | 补零 | 同根低成本基线 |
| H1 | 历史 PCA chain | 历史多层8步 | 现有参考 |
| A0 | PCA 均匀256×4 | 补零 | 同预算分配对照 |
| A1 | 与 H0 相同根 | 目标句独立的小 MLP | 简单非线性对照 |
| A2 | 与 H0 相同根 | 读取整个根、直接恢复64句 | 路径与上下文对照 |
| A3 | 与 A2 相同根 | 多步恢复 | 多步是否值得 |

首轮新训练优先 A1、A2、A3；A2 获胜后才比较均匀配额。对同句 PCA 坐标做线性预测可能很弱，因为 PCA 去相关；不把线性零收益推广为非线性/上下文零收益。

A2 可将每句已知前缀补齐到统一维度，并附真实观测 mask、相对句子位置与块位置，构成64个输入项。不能把归一化后缺失位置当真实零观测，mask 应独立提供。输出64个原始 SONAR 句向量或可逆变换后的向量。

跨句上下文版本可查看根中所有已存内容，不能查看原始叶子。增加只读目标句前缀的消融，区分上下文作用与模型大小。

一次恢复模型和多步模型各自训练。历史八步模型的一次调用可作附加诊断，不代替训练公平的一步基线。报告相同更新数与实际训练 GPU 时间，推理报告真实前向次数、模型参数和延迟。不得用“更大模型+更多训练”单独证明扩散有效。

### 命令、验收与停止条件

先实现并运行无需新模型的基线，再训练A1-V、A2-V。V的精确定义见步骤6，不得自行换回纯白化余弦。

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage baselines --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage vector-pilot --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0 \
  --config "$DMEM_PROJECT/improvements/dmem_v3/configs/vector_pilot.json"
```

**验收**：H0/H1/A0与A1-V/A2-V的输入信息、预算与组ID对齐；四叶子均有向量结果和固定valid文本输出；每个新模型记录200步smoke、pilot实际步数/时间、checkpoint和显存。

**停止条件**：非有限loss/梯度、输出叶子顺序错、读取gold、真实存储超预算但仍标为等预算。训练暂未胜过补零不是程序失败，照实记录并进入可独立执行的文本监督对照。

## 步骤6：接入文本事实损失，比较一步与多步（E2）

### 6.1 损失实现

先实现两组可解释目标：

```text
V：缺失坐标重建 + 最终叶子 SONAR 空间误差/余弦
T：V + 关键位置加权文本交叉熵
```

显式前缀方案的缺失坐标项：

\[
L_{\mathrm{miss}}=
\frac{\sum_{b,i,j}(1-O_{bij})\rho(\hat u_{bij}-u_{bij})}
{\sum_{b,i,j}(1-O_{bij})}
\]

O 是真实观测 mask；分母计入 batch 与句子维，避免误用广播造成尺度变化；没有缺失时定义损失为0。

原始 SONAR 空间项在最终叶子上计算：

\[
L_{\mathrm{SONAR}}=
\operatorname{mean}\|\hat m-m\|^2
+\gamma\operatorname{mean}(1-\cos(\hat m,m)).
\]

raw MSE 与白化 MSE 不是同一度量：在非白化 PCA 空间误差是 sum_j lam_j*(uhat_j-u_j)^2。内部拼接节点需按 layout 找回对应主成分索引和权重，或先拆成最终句子再计算。不要给全部1024个拼接坐标直接套同一个 lam。

文本项：

\[
L_{\mathrm{text}}=-\frac{\sum_t w_t\log P_D(x_t\mid x_{<t},\hat m)}{\sum_t w_t}.
\]

普通非padding token 权重1；实体、数字、单位、否定与修改跨度初始权重5，仅是起步超参数。跨度映射到全部 subword，语言/BOS等控制token按实际 tokenizer 处理，保留EOS监督，忽略padding。不以NER概率当作精确金标；规则与人工/合成标签来源均记录。

优先先固定一套权重，观察各损失对恢复器的梯度量级，再只在 valid 做小范围调节。保存每项损失与梯度统计；不能仅因标量大小相近就认为贡献相同。困难负例 margin/ranking 留到 T 正常后，单独消融，不首轮堆叠。

学习式 latent 没有可逐坐标比较的 PCA 观测时，不机械使用 L_miss；以恢复后的 SONAR/文本任务损失训练编码器与恢复器，必要的 latent 正则单独解释。

### 6.2 SONAR 训练桥接

复用实际安装版本的 decoder/tokenizer，阅读其模型接口后实现 teacher-forced logits。旧 decode_eval.py 中 predict/beam search 只用于评估，不作为训练接口。

- 冻结 SONAR encoder/decoder 参数；decoder 前向不使用 no_grad/inference_mode，不 detach 恢复向量。
- 保持 decoder 为 eval，保留对输入向量的梯度。核对语言前缀、目标移位、词表、padding与EOS。
- 验证输入原始向量和恢复向量都能计算有限 CE；仅反传文本损失时，恢复器的相关参数收到非零有限梯度，冻结 decoder 参数不更新。
- 训练直接 inverse transform 必须纯 Torch；原 pca_mem.py 的 NumPy 路径和带 no_grad 的 restore_pca 不能直接用于端到端训练。
- 先用小型文本 microbatch（例如8或16句）及梯度累积；不把历史 batch256块×16句直接传给大型 decoder。内存不足先缩小 microbatch，再考虑 checkpointing，不能省掉梯度伪称接入成功。

原始文本 CE 是训练代理，teacher forcing 可能弱化记忆使用。实际自由生成、实体最小对和记忆交换敏感性必须评估。后续可比较完整SONAR解码器与恢复解码器的 token 分布一致性，但不能以蒸馏替代真实实体监督。

### 6.3 rollout 与可靠性掩码

新增可微恢复路径，分开表示：O=根中真正保存的信息，S=当前已经产生的中间状态。O中的数据可硬固定；S-O不自动升级为真值。

比较：一次直接输出；历史式逐批只增补；允许修正全部未知部分的迭代恢复。后者每步重新投影到O约束，不锁定此前猜测。若新更新不符合原Cold采样定义，命名为约束迭代恢复，不冒称严格沿用原公式。

多步训练先做小步展开或部分rollout，再根据内存扩展；报告反传步数与截断位置。树端到端作为可选对照：纯Torch构造根、实际恢复并拆叶子，用最终叶子监督上层；测试m1最终损失能反传至相关上层参数。不能把独立节点混训称为完整树训练。

### 命令、验收与停止条件

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage sonar-bridge --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage text-pilot --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0 \
  --config "$DMEM_PROJECT/improvements/dmem_v3/configs/text_pilot.json"
```

text-pilot顺序训练A2-T和A3-T；默认新模型同seed、同可用输入，V/T的A2使用相同初始化协议。主消融优先从同一seed的相同初始参数训练，不把A2-V训练完再额外微调的A2-T与其当作等训练量对照。若做warm-start，单列前置训练和累计GPU时间。

**验收**：文本梯度贯通、SONAR参数未更新、关键token跨度正确、实际rollout训练可执行；A2-V/A2-T/A3-T有同子集文本、事实及成本比较表。新增生成坐标与真实观测mask分开，规则和采样名称准确。

**停止条件**：只有向量loss产生梯度、decoder前向被no_grad包住、误解码内部拼接向量、训练借用真实缺失坐标。CE下降而自由生成事实不提升属于负结果，不以训练曲线替代评测。

## 步骤7：条件执行——学习式压缩器试点（E3）

只有步骤3—6的工程验收通过且首轮新训练名额尚有余额时进入；不要求旧表示已经获得收益。若固定表示的缺口仍大，正是测试新编码的理由。首轮两种候选各一个配置，不做全组合搜索。

### B1 学习式嵌套特征编码

对每句SONAR向量加全局可学习变换，以多个前缀长度{128,256,512}的最终SONAR/文本任务联合监督。编码器和恢复器均接受梯度。前缀读取前的任何归一化/尺度必须可在解码端复现。

全维可逆并非硬条件；压缩后内容保真才是目标。若使用可逆变换，明确其完整状态可逆不意味着截断可逆。若使用任意自编码器，明确全维往返也需要测试。

首次使用与入围PCA方法一致的固定叶子配额，再研究预算分配；否则无法分解收益来源。

### B2 句子维/联合维度压缩

输入64×1024原始SONAR，经适配器与跨注意力压缩成固定latent，首选试点32×512（16384标量）。解码使用64个带相对位置的查询恢复64×1024；输出投影回SONAR维度。根可以是一组token，不要求是单向量或二叉拼接。

编码器可看全部待压缩输入；恢复端只看序列化后再加载的latent、共享参数及允许的布局，不查看gold。自注意力/跨注意力选择、隐藏维、encoder/decoder参数都记录。

量化训练开始可用前向FP16转换再转回FP32作为部署近似，确认梯度行为；正式比较必须以真实保存读取路径为准。若用更低bit/码本，保存尺度、码本、索引并核算，不能只报告理想bit数。

### 命令、验收与停止条件

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage codec-pilot --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cuda:0 \
  --config "$DMEM_PROJECT/improvements/dmem_v3/configs/codec_pilot.json"
```

顺序执行B1-T、B2-T。共享参数不按每个根重复收费，但要报告总大小。固定部署codec配置可共享；逐组布局、码率或尺度必须记账。主比较基于实际raw字节序列；方便检查的`.pt`容器开销另列，不能混淆两者。

**验收**：通过序列化后的根恢复，不依赖隐含原文或完整叶子；编码器与恢复器均收到梯度；四叶子事实质量、总码长和读写延迟完整。

**停止条件**：模型从未编码的附加字段恢复事实、存储变大但称等预算、编码器被detach而误称联合训练。预算或环境不允许时标“未执行及原因”，不占卡排队、不伪造结果。

## 8. 网络与训练预算（所有步骤统一遵守）

不固定6层/512，但先做小模型：恢复骨干可用4层、宽256、8头、FFN宽4d，作为建议初值；与历史参数量不相等，单列成本。跨注意力、普通MLP与历史Transformer不是同一架构，报告准确分类。

只有路线已有收益但呈欠拟合信号时，增加到4层/512或6层/512；每次只改一个主要容量因素。若训练好而验证差，优先查泛化、监督与数据，不自动扩大模型。不得一次跑层数×宽度×配额×loss×扩散步数的笛卡尔积。

建议默认执行范围：

- 工程 smoke：每配置最多200更新，固定小集验证梯度与数据链，不当作效果结果。
- 新模型 pilot：每配置最多2000更新或30分钟GPU计算，先到者停止；首轮最多6个新训练配置，顺序运行。这个预算是节流默认，不是效果保证；保存停止原因与实际完成步数。
- 首轮配置分配：A1-V、A2-V、A2-T、A3-T；剩余两个仅在前置链路通过时用于B1-T、B2-T。历史模型和无需训练的对照不占新训练配置名额。
- 未入围不自动加时。若收敛未充分，标为“当前预算不充分”，不可判定路线失败。
- 正式确认阶段只针对最多两个入围配置及强基线，seed 0/1/2，具体训练时限由执行任务中的资源预算确定；缺少该范围时先交付pilot结论和续跑配置，不擅自长时间训练。

相同更新数不是相同计算预算；两种统计都报告。若早停导致更新数不同，显式列出，不作无条件归因。

## 步骤9：统一选模、统计与汇总

验证基于实际恢复端点和固定文本子集，不再只用lv0随机退化的一次白化损失。

优先采用约束选择：关键事实F1/关系正确性提升，语义错误率与新增事实不明显恶化，再比较存储/延迟。受控集与自然对话分开，micro与macro都列；若没有可靠关系自动指标，用冻结盲审集的计数，不发明总分。

选模流程：向量验证可高频；固定文本验证在预定里程碑执行，保存所有候选指标；正式配置仅由valid决定。最终test执行一次统一矩阵；历史test可做回归但不当作未见确认集。

pilot继续信号：正确生成关键事实的数量增加，且没有被新增错误抵消；在同预算下优于简单基线，或质量接近但延迟明显更低。对于自然对话小数字分母，不设置“多对1个就成功”的百分比门槛。所有门槛在查看最终test前固化。

对入围配置做按对话的配对差值和bootstrap，报告cluster数量；LoCoMo只有10段对话，置信区间本身不稳定。无事实分母的重采样标NA并统计，不能补成0或1。受控集按模板/生成组分组，避免把同模板变体当完全独立样本。

每方法记录实际总字节、模型参数/共享存储、编码与恢复p50/p95、文本解码时间、峰值显存、GPU小时。可缓存根编码但必须单列写入成本；延迟测量先预热、必要同步、同硬件同batch。

后续query阶段：先固定取回叶子评估恢复，再独立加入路由；不要把gold路径当部署检索。跨记忆问题允许多叶子。若做LoCoMo QA，先恢复session/turn/evidence映射并确认截断后证据覆盖，不能把所有官方问题直接套在846块上。

### 汇总命令与必须填的表

```bash
CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -m improvements.dmem_v3.run \
  --stage finalize --project-root "$DMEM_PROJECT" --data-root "$DATA_ROOT" \
  --run-dir "$RUN" --device cpu
```

finalize不隐式触发训练或GPU解码。缺失必要产物时产生INCOMPLETE报告并非零退出；条件分支按已有决策明确跳过则可正常汇总。所有待补项必须列明。

| 方法ID | split/样本数 | 根总字节 | 余弦 | 实体F1 | 关系正确数/分母 | 新增错误 | 恢复p50/p95 | GPU小时 |
|---|---|---:|---:|---:|---|---:|---|---:|
| H0/H1/A0 | 待实测 | | | | | | | |
| A1-V/A2-V | 待实测 | | | | | | | |
| A2-T/A3-T | 待实测 | | | | | | | |
| B1-T/B2-T | 实测或注明未执行 | | | | | | | |

另给四叶子表、严格/规范化数字表、自然对话与控制集分表，以及至少10个按预先规则选择的成功/失败配对。无适用实体或缺少人工金标写NA，不填0或100%。同原始SONAR ceiling按相同句子ID对照。

**验收**：所有已运行方法都在表中；损失、预算、训练时长不一致处明确标注；结论能回答E0—E3，不能只列模型分数。

**停止条件**：汇总读取不同split/子集、引用不存在的checkpoint、把历史分数抄成新结果、把未完成训练写为完成。先修汇总，不继续新增实验掩盖问题。

## 10. 交付前必须通过的测试

以下测试针对高影响数据、梯度、预算和事实指标，不为每个辅助函数堆叠镜像测试。

- 两套均值、PCA往返、白化/非白化转换正确；NumPy历史与Torch实现对应。
- 根pack/unpack、非均匀布局、句子顺序、split reference和组ID正确。
- 补零树与直接前缀的等价；根数值一致但恢复路径不同能独立运行。
- 只有真实观测被硬固定；生成坐标可在允许修正的模式改变，测试不是仅检查shape。
- 实际序列化再读取的总字节和输出有效；训练/解码不读取未保存内容。
- 仅文本loss也能给恢复器非零有限梯度；冻结SONAR不更新；可学习编码器确实收到梯度。
- rollout最后叶子的损失能反传至早期恢复步骤/编码器，或清楚记录截断梯度的位置。
- 数字4/14、4/four、负数、小数、单位、编号、重复实体、John/Johnson及无实体样本通过固定测试。
- tiny固定集能降低目标但不作泛化证据；保存重载、resume、CPU/GPU显式设备行为正确。

先查失败原因再训练。不能因“历史脚本已有通过标记”跳过新增链路验证。

## 11. 最终交付与RUNLOG模板

交付：可运行代码、默认配置、精确命令、输入/代码版本、checkpoint、逐例预测、事实金标与评分规则、预算成本表、失败示例、路线建议。无需改动原始结果。

报告最少回答：

1. 哪些历史结果在本轮实际复现，哪些只是引用？
2. 修指标后，旧方法的事实表现如何变化？
3. 同一根内容下，一步、多步和树路径分别怎样？
4. 文本监督是否改善实体及关系，同时造成何种取舍？
5. 改编码端后是否在相同实际字节下获得收益？
6. 哪些结论受训练时长、样本量、历史test暴露和数据覆盖限制？
7. 扩散相较简单恢复是否值得继续？下一步应优先改表示、预算、恢复器还是查询？

输出表包含四叶子/时间位置的分项，不能只报告最好叶子；保留负结果和未充分收敛结果，不把训练完成当研究成功。最后根据证据选择下一阶段，不能只留下“训练正在运行”的状态。

在 `$RUN/RUNLOG_DMEM_V3.md` 每一步使用下面的模板，当步结束立即写，不等最后凭印象补日志：

```text
步骤/实验ID：
开始与结束时间：
代码版本、输入哈希、config路径：
完整命令、工作目录、GPU：
实际更新数、提前停止原因、累计GPU时间：
输出文件与checkpoint：
验收结果（实测数字与对应文件）：
异常/修复/重跑attempt：
下一步继续、跳过或停止的理由：
```

最终交付清单：

- `improvements/dmem_v3/`：可运行实现、配置、针对性测试、README和实际复现命令。
- `$RUN/audit/`、固定splits/groups、输入与代码manifest。
- 每个stage的checkpoint、日志、逐句ref/hyp与具名指标，均保留真实方法ID。
- `$RUN/tables/`：总预算、质量/成本、四叶子、数字/关系及消融表。
- `$RUN/RUNLOG_DMEM_V3.md`、`$RUN/report.md`：完成/未执行项、负结果、取舍与下一步建议。

首轮完成定义是：必要工程链路已验证、E0/E1/E2有实际结果、E3有执行结果或清楚的跳过依据、文档命令可以重现。模型未提升也可完成；缺GPU/权重等导致必要实验未执行时，明确交付“部分完成”，不能写总完成标记。

本文件是新的实施计划。已有 `PCA记忆压缩改进与远程执行方案_2026-11-27.md` 保留作背景；新任务的设计自由度、预算公平与默认实验范围以本配套文件及用户后续指令为准。
