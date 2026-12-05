# Kev 训练实验日志要求

配套计划：[训练与扩量计划](head-capacity-2026-11-24.md)。日志应能脱离训练 agent 的口头解释，复算模型质量、定位错误、比较资源，并找回对应权重。不要只交终端截图、一个 loss 曲线或“训练成功”。

## 交付目录

采用新的 `runs/head-capacity-<timestamp>/`，不同分支、数据档和训练种子使用不同子目录。UTF-8，JSON/JSONL 为严格 JSON；未知值写 `null` 并说明原因，不写 NaN/Infinity，不用 0 冒充未测量。

```text
run-root/
  progress.jsonl                       # 控制台实时发现和训练批次盘面、候选概率
  protocol.json                       # 冻结后的实验规则、数据档、评测种子与停止规则
  environment.json                    # 硬件、库、实际精度、代码身份
  data/
    manifest.json                     # 文件hash、样本分布、来源、去重与隔离
    train-4000.jsonl                   # 原始盘面与老师标签；8k/20k/50k同理
    dev-fast-128.jsonl
    dev-full-512.jsonl
    dev-historical-256.jsonl
    train-probe-128.jsonl
    collection.jsonl                  # 新盘采集、老师标注及失败记录
  H1/n-8000/seed-96730100/              # H0、U1及其他档位同结构
    resolved-config.json
    validation.json
    benchmark.json
    train.jsonl
    epochs.jsonl
    predictions/*.jsonl
    checkpoints/manifest.json
    decisions.jsonl
    summary.json
    stdout.log
    stderr.log
  games/                              # 只在实际启动整局时存在
    resolved-config.json
    episodes.jsonl
    moves/*.jsonl
    comparison.json
  code-snapshot/                      # 实际用到的代码/补丁、入口说明和依赖版本
  REPORT.md
  artifacts.sha256.json
```

数据文件可在本机用不可变引用避免重复保存；交给分析者的压缩包应包含盘面与标签，或确保其确实能访问相应不可变对象。不要只给另一台机器无法读取的绝对路径。checkpoint、缓存可留在原位置，随日志提供可访问位置、大小和 hash；分析包通常不需包含数十 GiB 的隐藏特征或底座权重。

正式运行前按[通用日志模板](training-logging.template.md)和[控制台协议](../../workbench/TRAINING-WATCH.md)完成接入短试，记录实际 `/channels` 的发现与更新、网页的终态及一个可查看盘面和候选概率的训练批次。

`progress.jsonl` 持续追加，独立于 `artifacts.sha256.json` 的固定工件清单。需要归档进度记录时，可在本次运行结束后核对其指纹。

## 身份和实际生效配置

实验分析记录含 `schema_version`、`run_id`、`arm`、`dataset_id`、`train_seed`、带时区的时间戳；涉及模型评估时还含 `checkpoint_id`。`run_id` 不随恢复进程改变，每次恢复另加 `attempt_id`。分析日志的 JSONL 事件有单调递增 `event_id`，恢复后不重复计算旧更新。控制台日志按其专用协议写入。

`environment.json` 必须记录：操作系统、Python/PyTorch/Transformers/PEFT/Kev 版本或 commit、CUDA/cuDNN/驱动、GPU 型号和显存、CPU/RAM、TF32/autocast/dropout/确定性选项，模型权重/前向/梯度/优化器/缓存各自 dtype。Windows 本机与外部 agent 的设备不同，耗时不能直接混成同硬件对照。

代码身份不能只写 Git HEAD：本仓库有未提交代码，需保存实际训练、模型、缓存、加载器、指标和评测入口文件的 hash，并附相关文件或补丁；未跟踪文件也要包括。记录完整命令参数、工作目录和运行入口。不得包含令牌、密码或无关个人文件。

`resolved-config.json` 在第一次正式更新前写好并绑定 hash，内容至少包括：

- 模型与 tokenizer 的 revision/文件 hash；S0 头与官方 LoRA 身份，是否合并；精确可训练参数名、形状和数量，分组及冻结范围。
- H1 的层数、宽度、头数、FFN、激活、归一化、mask、选项提取位置、残差公式与零初始化方式；U1 的原始参数列表及导出方式。
- 数据、标签、训练顺序、开发子集、训练监控子集的身份；所有 seed 的用途，不能只有一个笼统的 seed。
- batch/microbatch/累积、损失公式及权重、AdamW 参数、梯度裁剪、每组学习率与调度公式、计划轮数与更新上限。
- 实际前向和训练路径、缓存格式/边界/精度、代码版本、选模/延长/早停规则、评测频率和最终测试使用数。

若配置变更，另存带原因的 amendment 和新配置 hash；改变模型、损失、数据或精度必须另起 trial，不能悄悄修改 JSON 后继续沿用旧结果。计划配置与实际执行配置须分开保存。

## 数据清单和采集记录

每行盘面有稳定 `row_id`，由数据文件身份与原始索引定位；另存标准化 16 格盘面的 `board_sha256` 和 D4 canonical hash。字段至少包含：`board`、合法动作的有序列表、所有合法动作老师值、`best_actions`、tie epsilon、老师版本及搜索设置、来源策略/权重 hash、来源种子/对局 ID/步号、阶段、最大块和空格数、抽样类别、原始 trace 身份。

`manifest.json` 分数据档记录：

- 原始记录数、精确唯一盘面数、D4 等价类数、来源种子数/来源对局数、每局贡献的均值/最大值/p95。
- early/middle/late、最大块、空格数（0–2、3–5、≥6）、老师/学生、普通/高代价错步的分布；保留原 4k 数和新增数。
- 4k⊂8k⊂20k 的成员核对；重复排除数、跨分区排除数、标签失败数、配额缺口。
- 训练与开发在种子和 D4 等价类上的交集数；整局开发与最终 500 种子的排除核对。`final_test_seeds_used` 必须为 0。
- 数据文件字节 hash 和规范化行内容身份，老师可执行文件/设置身份，缓存字节数和缓存 key。

`collection.jsonl` 每完成一个来源对局或一个标注批次记录采集模型、种子、原始步数、候选数、留用数、标注成功/失败、各阶段耗时。可同时报告单位有效新盘面的生成与标注成本，避免只看到训练快而忽略数据准备成本。

## 训练过程

`train.jsonl` 每 25 次**优化器更新**至少写一条，首 3 步和异常额外记录。最后不足 25 步也写入。微批次反向次数不能当成 optimizer step。

必需字段：`epoch`、`optimizer_step`、`microsteps`、`examples_seen_total`、`window_examples`、`window_loss_sum`、`window_teacher_ce_mean`、`current_lrs`、裁剪前整体及各组梯度范数、是否裁剪、非有限值计数、该窗口训练秒数、累计训练/评测秒数、GPU 峰值 allocated/reserved、最近断点、样本顺序 hash。均值以实际样本数加权，不把不等长 batch 简单等权平均。

首 3 步、每轮和终点记录每个参数组相对初始化的变化范数；H1 额外记录原头 logit 与残差 logit 的 RMS/比例，判断分支是否实际参与决策。U1 记录第 23 层的梯度与变化，冻结前缀及 LoRA 必须不变。梯度范数为零时注明属于零初始化、全并列标签还是异常，不能一概判错。

可以额外记录 GPU 利用率，但不能以利用率替代吞吐和峰值显存。记录计时是否含数据传输、同步、日志与评估；比较纯训练时间时剔除明确分开的评估阶段，不删掉真实 I/O 成本。

## 逐轮和逐盘结果

`epochs.jsonl` 至少包含起点、每个完整轮次、共同曝光数检查点和实际停止点。每个集合和分组都写分母：

| 字段 | 含义 |
| --- | --- |
| `n_rows`, `n_episodes` | 本次统计盘面数和来源对局数 |
| `teacher_ce_mean` | 老师最佳动作集合的平均交叉熵 |
| `best_hits`, `best_rate` | 命中老师并列最佳集合的数量和比例 |
| `mean_cost` | 平均归一化老师错步代价，不是游戏分数 |
| `mean_cost_equal_episode` | 先按来源对局平均，再对对局等权平均 |
| `severe_count`, `severe_eligible_count` | 严重错步数和具有已定义严重错误阈值的盘面数 |
| `corrected`, `regressed`, `both_wrong` | 相对明确指定的 S0 或 H0，同一盘的错→对、对→错、都错数量 |
| `action_flips_from_previous` | 与前一个检查点相比的动作变化数 |
| `checkpoint_id`, `reference_checkpoint_id` | 本次权重及配对参考，不只写“baseline” |

同时按 early/middle/late、最大块 64/128/256/512/1024、空格数分组；空分组写数量 0，比例/均值为 null。监控集有意偏难，单列名称，不将其命中率当成全训练命中率。

统一指标定义：设老师动作值为 Q、模型选择 a。若 a 在老师最佳集合中，cost=0；否则 `cost=(max(Q)-Q[a])/(max(Q)-min(Q))`，分母为 0 时 cost=0。`raw_teacher_gap=max(Q)-Q[a]`。严重错步条件为 `cost>=0.5 AND raw_teacher_gap>=cutoff[stage]`，沿用 early=9186.25、middle=31651.5。late 没有既定 cutoff，`severe=null`，不可当作 0 错误混入严重错误率分母；late 仍统计命中和 cost。

快速 128 开发盘每轮保存逐盘预测；完整 512 和历史 256 在计划规定的终点/候选保存；全训练盘在每档实际终点保存一次。每条逐盘记录至少有：

```json
{
  "schema_version": 1,
  "run_id": "EXAMPLE_ONLY",
  "arm": "H1",
  "dataset_id": "train-8000",
  "train_seed": 96730100,
  "checkpoint_id": "EXAMPLE_ONLY",
  "split": "dev-fast-128",
  "row_id": "dev-full-512:000123",
  "valid_moves": ["up", "left", "right"],
  "probabilities": [0.2, 0.5, 0.3],
  "predicted_action": "left"
}
```

上述只是字段示例，不是实测结果。逐盘记录必须能通过 row_id 找到盘面和老师标签，合法动作顺序与概率逐项对应。原始合法动作 logits 建议保留；H1 的最终完整开发盘还需保存原 Pointer logits 与 residual logits。非法/填充动作不得用 Infinity 写入 JSON。

根据逐盘预测，报告至少 20 个“修正的高代价盘”和 20 个“新产生的高代价错步”，不足则全部列出。按代价变化排序，附盘面、老师并列最佳集合、各动作值、S0/H0/候选概率；不能只挑成功案例。

## 资源与校验

`benchmark.json` 分开记录数据准备、首次编码、缓存 I/O、训练、开发、游戏与加载导出的时间。训练计时先预热 5 更新，再测 20 更新，CUDA 同步后计时；报告 p50/p95 秒每更新、盘面每秒、峰值 allocated/reserved、CPU RSS、缓存大小、实际批量、是否卸载底座。新增训练与复用历史结果的耗时分开。

推理基准使用固定 32 张盘面、batch=1：先预热，再记录逐盘延迟及 p50/p95；注明是否包含 tokenization、前后处理、缓存和模型加载。模型加载单独计时。不同硬件、精度或不同测量范围，不生成一个没有说明的“快几倍”。

`validation.json` 记录每项具体结果及证据文件：第 0 步概率差/动作翻转、实时与缓存比较、batch 与单盘比较、合法动作/并列标签、梯度范围、冻结范围、断点恢复、最终独立重载。包含实际盘面数、最大/平均差和翻转 row_id，不能只有 `passed: true`。

保存重载核对必须针对入选的实际权重。H1 不能绕过新增分支误调用旧 `q/k` 快捷路径；U1 必须证明解冻层状态被加载。首个新实现先做一次小型恢复连续性检查，后续仅代码或恢复逻辑变化时重做，不每轮重复。

## 断点和判定

至少每 100 更新和每轮保存可恢复断点，使用原子写入；保留最近两个完整恢复槽及各评估检查点。断点包括全部可训练权重、optimizer、scheduler、Python/NumPy/CPU/CUDA RNG、样本顺序/位置、累计更新与曝光数、配置与数据 hash。不可覆盖原模型；恢复时不得因轮次重新开始而重复训练已经消费的样本。

`checkpoints/manifest.json` 列出 ID、文件位置/大小/hash、架构和加载器版本、训练步数/曝光数、是否固定终点/候选、冻结底座/适配器引用、独立加载状态。日志包可以不带大权重，但必须能按清单找到并校验。

`decisions.jsonl` 对每次续训、早停、扩量、进入整局和复用旧结果记录：使用的检查点、输入指标、阈值、规则版本、逐项布尔结果、最终动作、理由和时间。决定要先写入，再启动下一块训练；不能训练完再补写一套“事前规则”。没有增长、数据未备齐、工程失败、手动中断分别标记。

## 整局日志

`episodes.jsonl` 每局一行：模型/权重 hash、种子、起始棋盘、分数、最大块、步数、到达各目标块的首步、自然终局/目标结束/截断、总耗时、推理耗时、非法动作次数、异常、trace 文件 hash。未完成局必须保留，不能从均值中悄悄剔除；统计完成局与计划局数。

`moves/*.jsonl` 保留完整轨迹：步号、before、合法动作/概率、选择动作、滑动后与生成后棋盘、新块位置与值、本步得分和累计分数。无需在每一步额外调用老师；如做老师诊断，另列其计算成本和抽样范围。

`comparison.json` 保存每个种子配对差值、筛选 10 局与新增 30 局的独立统计、均值/中位数、胜负平、各目标块到达数、bootstrap 设定与区间。复用时列出旧权重/协议/种子/轨迹 hash 对应关系。不把相同起局种子解释成策略分歧后每一步都得到相同落点。

## 最终报告和回传清单

`REPORT.md` 开头直接回答本批是否改善、哪个分支/数据档、还缺什么证据。正文至少包含下面四张简表；未运行写“未运行＋原因”，不留容易被误解的空值。

1. **质量对照**：数据档、模型、训练种子、固定轮数/步数、终点全训练指标、快速/完整开发指标、历史困难盘指标、相对 H0 的变化、选中权重与停止原因。
2. **增长对照**：4k/8k/20k/50k 的唯一盘面数、来源对局数、轮数、曝光数、共同 20k 曝光点的结果、5/10/20 轮结果；将额外数据和额外更新区分。
3. **资源对照**：新增采集/标注、编码、训练、开发和游戏耗时、显存、缓存占用、推理延迟，明确哪些是当前实测、历史复用或估算。
4. **游戏与风险边界**：未进入整局的模型也列出原因；运行模型列出配对成绩、停止方式、开发种子数和最终测试种子使用数。

另用一段话说明：训练与开发是否分化；early/middle 是否改善；新头是否实际生效；末层是否实际更新；续训/扩量的收益是否跨训练种子出现。给出下一步建议，但不把猜测写成根因。

交付前用严格 JSON 解析检查全部结构化文件，按 row_id 重算聚合指标、纠错/退步和增长判定；核对概率和为 1、动作合法、行数/检查点身份匹配、最终测试使用数为 0。保存检查结果。生成包含相对路径和 SHA-256 的清单，再打包；这一步无需重新运行模型。

用户回传时优先提供 `REPORT.md`、`summary.json`、`resolved-config.json`、`epochs.jsonl`、`benchmark.json`、`validation.json`、`decisions.jsonl`，以及盘面/标签和预测 JSONL。最方便的是交付上述完整分析日志包，同时保留大权重的有效访问位置。失败的 trial 也要包含配置、stdout/stderr、最后有效步数和异常，不删除后重建同名目录。
