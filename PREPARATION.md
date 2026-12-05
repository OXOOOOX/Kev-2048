# 扩量训练前的数据准备

本流程只生成和校验盘面，不更新 Kev 权重。沿用 2026-11-23 训练方案：先检验搜索老师，再准备 8,000 张训练盘面、其中的 2,000 张起步子集，以及来自至少 200 局的 2,000 张固定开发盘面。最终 500 个对局测试种子提前保留，数据准备不会运行它们。

原有 `smoke`、`stock`、`play` 和 `data/stock_scale/` 保持原行为。新数据不能直接传给固定 512/128 规模的 `--preset stock`；使用 [TRAINING.md](TRAINING.md#expanded-training-with-early-stopping) 中的 `experiment` 入口进行扩量训练、早停和断点恢复。数据准备成功不代表训练完成或学生达到 2048 目标。

## 固定搜索老师

老师采用 [nneonneo/2048-ai](https://github.com/nneonneo/2048-ai) 的 MIT 许可版本，锁定提交 `41e298f4571a9505e421e3a19af7a1cb372a368c`。源码和编译产物都保存在本地忽略目录。以下下载、构建各执行一次，构建目标必须是新目录：

```powershell
git clone --no-checkout https://github.com/nneonneo/2048-ai.git .cache/teacher-2048-ai
git -C .cache/teacher-2048-ai checkout --detach 41e298f4571a9505e421e3a19af7a1cb372a368c
.\.venv\Scripts\python.exe tools/build_teacher.py --out .cache/teacher-build-v2
```

在 macOS（Apple Silicon）上需先安装 Xcode Command Line Tools（`xcode-select --install`），再运行同一构建脚本；`tools/build_teacher.py` 会自动调用 `clang++`（`-std=c++17 -ffp-contract=off -dynamiclib`）生成 `libteacher.dylib` 并写入 `manifest.json`：

```sh
python tools/build_teacher.py --out .cache/teacher-build-mac
```

构建清单记录源码、包装层、DLL 和构建日志的 SHA-256，保留上游许可证及 MSVC 参数。包装层固定 root 后深度 3/4/5，每个根动作独立创建缓存，保留上游 `1e-4` 概率剪枝和 `std::map` 缓存语义。它是带剪枝和上游缓存近似的启发式搜索，估值不是合并得分或胜率。深度 3 表示根动作后最多三轮“落子、玩家滑动”，叶子是滑动后、下次落子前的盘面。

Python `Game` 负责所有开局、落子、得分和轨迹；C++ 只提供滑动核对与动作估值。所有正式采集局在首次达到 2048、自然终局或 5,000 步时结束。受扰动老师以固定 10% 概率改走次优合法方向，再继续搜索。

## 新建与采集

从仓库根目录运行；不同实验使用新的 `--out`：

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.preparation init --out runs/preparation-20261123
.\.venv\Scripts\python.exe -m kev2048_release.preparation calibrate --out runs/preparation-20261123
.\.venv\Scripts\python.exe -m kev2048_release.preparation collect --out runs/preparation-20261123 --split dev --policy teacher --count 80 --seconds 1800
.\.venv\Scripts\python.exe -m kev2048_release.preparation collect --out runs/preparation-20261123 --split dev --policy perturbed --count 40 --seconds 1800
.\.venv\Scripts\python.exe -m kev2048_release.preparation collect --out runs/preparation-20261123 --split dev --policy official --count 50 --seconds 3600
.\.venv\Scripts\python.exe -m kev2048_release.preparation collect --out runs/preparation-20261123 --split dev --policy stock --count 50 --seconds 3600
```

`--count` 是该来源累计需要的局数，不是追加局数。重复命令校验并复用已经完成的局，仅生成缺少的局。训练来源改用 `--split train`。初始采集预算为老师 180 局、受扰动老师 90 局、官方与 stock 各 90 局；若抽样后某类不足，再增加对应 count。

老师资格测试使用独立 100 个种子，依次试深度 3/4/5；最先达到至少 95 次成功的配置才能采集。CPU 使用六个进程。Kev 使用 CUDA FP32、合法动作 argmax，不调用老师代走；先校验批量 8 与官方串行推理的动作及 `1e-5` 概率容差，失败时才退回官方串行，并记录原因。

`plan.json` 先分配不相交的训练、盘面开发、老师校准、整局开发和最终测试种子。数据、规则实现、老师与模型指纹随产物保存。`budget.json` 持续累计计算阶段用时：首轮总预算 24 小时，准备/训练/开发合计最多 16 小时，另留 8 小时给最终测试；老师校准累计最多 2 小时。中断恢复保守计入未确认停止的时间，不把中断期间自动当成免费额度。

## 筛选与核验

来源目标依次为老师 40%、官方 Kev 20%、stock Kev 20%、受扰动老师 20%；最大方块 `≤64 / 128–256 / 512–1024` 的目标为 `30% / 30% / 40%`。这些比例需要同时核对。当前弱模型的自走局面可能集中在早期；如果两组比例无法同时满足，报告实际分布和缺口，不把少量后期盘面重复计数凑数。

每局最多 20 张，一般相隔至少 5 步；先按来源局分集合，再排除跨集合 D4 旋转镜像重复。候选贯穿各阶段抽取，后期分别保留 512 和 1024，不只取刚出现 512 后的前几步。终局与只有一个合法动作的盘面不进入动作训练。新样本保留全部合法动作估值，以合法动作估值跨度的 1% 定义近似并列最佳集合；旧 stock 的标签不变。

在来源、阶段及每局容量分配确定后，Kev 候选最多六成按归一化老师估值差优先排序，其余沿时间分散抽取；实际仍须通过 D4 与间距检查。样本记录原走法、是否命中老师最佳集合以及原始/归一化估值差。这是候选采样策略，不是真实得分损失、胜率或必须满足的错步比例。

每局保留 `moves.jsonl` 和完整 `result.json`，盘面可从种子逐步重放；结果记录模型/老师身份、终止原因和轨迹指纹。所有运行产物留在 `runs/`，不进入 Git。一个运行目录同一时刻只允许一个采集/标注进程；半成品隔离保留，完成结果校验失败则报错，不覆盖。源码、模型或依赖指纹变化后，普通恢复拒绝继续。

采集完成后，导出目录也必须是新目录：

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.prepared_data build --run runs/preparation-20261123 --out runs/preparation-20261123/dataset-v2 --train-count 8000 --dev-count 2000 --seconds 3600
.\.venv\Scripts\python.exe -m kev2048_release.prepared_data verify --run runs/preparation-20261123 --out runs/preparation-20261123/dataset-v2 --recalc-teacher 8
```

导出前按阶段抽取候选，再全局执行每局 20 张和五步间距；老师已有估值可复用，Kev 候选由固定老师标注并缓存。标注目前串行执行，避免将未实现的并行能力算入预算。`train-2000.jsonl` 是训练集的分层子集，不能当成另一套独立评测数据。最终状态区分数量不足的 `incomplete`、分布有缺口的 `pilot_with_distribution_gaps` 和符合所列准备指标的 `ready`。

本机首批最终版本为 `runs/preparation-20261123/dataset-v2/`。`dataset-v1/` 保留了阶段比例微调前的导出，后续训练使用 v2。该目录中的 `README.md`、`manifest.json` 和验证记录给出实际数量、来源与检查结果。

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.preparation verify-episodes --out runs/preparation-20261123
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe experiments/verify_traces.py verify
```

实际结果见运行目录中的 `calibration.json`、`rules-check.json`、各来源的 `batch-parity.json`，以及导出数据的 `manifest.json` 和 `verification.json`。最终测试种子尚未使用时，不能报告最终验收通过。

## 从现有 8k 提取 2k 精选

```powershell
.\.venv\Scripts\python.exe tools/build_curated_subset.py --source runs/preparation-20261123/dataset-v2 --out runs/preparation-20261123/dataset-v2-curated-2000
```

精选只抽取训练主集中的完整原始行，早／中／后期分别取 800／900／300 张。1,300 张来自官方 Kev 和 stock Kev 的历史自走，700 张来自老师和受扰动老师。后期各保留 150 张最大方块为 512 和 1024 的盘面。首版覆盖原主集的全部 416 局，每局实际最多取 8 张。

模型自走中专留 450 张高代价错步，用同一标准检查原 2k 时为 150 张。入选者的实际走法偏离老师最佳动作集合，估值差至少达到当前盘面合法动作估值跨度的一半，且不低于同来源、同阶段这类错步的原始估值差中位数。其余仍覆盖普通自走局面与老师示范。`selection.json` 记录配额、筛选门槛、主集索引及和旧 2k 的对比。

新目录保留原 8k 主集和固定开发集的字节及顺序，`train-2000.jsonl` 为精选。原生验证器复核轨迹、标签、分割和子集关系后才发布。`configs/round4-curated-2000.json` 沿用原 2k／KL 0.15 的官方初始化和训练参数，提供同规模数据对照，同一编码环境可复用原 FP32 特征缓存。
