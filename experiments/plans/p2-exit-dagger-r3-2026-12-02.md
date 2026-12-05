# 实验计划与日志：P2 ExIt / DAgger-R3（高块在策略自采 + 多深度老师复标 + 轻量 AuxWM）

依据 [训练实验日志模板](training-logging.template.md) 与 [训练进度协议](../../workbench/TRAINING-WATCH.md) 建立，锁定 **纯盲棋原生 Prompt 单次前向（零 Afterstate、零树搜索、约 52 ms/步）**、**CUDA FP32 确定性模式** 与 **`final_test_seeds_used = 0`**。

## 1. 实验目标与起点策略

- **起点选择规则（事前冻结）**：在 P1（`runs/p1-rl-grpo-v2-20261202`）完成 150 粒跨开发盲测复核后，取 `{P1_best, RL_GRPO iter-004}` 中 150 粒盲测均分更高（且占角率 ≥ 93%）的冠军作为 P2 起点与 KL 锚点。
- **核心思路（ExIt：RL → 高块在策略 DAgger-R3 → 可选短程 RL 抛光）**：
  1. 以当前强 RL 冠军在全新 150 粒训练种子（`3111310000–3111310149`）上自采高质量轨迹（富集 `256 / 512 / 1024` 盘面），并在 12 粒独立开发种子（`3111318000–3111318011`）上生成在策略验证集 `exit-r3-onpolicy-dev-256.jsonl`；
  2. 经严格 D4 等价类过滤（对 `canon-dev-full-512`、`dev-historical-256` 及 `onpolicy-dev-256` 严格 `0` 泄露）后，调用本地 `teacher.dll` 做**多深度老师标注**：早/中盘（`max_tile < 256`）用 `depth=3`（~0.7 ms/盘），**后期高块盘（`max_tile >= 256`）升级为 `depth=4`**（~5.5 ms/盘）；
  3. 无偏均衡配比 `20,000` 步（`12,000` 全新冠军在策略步：`early=2500 / middle=4500 / late=5000`，外加 `8,000` 历史回放 `early=2500 / middle=2500 / late=3000`，不重采错步）；
  4. 从冠军初始化，以 **`Soft-KL(tau=0.20) + 1.0*ExpectedCost + 0.35*KL(champion||pi) + 0.12*AuxWM`**（`stage_weights={1,1,2}`）微调 1 轮（`1,250` 步，`head_lr=6e-6`, `adapter_lr=1.5e-6`, `aux_lr=3e-4`, `warmup_cosine`），导出检查点时**彻底丢弃 `AuxWorldModelHead`**（0 推理开销，100% 兼容原生 `PointerHead`）；
  5. 若 P2 ExIt 改善了静态 D3/D4 代价或高块表现，再从 P2 优胜点接 **2 轮 P1 修复版 RL 抛光**（全新训练种子切片 `RL_TRAIN_SEEDS[700:732]`），最终在 150 粒跨开发盲测池上做四方配对复核（`DAgger_BL_R2` vs `RL_GRPO iter-004` vs `P1_best` vs `P2_best`）。

## 2. 目录和日志

```text
runs/p2-exit-dagger-r3-20261202/
  progress.jsonl            # 控制台实时发现（单写入方，kev2048.training.v1）、批次盘面和候选概率
  resolved-config.json      # 实际生效配置、FP32/Dropout 约束、起点与多深度老师身份
  environment.json
  data/
    manifest.json           # 种子隔离、D4 零泄露证明与 final_test_seeds_used=0
    exit-r3-mix-20000.jsonl
    exit-r3-onpolicy-dev-256.jsonl
    ref-probs-champion-20000.jsonl
  train.jsonl               # 逐 step：loss、policy_loss、aux_loss、corner_acc、empty_mae、显存
  epochs.jsonl              # init / step-0625 / epoch-001 静态开发集 + RL_VAL(30) 指标
  games_collect/            # 150 局训练自采 + 12 局开发自采轨迹
  games_val/                # RL_VAL_SEEDS (30) 选模轨迹
  games_rep150/             # 150 粒跨池盲测复核
  checkpoints/manifest.json # step-0625 / epoch-001 独立重载与零 Aux 泄露校验
  decisions.jsonl
  audit.json
  artifacts.sha256.json
  REPORT.md
```

## 3. 正式运行前的短试

- [x] 用本次实际入口和独立短试目录验证事件发布，检查覆盖本次实际执行的阶段及终态。
- [x] 打开实际控制台及 `/channels`，记录任务出现、进度更新和终态。训练任务另点开实际批次，核对轮次、更新步数、盘面、老师动作和训练前向候选概率。
- [x] 用小样本检查失败或主动中止的状态呈现，将命令、检查结果和短试路径保存到实验记录。
- [x] 锁定数据和生效配置，确认开发种子与训练种子隔离、最终 500 个测试种子用量为 0、精度符合约定。

## 4. 短试与控制台验证记录

- **起点与锚点锁定（按事前规则由 P1 150 粒复核选出）**：[`P1_iter-001`](../../runs/p1-rl-grpo-v2-20261202/checkpoints/iter-001)（150 粒均分 **`4367.23`** vs `RL_GRPO_iter4` `4274.61`，`<128 = 1.3%`，`256+ = 86.0%`，`1024+ = 2/150`，D3 Cost **`0.1118`**，`head.pt` SHA-256 `ff6761659a046cb8f388a42dd64183a922b5f9d9464cecdfb164d19a016f9125`，`adapter_model.safetensors` SHA-256 `c29282e5e22a333be087fd384add7dc8810f9f836136376bb4fdb90be63fbe3f`）。
- **L0 单测**：`.venv\Scripts\python.exe -B -m unittest tests.test_exit_dagger_r3 -v` → `4/4 OK`（种子隔离、D4 禁区去泄露、无偏分阶段配额、多深度 `depth=3/4` 老师标注）。
- **L1 正常短试**：`.venv\Scripts\python.exe -B -u -m kev2048_release.head_capacity.exit_dagger_r3 --out runs/p2-exit-dagger-r3-short-trial-20261202-v4 --init-ckpt runs/p1-rl-grpo-v2-20261202/checkpoints/iter-001 --init-label P1_iter-001 --short-trial`
  - 目录：[runs/p2-exit-dagger-r3-short-trial-20261202-v4](../../runs/p2-exit-dagger-r3-short-trial-20261202-v4)（前三次排错留存 `short-trial-20261202` / `-v2` / `-v3` 按规则保留不覆盖）
  - 审计与重载：`audit.json` `passed=true`（`strict_json=10`, `strict_jsonl=18`, `gameplay_traces=10`, `final_test_seeds_used=0`, 零 `*aux*` 文件泄露）；`step-0003` 与 `epoch-001` 独立重载均 `max_logit_diff=0.0`, `argmax_flips=0`。
- **L1 异常终态短试**：`.venv\Scripts\python.exe -B -u -m kev2048_release.head_capacity.exit_dagger_r3 --out runs/p2-exit-dagger-r3-short-err-20261202 --simulate-error`
  - 目录：[runs/p2-exit-dagger-r3-short-err-20261202](../../runs/p2-exit-dagger-r3-short-err-20261202)（`exit=1`）
- **Workbench 控制台实测验收（`http://127.0.0.1:8768`）**：
  - `/channels` 自动发现 `p2-exit-dagger-r3-short-trial-20261202-v4`（`watch-training-67c8daa05afcb077`, `status="completed", phase="completed"`）与 `p2-exit-dagger-r3-short-err-20261202`（`watch-training-af8e443e81676d5f`, `status="error", phase="error"`）。
  - 浏览器核对完整阶段流（`starting -> data_collection(0/4 -> 3/4 -> 4/4) -> teacher_labeling(6/6, 12/12) -> train_cache(24/24) -> optimizer(ep1 1–3/6) -> evaluate(static-step-0003) -> optimizer(ep1 4–6/6) -> evaluate(static-epoch-001) -> completed`），点开第 1 轮第 1 步第 1 盘（`[[0,0,0,0],[0,0,0,2],[0,0,0,2],[4,4,2,4]]`）核对老师走法（`up/down`）与更新前候选概率（`up=29.13%, down=48.35%, left=15.98%, right=6.55%`）显示准确；错误短试页面正确呈现 `失败 / 执行出错`。
