# 实验计划与日志：纯盲棋在线强化学习（Arm A：GRPO-PPO from DAgger_BL_R2）

依据 [训练实验日志模板](training-logging.template.md) 与 [训练进度协议](../../workbench/TRAINING-WATCH.md) 建立，锁定 **纯盲棋单次前向（零 Afterstate、零树搜索）**、**CUDA FP32 确定性模式** 与 **`final_test_seeds_used = 0`**。

## 1. 实验目标与起点身份

- **目标**：在不增加任何推理时延（`~52 ms/步`）与不改 Prompt 结构的前提下，使用同种子多轨迹对比（GRPO）+ PPO 裁剪 + 精确 KL 锚定，直接在整局尺度优化盲棋策略（降 `<128` 暴毙率、拉高 `256+ / 512+` 与均分）。
- **起点检查点**：`runs/dagger-bl-r2-20261126/trials/DAgger_BL_R2_Full24_1ep/checkpoints/epoch-001`
  - `head.pt` SHA-256：`47ed784b31acdbbc0eb99ca7995f26c04f720d38731f2b6827a6a18bfd824a8c`
  - `adapter_model.safetensors` SHA-256：`883874488022895b181142d797fe9387397323ddc45348a4f63f50790137a177`
  - Frozen Qwen Base（`assets/qwen-base`）SHA-256：`dc3533967e638fd31be54f884778d661ef19d9ce1f6edef305b07d539034cdfc`
- **短试目录**：`runs/rl-grpo-short-trial-20261127-v2`（异常呈现验证：`runs/rl-grpo-short-trial-20261127-err`；首次因 `corner_rate` 键名失败的历史留存：`runs/rl-grpo-short-trial-20261127`）
- **正式 Pilot 目录**：`runs/rl-grpo-blind-20261127`

## 2. 目录和日志

```text
runs/rl-grpo-blind-20261127/
  progress.jsonl            # 控制台实时发现（单写入方，kev2048.training.v1）、批次盘面和候选概率
  resolved-config.json      # 实际生效配置、FP32/Dropout 约束和检查点身份
  environment.json          # 代码、设备、CUDA FP32 确定性和依赖版本
  data/manifest.json        # RL_TRAIN / RL_VAL / RL_BLIND_DEV50 隔离证明与 final_test_seeds_used=0
  train.jsonl               # 逐 PPO step：loss、pg_loss、kl、entropy、clip_frac、吞吐和显存
  epochs.jsonl              # 逐 RL 轮次：组采样统计与 RL_VAL_SEEDS(30) 贪心对照指标
  predictions/games/        # 逐盘动作、概率、收益与轨迹 SHA-256
  checkpoints/manifest.json # 各轮检查点与重载等价校验
  decisions.jsonl           # KL 早停、最优检查点与扩量/停损判定
  audit.json                # 严格 JSON/JSONL 解析、SHA-256 与隔离审计
  artifacts.sha256.json
  REPORT.md
```

## 3. 核心配置与种子隔离

- **推理与训练帧**：全流程 `canonBL` 规范坐标系 + `before -> move` 单次前向（0 搜索，0 Afterstate）。
- **精度与确定性**：CUDA `float32`，`allow_tf32=False`、`autocast=False`、`deterministic_algorithms=True`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，强制所有 Dropout 置 `0.0`。
- **超参（Phase 1 Pilot）**：
  - `iters = 4`，每轮 `seeds_per_iter = 16 × group_size = 4`（64 局/轮），`sampling_temp = 0.70`
  - `gamma = 0.98`，`max_train_transitions = 6144`，`batch_size = 16`，`microbatch = 8`
  - `head_lr = 5e-6`，`adapter_lr = 1.5e-6`，`clip_eps = 0.15`，`beta_kl = 0.04`，`beta_ent = 0.005`，`kl_stop = 0.12`
- **严格不交种子分区**：
  - `RL_TRAIN_SEEDS`：`3111280000–3111289999`（逐轮顺次切片，不跨轮复用）
  - `RL_VAL_SEEDS`（30 粒贪心过程监控）：`3111290000–3111290029`
  - `RL_BLIND_DEV50_SEEDS`（50 粒终验配对盲测）：`3111299000–3111299049`
  - 封存 `final_test`（`2611230200–2611230699`）：`final_test_seeds_used = 0`

## 4. 正式运行前的短试

- [x] 用本次实际入口和独立短试目录验证事件发布，检查覆盖本次实际执行的阶段及终态。
- [x] 打开实际控制台及 `/channels`，记录任务出现、进度更新和终态。训练任务另点开实际批次，核对轮次、更新步数、盘面、老师动作和训练前向候选概率。
- [x] 用小样本检查失败或主动中止的状态呈现，将命令、检查结果和短试路径保存到实验记录。
- [x] 锁定数据和生效配置，确认开发种子与训练种子隔离、最终 500 个测试种子用量为 0、精度符合约定。

## 5. 短试与控制台验证记录

- **L0 单测**：`.venv\Scripts\python.exe -m unittest tests.test_online_rl_grpo -v` → `6/6 OK`（含种子隔离、`step=0` ratio/KL 精确性、GRPO+RTG 优势、确定性 `canonBL` 采样、报告渲染）。
- **L1 正常短试**：`.venv\Scripts\python.exe -m kev2048_release.head_capacity.online_rl_grpo --out runs/rl-grpo-short-trial-20261127-v2 --short-trial`
  - 目录：[runs/rl-grpo-short-trial-20261127-v2](../../runs/rl-grpo-short-trial-20261127-v2)
  - 校验：`audit.json` `passed=true`，`final_test_seeds_used=0`，`step0_check` (`ratio_mean=0.9999992`, `mean_kl=3.15e-09`, `dropout_modules_zero=186`)，`reload_parity` (`max_logit_diff=0.0`, `argmax_flips=0`)。
- **L1 异常呈现**：`.venv\Scripts\python.exe -m kev2048_release.head_capacity.online_rl_grpo --out runs/rl-grpo-short-trial-20261127-err --simulate-error`
  - 目录：[runs/rl-grpo-short-trial-20261127-err](../../runs/rl-grpo-short-trial-20261127-err)
  - 终态：`exit=1`，`progress.jsonl` 正确记录 `starting -> data_collection -> error`。
- **L1 断点续训短试（`1 -> 2` 轮）**：
  - 命令：`.venv\Scripts\python.exe -m kev2048_release.head_capacity.online_rl_grpo --out runs/rl-grpo-resume-short-20261128 --short-trial --iters 1` 完成后原目录执行 `--short-trial --iters 2`。
  - 目录：[runs/rl-grpo-resume-short-20261128](../../runs/rl-grpo-resume-short-20261128)
  - 校验：`decisions.jsonl` 记录 `"event": "resume_verified"`（验证 `iter-001` 哈希与不可变配置一致），`audit.json` `passed=true`，`final_test_seeds_used=0`，控制台 `http://127.0.0.1:8768` 正确显示第 2 轮 `iter-2-rollout -> iter-2-ref-logits -> optimizer(第2轮 1/2, 2/2) -> evaluate -> completed` 及 4×4 盘面与更新前候选概率。
- **Workbench 控制台验收（`http://127.0.0.1:8768`）**：
  - `/channels` 自动发现 `rl-grpo-short-trial-20261127-v2`（`completed`）与 `rl-grpo-short-trial-20261127-err`（`error`）。
  - 浏览器核对阶段序列（`starting -> evaluate(rl-val-base) -> data_collection(4/4) -> train_cache(8/8) -> optimizer(1/2, 2/2) -> evaluate(rl-val-iter1) -> completed`），点开第 1 轮第 1 步第 1 盘（`[[0,0,0,0],[0,0,0,0],[0,0,2,0],[8,4,4,4]]`）确认更新前候选概率（`up=40.39%, down=null, left=45.68%, right=13.93%`）与动作标签显示完整。
