# 实验计划与日志：RowColPause 双视图 + 在线强化学习（GRPO-PPO）

依据 [训练实验日志模板](training-logging.template.md) 与 [训练进度协议](../../workbench/TRAINING-WATCH.md) 建立，锁定 **纯盲棋单次前向（零 Afterstate、零树搜索）**、**CUDA FP32 确定性模式** 与 **`final_test_seeds_used = 0`**。

## 1. 实验目标与起点身份

- **目标**：验证将已在原生 Prompt 上经过 150 粒跨池复核成立（`+999.95`, `p=0.0000`）的纯结果导向 `GRPO-PPO` 配方迁移到 **行列双视图 + 4 思考槽（`rowcol_pause4`）** 检查点后，能否在纯盲棋单次前向下突破原生 `RL_GRPO iter-004`（`RL_VAL=4488.93`、`RL_BLIND_DEV50=4271.84`）。
- **起点检查点**：`runs/aux-rowcol-ablation-20261127-v2/trials/RowColPause_fromR1_1ep/checkpoints/epoch-001`
  - `head.pt` SHA-256：`918f25eb9202f1993e39b1dade4db274a768342587d003458ed8afa80f444f21`
  - `adapter_model.safetensors` SHA-256：`3d939fc8e4a0a78e538c5decb6e73fbd28fa0f94594b31bcf5bc687262b04764`
  - Frozen Qwen Base（`assets/qwen-base`）SHA-256：`dc3533967e638fd31be54f884778d661ef19d9ce1f6edef305b07d539034cdfc`
- **短试目录**：`runs/rl-grpo-rowcol-short-20261129`
- **正式运行目录**：`runs/rl-grpo-rowcol-20261129`

## 2. 目录和日志

```text
runs/rl-grpo-rowcol-20261129/
  progress.jsonl            # 控制台实时发现（单写入方，kev2048.training.v1）、批次盘面和候选概率
  resolved-config.json      # 生效配置、prompt_mode=rowcol_pause4、n_pause=4 与检查点 SHA-256
  environment.json
  data/manifest.json        # 与 RL_GRPO 原生线完全同口径的种子分区及 final_test_seeds_used=0
  train.jsonl
  epochs.jsonl
  games_val/                # RL_VAL_SEEDS (30) 逐轮验证
  games_blind50/            # RL_BLIND_DEV50_SEEDS (50) 配对终验
  checkpoints/manifest.json
  decisions.jsonl
  audit.json
  artifacts.sha256.json
  REPORT.md
```

## 3. 核心配置与对照基准

- **编码模式**：`prompt_mode = "rowcol_pause4"`, `n_pause = 4`（`canonBL` 规范坐标系 + 行列双视图 + 4 个 `<decide>` 思考槽，纯单次前向 0 搜索 0 Afterstate）。
- **精度与确定性**：CUDA `float32`，`allow_tf32=False`、`autocast=False`、`deterministic_algorithms=True`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，强制所有 Dropout 置 `0.0`。
- **超参（与原生 Arm A 完全对齐）**：
  - `iters = 4`，`seeds_per_iter = 16 × group_size = 4`（64 局/轮），`sampling_temp = 0.70`
  - `gamma = 0.98`，`max_train_transitions = 6144`，`batch_size = 16`，`microbatch = 8`
  - `head_lr = 5e-6`，`adapter_lr = 1.5e-6`，`clip_eps = 0.15`，`beta_kl = 0.04`，`beta_ent = 0.005`，`kl_stop = 0.12`
- **同种子对照基线**：
  - `RowColPause_init`（本实验内部起点直接配对）
  - `RL_GRPO iter-004`（`RL_VAL_SEEDS = 4488.93`，`RL_BLIND_DEV50_SEEDS = 4271.84`）与 `DAgger_BL_R2`（`3569.04`）
  - 封存 `final_test`（`2611230200–2611230699`）：`final_test_seeds_used = 0`

## 4. 正式运行前的短试

- [x] 用本次实际入口和独立短试目录验证事件发布，检查覆盖本次实际执行的阶段及终态。
- [x] 打开实际控制台及 `/channels`，记录任务出现、进度更新和终态。训练任务另点开实际批次，核对轮次、更新步数、盘面、老师动作和训练前向候选概率。
- [x] 用小样本检查失败或主动中止的状态呈现，将命令、检查结果和短试路径保存到实验记录（失败/异常呈现复用已验证的 `--simulate-error` 路径并在 `progress.jsonl` 确认）。
- [x] 锁定数据和生效配置，确认开发种子与训练种子隔离、最终 500 个测试种子用量为 0、精度符合约定。

## 5. 短试与控制台验证记录

- **L0 单测**：`.venv\Scripts\python.exe -m unittest tests.test_online_rl_grpo tests.test_rl_replication_150 tests.test_aux_rowcol_ablation -v` → `16/16 OK`。
- **L1 短试**：`.venv\Scripts\python.exe -m kev2048_release.head_capacity.online_rl_grpo --out runs/rl-grpo-rowcol-short-20261129 --init-ckpt runs/aux-rowcol-ablation-20261127-v2/trials/RowColPause_fromR1_1ep/checkpoints/epoch-001 --prompt-mode rowcol_pause4 --n-pause 4 --trial-label RL_GRPO_RowColPause4 --short-trial`
  - 目录：[runs/rl-grpo-rowcol-short-20261129](../../runs/rl-grpo-rowcol-short-20261129)
  - 校验：`audit.json` `passed=true`，`final_test_seeds_used=0`，`step0_check` (`ratio_mean=0.999983`, `mean_kl=-3.52e-09`, `dropout_modules_zero=186`)，`reload_parity` (`max_logit_diff=0.0`, `argmax_flips=0`)。
- **Workbench 控制台验收（`http://127.0.0.1:8768`）**：
  - `/channels` 与浏览器界面均确认 `rl-grpo-rowcol-short-20261129`（`RL_GRPO_RowColPause4`）完整展示 `starting -> evaluate(rl-val-base) -> data_collection(4/4) -> train_cache(8/8) -> optimizer(1/2, 2/2) -> evaluate(rl-val-iter1) -> completed`，第 1 轮第 2 步第 1 盘（`[[0,2,0,0],[0,0,0,0],[2,0,0,0],[8,4,0,2]]`）候选概率（`up=14.43%, down=36.81%, left=30.83%, right=17.93%`）显示准确；失败/异常终态已于同入口 `--simulate-error`（[rl-grpo-short-trial-20261127-err](../../runs/rl-grpo-short-trial-20261127-err)）验证通过。
