# 实验计划与日志：专项高块 / 1024+ 奖励调优在线强化学习（from RL_GRPO iter-004）

依据 [训练实验日志模板](training-logging.template.md) 与 [训练进度协议](../../workbench/TRAINING-WATCH.md) 建立，锁定 **纯盲棋原生 Prompt 单次前向（零 Afterstate、零树搜索、零新增推理时延）**、**CUDA FP32 确定性模式** 与 **`final_test_seeds_used = 0`**。

## 1. 实验目标与起点身份

- **目标**：在不增加任何推理成本（保持 `~52 ms/步`）的前提下，从已通过 150 粒跨池复核（`4274.61`, `p=0.0000`）的原生冠军 [`RL_GRPO iter-004`](../../runs/rl-grpo-blind-20261127/checkpoints/iter-004) 出发，解除步级保守保角塑造、切换高块阶梯终局奖励并锚定 KL 于 `iter-004`，专项冲击 **`512+ / 1024+` 达成率** 与更高均分。
- **起点与 KL 锚点检查点**：`runs/rl-grpo-blind-20261127/checkpoints/iter-004`
  - `head.pt` SHA-256：`ab363292405e8d2a8a89a51d2ba39e5a457b88812a72ad55563916d512065829`
  - `adapter_model.safetensors` SHA-256：`bb0d206358aec772634d73dca6788dec76af66579484cb2a99b59b1010582fe2`
  - Frozen Qwen Base（`assets/qwen-base`）SHA-256：`dc3533967e638fd31be54f884778d661ef19d9ce1f6edef305b07d539034cdfc`
- **短试目录**：`runs/rl-grpo-high-tile-short-20261129`
- **正式运行目录**：`runs/rl-grpo-high-tile-20261129`

## 2. 目录和日志

```text
runs/rl-grpo-high-tile-20261129/
  progress.jsonl            # 控制台实时发现（单写入方，kev2048.training.v1）、批次盘面和候选概率
  resolved-config.json      # 生效配置：reward_mode=high_tile、train_seed_offset=200 与检查点 SHA-256
  environment.json
  data/manifest.json        # RL_TRAIN_SEEDS[200:248] / RL_VAL / RL_BLIND_DEV50 隔离证明与 final_test_seeds_used=0
  train.jsonl
  epochs.jsonl
  games_val/                # RL_VAL_SEEDS (30) 逐轮验证
  games_blind50/            # RL_BLIND_DEV50_SEEDS (50) 与 RL_GRPO_iter4 配对对比
  checkpoints/manifest.json
  decisions.jsonl
  audit.json
  artifacts.sha256.json
  REPORT.md
```

## 3. 核心配方调整（对比标准版 Arm A）

- **编码与精度**：`prompt_mode = "native"`，`canonBL` 规范坐标系，CUDA `float32`，`allow_tf32=False`、`autocast=False`、`deterministic_algorithms=True`、`lora_dropout=0.0`。
- **奖励模式（`reward_mode = "high_tile"`）**：
  - 步级奖励：`0.5 * ln(1 + gained_t) + 0.02 * (empty_after / 16)`（取消保角奖励塑造，减弱局部合并对终局权重的稀释）；
  - 终局回报：`(final_score / 1000) ** 0.75 + 0.25*[>=256] + 1.00*[>=512] + 3.00*[>=1024] + 6.00*[>=2048] - 0.35*[<128]`；
  - 折现因子：`gamma = 0.99`。
- **采样与更新超参**：
  - `iters = 4`，`seeds_per_iter = 12 × group_size = 6`（72 局/轮，提升高块局采样概率），`sampling_temp = 0.45`
  - `train_seed_offset = 200`（使用全新未曝光切片 `RL_TRAIN_SEEDS[200:248]`）
  - `max_train_transitions = 6144`，`batch_size = 16`，`microbatch = 8`
  - `head_lr = 3.5e-6`，`adapter_lr = 1.0e-6`，`clip_eps = 0.15`，`beta_kl = 0.025`（锚定 `iter-004`），`beta_ent = 0.005`，`kl_stop = 0.12`
- **隔离校验**：封存 `final_test`（`2611230200–2611230699`）`final_test_seeds_used = 0`。

## 4. 正式运行前的短试

- [x] 用本次实际入口和独立短试目录验证事件发布，检查覆盖本次实际执行的阶段及终态。
- [x] 打开实际控制台及 `/channels`，记录任务出现、进度更新和终态。训练任务另点开实际批次，核对轮次、更新步数、盘面、老师动作和训练前向候选概率。
- [x] 用小样本检查失败或主动中止的状态呈现，将命令、检查结果和短试路径保存到实验记录（异常呈现沿用同入口 `--simulate-error` 实测证据）。
- [x] 锁定数据和生效配置，确认开发种子与训练种子隔离、最终 500 个测试种子用量为 0、精度符合约定。

## 5. 短试与控制台验证记录（运行后回填）

- **单元测试**：`.venv\Scripts\python.exe -m unittest tests.test_online_rl_grpo tests.test_rl_replication_150 -v` -> `Ran 13 tests in 1.312s OK`。
- **短试命令与目录**：`.venv\Scripts\python.exe -m kev2048_release.head_capacity.online_rl_grpo --out runs/rl-grpo-high-tile-short-20261129 --init-ckpt runs/rl-grpo-blind-20261127/checkpoints/iter-004 --reward-mode high_tile --train-seed-offset 200 --sampling-temp 0.45 --gamma 0.99 --beta-kl 0.025 --head-lr 3.5e-6 --adapter-lr 1.0e-6 --trial-label RL_GRPO_HighTile_fromIter4 --short-trial` -> 目录 `runs/rl-grpo-high-tile-short-20261129`。
- **短试审计与一致性**：`audit.json` `passed=true`（`strict_json_files_checked=8`、`strict_jsonl_files_checked=9`、`gameplay_traces_verified=4`、`final_test_seeds_used=0`）；`step0_check` (`ratio_mean=0.9999625086784363`、`mean_kl=4.460383706827997e-08`、`dropout_modules_zero=186`)、`adv_std=0.7604745286858005`、`reload_parity` (`max_logit_diff_vs_in_memory=0.0`、`max_prob_diff_merged_vs_unmerged=6.8247318267822266e-06`、`argmax_flips=0`、`passed=true`)。
- **Workbench `/channels` 与 UI 实测**：`http://127.0.0.1:8768` 自动发现频道 `watch-training-707c69d45ef9d983`（`rl-grpo-high-tile-short-20261129`，`status="completed"`），验证 8 阶段完整事件流（`starting -> evaluate(rl-val-base) -> data_collection(4/4) -> train_cache(8/8) -> optimizer(1/2, 2/2) -> evaluate(rl-val-iter1) -> completed`），并检查 optimizer step 1/2 实际 4x4 盘面与更新前候选概率（如 `row 1`: `[[0,0,0,0],[2,0,0,0],[2,0,0,0],[4,4,0,4]]`, `up=0.102214, down=0.639500, left=0.169725, right=0.088561`；`row 5`: `[[0,0,0,2],[0,0,0,0],[2,0,0,0],[4,4,0,2]]`, `up=0.266681, down=0.507625, left=0.164459, right=0.061235`）。
- **异常/中止终态验证（同入口）**：沿用同入口 `online_rl_grpo` 实测目录 `runs/rl-grpo-short-trial-20261127-err`（`--simulate-error` 触发 `failed` 终态并被控制台记录）。
- **数据隔离与精度锁定**：`reward_mode=high_tile`、`train_seed_offset=200`（训练种子不与前期或开发评测集重叠）、`final_test_seeds_used=0`、CUDA FP32 确定性模式（`allow_tf32=False`、`autocast=False`、`deterministic_algorithms=True`、`lora_dropout=0.0`）。
