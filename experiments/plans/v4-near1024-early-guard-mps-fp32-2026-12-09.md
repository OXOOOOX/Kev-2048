# Apple M5 Pro V4 实验计划与日志（冲 1024 残局分叉 + 前期防猝死护栏 + Top-2 SWA）

依据仓库 [training-logging.template.md](training-logging.template.md) 与 [AGENTS.md](../../AGENTS.md) 建立本实验计划与验收记录。本轮为本地两阶段顺序计划的第一阶段（**方案 2 · Stage A**），完成后再接续第二阶段（**方案 1 · Stage B V3.1**）。

- **分支与代码版本**：`main`（提交 `96f68e5`）
- **设备与精度口径**：`--device mps`（Apple M5 Pro，24 GiB 统一内存），全链路 **FP32**（`amp_bf16 = false`、`eval_amp_bf16 = false`、`eval_dtype = "float32"`、`--grad-checkpointing off`、`microbatch = 8`）
- **老师库路径**：`.cache/teacher-build-mac`（`libteacher.dylib`，SHA-256：`68174d8de5b1c3640cf328dc3320f5fd9dc490f5a4292700618bdb4f1939857a`）
- **起点与 KL 锚点**：`runs/v3-cont-mps-fp32-20261208/checkpoints/iter-002`（`V3_Cont_iter-002`，150 粒 FP32 均分 `5057.04`）
  - `head.pt` SHA-256：`3e23710b9beefb16983b5db5ddf61d65e4298d64885ec5dfeb993b9a15f8e0a4`
  - `adapter_model.safetensors` SHA-256：`fccbfd7f1d0b6109c2df45debe6bfdb2863c30a651fe7ddc38736fabf2949771`
- **V4 核心结构参数**：
  - `--iters 3 --seeds-per-iter 20 --group-size 2 --train-seed-offset 2200`（`RL_TRAIN_SEEDS[2200:2260]`，60 粒未曝光训练种子）
  - `--fork-horizon 48 --near1024-fork-share 0.35`（专攻 `512+256` / 紧 512 残局冲 1024 分叉链条）
  - `--early-bucket-share 0.30 --early-guardrail-weight 1.20`（压低 `early` 阶段 16.23% 臭棋率与 `<256` 猝死）
  - `--head-lr 2.0e-6 --adapter-lr 6.0e-7 --eval-swa`
- **种子隔离**：
  - 训练种子：`RL_TRAIN_SEEDS[2200:2260]`
  - 开发验证种子：`RL_VAL_SEEDS`（30 粒，严格 FP32）
  - 150 粒盲测种子：`FRESH_DEV50_SEEDS + BLIND_DEV50_SEEDS + RL_BLIND_DEV50_SEEDS`（严格 FP32）
  - **最终 500 测试种子用量**：`final_test_seeds_used = 0`（`overlap_with_final_test = 0`，`overlap_with_plan_and_prior_cohorts = 0`）

## 目录和日志

```text
runs/v4-near1024-early-guard-preflight-20261209/   # V4 开跑前短试闭环（--short-trial --iters 1）
runs/v4-near1024-early-guard-mps-fp32-20261209/    # 正式 3 轮 V4 FP32 训练 + Top-2 SWA + 150 粒 FP32 盲测
```

每个运行目录均严格落盘：

```text
runs/<run>/
  progress.jsonl          # 控制台实时发现、阶段变更、训练批次盘面与更新前候选概率
  resolved-config.json    # 实际生效配置、V4 参数、FP32 精度与种子隔离声明
  environment.json        # 代码版本、硬件环境、数值设定和依赖版本
  data/manifest.json      # 种子划分、隔离检查与 final_test_seeds_used = 0
  train.jsonl             # 更新步数、样本曝光、损失、速度和统一内存峰值
  epochs.jsonl            # 逐轮与 iter-swa 评估、Step-0 检查与 FP32 重载一致性
  checkpoints/manifest.json
  decisions.jsonl         # KL 早停、最优检查点选择记录
  rep150-summary.json     # 150 粒跨开发盲测统计与配对比较（正式运行）
  audit.json              # 严格文件与 trace SHA-256 审计结果
  REPORT.md
```

## 正式运行前的短试

- [x] 启动实时监控工作台（`workbench/live.py --monitor-only --port 8766`），确认不抢占内存且自动监控新运行目录。
- [x] 用本次实际 V4 入口执行短试（`runs/v4-near1024-early-guard-preflight-20261209`），核对覆及所有实际阶段、终态 `completed`、`audit.json` 通过且 `final_test_seeds_used = 0`。
- [x] 查询实际 `/channels` 核对任务出现、进度更新、终态，并通过 `/training/batches` 与 `/training/batch` 核对真实批次盘面与更新前候选概率。
- [x] 锁定配置、种子隔离及起点哈希，启动正式 3 轮 V4 实验 `runs/v4-near1024-early-guard-mps-fp32-20261209`。

## 验收与运行进度记录

- **代码提交**：`6aca1f2` on `main`（39/39 单测通过）。
- **短试验收**（`runs/v4-near1024-early-guard-preflight-20261209`）：`audit.json` `passed=true`、`final_test_seeds_used=0`、`gameplay_traces_verified=4`；`resolved-config.json` 确认 `device="mps"`、`dtype="float32"`、`eval_amp_bf16=false`、`near1024_fork_share=0.35`、`early_bucket_share=0.30`、`early_guardrail_weight=1.20`、`eval_swa=true`；`/channels` 自动发现 `watch-training-2b9e0839a7f51df1` 且终态 `completed`；`/training/batches`（4 批、`board_source=recorded`）及 `/training/batch` 核对到真实批次盘面与候选分布。
- **正式 3 轮 V4 训练与接续 FP32 验收**：
  - 训练目录 `runs/v4-near1024-early-guard-mps-fp32-20261209` 完成全部 `480/480` 优化步（`iter-001/002/003`、`early_stopped=false`、峰值统一内存 `14.459 GB`）；在 `iter-003` 30 粒贪心验证中途（第 1 局完成后）发生 1 次偶发 MPS 推理异常退出（`v3-val-iter3` 未写完）。
  - 保留原训练目录与已保存的 `checkpoints/iter-003` 不动，在独立目录 `runs/v4-near1024-early-guard-eval-fp32-20261209` 完成 `iter-003` 30 粒验证（`5539.20`）、Top-2 `iter-swa` 构造与验证（`5341.73`）以及最终最优 **`iter-003`** 的 150 粒 FP32 盲测（均分 **`5106.27`**、中位 `4526.0`、`256+=133 (88.7%)`、`512+=74 (49.3%)`、`1024+=11 (7.3%)`、`<128=2 (1.33%)`、最低分 `916`、D3 后期严重臭棋率 `9.63%`）。
  - `runs/v4-near1024-early-guard-eval-fp32-20261209/audit.json`：`passed=true`、`final_test_seeds_used=0`、`gameplay_traces_verified=210`；工作台 `/channels`（`watch-training-5c5f8faef62e96b5`）终态 `completed`。
- **实验报告**：已写入 `experiments/v4-near1024-early-guard-mps-fp32-2026-12-09.md`。
