# Apple M5 Pro V3 训练精度配对消融实验计划与日志（FP32 vs `--amp-bf16`）

依据仓库 [training-logging.template.md](training-logging.template.md) 与 [AGENTS.md](../../AGENTS.md) 建立本实验计划与验收记录。

- **分支与基线提交**：`apple-silicon`（基于 `4c5225d`）
- **设备与老师目录**：`--device mps`（Apple M5 Pro，16 核 GPU，24 GiB 统一内存），`--teacher-dir .cache/teacher-build-mac`（`libteacher.dylib`）
- **共同起点与 KL 锚点**：`runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004`（`V3_iter-004`）
  - `head.pt` SHA-256: `d0171fb8c4980960a4c1db1112c304525ca8df6397e672d999c39bbc84196d68`
  - `adapter_model.safetensors` SHA-256: `6a75b0c9a47a5db08063e6003323552fd8fc1e2a92aef312efbb924773a8a75a`
- **种子隔离**：
  - 训练种子：`RL_TRAIN_SEEDS[2000:2032]`（`--train-seed-offset 2000 --iters 2 --seeds-per-iter 16 --group-size 2`）
  - 开发验证种子：`RL_VAL_SEEDS`（30 粒）
  - 统一复核盲测种子：`FRESH_DEV50_SEEDS + BLIND_DEV50_SEEDS + RL_BLIND_DEV50_SEEDS`（150 粒）
  - **最终 500 测试种子用量**：`final_test_seeds_used = 0`（严格封存）

## 运行目录设计

```text
runs/v3-prec-preflight-fp32-20261206/          # 正式前训练入口短试
runs/v3-prec-preflight-eval-20261206/          # 正式前统一 FP32 评测入口短试
runs/v3-prec-preflight-err-20261206/           # 错误状态（failed）控制台呈现验证
runs/v3-precision-ablation-fp32-20261206/      # Arm A：严格 FP32 + grad_ckpt=off + skip_rep150
runs/v3-precision-ablation-bf16-20261206/      # Arm B：仅新增 --amp-bf16 + grad_ckpt=off + skip_rep150
runs/v3-precision-ablation-eval150-fp32-20261206/  # 统一官方 FP32（amp_bf16=False）150 粒三臂配对盲测
```

每个运行目录均严格落盘：

```text
runs/<run>/
  progress.jsonl          # 控制台实时发现、阶段状态、训练批次盘面与候选概率
  resolved-config.json    # 实际生效配置、设备、精度与种子隔离声明
  environment.json        # 代码版本、硬件环境、数值设定和依赖版本
  data/manifest.json      # 种子划分、隔离检查与 final_test_seeds_used = 0
  train.jsonl             # 更新步数、样本曝光、损失、速度和统一内存峰值（训练目录）
  epochs.jsonl            # 逐轮评估、Step-0 检查与 FP32 重载一致性
  checkpoints/manifest.json
  decisions.jsonl         # KL 早停、选模及错误记录
  audit.json              # 严格文件与 trace SHA-256 审计结果
```

## 正式运行前验收清单

- [x] 启动实时工作台（`--monitor-only --port 8766`），确认不抢占 GPU 显存且自动监控全部新运行目录。
- [x] 用本次正式入口执行短试（`runs/v3-prec-preflight-fp32-20261206` 与 `runs/v3-prec-preflight-eval-20261206`），核对 `audit.json` 通过且 `final_test_seeds_used = 0`。
- [x] 查询实际 `/channels` 确认上述短试出现、阶段变化与终态 `completed` 呈现，并在训练短试目录通过 `/training/batches` 与 `/training/batch` 核对真实批次盘面、老师动作与更新前候选概率。
- [x] 使用 `--simulate-error` 运行 `runs/v3-prec-preflight-err-20261206`，核对 `/channels` 展示 `status="error"` 错误状态呈现。
- [x] 锁定配置、种子隔离及起点 SHA-256，串行启动 Arm A 与 Arm B，并在统一官方 FP32 条件下完成 150 粒盲测与配对统计。

## 执行与验收记录

- **工作台与短试预检**（`--monitor-only --port 8766`）：
  - `runs/v3-prec-preflight-fp32-20261206`：`audit.json` `passed=true`，`final_test_seeds_used=0`，`/channels` 终态 `completed`，`/training/batches` 与 `/training/batch` 核对到真实批次盘面、老师动作与更新前候选概率。
  - `runs/v3-prec-preflight-eval-20261206`：`audit.json` `passed=true`，`final_test_seeds_used=0`，12 条轨迹校验通过，`/channels` 终态 `completed`。
  - `runs/v3-prec-preflight-err-20261206`（`--simulate-error`）：`/channels` 正常呈现 `status="error"`、`phase="error"`。
- **正式双臂串行训练与统一 FP32 150 粒盲测**：
  - Arm A（FP32 对照）：`runs/v3-precision-ablation-fp32-20261206`（`audit.json` `passed=true`，`final_test_seeds_used=0`，90 条轨迹，`/channels` `status="completed"`，320/320 `recorded` 批次）。
  - Arm B（AMP-BF16 实验）：`runs/v3-precision-ablation-bf16-20261206`（`audit.json` `passed=true`，`final_test_seeds_used=0`，90 条轨迹，`/channels` `status="completed"`，320/320 `recorded` 批次）。
  - 统一官方 FP32 150 粒盲测：`runs/v3-precision-ablation-eval150-fp32-20261206`（`audit.json` `passed=true`，`final_test_seeds_used=0`，450 条轨迹，`/channels` `status="completed"`）。
- **实验结论报告**：已写入 `experiments/apple-silicon-precision-ablation-2026-12-06.md`。
- **跨平台对照追加与工程护栏落地（Windows 100W RTX 3080 Laptop 16 GiB）**：
  - 同参复核运行：`runs/v3-cuda-bf16-bench-20261206`、`runs/v3-cuda-bf16-short-20261206`（`audit.json` 通过）、`runs/v3-cuda-prec-bf16-20261206`（2 轮 `4829.39s`、`11.09 GiB`）与统一 FP32 150 粒盲测 `runs/v3-cuda-prec-eval150-fp32-20261206`（`4438.48` vs `V3_iter-004` `4821.52`，均 `final_test_seeds_used=0`）。
  - 代码修复：`device.py` 为 15 GiB+ CUDA（`mb<=8`）自动关闭梯度检查点并约束 `<22 GiB` CUDA 无检查点上限为 `mb=8`；`rl_v3_fork_guardrail.py`、`rl_grpo_v2.py`、`online_rl_grpo.py` 强制贪心验证与内置盲测走 FP32（`amp_bf16=False`），已补齐单测并追加汇总至实验报告第 6 节。
