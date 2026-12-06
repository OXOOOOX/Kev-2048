# Apple Silicon (M5 Pro) 精度配对消融实验报告：FP32 vs AMP-BF16（基于 V3_iter-004）

- **实验日期**：2026-12-06
- **代码分支与环境**：`apple-silicon`（基线提交 `4c5225d`），Apple M5 Pro (`--device mps`)，原生 C++ 老师 `.cache/teacher-build-mac/libteacher.dylib`
- **基线隔离声明**：本实验全部训练与统一评测均运行于 Apple Silicon `mps` 后端，与 Windows CUDA FP32 正式基线（`V3_iter-004` 历史存档 150 粒均分 `4821.52`）明确隔离，仅在本机同硬件同精度（FP32）复评对照后再作策略决策。
- **测试集封存状态**：全程 `final_test_seeds_used = 0`，最终 500 测试集零触碰。

---

## 1. 配对设计、检查点哈希与审计结论

### 1.1 受控变量设计

两臂严格固定相同起点、相同未曝光训练种子池与相同超参，**唯一变量为训练阶段是否启用 `--amp-bf16`**：

- **共同起点与 KL 锚点**：`runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004`（`V3_iter-004`）
  - `head.pt` SHA-256：`d0171fb8c4980960a4c1db1112c304525ca8df6397e672d999c39bbc84196d68`
  - `adapter_model.safetensors` SHA-256：`6a75b0c9a47a5db08063e6003323552fd8fc1e2a92aef312efbb924773a8a75a`
- **共同未曝光训练种子**：`--train-seed-offset 2000`（`RL_TRAIN_SEEDS[2000:2032]`，共 2 轮 × 16 seeds/轮，与历史训练/验证/150 盲测及 500 封存测试集零交集）。
- **两臂完全一致超参**：`--device mps --teacher-dir .cache/teacher-build-mac --grad-checkpointing off --iters 2 --seeds-per-iter 16 --group-size 2 --sampling-temp 0.50 --gamma 0.99 --gae-lambda 0.95 --fork-states 128 --fork-rollouts 2 --fork-horizon 32 --fork-temp 0.30 --fork-repeat 8 --fork-loss-weight 1.0 --full-transitions-per-iter 1536 --blunder-cost-threshold 0.30 --guardrail-weight-full 0.80 --guardrail-weight-fork 0.90 --beta-blunder 0.15 --late-depth 4 --batch-size 16 --microbatch 8 --head-lr 2.5e-6 --adapter-lr 7.5e-7 --clip-eps 0.15 --beta-kl 0.05 --beta-ent 0.004 --kl-stop 0.08 --skip-rep150`。
- **对照差异与独立目录**：
  - **Arm A（FP32 对照臂，`V3_PrecAbl_FP32`）**：`runs/v3-precision-ablation-fp32-20261206`（不传 `--amp-bf16`，`dtype=float32`）
  - **Arm B（AMP-BF16 实验臂，`V3_PrecAbl_BF16`）**：`runs/v3-precision-ablation-bf16-20261206`（仅追加 `--amp-bf16`，`dtype=bfloat16_amp`；Adam 主权重、loss 与 KL 计算保持 FP32）
  - **统一官方 FP32 150 粒盲测**：`runs/v3-precision-ablation-eval150-fp32-20261206`（`src/kev2048_release/head_capacity/eval_ablation_150.py`，`amp_bf16=false`，merged FP32，原生 Prompt + `canonBL`，0 搜索，0 Afterstate）。

### 1.2 终点检查点 SHA-256 与审计清单

| 运行 / 检查点 | 目录 | `head.pt` SHA-256 | `adapter_model.safetensors` SHA-256 | `audit.json` | 轨迹校验 | 工作台 `/channels` |
|---|---|---|---|---|---|---|
| `V3_iter-004`（起点） | `runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004` | `d0171fb8c4980960a4c1db1112c304525ca8df6397e672d999c39bbc84196d68` | `6a75b0c9a47a5db08063e6003323552fd8fc1e2a92aef312efbb924773a8a75a` | — | — | — |
| `ArmA_FP32` (`iter-002`) | `runs/v3-precision-ablation-fp32-20261206/checkpoints/iter-002` | `f541244765c6517fbe2b911a6f01fa65333432066ccc1ede4f5d7e8ef306f65b` | `cdf14675444b80424d76313a5837bc0a39d9b236060fcf52947750016a2bf295` | `passed=true`, `final_test_seeds_used=0` | 90/90 通过 | `completed`（320/320 `recorded` 批次） |
| `ArmB_BF16` (`iter-002`) | `runs/v3-precision-ablation-bf16-20261206/checkpoints/iter-002` | `c44d7331ca7ae34051d3b319c681e7d3e5a49e4c88945ebcf2fb3c7d46646c8a` | `462778dc4bf660f3c073882c4901b4ad175ebee0fd7371f81ca8a66469f61ea2` | `passed=true`, `final_test_seeds_used=0` | 90/90 通过 | `completed`（320/320 `recorded` 批次） |
| `Eval150`（统一 FP32） | `runs/v3-precision-ablation-eval150-fp32-20261206` | — | — | `passed=true`, `final_test_seeds_used=0` | 450/450 通过 | `completed` |

> 开跑前预检运行（`runs/v3-prec-preflight-fp32-20261206`、`runs/v3-prec-preflight-eval-20261206` 与 `--simulate-error` 的 `runs/v3-prec-preflight-err-20261206`）均已通过工作台 `--monitor-only --port 8766` 验收并记录于 `experiments/plans/apple-silicon-precision-ablation-2026-12-06.md`。

---

## 2. 训练过程对比（Arm A FP32 vs Arm B AMP-BF16）

### 2.1 耗时与内存开销

| 指标 | Arm A (`FP32`) | Arm B (`AMP-BF16`) | 对比（Arm B vs Arm A） |
|---|---:|---:|---:|
| 总训练耗时 | `8341.03s`（2.32 h） | `5797.87s`（1.61 h） | **1.44x 加速**（节省 `2543.16s` / `42.39 min`） |
| 数据采样与分叉 (`data_collection`) | `4291.1s`（2182.6 + 2108.5） | `2938.6s`（1494.7 + 1443.9） | **1.46x 加速** |
| 优化器更新 (`optimizer`) | `2418.9s`（1195.2 + 1223.7） | `1717.2s`（880.6 + 836.6） | **1.41x 加速** |
| 每步平均耗时 (`iter-1 / iter-2`) | `3.240s / 3.226s` | `2.437s / 2.489s` | **1.31x 单步加速** |
| 吞吐率 (`boards/s`, `iter-1 / iter-2`) | `4.94 / 4.96` | `6.56 / 6.43` | **+31% 吞吐** |
| 过程验证耗时 (`evaluate`, 含 `iter-0`) | `616.7s` | `314.4s` | **1.96x 加速** |
| 峰值统一内存 (`peak_vram_gb`) | `14.466 GB` | `13.628 GB` | **-0.838 GB（-5.79%）** |

### 2.2 逐轮数值稳定性与 PPO 指标

两臂均完整执行全部 `320` 个优化步（160 steps/iter × 2），`early_stopped=false`，`dropout_modules_zero=186`；`step0_check` 与 `reload_parity` 全部通过（两臂全部轮次 `max_logit_diff_vs_in_memory = 0.0`、`argmax_flips = 0`、`max_prob_diff_merged_vs_unmerged <= 4.55e-5`）。

| 臂 | 轮次 | Rollout Mean (Steps) | Critic OOF $R^2$ | Full / Fork Blunder | Mean Loss | BlunderMass | Mean KL / Max KL | Clip Frac | Grad Norm | 过程 `RL_VAL_SEEDS` (30 粒) |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| **Arm A (FP32)** | `iter-000` | — | — | — | — | — | — | — | — | Mean `5589.73` / Med `5594.0` / `<128=1` / `512+=16` / `1024+=2`（FP32） |
| **Arm A (FP32)** | `iter-001` | `3567.38` (`8838`) | `-0.0704` | `12.77% / 39.09%` | `0.02405` | `0.08513` | `0.002812 / 0.006851` | `0.1130` | `10.054` | Mean `4403.73` / Med `3590.0` / `<128=0` / `512+=11` / `1024+=1`（FP32） |
| **Arm A (FP32)** | `iter-002` | `4449.63` (`10692`) | `+0.0910` | `11.21% / 40.09%` | `0.02108` | `0.08870` | `0.004321 / 0.022261` | `0.0539` | `11.037` | Mean `4606.53` / Med `4266.0` / `<128=1` / `512+=13` / `1024+=0`（FP32） |
| **Arm B (BF16)** | `iter-000` | — | — | — | — | — | — | — | — | Mean `4474.00` / Med `3844.0` / `<128=0` / `512+=11` / `1024+=1`（**BF16 推理**） |
| **Arm B (BF16)** | `iter-001` | `4585.50` (`10691`) | `+0.0879` | `12.24% / 38.83%` | `0.02134` | `0.08040` | `0.006471 / 0.013750` | `0.2325` | `9.516` | Mean `5154.67` / Med `4494.0` / `<128=2` / `512+=14` / `1024+=4`（**BF16 推理**） |
| **Arm B (BF16)** | `iter-002` | `4007.13` (`9608`) | `+0.1157` | `12.96% / 36.42%` | `0.02578` | `0.07337` | `0.009082 / 0.017688` | `0.1957` | `10.022` | Mean `4404.40` / Med `3736.0` / `<128=1` / `512+=11` / `1024+=1`（**BF16 推理**） |

**训练过程关键观察**：
1. **未见数值崩塌**：`Arm B` 的梯度范数稳定在 `9.52 ~ 10.02`（甚至略低于 Arm A 的 `10.05 ~ 11.04`），`BlunderMass` 从 `0.0804` 下降到 `0.0734`；不过 `mean_kl`（`0.00647 -> 0.00908`）与 `clip_frac`（`0.2325 / 0.1957`）约为 `Arm A`（KL `0.00281 -> 0.00432`，clip `0.1130 / 0.0539`）的 2~3 倍，尽管仍远低于早停阈值 `kl_stop = 0.08`。
2. **实锤证实 BF16 验证存在显著失真噪声**：`iter-000` 对应完全相同的 `V3_iter-004` 权重，但在 30 粒 `RL_VAL_SEEDS` 上 FP32 验证为 **`5589.73`**，而 BF16 验证仅 **`4474.00`**（相差 **`-1115.73` 分**）；`Arm B` 终轮 `iter-002` 在过程中用 BF16 验证仅 `4404.40`，在统一官方 FP32 150 粒盲测中实际达到 **`4876.96`**。因此**绝不能用 BF16 推理进行过程选模或正式评测**。

---

## 3. 统一官方 FP32 150 粒盲测对照主表

评测目录：`runs/v3-precision-ablation-eval150-fp32-20261206`（总耗时 `10448.79s`，严格关闭 `amp_bf16`，merged FP32，原生 Prompt + `canonBL`，`--device mps`，`FRESH_DEV50_SEEDS + BLIND_DEV50_SEEDS + RL_BLIND_DEV50_SEEDS` 共 150 粒）。

| 检查点 | Mean | Median | Std | `<128` 失败 | `512+` 达成 | `1024+` 达成 | Max Score | Corner (`>=32`) | 终局 Corner | D3 全程均代价 (`>=0.25` 臭棋率) | D3 后期均代价 (`>=0.25` 臭棋率) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V3_iter-004`（本机 MPS FP32 复评）** | **4821.52** | 4348.0 | 2421.78 | 2 (1.33%) | 67 (44.67%) | 6 (4.00%) | 12356 | 95.31% | 90.67% | 0.1075 (12.87%) | 0.0936 (10.60%) |
| `ArmA_FP32`（`iter-002`） | 4244.43 | 3736.0 | 2160.74 | 3 (2.00%) | 58 (38.67%) | 1 (0.67%) | 10776 | **95.96%** | **94.00%** | 0.1157 (13.90%) | 0.1040 (11.47%) |
| **`ArmB_BF16`（`iter-002`）** | **4876.96** | 4102.0 | 2930.01 | 4 (2.67%) | **69 (46.00%)** | **10 (6.67%)** | **15376** | 95.13% | 91.33% | **0.1030 (12.30%)** | **0.0920 (10.41%)** |
| *参考：Windows CUDA FP32 存档（`V3_iter-004`）* | *4821.52* | — | — | — | — | — | — | — | — | — | — |

> 注：Apple M5 Pro 上的 MPS FP32 复评结果与 Windows CUDA FP32 历史存档均分完全一致（均为 **`4821.52`**），验证了本机 FP32 评测链路与官方基线的零数值漂移。

---

## 4. 三组 150 粒配对统计检验与分队列明细

### 4.1 池化 150 粒配对 Bootstrap 检验

| 配对比较 | Mean Diff | Median Diff | 95% Bootstrap CI | 双侧 `p` 值 | 胜 / 负 / 平 |
|---|---:|---:|---|---:|---|
| **`ArmB_BF16` vs `ArmA_FP32`** | **+632.53** | +106.0 | `[+67.01, +1205.33]` | **0.0278** | 75 / 74 / 1 |
| `ArmA_FP32` vs `V3_iter-004` | -577.09 | -706.0 | `[-1082.69, -69.11]` | 0.0260 | 60 / 89 / 1 |
| **`ArmB_BF16` vs `V3_iter-004`** | **+55.44** | +64.0 | `[-523.90, +648.32]` | 0.8384 | 77 / 71 / 2 |

### 4.2 三大独立 50 粒盲测队列拆分

| 队列（各 50 粒） | 臂 | Mean | Median | `<128` | `512+` | `1024+` | D3 后期均代价 (`>=0.25`) | `ArmB vs ArmA` 配对差值 (`95% CI`, `p`, 胜/负/平) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`fresh50`** | `V3_iter-004` | 5203.76 | 4948.0 | 0 | 28 | 1 | 0.0912 (10.31%) | — |
| | `ArmA_FP32` | 4387.68 | 3856.0 | 1 | 19 | 0 | 0.1063 (11.51%) | — |
| | `ArmB_BF16` | **4884.16** | 4068.0 | 2 | 22 | **3** | 0.1022 (11.57%) | **+496.48** (`[-444.28, +1477.36]`, `p=0.3134`, 22/28/0) |
| **`blind50`** | `V3_iter-004` | 4328.56 | 4116.0 | 1 | 17 | 2 | 0.1022 (11.48%) | — |
| | `ArmA_FP32` | 4403.68 | 3792.0 | 2 | 20 | 1 | 0.1021 (11.53%) | — |
| | `ArmB_BF16` | **5368.40** | **4772.0** | 2 | **26** | **5** | **0.0848 (9.60%)** | **+964.72** (`[-59.41, +2033.92]`, `p=0.0672`, 27/23/0) |
| **`rl_blind50`** | `V3_iter-004` | 4932.24 | 4466.0 | 1 | 22 | 3 | 0.0906 (10.32%) | — |
| | `ArmA_FP32` | 3941.92 | 3488.0 | 0 | 19 | 0 | 0.1041 (11.35%) | — |
| | `ArmB_BF16` | **4378.32** | 3706.0 | 0 | 21 | 2 | **0.0899 (10.12%)** | **+436.40** (`[-432.40, +1374.69]`, `p=0.3342`, 26/23/1) |

---

## 5. 客观解读与后续训练策略建议

### 5.1 如何客观解读本次结果

1. **不能简单解读为“BF16 算法本身绝对碾压 FP32 632 分”**：本实验仅做 2 轮在线 PPO/GRPO（每轮 16 seeds），在线采样随机性较高。`Arm A` 在第 1 轮恰逢低分 rollout（`roll_mean = 3567.38`, `critic_oof_r2 = -0.0704`），而 `Arm B` 第 1 轮恰好采样到高分批次（`roll_mean = 4585.50`, `critic_oof_r2 = +0.0879`），单种子路径分化足以解释部分差距。此外，`Arm B` 虽均值（`4876.96`）、`512+`（46.00%）、`1024+`（6.67%）、`D3 late cost`（`0.0920`）优于两方，但中位数（`4102.0` vs 起点 `4348.0`）、`<128` 失败局（`4` 局 vs 起点 `2` 局）和分数标准差（`2930.01`）波动也略高。
2. **核心假设已验证：开启 `--amp-bf16` 训练未发生系统性掉点**：`Arm B` 在三个彼此独立的 50 粒盲测队列（`fresh50`、`blind50`、`rl_blind50`）均分**全部高于 `Arm A`**，150 粒池化相对共同起点 `V3_iter-004` 保持 **`+55.44` 分（`p = 0.8384`，77 胜 71 负 2 平）** 且 D3 全程与后期决策代价均有微降。由于主权重、Adam 状态、loss、KL 与 GAE 均保持 FP32，前向/反传 `autocast(bfloat16)` 并未破坏 `Qwen3.5-0.8B` 策略网络与 4 分类决策头的学习能力。

### 5.2 精度方案决策（方案 1 vs 方案 2——以第 6 节跨平台修正为准）

> **合盘修正提示**：仅凭 Apple M5 Pro 单组 2 轮消融时曾推荐方案 2（`--amp-bf16` 训练 + FP32 评测）；但经第 6 节在 **Windows RTX 3080 Laptop (16 GiB)** 上完成同参数复测对照后，确认 **`--amp-bf16` 的 KL/clip 翻倍与采样波动具有跨平台普遍性**，而关闭梯度检查点（`--grad-checkpointing off`）即可在不损失任何精度的前提下实现无损提速。因此 **第 6.3 节已将双平台最终推荐正式修正为：统一采用纯 FP32 + `--grad-checkpointing off`（`mb=8`）**。

- *原单机初版阶段记录（保留追溯）*：在 Apple Silicon（M5 Pro）单机 2 轮实验中，`--amp-bf16` 带来了 `1.44x` 加速与 `0.84 GB` 内存节省且未掉分（`4876.96`）；然而在 3080 16G 同参对照下 `CUDA_BF16` 出现掉分（`4438.48` vs `4821.52`）与 D3 代价上升，故最终拍板仍回归纯 FP32 正式训练。

**选择理由**：
1. **无显著掉点风险且效率收益明确**：相对纯 FP32，方案 2 提供 **`1.44x` 端到端加速**（2 轮由 `2.32h` 缩短至 `1.61h`）并节省 **`0.84 GB` 统一内存**，单位时间可覆盖更多 RL 采样与分叉迭代。
2. **瓶颈规避**：本次已实测确认 BF16 的风险集中在**推理评测阶段**（同权重 `V3_iter-004` 在 `RL_VAL_SEEDS` 上 BF16 比 FP32 低 `1115.73` 分），而非 FP32 主权重下的 `amp_bf16` 梯度更新阶段。

### 5.3 后续工程与调参落地建议

1. **强制评测 FP32 隔离（高优先级工程修复）**：目前 `rl_v3_fork_guardrail.py` 会将 `amp_bf16` 透传至过程 `RL_VAL_SEEDS` 验证与内置 `_run_v3_rep150`。在修复为“过程验证与 rep150 默认强制 FP32”前，使用 `--amp-bf16` 时**必须持续传入 `--skip-rep150`**，并使用 `kev2048_release.head_capacity.eval_ablation_150`（严格 FP32）做选模和 150 粒盲测。
2. **关注 BF16 下的 KL / Clip 倍增信号**：`Arm B` 的 `mean_kl`（`0.0065 ~ 0.0091`）和 `clip_frac`（`0.20 ~ 0.23`）高于 FP32 约 2 倍。后续运行更长轮次（如 6~10 轮）时，继续保留 `--kl-stop 0.08` 保护；若观察到 `clip_frac` 持续高于 `0.25` 或 KL 逼近 `0.03`，建议将 `--head-lr` 与 `--adapter-lr` 下调约 15%~20%。

---

## 6. 跨平台对照追加：Windows 100W RTX 3080 Laptop (16 GiB) 实测与全路径总评

在基于提交 `d9dc8a8` 同步至 Windows 机器（100W RTX 3080 Laptop GPU, 16 GiB VRAM）后，执行了同口径稳态测速、短试闭环、正式 2 轮 `CUDA AMP-BF16`（`--grad-checkpointing off`, `mb=8`, `--train-seed-offset 2000`, `--skip-rep150`）以及统一官方 **FP32** 150 粒盲测对照（详细单机报告见 `experiments/windows-cuda-bf16-comparison-2026-12-06.md`；相关运行目录：`v3-cuda-cmp-microbench-20261205`、`v3-cuda-bf16-bench-20261206`、`v3-cuda-bf16-short-20261206`、`v3-cuda-prec-bf16-20261206`、`v3-cuda-prec-eval150-fp32-20261206`，均严格满足 `final_test_seeds_used = 0`）。

### 6.1 同口径双设备速度对比总表

| 场景 / 配置 | 100W RTX 3080 Laptop (16G) | Apple M5 Pro (24G) | 对比（3080 vs M5 Pro） |
|---|---:|---:|---|
| **批量推理 · FP32 (`bs=32`)** | **`19.70 boards/s`**（`50.75 ms/盘`，VRAM `4.43 GiB`） | `16.38 boards/s`（`61.07 ms/盘`） | **3080 快 1.20x** |
| **批量推理 · BF16 (`bs=32`)** *(仅测速)* | **`32.26 boards/s`**（`30.99 ms/盘`，VRAM `4.27 GiB`） | `26.40 boards/s`（`37.87 ms/盘`） | **3080 快 1.22x** |
| **训练微基准 · FP32 + `ckpt=on`** | **`3.269 s/步`**（`4.89 b/s`, `mb=8`, `3.58 GiB`） | `3.904 s/步`（`4.10 b/s`, `mb=4`, `4.25 GiB`） | **3080 快 1.19x** |
| **训练微基准 · FP32 + `ckpt=off` (`mb=8`)** | **`2.2726 s/步`**（`7.04 b/s`, `11.74 GiB` alloc / `11.94 GiB` resv） | `2.743 s/步`（`5.83 b/s`, `12.28 GiB`） | **3080 快 1.21x** |
| **训练微基准 · BF16 + `ckpt=on` (`mb=8`)** | **`2.631 s/步`**（`6.08 b/s`, `3.57 GiB`） | `2.835 s/步`（`5.64 b/s`, `4.23 GiB`） | **3080 快 1.08x** |
| **训练微基准 · BF16 + `ckpt=off` (`mb=8`)** | **`1.917 s/步`**（`8.35 b/s`, `10.97 GiB`） | `2.156 s/步`（`7.42 b/s`, `12.67 GiB`） | **3080 快 1.12x** |
| **2 轮长跑训练稳态 · BF16 + `ckpt=off`** | **`~1.98 s/步`**（均值 `8.07` / 中位 `8.14 b/s`） | `2.463 s/步`（`6.50 b/s`） | **3080 快 1.24x** |
| **2 轮端到端总耗时 · BF16 + `ckpt=off`** | **`4829.39 s`（`1.34 h`）** | `5797.87 s`（`1.61 h`） | **3080 快 1.20x**（省 `16.1 min`） |
| **2 轮端到端总耗时 · FP32 + `ckpt=off`** | *同口径 FP32 稳态快于 M5 Pro ~1.2x* | `8341.03 s`（`2.32 h`，稳态 `3.23 s/步`） | **3080 预计快 ~1.2x** |
| **单步实时看棋（工作台交互）** | 批量摊销 `50.75 ms`（未单独测单盘延迟） | FP32 `80.48 ms` / **MLX BF16 `25.11 ms`** | M5 Pro MLX 交互极流畅 |

### 6.2 Windows 3080 `CUDA AMP-BF16` 2 轮训练与统一 FP32 150 粒盲测对照

1. **短试闭环（`runs/v3-cuda-bf16-short-20261206` 与 FP32 `ckpt=on/off` 等价验证）**：`v3-cuda-bf16-short-20261206` 总耗时 `49.49 s`，`audit.json` `passed=true`、`final_test_seeds_used=0`，`step0_check` `ratio_mean=1.0, mean_kl=0.0`，`reload_parity` `max_logit_diff=0.0, max_prob_diff=1.75e-5, argmax_flips=0`，`peak_vram_gb=3.26 GiB`；且 FP32 短试 `ckpt=on`（`runs/v3-cuda-cmp-fp32-ckpt`）与 `ckpt=off`（`runs/v3-cuda-cmp-fp32-nockpt`）产出的 `head.pt` 与 `adapter_model.safetensors` SHA-256 逐字节完全一致。
2. **2 轮正式训练（`runs/v3-cuda-prec-bf16-20261206`）**：
   - 全程稳定维持 `mb=8` 零回退，峰值显存 **`11.09 GiB`**，总耗时 **`4829.39 s`（1.34 h）**。
   - **BF16 `RL_VAL` 掉分跨平台复现**：相同起点 `V3_iter-004` 在 `iter-000` BF16 验证均分降至 **`4097.60`**（相对 FP32 `5589.73` 掉了 **`-1492.13` 分**）；`iter-001` / `iter-002` BF16 验证分别为 `4998.27` / `4724.67`。
   - **KL / Clip 翻倍与稳健一致性**：`step0 ratio=1.000000, kl=0.0`，第 1 / 2 轮 `mean_kl = 0.00583 / 0.00924`（`max_kl = 0.0154 / 0.0193`）、`clip_frac = 0.2147 / 0.2083`，与 M5 Pro `Arm B`（KL `0.00647 / 0.00908`、clip `0.2325 / 0.1957`）几乎完全重合；两轮 `reload_parity` 均为 `0` 翻转（最大概率差 `1.45e-5 / 1.90e-5`）。
3. **统一 FP32 150 粒盲测（`runs/v3-cuda-prec-eval150-fp32-20261206`）**：

| 检查点（均于 CUDA FP32 评测） | Mean | vs `V3_iter-004` 配对差值 (`p` 值, W/L/T) | `512+` | `1024+` | D3 `Cost` (all / late) | D3 `Sev>=0.25` (all / late) | 分池 (`fresh50 / blind50 / rl_blind50`) |
|---|---:|---|---:|---:|---|---|---|
| `V3_iter-004`（基准） | **4821.52** | — | 67 (44.7%) | **6 (4.0%)** | `0.1075 / 0.0936` | `12.87% / 10.60%` | `5203.76 / 4328.56 / 4932.24` |
| `CUDA_BF16` (`iter-002`) | **4438.48** | `-383.04`（`p=0.1354`, `72/77/1`） | 58 (38.7%) | 2 (1.3%) | `0.1127 / 0.1072` | `13.56% / 12.29%` | `4647.52 / 4672.96 / 3994.96` |

- 配对分池显示：`fresh50` `-556.24`（`p=0.173`）、`blind50` `+344.40`（`p=0.450`）、`rl_blind50` **`-937.28`（`p=0.0304`）**。
- **对比 M5 Pro 合盘解读**：M5 Pro 上 `AMP-BF16` 2 轮偶然走高（`4876.96`），而 CUDA 上完全同超参的 `AMP-BF16` 反过来跌至 `4438.48`（且 `1024+` 降至 2 局、后期决策代价恶化）。结合两机实测，开启 `--amp-bf16` 后 `KL` 与 `clip_frac` 在双平台上均精准放大至 FP32 的 2~3 倍，因此**无法证明 `--amp-bf16` 对冲分训练无损**。

### 6.3 跨平台最终策略与已落地工程修复

1. **双平台正式训练与评测最终定案**：
   - **主力 Windows RTX 3080 Laptop (16 GiB)**：采用 **纯 FP32 + `--grad-checkpointing off` (`mb=8`)**——实测 `7.04 boards/s`（`~2.27 s/步`），只比 `AMP-BF16 + ckpt=off`（`8.07–8.35 b/s`）慢约 15%，但彻底零精度损失、零 KL/clip 额外抖动，且速度已反超 M5 Pro 开 BF16。
   - **并行 Apple M5 Pro (24 GiB)**：正式训练与评测同样采用 **纯 FP32 + `--grad-checkpointing off` (`mb=8`)**（`4.95–5.83 b/s`，追平 3080 旧默认配置），双机并行刷不同实验；工作台实时看棋使用 **MLX Metal（`25–45 ms/步`）**。
2. **本轮同步落地的代码护栏**：
   - **16 GiB+ CUDA 自动关闭梯度检查点与安全微批上限**（`src/kev2048_release/device.py`）：`should_use_grad_checkpointing(..., mode="auto", microbatch<=8)` 在显存 `>= 15 GiB` 的 CUDA 显卡上默认关闭激活重算（节省约 30%–40% 单步耗时），同时 `max_safe_microbatch` 对 `< 22 GiB` CUDA 卡在无检查点模式下限为 `mb=8`，防止 `mb=16` OOM。
   - **三大 RL 训练入口强制锁死 FP32 验证与评测**（`rl_v3_fork_guardrail.py`、`rl_grpo_v2.py`、`online_rl_grpo.py`）：即使训练显式传入 `--amp-bf16`，过程贪心验证（`RL_VAL_SEEDS` / SWA）与内置 50/150 粒盲测均强制传入 `amp_bf16=False`，并在 `resolved-config.json` / `environment.json` 记录 `eval_amp_bf16=false, eval_dtype="float32"`，杜绝 BF16 推理掉分污染选模（附带 AST 与显存 mock 单测覆盖）。
