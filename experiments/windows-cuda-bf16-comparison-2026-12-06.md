# Windows CUDA (RTX 3080 Laptop 16 GiB) AMP-BF16 基准测试与 150 粒盲测消融报告

- **实验日期**：2026-12-06
- **代码分支与基线提交**：`apple-silicon`（`HEAD = d9dc8a8`）
- **硬件与环境**：Windows CUDA，`NVIDIA GeForce RTX 3080 Laptop GPU`（100W / 16384 MiB VRAM，Driver `596.47`），`allow_tf32=False`，开启确定性算法（`deterministic algorithms`），原生 C++ 老师 `.dll` 正常。
- **基线隔离与封存声明**：
  - 全程 `final_test_seeds_used = 0`，最终 500 个测试种子零触碰。
  - 所有测速、短试、2 轮 `CUDA AMP-BF16` 训练及统一官方 FP32 150 粒盲测均写入全新独立 `runs/` 目录，未覆盖任何历史运行记录，未修改默认权重或发布状态；BF16 与实验性测速结果与正式 CUDA FP32 基线严格隔离。
  - 共同起点检查点：`runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004`（`V3_iter-004`）
    - `head.pt` SHA-256：`d0171fb8c4980960a4c1db1112c304525ca8df6397e672d999c39bbc84196d68`
    - `adapter_model.safetensors` SHA-256：`6a75b0c9a47a5db08063e6003323552fd8fc1e2a92aef312efbb924773a8a75a`

---

## 1. 推理与 Full-24 LoRA 训练微基准（RTX 3080 Laptop 100W / 16 GiB）

### 1.1 第一轮全量 Sweep（`runs/v3-cuda-cmp-microbench-20261205/results.json`）

**推理稳态微基准（32 个 canonicalized dev 盘面，merged `V3_iter-004`）**：

| 精度模式 | Batch | 耗时 (`s/batch`) | 吞吐 (`boards/s`) | 单盘摊销 (`ms/board`) | Peak Allocated (`GiB`) | Peak Reserved (`GiB`) | `max_prob_diff` vs FP32 | `argmax` 翻转 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 1 | `2.8490` | `11.23` | `89.03` | `2.89` | `2.96` | `0.0` | `0` |
| `fp32` | 32 | `1.5495` | `20.65` | `48.42` | `4.43` | `4.62` | `0.0` | `0` |
| `autocast-bf16` | 1 | `3.2472` | `9.85` | `101.47` | `2.88` | `2.96` | `0.0779445` | `0` |
| `autocast-bf16` | 32 | `0.9539` | `33.55` | `29.81` | `4.27` | `4.40` | `0.0697379` | `0` |
| `bf16-weights` | 1 | `2.8686` | `11.16` | `89.64` | `1.48` | `1.54` | `0.0669440` | `0` |
| `bf16-weights` | 32 | `0.8929` | `35.84` | `27.90` | `2.80` | `2.97` | `0.0729238` | `0` |

**Full-24 LoRA 训练微基准（`batch=16`，预热 1 步测 2 步均值，0 OOM）**：

| 配置 | `s/step` | 吞吐 (`boards/s`) | Peak Allocated (`GiB`) | Peak Reserved (`GiB`) |
|---|---:|---:|---:|---:|
| `fp32, mb=4, ckpt=True` | `3.3149` | `4.83` | `3.29` | `3.36` |
| `fp32, mb=8, ckpt=True` | `3.1821` | `5.03` | `3.58` | `3.65` |
| `fp32, mb=4, ckpt=False` | `2.4381` | `6.56` | `7.37` | `7.50` |
| `fp32, mb=8, ckpt=False` | `2.2726` | `7.04` | `11.74` | `11.94` |
| `autocast-bf16, mb=8, ckpt=True` | `2.3084` | `6.93` | `3.57` | `3.63` |
| `autocast-bf16, mb=4, ckpt=False` | `1.8459` | `8.67` | `7.45` | `7.58` |
| `autocast-bf16, mb=8, ckpt=False` | `1.7100` | `9.36` | `10.97` | `11.12` |

### 1.2 长预热稳态与功耗对照（`runs/v3-cuda-bf16-bench-20261206/results.json`）

**批量推理（`batch=32`，2 步预热 + 5 步计时）**：

| 配置 | `s/batch` | `boards/s` | `ms/board` | Peak VRAM (`GiB`) | 功耗 / 温度 / SM 时钟 | `max_prob_diff` | `argmax` 翻转 |
|---|---:|---:|---:|---:|---|---:|---:|
| `fp32` (`bs=32`) | `1.6241` | `19.70` | `50.75` | `4.43` | `75.8 W / 69.0 °C / 1095 MHz` | `0.0` | `0` |
| `autocast-bf16` (`bs=32`) | `0.9918` | `32.26` | `30.99` | `4.27` | `97.2 W / 68.0 °C / 1485 MHz` | `0.0697379` | `0` |

**Full-24 LoRA 训练更新稳态（`batch=16, mb=8`，20 步预热 + 10 步均值）**：

| 配置 | `s/step`（`min`–`max`） | `boards/s` | Peak VRAM (`GiB`) | Peak Reserved (`GiB`) | 相对 `FP32 + ckpt=on` | 功耗 / 温度 / SM 时钟 |
|---|---|---:|---:|---:|---:|---|
| `fp32, mb=8, ckpt=True` | `3.2688` (`3.1333`–`3.4025`) | `4.89` | `3.58` | `3.65` | `1.00x` | `97.5 W / 77.0 °C / 1245 MHz` |
| `autocast-bf16, mb=8, ckpt=True` | `2.6312` (`2.6006`–`2.7523`) | `6.08` | `3.57` | `3.63` | `1.24x` | `89.5 W / 75.0 °C / 1410 MHz` |
| `autocast-bf16, mb=8, ckpt=False` | `1.9171` (`1.8918`–`1.9442`) | `8.35` | `10.97` | `11.12` | `1.71x` | `92.3 W / 75.0 °C / 1470 MHz` |

---

## 2. V3 端到端短试闭环验证（`--short-trial --iters 1 --device cuda`）

四次独立短试均正常退出，`audit.json` 均为 `passed=true`、`final_test_seeds_used=0`、`gameplay_traces_verified=4`：

| 运行目录 | 精度 / `--grad-checkpointing` | `step0_check` (`ratio_mean / mean_kl / dropout=0`) | `reload_parity` (`max_logit_diff / max_prob_diff / flips`) | `peak_vram_gb` | `opt_bps` | `total_elapsed_s` |
|---|---|---|---|---:|---|---:|
| `runs/v3-cuda-cmp-fp32-ckpt` | `FP32` / `on` | `0.99998803 / -1.63e-08 / 186` | `0.0 / 1.767e-05 / 0` (`passed=true`) | `3.24` | `[4.71, 4.80, 4.77]` | `50.94` |
| `runs/v3-cuda-cmp-fp32-nockpt` | `FP32` / `off` | `0.99998803 / -1.63e-08 / 186` | `0.0 / 1.767e-05 / 0` (`passed=true`) | `7.20` | `[6.49, 6.93, 6.80]` | `48.86` |
| `runs/v3-cuda-cmp-bf16-nockpt` | `AMP-BF16` / `off` | `1.00000000 / 0.0 / 186` | `0.0 / 1.752e-05 / 0` (`passed=true`) | `7.33` | `[7.62, 7.45, 7.23]` | `47.00` |
| `runs/v3-cuda-bf16-short-20261206` | `AMP-BF16` / `on` | `1.00000000 / 0.0 / 186` | `0.0 / 1.752e-05 / 0` (`passed=true`) | `3.26` | `[4.83, 4.70, 4.55]` | `49.49` |

> 注：`v3-cuda-cmp-fp32-ckpt` 与 `v3-cuda-cmp-fp32-nockpt` 产出的 `head.pt`（`88e729d3ec4893b5c5dffc6316d8f677e048353a9267b652db7fda8adbdfb610`）与 `adapter_model.safetensors`（`370dc6642441738c7b086ae0114ba357749b5a3da5f469b21e8283291562897a`）哈希逐字节一致。

---

## 3. 2 轮同参 `CUDA AMP-BF16` 训练与统一 FP32 150 粒盲测

### 3.1 训练配置与检查点审计

- **训练运行目录**：`runs/v3-cuda-prec-bf16-20261206`（`--device cuda --amp-bf16 --grad-checkpointing off --train-seed-offset 2000 --iters 2 --batch-size 16 --microbatch 8 --skip-rep150` 等其余超参与 M5 Pro 精度消融臂严格一致）
- **统一 FP32 150 粒盲测目录**：`runs/v3-cuda-prec-eval150-fp32-20261206`（`eval_ablation_150`，严格 `float32`，`amp_bf16=false`，`temperature=1.0`，0 搜索，0 Afterstate）

| 产物 / 运行 | 目录 | `head.pt` SHA-256 | `adapter_model.safetensors` SHA-256 | 审计结果 |
|---|---|---|---|---|
| `CUDA_BF16` (`iter-001`) | `runs/v3-cuda-prec-bf16-20261206/checkpoints/iter-001` | `1cff0f19581a2da9b3a04f22c240bfcec659f4dc3066048ab07efeb90d15a4c1` | `0e47d3df0633287b955ef3944d81077efac233ced9de3cb56f9046174fb957a3` | `reload_parity`: `0.0 / 1.454e-05 / 0 flips`, `passed=true` |
| `CUDA_BF16` (`iter-002`) | `runs/v3-cuda-prec-bf16-20261206/checkpoints/iter-002` | `9537cb2e578e3e78306b8c251cca9ea37363f69f3ff64d998e2c7370d91896ca` | `9f307d20c11f8f48527affc58d4d005de7e38873a0d1d41d8668baef5487452d` | `reload_parity`: `0.0 / 1.895e-05 / 0 flips`, `passed=true` |
| 训练审计（整跑） | `runs/v3-cuda-prec-bf16-20261206/audit.json` | — | — | `passed=true`, `final_test_seeds_used=0`, `gameplay_traces_verified=90` |
| 150 粒盲测审计 | `runs/v3-cuda-prec-eval150-fp32-20261206/audit.json` | — | — | `passed=true`, `final_test_seeds_used=0`, `gameplay_traces_verified=300` |

### 3.2 训练指标与 `RL_VAL` BF16 精度漂移复现

- **总耗时与显存**：`4829.391s`（`1.34 h`），`peak_vram_gb = 11.094 GiB`（`microbatches=[8]`），训练优化步 `opt_bps` 均值 `8.0650 boards/s`、中位数 `8.1370 boards/s`（范围 `6.2321`–`8.4065`）。
- **`RL_VAL` BF16 掉分现象**：起点 `V3_iter-004`（`iter=0`）在训练侧 `RL_VAL`（`AMP-BF16`）下均分仅 `4097.6`（中位数 `3888.0`，`1024+ = 1`），与 M5 Pro `RL_VAL`（FP32 `5589.73` vs BF16 `4474.00`）呈现同类下降，但幅度更剧烈。
- **PPO 逐轮统计**：
  - `iter=1`：`roll_mean=4398.5`, `val_mean=4998.27` (`val_med=5448.0`, `1024+=0`), `steps=160` (`early_stopped=false`), `step0_check`: `ratio_mean=1.0, mean_kl=0.0, dropout=186`, `mean_kl=0.005835`, `max_kl=0.015369`, `clip_frac=0.214716`, `mean_blunder_mass=0.079188`, `mean_grad_norm=10.4417`。
  - `iter=2`：`roll_mean=4416.5`, `val_mean=4724.67` (`val_med=4804.0`, `1024+=2`), `steps=160` (`early_stopped=false`), `mean_kl=0.009238`, `max_kl=0.019329`, `clip_frac=0.208294`, `mean_blunder_mass=0.078020`, `mean_grad_norm=10.1728`。

### 3.3 统一官方 FP32 150 粒盲测结果（`eval_ablation_150`）

**Pooled 150 粒主表**：

| Arm | Mean | Median | Std | <128 | 256+ | 512+ | 1024+ | 2048+ | Corner% | D3 Cost (all / late) | D3 Sev>=0.25 (all / late) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V3_iter-004` | `4821.52` | `4348.0` | `2421.78` | `2/150 (1.3%)` | `131/150 (87.3%)` | `67/150 (44.7%)` | `6/150` | `0/150` | `95.31%` | `0.1075 / 0.0936` | `12.87% / 10.60%` |
| `CUDA_BF16` (`iter-002`) | `4438.48` | `3998.0` | `2040.59` | `1/150 (0.7%)` | `132/150 (88.0%)` | `58/150 (38.7%)` | `2/150` | `0/150` | `96.62%` | `0.1127 / 0.1072` | `13.56% / 12.29%` |

- **同种子配对检验（`CUDA_BF16 vs V3_iter-004`）**：`72W-77L-1T`，均值差 `-383.04`，95% Bootstrap CI `[-895.64, +116.80]`，`p = 0.1354`。
- **三池明细（各 `n=50`）**：
  - `fresh50`：`V3_iter-004` `5203.76`（Med `4948.0`, `512+ 28/50`, `1024+ 1/50`, `D3 late 0.0912`）vs `CUDA_BF16` `4647.52`（Med `4362.0`, `512+ 23/50`, `1024+ 1/50`, `D3 late 0.1189`）；diff `-556.24`，CI `[-1389.68, +241.62]`，`p=0.173`。
  - `blind50`：`V3_iter-004` `4328.56`（Med `4116.0`, `512+ 17/50`, `1024+ 2/50`, `D3 late 0.1022`）vs `CUDA_BF16` `4672.96`（Med `4376.0`, `512+ 23/50`, `1024+ 0/50`, `D3 late 0.1049`）；diff `+344.40`，CI `[-574.24, +1246.36]`，`p=0.4496`。
  - `rl_blind50`：`V3_iter-004` `4932.24`（Med `4466.0`, `512+ 22/50`, `1024+ 3/50`, `D3 late 0.0906`）vs `CUDA_BF16` `3994.96`（Med `3472.0`, `512+ 12/50`, `1024+ 1/50`, `D3 late 0.0932`）；diff `-937.28`，CI `[-1831.45, -81.67]`，`p=0.0304`。

---

## 4. RTX 3080 Laptop (100W / 16 GiB) vs Apple M5 Pro 同口径横向对比

> Apple M5 Pro 数据直接引用自 `experiments/apple-silicon-optimization-2026-12-05.md` 与 `experiments/apple-silicon-precision-ablation-2026-12-06.md`。

| 平台与配置 | 批量推理 `bs=32` | 训练单步 `s/step` / `boards/s` | 2 轮总耗时 | 峰值显存/内存 | `KL` (`iter 1 / 2`) | `clip_frac` (`iter 1 / 2`) | 统一 FP32 150 粒 (`Mean / 1024+ / D3 late`) |
|---|---|---|---|---|---|---|---|
| **3080 FP32 (`ckpt=on`, 历史参考)** | `19.70`–`20.65 b/s` | `3.18`–`3.27s` (`4.89`–`5.03 b/s`) | — | `3.58 GiB` | — | — | `V3_iter-004`: `4821.52 / 6 / 0.0936` |
| **3080 FP32 (`ckpt=off, mb=8`, 微基准)** | `19.70`–`20.65 b/s` | `2.27s` (`7.04 b/s`) | — | `11.74 GiB` | — | — | （无损 `FP32` 数值等价） |
| **3080 AMP-BF16 (`ckpt=on, mb=8`)** | `32.26`–`33.55 b/s` | `2.31`–`2.63s` (`6.08`–`6.93 b/s`) | — | `3.57 GiB` | — | — | — |
| **3080 AMP-BF16 (`ckpt=off, mb=8`, 本次全跑)** | `32.26`–`33.55 b/s` | `1.71`–`1.92s` (`8.07`–`8.35 b/s`) | `4829s` (`1.34 h`) | `11.09 GiB` | `0.00583 / 0.00924` | `0.2147 / 0.2083` | `4438.48 / 2 / 0.1072` (`p=0.1354` vs V3) |
| **M5 Pro FP32 (`ckpt=off, mb=8`)** | `16.38 b/s` | `3.23s` (`4.95 b/s`) | `8341s` (`2.32 h`) | `14.47 GB` | `0.00281 / 0.00432` | `0.1130 / 0.0539` | `4244.43 / 1 / 0.1040` |
| **M5 Pro AMP-BF16 (`ckpt=off, mb=8`)** | `26.40 b/s` | `2.46s` (`6.50 b/s`) | `5798s` (`1.61 h`) | `13.63 GB` | `0.00647 / 0.00908` | `0.2325 / 0.1957` | `4876.96 / 10 / 0.0920` (`p=0.8384` vs V3) |

---

## 5. 结论

1. **Windows 16 GiB 3080 首选加速路径为 `FP32 + --grad-checkpointing off`**：实测 `fp32, mb=8, ckpt=False` 仅占用 `11.74 GiB`（`reserved 11.94 GiB`），在 16 GiB 显存下零 OOM，单步耗时由 `3.18–3.27s` 降至 `2.27s`（`7.04 boards/s`），在**严格保持 FP32 无损数值精度**的前提下获得约 **1.40x–1.44x** 训练加速。
2. **`CUDA AMP-BF16` 行为与 MPS 完全同源，当前版本不宜替换正式 FP32 训练默认设置**：
   - `CUDA AMP-BF16` 在 PPO 更新中同样表现出约 2–3 倍升高的 `mean_kl`（`0.00583 / 0.00924`）与 `clip_frac`（`0.2147 / 0.2083`），并在训练侧 `RL_VAL` 评测时因 BF16 logit 量化产生严重估值下移（起点 `4097.6` vs 官方 FP32 `4821.52`）。
   - 在统一官方 FP32 150 粒盲测上，`CUDA_BF16` 均分 `4438.48` 较起点 `V3_iter-004`（`4821.52`）低 `-383.04`（`p=0.1354`，其中 `rl_blind50` 子集 `-937.28`, `p=0.0304`），且在未启用 BF16-safe guardrail / FP32-eval 解耦前未能稳定超越起点。
3. **跨平台绝对性能**：在同精度同配置（`AMP-BF16, ckpt=off, mb=8`）下，100W RTX 3080 Laptop 的 2 轮总耗时为 `4829s`（`1.34 h`），较 Apple M5 Pro（`5798s` / `1.61 h`）快约 **1.20x**；推理端 `bs=32` (`32.3–33.5 b/s`) 较 M5 Pro (`26.40 b/s`) 快约 **1.25x**。
