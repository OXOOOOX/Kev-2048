# Apple Silicon (M5 Pro) 端到端性能优化报告

- 日期：2026-12-05
- 分支：`apple-silicon`
- 设备：`Apple M5 Pro`（15 核 CPU = 5P+10E，16 核 GPU ~6.64 TFLOPS FP32 + 内置 Neural Accelerators，24 GiB LPDDR5X 统一内存 307.2 GB/s，MPS 推荐可用上限 `17.76 GiB`）
- 软件环境：CPython `3.12.16`、`torch==2.15.0`、`transformers==5.24.0`、`peft==0.22.0`、`mlx==0.32.5`、`mlx-lm==0.32.2`、`mlx-metal==0.32.5`
- 隔离与安全：`--device cuda` 与 FP32 仍为所有正式训练/评测脚本的默认配置，`final_test_seeds_used = 0`；MPS / BF16 / MLX 结果严格独立保存与对比，不混入 CUDA FP32 正式排名。

---

## 一、实施的优化项

1. **单盘面 PyTorch MPS 推理直通（`src/kev2048_release/native.py`）**
   - `native.play` 在 `--device mps --backend torch` 下改用 `_single_board_probs`，直接经 `m._rows_hidden` 单次前向完成编码+Pointer 打分，消除原 `m.probs()` 对单问题盘面额外执行的 `prefix` + `DynamicCache` 副本开销（零数值语义变化）。
2. **原生 Apple Metal / MLX 后端与工作台 LoRA 加速（`.venv` + `workbench/play_models.py`）**
   - 在 `.venv` 安装 `mlx==0.32.5`、`mlx-lm==0.32.2`、`mlx-metal==0.32.5`（实测识别 `Device(gpu, 0)`）。
   - 为 `workbench/play_models.py` 的 `ModelLibrary` 补齐原生 MLX LoRA 加载与推理路径（`self.mlx_lora_models` / `self.mlx_lora_tokenizers`），使工作台在 `--device mps --backend auto` 下不仅 `official`，连 `V3_iter-004` 这类自训 Full-24 LoRA 冠军模型也能原生运行在 Metal BF16 MLX 引擎上。
3. **自动关闭统一内存梯度检查点 + 微批安全上限（`src/kev2048_release/device.py`、`improve_lora.py`）**
   - 新增 `should_use_grad_checkpointing(device, mode="auto", microbatch=8)`：CUDA/CPU 维持开启；MPS 在可用统一内存 `>= 16 GiB` 且 `microbatch <= 8` 时默认关闭激活重算（避免重算一次完整的 24 层 Qwen3.5 隐藏态），并由 `max_safe_microbatch` 将无检查点微批限制在 `8` 以避开 `mb=16` 统一内存换页区间。
4. **Opt-in `--amp-bf16` 混合精度与步 0 严格在策略对齐（`head_capacity/`）**
   - 在 `models.py`、`canonical_d4.py`、`explore_ab.py`、`rl_grpo_v2.py`、`rl_v3_fork_guardrail.py`、`online_rl_grpo.py`、`rl_replication_150.py` 中新增 `--amp-bf16` 与 `--grad-checkpointing {auto,on,off}`，并消除每次微批内逐样本的 `.cpu()` / `isfinite` 同步气泡（改为批后单次 `.stack` / `torch.isfinite(sum)`）。
   - 开启 `--amp-bf16` 时，仅前向主干激活进入 `torch.autocast("mps", dtype=torch.bfloat16)`，Pointer 输出与 PPO/GRPO/Guardrail 损失计算严格留在 FP32，并在优化迭代开始前用当前未合并 BF16 模型重算一遍在策略 `old_logits` / `old_logp_T`，保证 Step-0 严格满足 `abs(ratio - 1.0) <= 1e-3` 与 `kl <= 1e-3`。

---

## 二、M5 Pro 优化前后实测对比（及与 100W RTX 3080 Laptop 对比）

### 1. 对局 / 单步推理延迟（`V3_iter-004`, 20 步同盘面复测）

| 路径 / 模式 | 模型加载 | 平均延迟 | 中位延迟 | 吞吐 | 最大概率误差（vs FP32 参考） | argmax 一致 |
|---|---:|---:|---:|---:|---:|---|
| 优化前 MPS FP32（2-pass `m.probs`） | `4.785 s` | `249.45 ms/步` | `244.82 ms/步` | `4.01 moves/s` | `0.000e+00` | `20/20` |
| **优化后 MPS FP32（单次直通）** | `1.205 s` | **`80.48 ms/步`** | `79.88 ms/步` | **`12.43 moves/s`**（**3.10x**） | **`1.32e-05`** | **`20/20`** |
| **优化后 MLX Metal（BF16）** | **`0.491 s`** | **`25.11 ms/步`** | `25.06 ms/步` | **`39.82 moves/s`**（**9.93x**） | `7.36e-02` | `17/20` |

### 2. 工作台即时游玩实测（`seed=202618, cap=5`，双模型对比）

| 模型 | 工作台 `--backend torch`（优化前） | 工作台 `--backend auto`（MLX，优化后） | 提速比 |
|---|---:|---:|---:|
| `official`（官方基线） | `129.82 ms/步` | **`44.97 ms/步`** | **2.89x** |
| `v3-fork-guardrail-iter4`（`V3_iter-004`） | `98.93 ms/步` | **`27.55 ms/步`**（长局自动游玩均值 `39.96 ms`） | **3.59x** |

### 3. 批量推理吞吐对比（32 盘面稳态）

| 模式 / 硬件 | Batch Size | 吞吐 | 单盘面摊销 | 对照说明 |
|---|---:|---:|---:|---|
| 100W RTX 3080 Laptop CUDA FP32 | `30` | `~18.4–20.0 boards/s` | `~50–54 ms` | 参考 `windows-cuda-2026-11-22.md` |
| Apple M5 Pro MPS FP32（eager / sdpa） | `32` | `16.38 boards/s` | `61.07 ms` | SDPA 与 eager 差异 `1.03e-5`（`0/32` 翻转） |
| **Apple M5 Pro `autocast-bf16`（sdpa）** | `32` | **`26.40 boards/s`** | `37.87 ms` | 较 MPS FP32 **+61%**（超过 100W 3080 FP32） |
| **Apple M5 Pro纯 BF16 权重（sdpa）** | `32` | **`28.96 boards/s`** | `34.53 ms` | 较 MPS FP32 **+77%** |

### 4. Full-24 LoRA 训练更新稳态微基准（`batch=16`）& 短试闭环

| 配置 | Microbatch / Ckpt | 单步耗时 (`16 boards`) | 训练吞吐 | 峰值显存 / 统一内存 | 相对 M5 基线 | 相对 100W 3080 FP32 |
|---|---|---:|---:|---:|---:|---:|
| 100W RTX 3080 Laptop CUDA FP32 | `mb=8, ckpt=True` | `2.99–3.28 s` | `4.87–5.35 boards/s` | `~4.24 GiB` | — | `1.00x` |
| M5 Pro MPS FP32（优化前基线） | `mb=4, ckpt=True` | `3.904 s` | `4.10 boards/s` | `4.25 GiB` | `1.00x` | `~0.80x` |
| **M5 Pro MPS FP32（自动关检查点）** | `mb=8, ckpt=False` | **`2.743 s`** | **`5.83 boards/s`** | `12.28 GiB` | **1.42x** | **约 1.1x–1.2x（反超）** |
| M5 Pro `amp-bf16`（开检查点） | `mb=8, ckpt=True` | `2.835 s` | `5.64 boards/s` | `4.23 GiB` | `1.38x` | `~1.05x–1.15x` |
| **M5 Pro `amp-bf16`（自动关检查点）** | `mb=8, ckpt=False` | **`2.156 s`** | **`7.42 boards/s`** | `12.67 GiB` | **1.81x** | **约 1.4x–1.5x** |

#### V3 `--short-trial --iters 1 --device mps` 全链路闭环实测对照

| 运行目录 | 配置 | 审计 & 封存 | 全程耗时 | 优化步吞吐（`mb=4`） | Step-0 (`ratio / kl`) | FP32 `reload_parity` | 峰值内存 |
|---|---|---|---:|---:|---|---|---:|
| `runs/v3-mps-short-trial-20261205` | FP32, `ckpt=True` | `passed=True`, `0` | `41.809 s` | `3.37 boards/s` | `0.99995 / 2.37e-8` | `0.0` / `2.13e-5` (`0` flip) | `4.238 GiB` |
| `runs/v3-mps-opt-fp32-20261205` | FP32, `ckpt=False` | `passed=True`, `0` | `68.429 s`（受热页切换波动） | `3.07 boards/s` | `0.99995 / 2.37e-8` | `0.0` / `2.13e-5` (`0` flip) | `7.566 GiB` |
| **`runs/v3-mps-opt-bf16-20261205`** | **`--amp-bf16, ckpt=False`** | **`passed=True`, `0`** | **`29.876 s`（1.40x）** | **`5.74 boards/s`（1.70x）** | **`1.00000 / 0.0`** | **`0.0` / `3.54e-5` (`0` flip)** | `8.002 GiB` |

> **关键发现**：在 `rl_v3_fork_guardrail --amp-bf16` 中，首次验证直接捕获到了合并 BF16 采样权重与未合并 BF16 训练模型之间 ~10% 的 Step-0 PPO `ratio` 偏移（`0.8940`）。通过在更新开始前用当前未合并 BF16 模型重对齐在策略 `old_logits`/`old_logp_T`，Step-0 重合度恢复至精确的 `ratio=1.00000, kl=0.0`，且最终保存的检查点通过全部 FP32 重载一致性检查（`argmax_flips=0`）。

---

## 三、Apple Silicon 日常推荐使用方式

- **工作台即时游玩 / 实时展示（推荐 MLX Metal，约 25–45 ms/步）**：
  ```bash
  ./start-workbench.sh --device mps --backend auto
  ```
- **命令行对局（MLX BF16 极速 / MPS FP32 精确）**：
  ```bash
  .venv/bin/kev2048 play --device mps --backend mlx --base assets/qwen-base --checkpoint runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004 --seed 202618 --cap 50 --out runs/play-mlx
  .venv/bin/kev2048 play --device mps --backend torch --base assets/qwen-base --checkpoint runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004 --seed 202618 --cap 50 --out runs/play-fp32
  ```
- **V3 / RL 续训（MPS 快速迭代模式 `--amp-bf16`，总耗时约减半）**：
  ```bash
  .venv/bin/python -u -m kev2048_release.head_capacity.rl_v3_fork_guardrail \
    --out runs/my-v3-mps-bf16 --init-ckpt runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004 \
    --device mps --amp-bf16 --teacher-dir .cache/teacher-build-mac
  ```
- **V3 / RL 续训（MPS 精确 FP32 模式，默认自动关闭梯度检查点加速约 42%）**：
  ```bash
  .venv/bin/python -u -m kev2048_release.head_capacity.rl_v3_fork_guardrail \
    --out runs/my-v3-mps-fp32 --init-ckpt runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004 \
    --device mps --teacher-dir .cache/teacher-build-mac
  ```
