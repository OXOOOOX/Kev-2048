# Kev-2048 Apple Silicon MPS 基础冒烟实验日志

2026-12-05，Asia/Shanghai。基于 `apple-silicon` 分支提交 `120d71902eb5eaedf2825b81d7e1b5f497e6e352` 进行本机 Apple Silicon（MPS FP32）基础冒烟验证，确认算子兼容性、同/跨设备数值精度误差、可复现性与训练/推理吞吐。以下文件路径相对仓库根目录，模型、缓存与运行产物保留在本机忽略目录（`assets/`、`.cache/`、`runs/`、`.venv/`），未随本次日志提交。

## 环境与资产核验

| 项目 | 本机实测环境 |
|---|---|
| 设备 / 架构 | Apple M5 Pro（`arm64`），24 GiB 统一内存 |
| 操作系统 | macOS 27.2.1（build `26B8132`） |
| Python / PyTorch | `.venv` 内 Python 3.12.16、PyTorch `2.15.0`（`mps_built: True`、`mps_available: True`） |
| 关键依赖版本 | `transformers==5.24.0`、`peft==0.22.0`、`pydantic==2.13.4`、`accelerate==1.16.0`、`datasets==5.2.0`、`numpy==2.3.5`、`scikit-learn==1.8.0`、`huggingface-hub==2.4.0` |
| Kev 源码 | `kev==0.1.0`（`--no-deps` 安装提交 `65b1e763943ace53fd3a4aae00d8d08dbd849772`） |

1. 安装 Xcode Command Line Tools 后，使用 `uv` 在 `.cache/` 内引导 CPython 3.12.16 并建立 `.venv`，安装可编辑包 `kev2048-release`、`torch`、`requirements-native.txt` 与固定版本 `kev`。
2. 预检命令全部通过：
   - `kev2048 verify-data`：通过（512 条训练、128 条开发盘面，D4 与种子隔离校验通过）。
   - `python -m unittest discover -s tests -p test_training_release.py`：5 项测试全部通过。
   - `python -m unittest discover -s tests -p test_apple_silicon.py`：7 项测试全部通过。
3. 执行 `kev2048 fetch-assets --out assets` 拉取 `Qwen/Qwen3.5-0.8B-Base`（修订 `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`）至 `assets/qwen-base/`，以及 `jaredpalmer/kev-0.8b`（修订 `9a45d25eb2ab761841196625383fa1dff0e56c1e`）至 `assets/official-kev/`。
   - 下载完成后，`src/kev2048_release/assets.py:25` 检查 `assets/qwen-base/model.safetensors` 时抛出 `FileNotFoundError`，原因是该修订版权重文件名为 `model.safetensors-00001-of-00001.safetensors`（配合 `model.safetensors.index.json`）。
   - 经 `shasum -a 256` 逐项复核，实际文件哈希与锁定清单完全一致，且 `transformers` 可直接通过索引加载：
     - `assets/qwen-base/model.safetensors-00001-of-00001.safetensors`：`c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c`（匹配 `BASE_DIGEST`）
     - `assets/official-kev/head.pt`：`f400bd12802b2b105ae45d6b03774a158a3db4fccff42413734ddca2e5c920b6`（匹配 `ORIGINAL_DIGESTS`）
     - `assets/official-kev/adapter_model.safetensors`：`9b908623acb162118575f4e7a94524f9c139c335be4bfb74d6cfceca01e1885a`（匹配 `ORIGINAL_DIGESTS`）
     - `assets/official-kev/tokenizer.json`：`06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`（匹配 `ORIGINAL_DIGESTS`）

## MPS 算子兼容性与日志告警

全流程未开启 `PYTORCH_ENABLE_MPS_FALLBACK`，Qwen3.5-0.8B + LoRA 编码、Pointer Head 训练、检查点重载与 FP32 对局均在 `--device mps` 原生跑通，无算子报错或 `NaN`/`Inf`。日志中出现以下预期提示：

- `[transformers] causal_conv1d_fn is falling back to its reference PyTorch implementation because causal_conv1d is not installed.`
- `[transformers] chunk_gated_delta_rule is falling back to its reference PyTorch implementation because flash-linear-attention is not installed.`
- `UserWarning: index_put_with_accumulate_mps does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True, warn_only=True)'.`（在训练反向传播触发，按 MPS 策略仅告警）
- `torch/distributed/elastic/multiprocessing/redirects.py:35] NOTE: Redirects are currently not supported in MacOs.` 与 `FutureWarning: past_key_values is deprecated...`（无害提示）。

## Smoke 训练与 CPU vs MPS 对比基准

分别运行独立 MPS 冒烟训练（`runs/smoke-mps`）以及 CPU vs MPS 两轮交替冒烟基准（`runs/bench-smoke-mps`），均采用 `smoke` 预设（8 训练盘面 / 8 开发盘面，2 epochs，batch 16，FP32，`--threads 2`，进程顺序为 `01-cpu` → `01-mps` → `02-mps` → `02-cpu`）：

```sh
kev2048 train --preset smoke --device mps --base assets/qwen-base --checkpoint assets/official-kev --out runs/smoke-mps
python tools/bench_training.py --preset smoke --accelerator mps --threads 2 --repeats 2 --out runs/bench-smoke-mps
```

### 总耗时与加速比

| 设备 | 第一次（秒） | 第二次（秒） | 中位数（秒） | 全程加速比 |
|---|---:|---:|---:|---:|
| CPU（`threads=2`） | 39.155 | 38.415 | 38.785 | 1.00x |
| MPS（FP32） | 7.945 | 7.359 | 7.652 | **5.07x**（`5.068`） |

### 六阶段中位数耗时与吞吐

| 阶段 | CPU 中位数（秒） | MPS 中位数（秒） | 吞吐 / 对比 |
|---|---:|---:|---|
| `initial_model_load` | 0.957 | 1.301 | 0.74x（MPS 传权开销） |
| `train_encoding`（8 盘面 + 8 条 parity） | 18.090 | **1.641** | CPU `0.44 boards/s` vs MPS **`4.87 boards/s`**（**11.02x**） |
| `head_fit`（2 epochs，batch 16） | 0.008 | 0.060 | 0.13x（极小张量 launch 开销） |
| `checkpoint_save` | 0.010 | 0.014 | 0.72x |
| `development_evaluation`（8 盘面） | 3.125 | **0.628** | CPU `2.56 boards/s` vs MPS **`12.74 boards/s`**（**4.98x**） |
| `official_reload`（重载 + 8 条 parity + 复验） | 14.861 | **2.170** | **6.85x** |

## 数值精度误差与可复现性

| 对比维度 | 指标 | 实测结果 |
|---|---|---|
| **同设备内部一致性**（batch-8 特征 vs `model.probs`） | CPU `train_parity` / `reload_parity` 最大绝对概率差 | `3.10e-6` / `4.11e-6`（均 ≤ `1e-5`） |
| | MPS `train_parity` / `reload_parity` 最大绝对概率差 | **`7.51e-6` / `2.68e-6`**（均 ≤ `1e-5`，8/8 argmax 一致） |
| **CPU vs MPS 跨设备误差**（`01-cpu` vs `01-mps`） | `baseline-dev`（8 盘面）最大 / 平均绝对概率差 | **`5.901e-6` / `1.271e-6`**（argmax 一致率 **8/8**） |
| | `candidate-dev`（8 盘面）最大 / 平均绝对概率差 | **`5.811e-6` / `1.260e-6`**（argmax 一致率 **8/8**） |
| | Epoch 1 / 2 训练 loss 绝对差 | **`9.537e-7` / `7.153e-7`** |
| | 训练后 `head.pt` 参数最大 / 平均绝对差 | `k.bias`：`1.595e-4` / `5.424e-5`；`k.weight`：`7.896e-5` / `1.682e-9`；`q.weight`：`7.474e-5` / `2.300e-9`；`q.bias`：`6.054e-7` / `3.274e-9` |
| **同设备两次独立运行复现性** | CPU `01-cpu` vs `02-cpu` `candidate_head_sha256` | `3b321d08044d45f485e424d534c989dfbc35c95b478ebf87f03abff11ede8a33`（参数与预测差 `0.000e+00`） |
| | MPS `01-mps` vs `02-mps` `candidate_head_sha256` | **`9955dd937bbe97ede7d7dc2b97ce3ddf45036bd992270bea93a37963788e42fa`**（与 `runs/smoke-mps` 一致；参数与预测差 `0.000e+00`，8/8 argmax 一致） |

> 虽然反向传播中 `index_put_with_accumulate_mps` 触发了非确定性告警，但在本次 smoke 负载下两次独立 MPS 训练仍产出了逐比特完全一致的检查点。

## MPS FP32 对局冒烟

```sh
kev2048 play --device mps --backend torch --base assets/qwen-base --checkpoint runs/smoke-mps/checkpoint --seed 202618 --cap 5 --out runs/smoke-mps-game-fp32
```

- 结果：`device=mps`、`backend=torch`、`dtype=fp32`，`seed=202618`，完成 `turn=5`（`stop="cap"`，`score=8`，`tile=4`）。
- 耗时：进程总墙钟约 24 秒（含进程启动与加载权重），5 步落子写入 `moves.jsonl` 集中在约 1–2 秒内完成。

## 实验边界说明

- 本报告仅覆盖 `smoke`（8/8）基础冒烟与 MPS/CPU 对照，不使用也不触及保留的 500 个最终测试种子。
- 按仓库约定，正式 CUDA FP32 基线不与 MPS 或 MLX（`bf16`）运行结果混用；后续 `stock`（512/128）基准、可选 `mlx-lm` 对比及本地 `libteacher.dylib` 构建结果将另行记录。
