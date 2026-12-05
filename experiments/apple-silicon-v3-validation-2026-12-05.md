# Apple Silicon (M5 Pro) V3 权重校验、工作台游玩与 `head_capacity` MPS 适配报告

- 日期：2026-12-05
- 分支：`apple-silicon`（基于提交 `3b44fec`）
- 硬件与系统：`Apple M5 Pro`（24 GiB 统一内存，`mps_recommended_max_bytes = 19069665280` ≈ 17.76 GiB，15 核 CPU），`macOS-27.2.1-arm64`
- 运行环境：CPython `3.12.16`、`torch==2.15.0`、`transformers==5.24.0`、`peft==0.22.0`、`safetensors==0.8.0`、`numpy==2.3.5`、`kev==0.1.0`
- 隔离原则：严格遵守 `AGENTS.md`，`final_test_seeds_used = 0`，所有 MPS 运行均写入独立 `runs/` 目录，未覆写或混入任何 CUDA FP32 正式基线。

---

## 任务 1：权重传输包校验与解包

1. 压缩包 `kev2048-weights-v3-20261205.tar.gz` SHA-256 实测与预期完全一致：
   - `ac4bf2d0d75c16303eaddf31f5cef53ee76de824e75fd603f8a48bb04ac99c72`
2. 解包前使用 `tar -tzf` 核对路径，与本机已有 `runs/smoke-mps`、`runs/smoke-mps-game-fp32`、`runs/bench-smoke-mps` 无任何路径冲突；解包后将清单移至 `.local/BUNDLE-SHA256.json`。
3. 逐文件 SHA-256 校验结果：**432 / 432** 全部匹配（0 缺失、0 不一致），关键检查点摘要：
   - `runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004/head.pt`: `d0171fb8c4980960a4c1db1112c304525ca8df6397e672d999c39bbc84196d68`
   - `runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004/adapter_model.safetensors`: `6a75b0c9a47a5db08063e6003323552fd8fc1e2a92aef312efbb924773a8a75a`
   - `runs/p1-rl-grpo-v2-20261202/checkpoints/iter-001/head.pt`: `ff6761659a046cb8f388a42dd64183a922b5f9d9464cecdfb164d19a016f9125`
   - `runs/p1-rl-grpo-v2-20261202/checkpoints/iter-001/adapter_model.safetensors`: `c29282e5e22a333be087fd384add7dc8810f9f836136376bb4fdb90be63fbe3f`

---

## 任务 2：单分片权重兼容修复与 LoRA 发现

- 在 `src/kev2048_release/assets.py` 抽取公共函数 `base_weight_path(base_dir)`，统一兼容 `model.safetensors` 与单分片命名 `model.safetensors-00001-of-00001.safetensors`，同时严格校验 `BASE_DIGEST`。
- 更新 `workbench/play_models.py`（`_resolve_pin_path`、`verify_pins`、`_base_files_present`）及 `workbench/live.py`（`verify_live_console_pins`）接入该兼容逻辑。
- 在 `workbench/play_models.py` 新增 `"manifest"` / `"rep150_direct"` 验证来源，并注册 `v3-fork-guardrail-iter4`（`RL-V3 冠军 · iter-004`，`runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004`）使工作台可自动发现、校验并加载 `V3_iter-004`。
- 在 `tests/test_apple_silicon.py` 补充单分片兼容与 `V3_iter-004` 发现单测。

---

## 任务 3：macOS 原生搜索老师 `libteacher.dylib` 编译与校验

1. 克隆固定修订 `nneonneo/2048-ai`（`41e298f4571a9505e421e3a19af7a1cb372a368c`）至 `.cache/teacher-2048-ai`。
2. 执行 `python tools/build_teacher.py --out .cache/teacher-build-mac` 编译生成 `.cache/teacher-build-mac/libteacher.dylib`（`clang++ -O2 -Wall -std=c++17 -ffp-contract=off -fPIC -dynamiclib`，SHA-256: `68174d8de5b1c3640cf328dc3320f5fd9dc490f5a4292700618bdb4f1939857a`）。
3. 加载验证：50 局 2,000 步 `Teacher.slide` 与 Python `Game.slide` 滑块一致率 **2,000 / 2,000**，`values()` 全部有限。
4. `workbench/test_wide_teacher.py -v`（优先读取 macOS 下的 `.cache/teacher-build-mac`）实测：**3 / 3 OK (0 skipped)**，深度 3 原生搜索与 `wide_teacher` 一致。

---

## 任务 4：`V3_iter-004` MPS 推理与工作台即时游玩验证

### 4.1 独立 MPS FP32 推理对比（`runs/v3-iter004-play-mps-fp32`）

- 对局验证（`seed=202618`, `cap=20`, `--device mps --backend torch`）：20 步正常完成（`score=80`, `tile=16`, `stop=cap`）。
- 逐盘面基准与精度对照（`20` 步全盘重演）：
  - 模型加载耗时：`4.785 s`
  - 单步平均延迟：`249.45 ms/move`（中位 `244.82 ms/move`，吞吐 `4.01 moves/s`）
  - 与保存轨迹概率最大绝对误差：`0.000e+00`
  - `argmax` 动作一致率：**20 / 20 (100%)**
- 可选 `--backend mlx` 说明：`uv pip install --dry-run mlx-lm` 显示依赖无冲突，但实际下载 `mlx-metal`（76.6 MiB）连续两次网络停滞超时（>120s / >90s），本轮不强行安装，保持 `--backend torch` 精确路径。

### 4.2 工作台实时验证（`./start-workbench.sh --device mps --backend torch --port 8766`）

- `GET /channels`：返回 HTTP 200，正常发现 8 个历史与本地频道。
- `GET /play/state`：同时列出 `"official"`（`官方基线`）与 `"v3-fork-guardrail-iter4"`（`RL-V3 冠军 · iter-004`，展示 150 粒复核均分 `4821.52`）。
- `POST /play/start`（同局对比 `["official", "v3-fork-guardrail-iter4"]`, `seed=202618`, `mode="classic"`, `cap=3`）：
  - 会话终态：`completed`
  - `official`：`status=cap`, `turn=3`, `score=4`, `max_tile=4`, `decision_ms=129.82 ms`, 概率和 `1.000000`
  - `v3-fork-guardrail-iter4`：`status=cap`, `turn=3`, `score=4`, `max_tile=4`, `decision_ms=98.93 ms`, 概率和 `1.000000`（工作台走 KV 前缀缓存，实测单步约 99 ms）。

---

## 任务 5：`head_capacity` MPS 适配、单测与 V3 短试闭环

### 5.1 依赖梳理与适配改动

排查 `src/kev2048_release/head_capacity/` 主线模块对 `cuda` / `torch.cuda.*` 与 `teacher.dll` 的直接依赖后，统一接入 `kev2048_release.device` 与 `kev2048_release.teacher.library_info`（保留 `--device cuda` 与 `--teacher-dir .cache/teacher-build-v2` 为正式默认）：
- `src/kev2048_release/device.py`：新增 `free_memory`、`is_oom_error`、`reset_peak_memory_stats`、`peak_memory_gb`、`manual_seed`、`get_rng_state`、`set_rng_state`。
- `src/kev2048_release/artifacts.py`：新增 `load_plan_seeds(out)` 仅验证 `plan-lock.json` 对 `plan.json` 的 SHA-256 锁定与 `final_test` 500 种子指纹，解决跨机复用 Windows `runs/preparation-20261123/plan.json` 时因旧 `teacher_dir` 与历史源码哈希阻断的问题（严格保留 `load_plan()` 不变）。
- `src/kev2048_release/improve_lora.py`、主线 `head_capacity/models.py`、`aux_rowcol_ablation.py`、`continue30.py`、`explore_ab.py`、`online_rl_grpo.py`、`rl_grpo_v2.py`、`rl_replication_150.py`、`rl_v3_fork_guardrail.py`：全面支持 `--device cuda|mps|cpu` 与 `--teacher-dir`，统一使用设备无关的同步、显存统计/释放、MPS OOM 回退及环境快照记录。

### 5.2 单元测试通过情况

- 核心与 MPS 适配单测（`tests/test_artifacts.py`、`tests/test_rl_v3_fork_guardrail.py`、`tests/test_rl_grpo_v2.py`、`tests/test_rl_replication_150.py`、`tests/test_online_rl_grpo.py`、`tests/test_apple_silicon.py`、`tests/test_training_release.py`）：**42 / 42 通过**（耗时 `0.609 s`）。
- Workbench 全套单测（`TMPDIR=.cache/tmp python -m unittest discover -s workbench -p "test_*.py"`）：**108 / 108 通过（skipped=4）**（耗时 `10.807 s`）。

### 5.3 `rl_v3_fork_guardrail --short-trial --iters 1 --device mps` 验收结果

运行命令（独立目录 `runs/v3-mps-short-trial-20261205`）：

```bash
.venv/bin/python -u -m kev2048_release.head_capacity.rl_v3_fork_guardrail \
  --out runs/v3-mps-short-trial-20261205 \
  --init-ckpt runs/p15-rl-v3-fork-guardrail-20261204/checkpoints/iter-004 \
  --short-trial --iters 1 --device mps \
  --teacher-dir .cache/teacher-build-mac
```

- 总耗时：**41.809 s**（正常退出 0）。
- `audit.json`：`passed = true`，`final_test_seeds_used = 0`，`gameplay_traces_verified = 4`，`errors = []`。
- `resolved-config.json` / `environment.json`：`device = "mps"`、`teacher_dir = ".cache/teacher-build-mac"`、`deterministic_algorithms = true`、`deterministic_warn_only = true`（`index_put_with_accumulate_mps` 触发 PyTorch warn_only 警告但前/反向均有限）、全路径 `float32`。
- `epochs.jsonl` 关键指标：
  - `v3-val-base`（2 局 × 20 步）：`3.2 s`
  - `v3-iter-1-rollout`（4 局 × 16 步 = 64 转移）+ `v3-iter-1-fork`（4 状态 × 28 分支）：`16.5 s`
  - `v3-iter-1-blunder-guardrail`（12 个老师盘面）+ `iter-1-ref-logits`（16 条样本）：`2.24 s`
  - 优化器训练（4 步，`batch_size=4`, `microbatch=4`）：
    - `step0_check`：`ratio_mean = 0.999953`，`mean_kl = 2.367e-08`，`dropout_modules_zero = 186`
    - 单步耗时：约 `1.19 s/step`（`3.23–3.57 boards/s`）
    - `peak_vram_gb`：**4.238 GiB**（远低于 M5 Pro 17.76 GiB `mps_recommended_max_bytes` 上限）
    - 梯度与损失：`mean_loss = 0.1405`，`mean_kl = 5.698e-04`，`mean_grad_norm = 39.027`（全有限）
  - 重载等价性 `reload_parity`：`max_logit_diff_vs_in_memory = 0.0`，`max_prob_diff_merged_vs_unmerged = 2.134e-05`，`argmax_flips = 0`，`passed = true`。
  - `v3-val-iter1`（2 局 × 20 步）：`2.9 s`。
- Workbench `/channels` 验收（`http://127.0.0.1:8766`）：
  - `GET /channels` 自动发现 `v3-mps-short-trial-20261205`，阶段链完整（`starting -> evaluate -> data_collection -> teacher_labeling -> train_cache -> optimizer -> evaluate -> completed`），终态 `completed`。
  - `GET /training/batches` 与 `GET /training/batch` 返回 4 步真实训练批次盘面与更新前候选概率分布。

---

## M5 Pro 正式续训 / 消融速度估算与可行性结论

1. **内存容量可行性**：短试期间 MPS 峰值统一内存仅 **4.238 GiB**（正式规模即使将 `microbatch` 升至 `8`，也在 24 GiB / 可用 17.76 GiB 安全区间内，且已有 `is_oom_error` 微批回退保护）。
2. **吞吐与耗时估算**（基于短试与工作台实测推算正式 V3 默认参数 `iters=4, seeds_per_iter=16, group_size=2, fork_states=128, fork_rollouts=2, fork_repeat=8, full_transitions_per_iter=1536, batch_size=16, microbatch=8`）：
   - 训练反传阶段：实测 4 步 `batch_size=4` 约 `3.23–3.57 boards/s`（约 `1.19 s / 4 boards`）。满配每轮最多约 `3,584` 条记录（224 optimizer steps），单轮更新约 **12–18 分钟**（若触发 KL 早停则更短）。
   - 采样与验证阶段：每轮 32 局完整对局 + 256 条分叉展开 + 24 局验证（并发批量推理），预计单轮采样与验证约 **8–15 分钟**；4 轮合计训练+采样约 **1.5–2.2 小时**；若包含末尾 `150` 粒完整复核评测（`rep150`），总墙钟耗时预计在 **2–3 小时**量级。
3. **结论与建议**：
   - **适合**：Apple M5 Pro 完全能够胜任本地调试、1–4 轮短/中规模 V3 续训原型与消融验证（显存充裕、工作台闭环与重载等价误差 `< 2.2e-5`、`argmax_flips = 0`）。
   - **口径隔离提醒**：由于 Apple MPS 下 `index_put_with_accumulate_mps` 在 `deterministic_algorithms(True, warn_only=True)` 下触发非严格确定性回退警告，**所有 `--device mps` 运行结果仅可作为 MPS 同平台对照/消融使用，不得直接混入 CUDA FP32 正式基线排名**；最终用于正式发版对比的检查点与 500 种子最终测试仍应在 CUDA FP32 环境复跑或复验。
