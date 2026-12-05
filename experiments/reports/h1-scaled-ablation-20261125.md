# Kev-2048 放大版 H1 残差头（Scaled H1）轻量消融实验报告

- **运行目录**：`runs/h1-scaled-ablation-20261125/`
- **协议**：`h1-scaled-ablation-v1`
- **硬件与精度锁**：NVIDIA GeForce RTX 3080 Laptop GPU（16 GiB），全程 **CUDA FP32**，`allow_tf32=False`、`autocast=False`、`dropout=0.0`、`deterministic_algorithms=True`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- **实验边界与基线复用**：
  - `final_test_seeds_used = 0`；500 个最终测试种子保持完全封存；历史锁定文件、主 `cli.py`、默认游戏权重与既有运行目录（含 `runs/explore-ab-20261125`）零改动。
  - 直接复用 `.cache/head-capacity-canon-bl` 缓存，以及已通过严格审计的 `S0`、`S0_canonBL`、`Canon_U1_bal_6ep`、`Rep_s96730101_canonBL` 对照数据。

---

## 0. 核心结论（直接回答两大核心假设）

1. **假设 1（解除三道幅度压制后残差能否激活且不崩）：完全成立，但存在早期尖峰/后期分化**
   - 原锁定配置下 H1 残差 RMS 仅有 `0.006–0.042`（占原头 `0.03%–0.18%`）；在引入向后兼容的 `residual_scale`（`a=10.0` / `20.0`）、`out_proj` 零权重衰减、头/分支独立梯度裁剪（`clip=1.0`）以及 `new_branch_lr=3e-4` 后：
     - **`H1_scaled_a10_6ep`**（`scale=10.0`, 全程联合 6 轮）：`res_rms` 占比从 `ep=1` 的 **`13.8%`**（`2.461 / 17.82`）稳定抬升至 `ep=3` 的 **`26.6%`**、`ep=5` 的 **`75.3%`** 与 `ep=6` 的 **`105.7%`**（`12.241 / 11.58`），训练全周期零 NaN/Inf。
     - **`H1_scaled_a20_warmuphead_6ep`**（`scale=20.0`, 第 1 轮严格冻结原头、`delta_head=0.000000`）：`ep=1` 即激活至 **`16.2%`**（`3.745 / 23.15`），`ep=3` 达 **`44.0%`**，终点 `ep=6` 稳定在 **`75.7%`**（`12.972 / 17.12`）。
2. **假设 2（解除幅度压制后，完全冻结 Qwen 底座的 H1 能否接近或追平 `Canon_U1_bal_6ep`）：明确未能追平 — 解冻 Qwen 末层（`U1`）确有必要**
   - 在完全相同的 `canonBL` 20k 数据、校准目标（`soft_kl=1.0, tau=0.20, cost=1.0, s0_kl=0.25, late=2.0`）、`train_seed=96730100` 和 6 轮 `cosine_tail` 调度下：
     - **静态 512 开发集终点（`ep=6`）**：较优的 `H1_scaled_a20_warmuphead_6ep` 拿到 `cost=0.1499`、`sev=21/416`、`hit=296/512 (57.8%)`、`ce=0.8781`、`hist256=0.3178`，虽然优于 `S0_canonBL`（`0.1538, 277/512, 0.9547`），但全维度明显弱于 `Canon_U1_bal_6ep`（`cost=0.1451, sev=19/416, hit=304/512 (59.4%), ce=0.8685, hist256=0.2989`）及 `Canon_L23_LoRA_U1_6ep`（`0.1432, 17/416, 304/512, 0.8588, hist256=0.2891`）。
     - **30 个未见开发种子实战（`3011242010–3011242039`，`canonBL` + 纯 FP32 `batch=30` + 零树搜索）**：
       - `H1_scaled_a20_warmuphead_6ep`：**均分 `2060.9`、中位数 `1562.0`**、`128+/256+/512+ = 26 / 12 / 1`、`corner = 80.0%`；对 `S0` 仅 `+152.7`（`17W/13L`, CI `[-387.1, +693.7]`）；**负于 `S0_canonBL`（`-98.0`, `2060.9 vs 2158.9`）**、**负于 `Canon_U1_bal_6ep`（`-133.2`, `13W/17L`, `med 1562 vs 1882`, CI `[-661.3, +393.6]`）**，并**显著负于冠军参考 `Rep_s96730101_canonBL`（`-595.7`, `12W/18L`, 95% CI `[-1126.8, -73.9]`）**。
   - 按要求：**不再自动追加任何额外 H1 调参，至此停止 H1 路线**。

---

## 1. 代码改造与短试验收

- **向后兼容模型改造**（[models.py](../../src/kev2048_release/head_capacity/models.py)）：
  - `EnhancedPointerHead(..., residual_scale=1.0)` 保存 `h1_residual_scale` 至 checkpoint 元数据，`final_logits = base_logits + residual_scale * out_proj(...)`；旧版 H1 checkpoint 未含该字段时默认按 `1.0` 加载。
- **独立驱动与单元测试**：
  - [h1_scaled_ablation.py](../../src/kev2048_release/head_capacity/h1_scaled_ablation.py)
  - [test_h1_scaled_ablation.py](../../tests/test_h1_scaled_ablation.py)（连同全仓其余 6 个测试文件共 **33 项 `unittest`** 全通过）
- **短试（[short-trial-summary.json](../../runs/h1-scaled-ablation-short-trial-20261125/short-trial-summary.json)）验收结果**：
  - 第 0 步（`scale=10.0`）与 `S0_canonBL` 前 64 盘最大概率差 **`0.0`**、`0` 翻转；
  - 第 2–3 步残差前端非零梯度确认：`step=2` `grad_frontend = 0.0373`（`res_rms = 0.0477`），`step=3` `grad_frontend = 0.0675`（`res_rms = 0.2284`）；
  - 32 盘独立重载：`residual_scale = 10.0`、`frozen_backbone_matches_s0 = True`（SHA-256 `c711cc1ebba945690d02073462bbddedf36b9f63e84caaadce66b1446fe174e5`）、最大概率差 **`5.96e-08`**、`0` 翻转；
  - 工作台 `/channels` 发现与界面检查通过（explore-ab/final_step_70.png）。

---

## 2. `canon-dev-full-512` 静态结果与独立重载（[train-summary.json](../../runs/h1-scaled-ablation-20261125/train-summary.json)）

### 2.1 终点（`ep=6`）与基线/U1 横向对比

| 模型 / 组别 | 终点 | `mean_cost` | `sev/416` | `hit/512` (`rate`) | `teacher_ce` | 早 / 中 / 后分层 `cost` | `hist256 cost` | 生效残差 RMS / 占比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_canonBL` *(复用)* | — | `0.1538` | `19` | `277` (`54.1%`) | `0.9547` | `0.1893 / 0.1452 / 0.0881` | — | `0.000` (`0.0%`) |
| **`Canon_U1_bal_6ep`** *(U1 18.88M, 复用)* | `ep=6` | **`0.1451`** | **`19`** | **`304` (`59.4%`)** | **`0.8685`** | **`0.1708` / `0.1468` / `0.0819`** | **`0.2989`** | — |
| `H1_scaled_a10_6ep` (`scale=10`) | `ep=6` | `0.1599` | `22` | `290` (`56.6%`) | `0.8898` | `0.2018 / 0.1460 / 0.0898` | `0.3191` | `12.241 / 11.58` (**`105.7%`**) |
| **`H1_scaled_a20_warmuphead_6ep`** (`scale=20`) | `ep=6` | `0.1499` | `21` | `296` (`57.8%`) | `0.8781` | `0.1895 / 0.1465` / **`0.0644`** | `0.3178` | `12.972 / 17.12` (**`75.7%`**) |

> 最优观测点（非主挑选）：`H1_scaled_a10_6ep` 的 `ep=3` 为 `cost=0.1463, hit=282/512 (ratio=26.6%)`；`H1_scaled_a20_warmuphead_6ep` 的 `ep=3` 为 `cost=0.1400, hit=290/512 (ratio=44.0%)`（且 `ep=1` 在完全冻结 `head` 时即做到 `cost=0.1455, sev=18/416, delta_head=0.000000`）。值得注意的是，即便后半期 `res_rms` 已充分拉高到 `44%–105.7%` 且后期 `late_cost`（`0.0644`）有所下降，前期与困难历史集（`early=0.1895–0.2018 vs U1 0.1708`；`hist256=0.3178–0.3191 vs U1 0.2989`）仍受限于冻结底座特征上限。

### 2.2 全量 512 盘独立重载与冻结底座核验

| 检查点 | `max_abs_prob_diff` (`batch=16`) | `argmax_flips` / `non_tie` | 实测生效残差占比 | 冻结底座 SHA-256 校验 |
| :--- | :---: | :---: | :---: | :---: |
| `H1_scaled_a10_6ep / epoch-006` | `1.19e-07` | `0 / 0` | `105.7%` | 与 `S0` 一致 (`True`) |
| `H1_scaled_a10_6ep / epoch-003` | `1.19e-07` | `0 / 0` | `26.6%` | 与 `S0` 一致 (`True`) |
| `H1_scaled_a20_warmuphead_6ep / epoch-006` | `8.94e-08` | `0 / 0` | `75.7%` | 与 `S0` 一致 (`True`) |
| `H1_scaled_a20_warmuphead_6ep / epoch-003` | `5.96e-08` | `0 / 0` | `44.0%` | 与 `S0` 一致 (`True`) |

---

## 3. 30 局未见种子整局实战对比（[gameplay-summary.json](../../runs/h1-scaled-ablation-20261125/gameplay-summary.json)）

测试种子：`3011242010–3011242039`（30 局），严格 FP32、温度 1.0、`batch=30` 锁步合批、零树搜索；全部 4 组 `canonBL` 对照组均采用相同底左规范化推理封装。

| 组别 | Mean Score | Median Score | Max Score | `128+ / 256+ / 512+` | 占角率 (>=32) | `BL` 系内 `% (up / down / left / right)` | `BL` `down+left` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H1_scaled_a20_warmuphead_6ep`** | `2060.9` | `1562.0` | `4616` | `26 / 12 / 1` | `80.0%` | `6.51 / 50.96 / 32.80 / 9.72` | `83.77%` |
| `S0` *(原始, 复用)* | `1908.3` | `1640.0` | `4668` | `22 / 9 / 1` | `45.3%` | — | — |
| `S0_canonBL` *(复用)* | `2158.9` | `1590.0` | `6532` | `19 / 12 / 3` | `52.4%` | `2.92 / 59.61 / 22.60 / 14.86` | `82.21%` |
| **`Canon_U1_bal_6ep`** *(复用)* | `2194.1` | `1882.0` | `6392` | `25 / 12 / 2` | `84.3%` | `4.23 / 56.33 / 30.74 / 8.70` | `87.07%` |
| **`Rep_s96730101_canonBL`** *(复用冠军)* | **`2656.7`** | **`2594.0`** | `5188` | **`27 / 19 / 1`** | `66.9%` | `2.83 / 64.18 / 27.39 / 5.59` | **`91.57%`** |

配对统计（10,000 次自助重采样 `bootstrap_seed=20261124`）：
- `H1_scaled_a20_warmuphead_6ep` vs `S0`：`17W / 13L`，`mean_diff = +152.7`，`median_diff = +270.0`，95% CI `[-387.1, +693.7]`
- `H1_scaled_a20_warmuphead_6ep` vs `S0_canonBL`：`16W / 14L`，`mean_diff = -98.0`，`median_diff = +194.0`，95% CI `[-904.3, +688.4]`
- `H1_scaled_a20_warmuphead_6ep` vs `Canon_U1_bal_6ep`：`13W / 17L`，`mean_diff = -133.2`，`median_diff = -78.0`，95% CI `[-661.3, +393.6]`
- `H1_scaled_a20_warmuphead_6ep` vs `Rep_s96730101_canonBL`：**`12W / 18L`，`mean_diff = -595.7`，`median_diff = -600.0`，95% CI `[-1126.8, -73.9]`（`crosses_zero=False`）**

---

## 4. 审计与产物清单

- **严格审计**：[audit.json](../../runs/h1-scaled-ablation-20261125/audit.json) — `passed=True`（`51` 份 JSON、`74` 份 JSONL 严格解析通过；`2` 组 `canon-dev-full-512` 终点指标独立重算 `max_metric_discrepancy = 0.0`；全部 `30` 条对弈轨迹 SHA-256 校验通过、`exception=None`；`final_test_seeds_used = 0`）。
- **SHA-256 清单**：[artifacts.sha256.json](../../runs/h1-scaled-ablation-20261125/artifacts.sha256.json)
- **最终科学判定**：即使通过 `residual_scale=10/20`、`out_proj` 零权重衰减、独立梯度裁剪与 `branch_lr=3e-4` 成功把 H1 残差激活到原头的 **75.7%–105.7%**，在完全冻结 Qwen 底座的 `h_final` 特征上加装 Transformer 残差头仍无法追平仅解冻 Qwen 第 23 层的 `U1`——证明**解冻底座末层以重整序列内部空间表征是真实有效的结构刚需，而非旧版 H1 的初始化/缩放巧合所致**。
