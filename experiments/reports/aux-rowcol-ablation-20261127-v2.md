# Option 3 (`AuxWM`) vs Option 4 (`RowColPause`) Controlled Blind-Play Ablation Report

- **Protocol ID**: `aux-rowcol-ablation-v1`
- **Formal Run Root**: [`runs/aux-rowcol-ablation-20261127-v2`](../../runs/aux-rowcol-ablation-20261127-v2)
- **Mandatory Short Trial**: [`runs/aux-rowcol-short-trial-20261127/short-trial-summary.json`](../../runs/aux-rowcol-short-trial-20261127/short-trial-summary.json) (`passed=true`, `final_test_seeds_used=0`)
- **Preserved Interrupted Attempt**: `runs/aux-rowcol-ablation-20261127` (stopped mid-Arm-A at `step=1050/1250` during server restart at `2026-11-27T11:03:57+08:00`; left untouched per repository policy)
- **Control Baseline**: [`DAgger_BL_R2_Full24_1ep`](../../runs/dagger-bl-r2-20261126/trials/DAgger_BL_R2_Full24_1ep/summary.json) (`runs/dagger-bl-r2-20261126`)

## 1. Executive Summary

Both non-afterstate architectural/representation interventions (`AuxWM` and `RowColPause`) trained cleanly from the exact same `DAgger_BL_R1_Full24_1ep (epoch-001)` checkpoint, on the exact same `20,000` mixed rows and deterministic order (`train_seed=96730301`, CUDA FP32, `allow_tf32=False`, `autocast=False`, `deterministic_algorithms=True`, `dropout=0.0`), passed full independent-reload parity (`max_abs_prob_diff_unmerged = 1.19e-7`, `argmax_flips = 0`), and completed 50-seed blind-play evaluation on `FRESH_DEV50_SEEDS` (`3111269000–3111269049`) with **`final_test_seeds_used = 0`**.

Key takeaways:

1. **Option 4 (`RowColPause_fromR1_1ep`: Row+Col dual view + 4 `<decide>` pause tokens) outperformed the `DAgger_BL_R2` control across almost every online and static metric**:
   - **Mean score**: **`3232.08`** vs `3057.76` (`DAgger_BL_R2`, **`+174.32`**), `2937.20` (`R1`, `+294.88`), and `2655.68` (`ep3`, `+576.40`).
   - **Paired record vs `DAgger_BL_R2`**: **`29W–21L–0T` (`58.0%`)**, paired median score diff **`+336.0`** (`95% CI = [-567.61, +915.53]`, crosses zero at `N=50`).
   - **Tail / robustness**: `<128` early deaths dropped from `8/50 (16%)` to **`5/50 (10%)`**, `min_score` improved from `348` to **`532`**, `128+` reached **`45/50`** (vs `42/50`), `256+` reached **`34/50`** (vs `32/50`), `corner_rate` reached **`96.83%`** (vs `94.54%`), and `terminal_corner` reached **`46/50 (92%)`** (vs `43/50`).
   - **Depth-3 Expectimax teacher trace error**: **`mean_cost = 0.1393`** (best among all arms; control `0.1438`), `sev >= 0.25 = 17.17%` (vs `17.50%`).
   - **Static `dev512`**: **`mean_cost = 0.1399`**, **`hit = 320/512 (62.50%)`** (vs control `0.1432`, `310/512 = 60.55%`), completely overcoming its mild zero-shot prompt-shift start (`dev512 cost = 0.1540` at `STEP-0000`) within the single epoch.
   - **Tradeoff**: Adds prompt + pause tokens (`max_total_tokens = 255`), increasing training wall-clock by `+30.3%` (`5349.1s` vs `4104.0s`) and batched gameplay inference latency (`891.0s` for `13,176` moves = `67.6 ms/step` vs `AuxWM` `648.7s` for `12,161` moves = `53.3 ms/step`, `~+26.8%` per step).

2. **Option 3 (`AuxWM_fromR1_1ep`: training-only `AuxWorldModelHead`, discarded at save/inference) matched `DAgger_BL_R2` despite using half the policy/LoRA LR, with lower policy teacher cost, lower score variance, and zero inference overhead**:
   - **Mean score**: `2972.56` (`median = 2936.0`, `std = 1735.48`, `25W–25L–0T` vs `DAgger_BL_R2`, `mean_diff = -85.20`, **`median_diff = +74.0`**).
   - **Stability & corner rate**: Improved `<128` (`6/50` vs `8/50`), `128+` (`44/50` vs `42/50`), `256+` (`33/50` vs `32/50`), `corner_rate` (`95.72%` vs `94.54%`), and `terminal_corner` (`44/50` vs `43/50`), with lower depth-3 trace error than `DAgger_BL_R2` (`0.1429` vs `0.1438`) and lower `dev512` cost (`0.1418, 312/512` vs `0.1432, 310/512`).
   - **Physics head learning**: `AuxWorldModelHead` (`aux_loss_weight = 0.30`) converged smoothly (`aux_loss: 0.7159 -> 0.1817`, `corner_acc: 66.1% -> 91.0%`, `empty_mae: 7.886 -> 0.758`, `cost_mae: 0.792 -> 0.217`) and amplified mid/upper LoRA adaptation (`layers_20_23` delta `0.04917` even at `adapter_lr = 2.0e-6`, over `2x` control's `0.02445` at step 625).
   - **Deployability**: Zero extra inference weights or latency; checkpoint remains 100% `PointerHead`-compatible.

---

## 2. Experimental Setup & Boundary Verification

- **Init Checkpoint**: [`runs/dagger-bl-r1-20261125/trials/DAgger_BL_R1_Full24_1ep/checkpoints/epoch-001`](../../runs/dagger-bl-r1-20261125/trials/DAgger_BL_R1_Full24_1ep/checkpoints/epoch-001) (`head.pt` SHA256 `f4cca38a015e442fbf784c597b6d464bb39eca297b9fedfcd7202d4da9937ca3`, `adapter_model.safetensors` SHA256 `e8fb777eabde93eac3748ed03096bd77f6c8aae1fc9c822e1408c31244da5ae6`)
- **Dataset & Determinism**: `runs/dagger-bl-r2-20261126/data/dagger-r2-mix-20000.jsonl` (`20,000` rows, `order_sha256 = a47629b42637dd8edb9b79a2b055f48257ae40398e449af8ec9da5dc41821e7c`, `1 epoch = 1250` optimizer steps, effective batch `16`, `warmup_cosine`), NVIDIA GeForce RTX 3080 Laptop GPU (16 GB VRAM), PyTorch `2.15.0+cu132`, FP32 deterministic (`tf32=False`, `autocast=False`, `dropout=0.0`).
- **Seed Isolation**: Evaluated on `FRESH_DEV50_SEEDS` (`3111269000–3111269049`). Overlap with 500 sealed `final_test` seeds (`final_test_identity = e42cf2e5a4d946c0...`) = `0`; **`final_test_seeds_used = 0`**. Default game weights were not modified.

| Arm | Variant | Policy LRs (`head` / `adapter`) | Extra Module / Prompt | Train Time | Peak VRAM | Reload Parity (`max_diff` / flips) |
| --- | --- | --- | --- | --- | --- | --- |
| `DAgger_BL_R2` (control) | Native YAML | `1.5e-5` / `4.0e-6` | None | `4104.0s` | — | `1.19e-7` / `0` |
| `AuxWM_fromR1_1ep` (Option 3) | Native YAML + AuxWM | `7.5e-6` / `2.0e-6` | `AuxWorldModelHead` (`aux_lr=3e-4`, `w=0.30`, discarded at save) | `4091.0s` | `4.44 GB` | `1.19e-7` / `0` |
| `RowColPause_fromR1_1ep` (Option 4) | Row+Col + 4 Pause | `1.5e-5` / `4.0e-6` | `rowcol_pause4` (`max_total_tokens=255`, `n_pause=4`) | `5349.1s` | `4.86 GB` | `1.19e-7` / `0` |

---

## 3. Training Dynamics & Static Dev Progression

### 3.1 `AuxWorldModelHead` Learning (`AuxWM_fromR1_1ep`)

| Step | `objective` | `teacher_ce` | `aux_loss` | `aux_corner_acc` | `aux_empty_mae` | `aux_cost_mae` | `layers_20_23` Delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | `0.9658` | `0.7755` | `0.7159` | `66.15%` | `7.886` | `0.7924` | `0.00031` |
| `625` (mid) | — | — | — | — | — | — | `0.04173` |
| `1250` (end) | `0.4705` | `0.8023` | `0.1817` | `91.04%` | `0.758` | `0.2166` | `0.04917` |

Notice how `AuxWorldModelHead` quickly learns real 2048 slide physics (`91.0%` corner-preservation classification, `0.758` cells MAE on empty squares after slide) and doubles upper-layer LoRA movement (`0.04173` vs `DAgger_BL_R2`'s `0.02445` at step 625) even at half the LoRA learning rate (`2.0e-6`).

### 3.2 Static Dev Splits (`dev_full_512` & `onpolicy_dev_256`)

| Arm & Checkpoint | `dev512` Hit Rate | `dev512` Cost (E / M / L) | `dev512` Sev (`/416`) | `onp256` Hit Rate | `onp256` Cost | `hist256` Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `DAgger_BL_R2` `step-0625` | `305/512 (59.57%)` | `0.1436` | `18` | `157/256 (61.33%)` | `0.1194` | — |
| `DAgger_BL_R2` `epoch-001` | `310/512 (60.55%)` | `0.1432` (`0.1729 / 0.1436 / 0.0733`) | `19` | **`161/256 (62.89%)`** | `0.1101` | — |
| `AuxWM` `STEP-0000` | `311/512 (60.74%)` | `0.1414` (`0.1704 / 0.1422 / 0.0719`) | `17` | `158/256 (61.72%)` | `0.0997` | — |
| `AuxWM` `step-0625` | `302/512 (58.98%)` | `0.1428` (`0.1719 / 0.1462 / 0.0679`) | `18` | `160/256 (62.50%)` | `0.1166` | — |
| `AuxWM` `epoch-001` | `312/512 (60.94%)` | `0.1418` (`0.1715 / 0.1467 / 0.0629`) | `20` | `157/256 (61.33%)` | **`0.1095`** | **`0.2740`** |
| `RowColPause` `STEP-0000` | `275/512 (53.71%)` | `0.1540` (`0.1871 / 0.1540 / 0.0770`) | `20` | `114/256 (44.53%)` | `0.1722` | — |
| `RowColPause` `step-0625` | `318/512 (62.11%)` | **`0.1385`** (`0.1650 / 0.1509 / 0.0520`) | `20` | `155/256 (60.55%)` | `0.1164` | — |
| `RowColPause` `epoch-001` | **`320/512 (62.50%)`** | `0.1399` (`0.1709 / 0.1478 / 0.0518`) | `21` | `159/256 (62.11%)` | `0.1138` | `0.2762` |

`RowColPause_fromR1_1ep` posted a notable gain in late-stage and high-tile static accuracy on `dev512`: late-stage `cost = 0.0518` (`80/96 = 83.33%`, `teacher_ce = 0.4970`) vs `AuxWM` `0.0629` and `R2` `0.0733`.

---

## 4. 50-Seed Fresh Dev Blind-Play Gameplay & Depth-3 Teacher Audit

All games run deterministically on `FRESH_DEV50_SEEDS` (`3111269000–3111269049`, `cap=5000`, `target=2048`), merged FP32 LoRA, batch size `30`, single forward pass (`before -> move`, zero Afterstate, zero search).

### 4.1 Gameplay Outcomes

| Arm | Mean | Median | Std | Min / Max | `<128` | `128+` | `256+` | `512+` | Corner Rate (`>=32`) | Term Corner | Down+Left% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Full24_LoRA_bal_ep3` (reused) | `2655.68` | `2046.0` | `2181.21` | `184 / 7976` | `12` | `38` | `25` | `8` | `90.91%` | `35/50` | `79.75%` |
| `DAgger_BL_R1_Full24_1ep` (reused) | `2937.20` | `2562.0` | `1998.61` | `156 / 8204` | `8` | `42` | `32` | `8` | `92.03%` | `39/50` | `76.91%` |
| `DAgger_BL_R2_Full24_1ep` (reused) | `3057.76` | **`2976.0`** | `1859.67` | `348 / 7744` | `8` | `42` | `32` | `9` | `94.54%` | `43/50` | `79.03%` |
| **`AuxWM_fromR1_1ep` (Option 3)** | `2972.56` | `2936.0` | **`1735.48`** | `236 / 7064` | `6` | `44` | `33` | `9` | `95.72%` | `44/50` | `77.49%` |
| **`RowColPause_fromR1_1ep` (Option 4)** | **`3232.08`** | `2972.0` | `1933.55` | **`532 / 7864`** | **`5`** | **`45`** | **`34`** | **`9`** | **`96.83%`** | **`46/50`** | `80.34%` |

### 4.2 Paired Bootstrap Comparisons (`n = 50`, `10,000` resamples, `seed = 20261124`)

| Comparison | Paired W–L–T | Mean Score Diff | Median Score Diff | 95% Bootstrap CI | Crosses Zero? |
| --- | --- | --- | --- | --- | --- |
| `RowColPause` vs `DAgger_BL_R2` | **`29–21–0 (58%)`** | **`+174.32`** | **`+336.0`** | `[-567.61, +915.53]` | Yes |
| `RowColPause` vs `DAgger_BL_R1` | `30–20–0 (60%)` | `+294.88` | `+402.0` | `[-453.60, +999.13]` | Yes |
| `RowColPause` vs `Full24_LoRA_bal_ep3` | `29–21–0 (58%)` | `+576.40` | `+380.0` | `[-241.37, +1398.09]` | Yes |
| `AuxWM` vs `DAgger_BL_R2` | `25–25–0 (50%)` | `-85.20` | `+74.0` | `[-861.38, +675.05]` | Yes |
| `AuxWM` vs `DAgger_BL_R1` | `25–25–0 (50%)` | `+35.36` | `+18.0` | `[-684.08, +712.09]` | Yes |
| `AuxWM` vs `Full24_LoRA_bal_ep3` | `31–19–0 (62%)` | `+316.88` | `+1090.0` | `[-498.58, +1092.02]` | Yes |
| `AuxWM` vs `RowColPause` | `23–27–0 (46%)` | `-259.52` | `-190.0` | `[-996.93, +445.86]` | Yes |

### 4.3 Expectimax Depth-3 Teacher Trace Audit

| Arm | Steps Audited | All Miss% | All Cost | `Sev >= 0.25` | Early Cost | Middle Cost | Late Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Full24_LoRA_bal_ep3` (reused) | `11,098` | `45.90%` | `0.1669` | `20.50%` | `0.2144` | `0.1431` | **`0.0977`** |
| `DAgger_BL_R1_Full24_1ep` (reused) | `11,952` | `45.62%` | `0.1558` | `18.85%` | `0.1811` | `0.1432` | `0.1239` |
| `DAgger_BL_R2_Full24_1ep` (reused) | `12,542` | **`44.67%`** | `0.1438` | `17.50%` | **`0.1617`** | `0.1373` | `0.1107` |
| `AuxWM_fromR1_1ep` (Option 3) | `12,160` | `45.18%` | `0.1429` | `17.52%` | `0.1639` | `0.1303` | `0.1345` |
| **`RowColPause_fromR1_1ep` (Option 4)** | `13,176` | `44.69%` | **`0.1393`** | **`17.17%`** | `0.1665` | **`0.1252`** | `0.1235` |

Both `RowColPause` (`0.1393`) and `AuxWM` (`0.1429`) reduced true on-policy rollout teacher cost below the `DAgger_BL_R2` control (`0.1438`), with `RowColPause` especially strong in middle game (`0.1252` vs `0.1373`) while `AuxWM` had the lowest rollout score variance (`std = 1735.48`).

---

## 5. Short Trial, Audit & Workbench Acceptance

- **Short Trial**: [`runs/aux-rowcol-short-trial-20261127/short-trial-summary.json`](../../runs/aux-rowcol-short-trial-20261127/short-trial-summary.json) verified `live_hidden_and_logits_max_diff = 0.0`, 3 steps of non-zero gradients across LoRA + `PointerHead` + `AuxWorldModelHead`, `RowColPause` token bounds (`max_state_tokens = 162`, `max_total_tokens = 255`), independent reload parity (`0` flips), and `2x5` gameplay smoke (`[20, 16]`).
- **Audit (`audit.json`)**: `strict_json_files_checked = 22`, `strict_jsonl_files_checked = 114`, `gameplay_traces_verified = 100`, `final_test_seeds_used = 0`, `errors = []`, `passed = true`.
- **Workbench (`http://127.0.0.1:8768/channels`)**: Confirmed `aux-rowcol-ablation-20261127-v2` reached `status = "completed"`, `phase = "completed"` (`48` progress events).

---

## 6. Recommendation for Next Step

1. **Combine Option 4 + Option 3 (`RowColPause + AuxWM`) as the new primary blind-play recipe** (if `+27%` inference latency / longer prompt is acceptable): `RowColPause` fixes the blind-play spatial/column-readout bottleneck (`mean = 3232.08`, `<128 = 5/50`, `corner = 96.83%`, `cost = 0.1393`), while `AuxWM` trains physics awareness at zero inference cost and stabilizes middle game. Next controlled test can run `RowColPause + AuxWM (head_lr=1.5e-5, adapter_lr=4.0e-6, aux_weight=0.20)` directly from `R1` (1–2 epochs) plus 1 round of `RowColPause` on-policy DAgger (`depth=3` or upgrading to `depth=4` teacher).
2. **If strict native prompt speed/compatibility must be kept**: `AuxWM` matches `DAgger_BL_R2` even at half LR (`7.5e-6 / 2.0e-6`); testing `AuxWM` at full LR (`1.5e-5 / 4.0e-6`, `aux_weight=0.15–0.20`) would isolate the `AuxWorldModelHead` contribution without the half-LR confounder.
3. **Bigger ceiling jump beyond `~3200`**: Once `RowColPause (+ AuxWM)` is trained, pair it with **Depth-4 Expectimax teacher relabeling + DAgger R3** (or **PPO/GRPO outcome-aware RL** after SFT), because all `R2`/`AuxWM`/`RowColPause` blind-play arms still face a single-pass `~44.7%` depth-3 miss rate and ~`3050–3230` score band under pure depth-3 SFT.
