# R2-Warm-Started `PureAux` vs `RowCol + PreThink + Aux` Blind-Play Ablation Report

- **Protocol ID**: `aux-prethink-r2-v1`
- **Formal Run Root**: [`runs/aux-prethink-r2-20261127`](../../runs/aux-prethink-r2-20261127)
- **Short Trial Evidence**: [`runs/aux-prethink-r2-short-trial-20261127/short-trial-summary.json`](../../runs/aux-prethink-r2-short-trial-20261127/short-trial-summary.json) (`passed=true`, `final_test_seeds_used=0`)
- **Warm-Start Baseline & Control**: [`DAgger_BL_R2_Full24_1ep`](../../runs/dagger-bl-r2-20261126/trials/DAgger_BL_R2_Full24_1ep/checkpoints/epoch-001)
- **Independent Blind-Dev Cohort**: `BLIND_DEV50_SEEDS` (`3111279000–3111279049`, `n=50`, `0` overlap with sealed `final_test`, all `plan.json` splits, DAgger R1/R2 train/dev, and prior `FRESH_DEV50_SEEDS`)

---

## 1. Executive Summary

Both interventions warm-started cleanly from `DAgger_BL_R2_Full24_1ep (epoch-001)` using `ref-probs-r2-epoch-001-20000.jsonl` as the FP32 merged KL anchor (`20,000` mixed rows, `1 epoch = 1250` steps, `warmup_cosine`, CUDA FP32 deterministic), discarded `AuxWorldModelHead` cleanly on save (`0` `*aux*` files in any checkpoint, verified by both reload checks and `audit.json`), passed independent reload parity (`max_abs_prob_diff_unmerged = 1.19e-7`, `argmax_flips = 0`), and were evaluated head-to-head against `DAgger_BL_R2_Full24_1ep` on `50` previously unseen blind-dev seeds (`final_test_seeds_used = 0`).

Main findings:

1. **Causal Pre-`<opt>` `<think> x 4` Layout + `AuxWM` Physics Learning Worked Mechanistically**:
   - In short-trial `embed_tokens` autograd checks, `L_aux` pushed non-zero gradients into all `4` pre-`<opt>` `<think>` slots (`token_id=248068`), even when `h_decide` was detached (`h_opts`-only `L_aux` grads: `[0.089017, 0.048047, 0.074909, 0.195937]`).
   - On `RowColPreThinkAux_fromR2_1ep`, `AuxWorldModelHead` reached our lowest auxiliary loss and highest physics accuracy across all runs (**`aux_loss = 0.1661`**, **`corner_acc = 92.1%`**, **`empty_mae = 0.735`** vs `PureAux`'s `0.1736 / 91.0% / 0.742`).
   - Static 1-step `dev_full_512` cost on `RowColPreThinkAux_fromR2_1ep` dropped from `0.2337` (`STEP-0000` zero-shot prompt shift) to **`0.1239`** (`hit = 317/512 = 61.91%`, `late cost = 0.0364`) — the lowest static `dev512` teacher cost observed across any run in this repo.
   - `PureAux_fromR2_1ep` (native prompt, zero inference latency overhead) improved static `onpolicy_dev_256` from `0.1101 (161/256)` to **`0.1029 (165/256)`** and `dev_historical_256` to **`0.2642`**.

2. **Online 50-Seed Blind-Play (`BLIND_DEV50_SEEDS`) Did Not Surpass `DAgger_BL_R2` via Another Static Epoch on R2's Same 20k Mix**:
   - `DAgger_BL_R2_Full24_1ep` scored strongly on this fresh 50-seed cohort: **`mean = 3197.20`**, `median = 3230.0`, `corner_rate = 97.88%`, `terminal_corner = 48/50`, depth-3 teacher `mean_cost = 0.1386`.
   - **`PureAux_fromR2_1ep`**: `mean = 3058.88`, `median = 2792.0`, `std = 1981.02`, **`min/max = 484 / 9576`**, `<128 = 9/50`, `512+ = 9/50`, `corner = 95.60%`; paired vs R2: `22W–28L–0T`, `mean_diff = -138.32`, `95% CI = [-919.16, +633.36]`. Lowest overall miss rate (**`43.87%`**) and strong `middle` (`0.1200`) / `late` (`0.1287`) trace cost, offset by higher `early` trace cost (`0.1841` vs `0.1586`).
   - **`RowColPreThinkAux_fromR2_1ep`**: `mean = 3067.04`, `median = 2932.0`, lowest `std = 1841.49`, `min/max = 152 / 7660`, `<128 = 7/50`, highest **`256+ = 35/50 (70%)`** (vs `32/50` R2), `512+ = 7/50`, `corner = 95.32%`; paired vs R2: **`25W–25L–0T (50%)`**, **`median_diff = +2.0`**, `mean_diff = -130.16`, `95% CI = [-764.90, +495.39]`. Late-stage rollout teacher cost dropped dramatically (**`0.0846`**, `miss = 36.94%`, `sev >= 0.25 = 9.03%` vs R2 `0.1365`, `40.32%`, `16.65%`), while `middle` (`0.1469` vs `0.1267`) and `early` (`0.1665` vs `0.1586`) trace cost increased without new on-policy rollouts.

---

## 2. Architecture, Causal Token Ordering & Training Config

### 2.1 Token Sequence Order (`RowColPreThinkAux_fromR2_1ep`)

```text
<|fim_prefix|> + board (YAML) + cols (4 compact column strings)
  -> <|fim_middle|> + instructions
  -> <think> x 4 (id=248068, opt=OPT_NONE)
  -> [<|box_start|> "Slide <dir>" <|box_end|>]_{dir in legal}
  -> <|fim_suffix|> (<decide>)
```

Because Qwen3.5 is causal, placing `<think> x 4` before `<opt>` guarantees:
- Each `<think>` slot reads `board + cols + instructions` (never peeking at `<opt>`).
- Every `<opt>` representation `h_o` and `<decide>` representation `h_d` can attend to all 4 `<think>` slots.
- `AuxWorldModelHead` (`2*1024 -> 256 (SiLU) -> 5`) predicts `[empty_after/16, delta_empty/8, log1p(gain)/10, cost, corner_kept]` on `(h_decide, h_opt)` during training only (`aux_weight = 0.30`, `aux_lr = 3e-4`) and is completely omitted at checkpoint export.

### 2.2 Short-Trial Causal Gradient Proof (`short-trial-summary.json`)

| Check (on `mix_rows[0]`, `embed_tokens` output hook) | Slot 0 | Slot 1 | Slot 2 | Slot 3 |
| --- | --- | --- | --- | --- |
| `L_aux` only (`h_decide` + `h_opts`) grad norm | `0.109926` | `0.066072` | `0.085638` | `0.232485` |
| `L_aux` via `h_opts` only (`h_decide.detach()`) grad norm | `0.089017` | `0.048047` | `0.074909` | `0.195937` |

### 2.3 Training Runs Summary

| Arm | Prompt | Policy LRs (`head` / `adapter`) | Train Time | Final `aux_loss` | Final `corner_acc` | Final `empty_mae` | Reload Parity (`max_diff` / flips) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `PureAux_fromR2_1ep` | Native (`max_tok~155`) | `1.0e-5` / `2.5e-6` | `4380.2s` | `0.1736` | `90.98%` | `0.742` | `1.19e-7` / `0` |
| `RowColPreThinkAux_fromR2_1ep` | `rowcol_prethink4` (`max_tok=255`) | `1.5e-5` / `4.0e-6` | `5649.6s` | **`0.1661`** | **`92.05%`** | **`0.735`** | `1.19e-7` / `0` |

---

## 3. Static Dev & Physics Convergence

| Arm & Checkpoint | `dev512` Hit Rate | `dev512` Cost (E / M / L) | `dev512` Sev (`/416`) | `onp256` Hit Rate | `onp256` Cost | `hist256` Cost |
| --- | --- | --- | --- | --- | --- | --- |
| `PureAux` `STEP-0000` (=R2) | `310/512 (60.55%)` | `0.1432` | `19` | `161/256 (62.89%)` | `0.1101` | — |
| `PureAux` `step-0625` | `311/512 (60.74%)` | `0.1375` (`0.1637 / 0.1368 / 0.0778`) | `20` | `158/256 (61.72%)` | `0.1148` | — |
| `PureAux` `epoch-001` | `300/512 (58.59%)` | `0.1439` (`0.1752 / 0.1447 / 0.0690`) | `20` | **`165/256 (64.45%)`** | **`0.1029`** | **`0.2642`** |
| `RowColPreThinkAux` `STEP-0000` | `245/512 (47.85%)` | `0.2337` | `47` | `102/256 (39.84%)` | `0.2308` | — |
| `RowColPreThinkAux` `step-0625` | `311/512 (60.74%)` | `0.1272` (`0.1694 / 0.1126 / 0.0578`) | **`17`** | `151/256 (58.98%)` | `0.1271` | — |
| `RowColPreThinkAux` `epoch-001` | **`317/512 (61.91%)`** | **`0.1239`** (`0.1606 / 0.1248 / 0.0364`) | `19` | `155/256 (60.55%)` | `0.1223` | `0.2791` |

Parameter movement (`delta_norms_from_init` at `epoch-001`):
- `PureAux_fromR2_1ep`: `head=0.08742`, `adapter_all=0.13373` (`0_11=0.09132, 12_19=0.07690, 20_23=0.06027`)
- `RowColPreThinkAux_fromR2_1ep`: `head=0.21658`, `adapter_all=0.28631` (`0_11=0.21998, 12_19=0.15183, 20_23=0.10263`)

---

## 4. 50-Seed Independent Blind-Dev Gameplay (`BLIND_DEV50_SEEDS`)

All 3 arms ran deterministically on `BLIND_DEV50_SEEDS` (`3111279000–3111279049`, `cap=5000`, `target=2048`, merged FP32 `bs=30`, `canonBL`, single forward pass).

### 4.1 Rollout Summary & Latency

| Arm | Mean | Median | Std | Min / Max | `<128` | `128+` | `256+` | `512+` | Corner% | Term Corner | Gameplay Time (50g) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`DAgger_BL_R2_Full24_1ep`** | **`3197.20`** | **`3230.0`** | `1993.64` | `196 / 7444` | **`7`** | **`43`** | `32` | **`11`** | **`97.88%`** | **`48/50`** | **`675.4s`** (`52.1 ms/step`) |
| `PureAux_fromR2_1ep` | `3058.88` | `2792.0` | `1981.02` | **`484 / 9576`** | `9` | `41` | `31` | `9` | `95.60%` | `45/50` | `676.9s` (`53.8 ms/step`) |
| `RowColPreThinkAux_fromR2_1ep` | `3067.04` | `2932.0` | **`1841.49`** | `152 / 7660` | **`7`** | **`43`** | **`35`** | `7` | `95.32%` | `43/50` | `858.4s` (`68.0 ms/step`) |

### 4.2 Paired Bootstrap Comparisons (`n = 50`, `10,000` resamples, `seed = 20261124`)

| Comparison | Paired W–L–T | Mean Diff | Median Diff | 95% Bootstrap CI | Crosses Zero? |
| --- | --- | --- | --- | --- | --- |
| `PureAux_fromR2_1ep` vs `DAgger_BL_R2` | `22–28–0 (44%)` | `-138.32` | `-274.0` | `[-919.16, +633.36]` | Yes |
| `RowColPreThinkAux_fromR2_1ep` vs `DAgger_BL_R2` | `25–25–0 (50%)` | `-130.16` | **`+2.0`** | `[-764.90, +495.39]` | Yes |
| `RowColPreThinkAux_fromR2_1ep` vs `PureAux_fromR2_1ep` | `24–26–0 (48%)` | `+8.16` | `-110.0` | `[-726.17, +737.78]` | Yes |

### 4.3 Expectimax Depth-3 Teacher Trace Audit

| Arm | Moves Audited | All Miss% | All Cost | `Sev >= 0.25` | Early Cost | Middle Cost | Late Cost | Late Miss% / `Sev>=0.25` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`DAgger_BL_R2_Full24_1ep`** | `12,946` | `44.51%` | **`0.1386`** | **`16.96%`** | **`0.1586`** | `0.1267` | `0.1365` | `40.32%` / `16.65%` |
| `PureAux_fromR2_1ep` | `12,578` | **`43.87%`** | `0.1446` | `17.71%` | `0.1841` | **`0.1200`** | `0.1287` | `39.51%` / `15.05%` |
| `RowColPreThinkAux_fromR2_1ep` | `12,618` | `44.95%` | `0.1480` | `18.36%` | `0.1665` | `0.1469` | **`0.0846`** | **`36.94%`** / **`9.03%`** |

---

## 5. Diagnosis & Next-Step Recommendation

### Why Static Metrics Dropped to `0.1239` While 50-Seed Rollout Mean Stayed Near `~3060`
1. **Stale static dataset (`dagger-r2-mix-20000.jsonl`)**: Both arms trained an extra epoch on the exact same `20k` mixture collected under `R1` / `S0`, without collecting any on-policy states from the new `<think>`-augmented policy. That explains the split between static/late-game gains (`dev512 cost = 0.1239`, `late rollout cost = 0.0846`) and out-of-distribution `early`/`middle` compounding error (`middle rollout cost = 0.1469` vs `0.1267`).
2. **Pre-`<opt>` `<think>` cold-start shock (`STEP-0000 cost = 0.2337`)**: Inserting previously unseen `<think>` tokens right before `<opt>` caused a much larger initial distribution shock than post-`<opt>` `<|fim_suffix|>` pause tokens (`0.1540` in `RowColPause`), requiring much larger weight movement (`adapter delta = 0.286` vs `0.246`) in only 1 epoch.

### Concrete Next Steps
1. **Run 1 round of on-policy DAgger (`R3`) directly with `RowColPreThinkAux` (or `RowColPause`)**: Collect `8,000–10,000` rollouts generated *using the new prompt itself* (eliminating exposure bias in early/middle game), ideally relabeled by **Depth-4 Expectimax teacher**, and lower `aux_weight` (`0.10–0.15` instead of `0.30`) after epoch 1 so policy sharpness is preserved.
2. **If zero-overhead native prompt is required**: Keep `DAgger_BL_R2` (which still holds top `BLIND_DEV50` mean `3197.20` and `52.1 ms/step` latency) or pair `PureAux` (`aux_weight = 0.10–0.15`) directly with fresh Depth-4 teacher / PPO-GRPO on-policy rollouts rather than re-running a second pass over `R2` data.

---

## 6. Verification & Compliance Record

- **Seed Isolation**: `final_test_seeds_used = 0` strictly across all JSON/JSONL outputs (`BLIND_DEV50_SEEDS` has `0` overlap with sealed `final_test`, all `plan.json` splits, DAgger R1/R2, and `FRESH_DEV50_SEEDS`).
- **Audit (`audit.json`)**: `strict_json_files_checked = 23`, `strict_jsonl_files_checked = 165`, `gameplay_traces_verified = 150`, zero `*aux*` files in any checkpoint directory, `errors = []`, `passed = true`.
- **Workbench (`http://127.0.0.1:8768/channels`)**: Confirmed both `aux-prethink-r2-short-trial-20261127` and `aux-prethink-r2-20261127` reached `status = "completed"`, `phase = "completed"`.
