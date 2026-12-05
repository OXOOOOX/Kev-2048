# Running the native Kev training from a clone

For teacher calibration, isolated seed pools and larger board collection, see [PREPARATION.md](PREPARATION.md). The config-driven expanded experiment below consumes that verified data; the historical smoke/stock presets retain their original behavior.

This is real offline PyTorch training through the official upstream **Kev** API, not a hosted TypeSafe Jev call. It leaves the Qwen base and Kev LoRA frozen and trains a copy of the existing pointer head only. It changes no original weights, uses no search at gameplay inference, and writes a separate, officially reloadable checkpoint directory. The no-model validation command does not train.

## Setup

Use Python 3.12 or 3.13 (cloud verified with 3.12), Git, and a clean virtual environment. From the repository root:

```sh
python -m venv .venv
# POSIX: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
kev2048 verify-data
python -m unittest discover -s tests -p test_training_release.py
```

The rule and archived seeded-trace tests and 640-fixture digest/split verifier need no ML dependencies or network. For native commands, install PyTorch using its [official platform selector](https://pytorch.org/get-started/locally/) (CPU recommended for the historical comparison; Windows/NVIDIA users choose a CUDA wheel matching their driver). Then install the tested dependency snapshot and pinned Kev source:

```sh
python -m pip install -r requirements-native.txt
python -m pip install --no-deps "git+https://github.com/jaredpalmer/kev.git@65b1e763943ace53fd3a4aae00d8d08dbd849772"
python -c "import torch, kev; print(torch.__version__, torch.cuda.is_available())"
```

The cloud test used PyTorch 2.15.0+cpu, Transformers 5.24.0 and the other versions listed. The upstream checkout's dependency constraints differ from the cloud runtime, so the source install deliberately does not replace those versions. CPU smoke is verified. Windows CUDA is an opt-in FP32 path, and its results can differ numerically from CPU. If deterministic CUDA kernels or native parity reject it, use CPU; no precision switch happens automatically. Budget 8 GB free host RAM and approximately 2 GB disk for model assets. GPU memory needs depend on its runtime, not only on the size of the weight files.

## Pinned model downloads

From the repository root, the following downloads public files into a local gitignored directory. No training data, prompt, or new checkpoint is sent to the hub.

```sh
kev2048 fetch-assets --out assets
```

It resolves [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` and [jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b) revision `9a45d25eb2ab761841196625383fa1dff0e56c1e`. The command verifies model, adapter, tokenizer and released pointer hashes against pinned manifests. If one of those assets already exists locally, use its directory directly instead of downloading. The native commands are offline and expect the base snapshot's config, tokenizer, and safetensors; checkpoint directory with `head.pt`, `adapter_model.safetensors`, `adapter_config.json`, `tokenizer.json`, and `tokenizer_config.json`. Only use a trusted official or locally generated checkpoint.

## Genuine smoke, full preset, and a new game trace

```sh
kev2048 train --preset smoke --base assets/qwen-base --checkpoint assets/official-kev --out runs/smoke
kev2048 play --base assets/qwen-base --checkpoint runs/smoke/checkpoint --seed 202618 --cap 3 --out runs/smoke-game
kev2048 train --preset stock --base assets/qwen-base --checkpoint assets/official-kev --out runs/stock-from-released
```

The smoke uses 8 train and 8 dev boards, runs both optimization epochs, checks that pointer parameters moved, reloads the final checkpoint using official Kev, and writes legal probabilities/results. The play command invokes that actual checkpoint once per board, writes each move and its spawned tile, then writes final score, max tile, and terminal/cap. The Linux CPU release smoke completed both epochs and matched all eight official reload argmaxes (max probability error about 2.3e-6). Smoke has no gameplay or quality gate. A complete stock run fits 512 train and screens 128 disjoint dev boards; runtime depends on available compute. Change the new output directory name for each run; existing output paths are refused rather than overwritten.

For CUDA, append `--device cuda` to `train` and `play` commands. For Apple Silicon (macOS M-series), append `--device mps` (and optionally `--backend mlx` or `--backend auto` on `play` when `mlx-lm` is installed; `mlx` uses Metal `bf16`, whereas `--backend torch` keeps FP32). Development scoring, cache, training, and inference retain FP32 and ordered native legal argmax. Published numbers are CPU only.

The historical 512-board experiment started from an earlier privately generated V2 pointer, not directly from the official released pointer. This repo does not contain the historical checkpoint. If you have a separately authorized local copy of its checkpoint directory, run the same exact recipe with its path and a strict SHA check:

```sh
kev2048 train --preset stock --base assets/qwen-base --checkpoint assets/your-v2 --require-historical-init --out runs/stock-from-v2
```

A fresh clone using official weights genuinely executes the same fit but is **not** expected to reproduce the cloud V2→candidate outcomes. Its mathematical gate statistic is separated from eligibility for the historical protocol, and the artifact records which initialization it actually used. Torch/platform versions may change numerical results even with the exact V2 starting SHA.

## Reuse stock training features across runs

Pass the same `--feature-cache` directory to stock training commands. Use a fresh `--out` for each run:

```sh
kev2048 train --preset stock --device cuda --threads 2 --base assets/qwen-base --checkpoint assets/official-kev --feature-cache .cache/stock-training-features --out runs/stock-cached
```

The cache stores the frozen encoder's FP32 vector for the decision position and one vector per legal action for each of the 512 training boards. A second run can load those vectors from disk even when initialized with a different pointer head. Each run computes its own reference probabilities and checks eight cached boards against official Kev. Development features are computed after saving and hashing the new checkpoint.

The cache key includes the local base and adapter files, tokenizer, checked data, encoding implementation and settings, and device/runtime. Changes to those inputs create a new entry. Invalid or corrupted cache entries are rebuilt. `training_feature_cache` in `result.json` records the hit or miss, and the existing training encoding timer includes the lookup, parity check, and any encoding or write. The cache is optional, and `.cache/` is gitignored.

## Benchmark the Windows laptop (PowerShell)

After the setup and the one-time model download above, run from the cloned repository root. The full benchmark is offline. First confirm that PyTorch can see the NVIDIA GPU; if `cuda_available` is False, install a CUDA-enabled PyTorch build for your driver before attempting a comparison.

```powershell
python -c "import torch; print('torch', torch.__version__, 'cuda_build', torch.version.cuda, 'cuda_available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python tools/bench_training.py --preset smoke --threads 2 --repeats 2 --out runs/bench-smoke --dry-run
python tools/bench_training.py --preset smoke --threads 2 --repeats 2 --out runs/bench-smoke
```

Use AC power and the same laptop power profile. After smoke passes, use `--preset stock --out runs/bench-stock` for the 512-train/128-dev comparison. The output path must be new. You can pass `--base`, `--checkpoint` and `--data` if your files are elsewhere. The launcher uses the active Python environment, exactly the same initial head and data on CPU/CUDA, fixed thread settings, separate new output directories, and alternates the run order between repeats. Every run starts in a fresh process; OS file caches are not cleared.

Read `runs/bench-smoke/benchmark.json` for the median, per-run elapsed time, and speed ratio. The total includes imports, model loading, training, dev evaluation, checkpoint save and official reload. Each training result also times initial model load, feature encoding with the parity check, head optimization, checkpoint save, dev evaluation, and reload separately. CUDA is synchronized at phase boundaries so queued work is included in the phase that launched it. Use the stock result when judging training throughput; the tiny smoke run is more sensitive to startup. If CUDA fails or the inputs do not match, the script records the failing log and reports no speed ratio. It never silently changes precision or retries on CPU.

The [Windows CUDA run log](experiments/windows-cuda-2026-11-22.md) records measured smoke and stock timings on an RTX 3080 Laptop GPU, plus the paired gameplay and feature cache experiments.

## Apple Silicon (macOS M-series)

On Apple Silicon Macs (M1/M2/M3/M4/M5), install Python 3.12 or 3.13, install the standard macOS PyTorch wheel (which includes MPS support), then install `requirements-native.txt` and pinned `kev`:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m pip install torch
python -m pip install -r requirements-native.txt
python -m pip install --no-deps "git+https://github.com/jaredpalmer/kev.git@65b1e763943ace53fd3a4aae00d8d08dbd849772"
python -c "import torch, kev; print(torch.__version__, 'mps_available:', torch.backends.mps.is_available())"
```

Optional: for faster Metal (`bf16`) inference in `kev2048 play` and workbench instant play (since PyTorch MPS falls back to reference code for Qwen3.5 Gated DeltaNet layers), install `mlx-lm`:

```sh
python -m pip install mlx-lm
```

Verify MPS smoke training, CPU vs MPS benchmark, and fast vs FP32 inference:

```sh
kev2048 fetch-assets --out assets
kev2048 train --preset smoke --device mps --base assets/qwen-base --checkpoint assets/official-kev --out runs/smoke-mps
kev2048 play --device mps --backend torch --base assets/qwen-base --checkpoint runs/smoke-mps/checkpoint --seed 202618 --cap 5 --out runs/smoke-mps-game-fp32
kev2048 play --device mps --backend mlx --base assets/qwen-base --checkpoint runs/smoke-mps/checkpoint --seed 202618 --cap 5 --out runs/smoke-mps-game-mlx
python tools/bench_training.py --preset smoke --accelerator mps --threads 2 --repeats 2 --out runs/bench-smoke-mps
```

Notes for Apple Silicon:
- PyTorch MPS enables `torch.use_deterministic_algorithms(True, warn_only=True)` and records `deterministic_warn_only: true` plus `mps` metadata in the feature-cache key so MPS caches stay isolated from CPU/CUDA.
- Formal CUDA FP32 experiment baselines must never be mixed with MPS or MLX (`bf16`) runs.
- Unmerged multi-LoRA switching in `workbench/play_models.py` runs on `--device mps` via PyTorch (`--backend torch`).

## Protocol and limits

The 512/128 fixtures are synthetic reachable 2048 positions. Rewards are standard merge points; teacher labels are local depth-3-after-root expectimax heuristic values, not game scores. Fixtures are already labeled and verified by SHA; the clone does not need to download the teacher or relabel. The full historical source corpus, raw caches, model weights, and older experimentation remain cloud-side. Only this bounded, parameterized final experiment uses the bundled fixtures.

Stock fit: FP32, AdamW LR 8e-5 / decay .02, two epochs, batch 16, gradient cap 1, ties handled as summed mass over best set, plus 0.15 KL against frozen initial policy. No dev row goes through the model until the final head bytes are hashed. Official reload checks eight dev predictions and rechecks cached-head outputs for all dev boards. Run results contain paired hits, exact hits and raw teacher regret, plus separate crowded and difficulty slices. Gameplay uses the repository's independent Python 2048 rules. The capped score is not a natural loss, and best-set hit rates are not a measured chance of reaching 2048.

## Expanded training with early stopping

Run from the repository root after the prepared dataset reports `ready`:

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli experiment --config configs/round1-head-2000.json --out runs/round1-head-2000-20261123
# Resume an interrupted run with identical inputs, code, runtime and configuration:
.\.venv\Scripts\python.exe -m kev2048_release.cli experiment --config configs/round1-head-2000.json --out runs/round1-head-2000-20261123 --resume
```

The supplied configuration trains on the exact 2,000-board subset and evaluates the fixed 2,000-board development set every epoch. It starts four independent heads from the pinned official Kev weights: learning rates `8e-5 / 3e-4` crossed with KL weights `.03 / .15`. Qwen and LoRA remain frozen. AdamW uses decay `.02`, batch size `64`, gradient cap `1`, FP32 and at most `30` epochs. The objective is negative log summed probability over the teacher's best-action set plus `KL(initial policy || current policy)`; temperature stays `1.0`.

Epoch 0 is the unchanged baseline. Every complete epoch records train/development teacher loss, total loss, best-set hits, regret and stage/crowding/source slices. The saved best head always has the smallest development teacher loss, including epoch 0 as a possible fallback. Early stopping counts three consecutive epochs without a relative loss improvement of at least `0.5%` from the last significant-improvement anchor. Small improvements can accumulate toward that threshold. The best-head comparison is independent of the patience counter.

The first run encodes all 8,000 master training boards and 2,000 development boards, storing checksummed FP32 feature shards under `.cache/expanded-training-features/`. Extraction observes the head inputs during each actual official `model.probs` call using a temporary, read-only hook. This preserves Qwen3.5's serving prefix/cache path: full-row encoding can have slightly different FP32 rounding that a trained head amplifies beyond the `1e-5` tolerance. Evaluation, references and epoch selection use the official single-board pointer arithmetic; training gradients use mini-batches.

The 2,000 subset selects master features by exact row identity. Future full-data experiments can reuse the same master cache by selecting `train.jsonl` in a new configuration and output directory. Data, extraction implementation, encoder, tokenizer or runtime changes invalidate cache identity. Cold writes are read back bit-for-bit; both cold and warm paths check sampled predictions against native Kev. Old full-row caches occupy a separate identity and are not used by the expanded official-path extractor.

Each trial writes `history.json`, `learning-curves.csv`, `dev-predictions.json`, a separate official `checkpoint/`, and `result.json`. Epoch-boundary optimizer/head states are versioned under `states/`; `state.json` points atomically to the latest verified state. A timed-out partial epoch rolls back to the last completed epoch. Explicit resume checks identity and checksums, skips completed trials and does not restart an early-stopped trial. A completed resume validates evidence without retraining. Global and per-trial `progress.jsonl`/`status.json` provide live progress.

After completion, `python tools/plot_experiment.py --run runs/round1-head-2000-20261123` renders `learning-curves.png` and `.svg` from the saved histories. This optional report command requires Matplotlib; training and CSV output do not.

Every saved checkpoint is reloaded through official Kev. All development predictions must preserve legal argmax and stay within `1e-5` probability error; sampled native encoder predictions are also checked. The preparation budget ledger includes this experiment, with a per-invocation four-hour limit and the shared 16-hour preparation/training/development ceiling. Configuration and implementation changes require a new experiment directory.

This command ranks the four heads by board-development loss and nominates two for the planned gameplay development comparison. It consumes neither gameplay-development seeds nor the final 500 test seeds. Its hit rate is agreement with teacher labels, not a 2048 gameplay success rate.

## Paired gameplay development evaluation

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli evaluate-gameplay --config configs/gameplay-head-2000.json --out runs/gameplay-dev-head2000-20261123
.\.venv\Scripts\python.exe -m kev2048_release.cli evaluate-gameplay --config configs/gameplay-head-2000.json --out runs/gameplay-dev-head2000-20261123 --resume
```

This entry point compares the two selected heads with the pinned official baseline on all 100 reserved `gameplay_dev` seeds, with a fixed first-30 screening summary. All three arms continue through 100 games. It rejects overlap with training, board-development, teacher-calibration or final-test seeds. The 500 final seeds are not executed. Each game stops at its first 2048 tile, natural terminal state, or 5,000 moves; capped games remain in the denominator. Model errors are separate events and never count as ordinary losses.

Every checkpoint is fully reloaded through Kev and checked against fixed official-path features. A batch-8 diagnostic compares probabilities and legal argmax for all three heads. Gameplay uses the official prefix serving path at FP32 and temperature 1: full-row batching can change rounding when padding groups change after interruption. Identical-board features may be reused across the verified identical frozen encoders, while each model has its own pointer head and independent game/RNG. The reported policy time apportions shared encoder work and is not an independent latency benchmark of the three models.

Every move saves the board, legal probabilities, selected argmax, deterministic spawn, score and stop state, and flushes to disk. Resume replays these moves to restore both game and RNG. An incomplete trailing line is backed up before recovery; complete corrupted lines, altered identities and damaged completed results are rejected. Completed games are verified and skipped. `--seconds 180` can impose a short operational budget for a stop/resume test without changing model or seed identity; a later `--resume` uses the configured limit. All compute time is charged to the shared preparation/development budget.

### Reuse the official arm in a later comparison

A fresh `evaluate-gameplay` looks for a completed comparison next to its output and in the project’s `runs/` folder. It can copy all 100 official move logs when the ordered development and screening seeds, official checkpoint and encoder hashes, stopping rules, inference settings, implementation and CUDA environment agree. The official files in the source stay in their original run. The new run records the source comparison and move hashes in `baseline-reuse.json` and replays each copied log before accepting it.

Use a new output directory and point `--config` at the next candidate experiment. Use `--baseline-from runs/gameplay-dev-head2000-20261123` to require that specific source after it completes, or `--fresh-baseline` to run a fresh official arm. With a verified import, only the two candidate arms play games. All three models still undergo the existing inference consistency checks, and the official model provides their frozen encoder. The report includes the 100 imported official games in the 300-game paired comparison. Their inference times come from the source run. Resume uses the copies in the new output even if the source later moves.

The report ranks models by 2048, then 1024, then 512 arrival count, then median score at stopping. It includes Wilson 95% intervals, low-tail scores and paired seed comparisons. The same seed does not guarantee identical random spawns after trajectories diverge, because legal empty-cell counts affect RNG consumption. Development estimates guide model selection and do not constitute the final 500-game acceptance test.

Completed resumes validate persisted statistics after JSON key normalization. This compatibility layer preserves the fingerprinted inference source and verifies the full 300-episode seed coverage, trajectory hashes, checkpoint identity and summary without rewriting the result. Partial resumes continue through the original runner.

The completed 2,000-board gameplay comparison selected LR `8e-5`, KL `.15` by the prescribed ranking. `configs/round2-head-8000.json` selects the complete master training set and this single trial, retaining official initialization and the fixed development set. Use a new experiment output directory. See [the gameplay report](experiments/gameplay-head2000-2026-11-23.md) for the limited statistical evidence and the expansion decision; no final-test seeds were used.

## Staged evaluation with existing reference games

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli evaluate-staged-gameplay --config configs/gameplay-head-8000-staged.json --out runs/gameplay-dev-head8000-staged-20261123
# Explicitly resume this same candidate, code, environment and reference evidence:
.\.venv\Scripts\python.exe -m kev2048_release.cli evaluate-staged-gameplay --config configs/gameplay-head-8000-staged.json --out runs/gameplay-dev-head8000-staged-20261123 --resume
```

This entry point reads the completed official and both 2k arms from `reference_run` and evaluates only the explicitly selected 8k finalist. It verifies all old trajectories, checkpoint hashes and source evidence, then requires the same frozen encoder, runtime, prompt, native serving path and probe data. An official model is loaded for encoder/probe validation; no official or 2k gameplay is rerun.

The first stage is exactly the first 30 reserved development seeds. The candidate must strictly exceed the strongest reference on those same seeds by the ordered tuple `(2048 count, 1024 count, 512 count, median score)`. Ties do not expand. The current threshold is `(0, 0, 2, 1548)` from the 2k/KL .03 arm; the full-100 ranking is not used at the 30-seed gate. The decision and first-30 result hashes are saved before any later seed is created. If the gate passes, only the remaining 70 seeds run, keeping the initial 30 unchanged. Otherwise the run completes as `screened_out_30`.

Reports distinguish newly evaluated candidate games from reused reference games: 30 new plus 90 reused after screening, or 100 new plus 300 reused after expansion. These are adaptive development comparisons, not final acceptance. Final-test seeds are never scheduled. `--seconds` can stop the operational budget without changing the gate or seed identity. Completed resumes only verify; missing evidence or a damaged report cannot trigger replacement gameplay, and a verification timeout cannot overwrite the completed result.

## Round 3 training improvement

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli improve --config configs/round3-improve.json --out runs/round3-improve-20261123
.\.venv\Scripts\python.exe -m kev2048_release.cli improve --config configs/round3-improve.json --out runs/round3-improve-20261123 --resume
.\.venv\Scripts\python.exe tools/plot_experiment.py --run runs/round3-improve-20261123
```

The improvement run reuses the 8k train and 2k development feature shards after checking their identity and official inference parity. It fits two diagnostics on 256 distinct training episodes, then compares longer optimization, 50/35/15 stage weighting, and an additional expected teacher action cost. Checkpoints are chosen by each recipe's development objective without KL. The common screening metric is the stage-weighted mean normalized teacher cost of the chosen action. The gate compares that metric and the three stage guards against the verified 2k/KL .15 head.

If no head qualifies and the fitting gate permits, a 32-update LoRA pilot measures CUDA BF16 training and official FP32 reload. The measured projection determines whether to run one or two matched epochs against a head-only control. Four hours is a planning target. The shared preparation and development ledger sets the execution limit. The run saves completed epochs, timing and selection decisions under the specified output directory. Explicit resume checks those inputs and reuses completed work.

At most one qualifying candidate plays reserved development seeds. The existing three reference arms are read from the original comparison. The fixed 30-game screen and strict expansion rule are unchanged. The final 500 test seeds remain reserved. See `selection.json` for the board gate, `lora-decision.json` and `lora-result.json` for the LoRA decision, and `gameplay/result.json` if the selected candidate reaches gameplay.

## Matched training with boards from the current policy

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli correction --config configs/round5-current-kev-2000.json --out runs/round5-current-kev-2000-20261123
.\.venv\Scripts\python.exe -m kev2048_release.cli correction --config configs/round5-current-kev-2000.json --out runs/round5-current-kev-2000-20261123 --resume
```

The verified 2k/KL .15 head plays on a separate fixed pool of training seeds. The teacher scores the visited early and middle boards for sample selection. The comparison replaces up to 200 of the original 2,000 boards at the same stages, reserving half of the replacements for large mistakes. It keeps the original stage counts and the late-stage examples. `training-data/` holds the trajectories, label provenance and the exact mixed set.

Training starts from the official head with the original 2k recipe. It reads the original FP32 cache for retained boards and encodes the replacement boards through the native single-board path. The shared preparation ledger tracks computation. An explicit resume verifies saved inputs, reuses completed collection episodes, and resumes from a complete training epoch where available.

A candidate must first pass the original fixed-board cost and stage checks. The quick gameplay screen then runs only the first 10 development seeds. It stops there if the candidate reaches no 512 tile, its median score is strictly below 80% of the old 2k/KL .15 median, and it loses at least 8 matched games by score. Otherwise it adds the remaining 20 screening games. The original strict 30-game improvement rule controls expansion to 100. Official and both 2k reference trajectories are reused. Training collection and new development games are accounted for separately. The final 500 test seeds remain reserved.

## Round 6 development games and action-order training

Run the two stages in sequence. They share the preparation and development budget. Add `--resume` to the corresponding command to continue the same output.

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli round6-b18 --config configs/round6-order.json --out runs/round6-b18-20261123
.\.venv\Scripts\python.exe -m kev2048_release.cli round6-order --config configs/round6-order.json --b18-run runs/round6-b18-20261123 --out runs/round6-order-20261123
```

The first command exports the actual epoch 18 state from the 8k stage-weighted trial, verifies it against 2,000 cached boards and 32 native probes, and runs the one approved exception to the 10% board-improvement threshold. It reuses the official and both 2k game logs and plays only the new candidate at the fixed 10, 30 and 100 development milestones.

The second command trains on the original 2,000 boards for 22 epochs. Each board is presented in original and reversed legal-action order 11 times each. The encoder runs once per new presentation to build order-specific features. The archived control supplies the corresponding original-order epoch states. Both arms are screened at epochs 6, 10, 14, 18 and 22 by stage guards and weighted teacher cost. A separate panel of 192 boards covers the original order, reversal and a one-position left rotation. Formal gameplay uses the usual single-pass original order.

`epoch-comparison.json` records every permitted epoch, `order-panel.json` reports per-direction choices and flips, and `selection.json` identifies a qualifying head. When no epoch meets all three stage guards, epoch 22 is exported for a matched diagnostic. The 100-game incumbent decision is in `result.json`. Both commands use the development seed pool and reserve the final 500 test seeds.

## Nested training sizes and paired 256 reach rates

```powershell
.\.venv\Scripts\python.exe -m kev2048_release.cli round7-scale --config configs/round7-scale.json --out runs/round7-scale-20261123
```

The command can start from an empty directory or its prepared `data/` folder. Add `--resume` to continue an existing run or verify its completed evidence. Each of the 1,000, 2,000, 4,000, 6,000 and 8,000 board sets is a prefix of the same ordering. Every 1,000 boards contain 300 early, 300 middle and 400 late positions, including four teacher-identified mistakes at a maximum tile of 64 and four at 128 from separate training-seed games. The original 8k encoder cache serves the retained boards. The independent additions are encoded once across the ladder.

Each head starts from the official weights and uses the same normal-order recipe and fixed 2,000-board development set. All five play the same first ten complete development games. At least eight 128s and four 256s advance an arm to 30 games. At least 26 and 15 respectively advance it to 100. The 100-game stage goal requires at least 80 reaching 128 and 51 reaching 256. Larger tiles and score are also recorded. Official, original 2k and B18 references reuse their existing games. Final test seeds remain reserved.

The primary result in `growth.json` is the increase in 256 reach rate in percentage points per 1,000 additional training boards. For each adjacent pair it also records the relative change and the seed IDs gaining or losing that milestone. Each comparison uses identical seeds and its own denominator.

## Round 21: five-epoch LoRA and head-only comparison

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_round21_lora -v
.\.venv\Scripts\python.exe -B -u -m kev2048_release.round21_lora --out runs/round21-lora-fp32-4k-20261124 --phase run
```

Both arms start from the actual R17 seed `96730100` epoch-50 head and the same official adapter. They train on the unchanged R14 4,000 boards for five epochs, 1,250 optimizer updates, using ordinary teacher best-action-set cross entropy, no KL, no action-cost term and no replay weighting. The head learning rate is `2e-5`; the LoRA arm additionally updates all existing rank-16 adapters at `1e-5`. Both use fresh AdamW, effective batch 16, disabled dropout and CUDA FP32 with TF32 disabled.

The pilot verifies gradients, native batch semantics and cached/live one-step agreement before training. The head arm builds a new unmerged FP32 feature cache, bound to the current encoder and runtime; the LoRA arm always recomputes features. Every epoch records the fixed 256-board development panel and a 512-board training monitor, including the 103 audited hard boards. The fixed fifth-epoch endpoints receive a full-training-set read and an official merged FP32 single-board development-panel read. These are exploratory fixed-board results, with no automatic gameplay promotion and no use of the final 500 test seeds.

The same command resumes the existing run from the last complete 25-step checkpoint, including Adam state. A two-slot atomic resume pointer protects the last valid checkpoint. `configuration.json`, `pilot.json`, `execution.json`, per-epoch checkpoints, predictions and `result.json` retain the comparison evidence. See [the R21 experiment record](experiments/round21-lora-4k-2026-11-24.md) for the discarded BF16 pilot and measured results.

## Round 22: lower LoRA learning rate with reused head controls

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_round22_lora_lr -v
.\.venv\Scripts\python.exe -B -u -m kev2048_release.round22_lora_lr --out runs/round22-lora-low-lr-4k-20261124
.\.venv\Scripts\python.exe -B tools/analyze_round22.py --run runs/round22-lora-low-lr-4k-20261124 --plot experiments/results/round22-lora-learning-curves.png
```

R22 starts from the same common initialization as the completed R21 FP32 run. It lowers only the LoRA learning rate from `1e-5` to `2e-6` and observes three complete epochs (750 updates, 12,000 board presentations). The head learning rate remains `2e-5`; the same 4,000 boards, ordinary teacher loss, batch 16, shuffle seed, optimizer recipe, dropout and FP32 execution remain fixed. LoRA features are recomputed at each update.

The archived R21 head and original-LR LoRA results at epochs 1–3 are reused without retraining. Every new epoch records the same 512 training-monitor boards and 256 development boards. The matched epoch-three head's full-4k statistic is computed cheaply from its saved head and the verified original feature cache. Only the new LoRA endpoint receives a native merged single-board check; no repeated per-epoch model replay or full regression suite is scheduled. Same-command resume preserves Adam state and rejects a checkpoint with the old learning rate. A separate output directory and bound input hashes protect the R21 references.

These are exploratory fixed-board comparisons, with no new gameplay, no automatic model promotion and no use of the final 500 test seeds. See [the R22 experiment record](experiments/round22-lora-low-lr-4k-2026-11-24.md) for measured results and interpretation.

## Round 23: last-four-layer LoRA with conditional continuation

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_round23_scope -v
.\.venv\Scripts\python.exe -B -u -m kev2048_release.round23_last4 --out runs/round23-last4-lora-4k-20261124
.\.venv\Scripts\python.exe -B tools/analyze_round23.py --run runs/round23-last4-lora-4k-20261124 --plot experiments/results/round23-lora-learning-curves.png
```

R23 keeps the same common initialization, 4,000 boards, ordinary teacher loss, seed, FP32 runtime and learning rates (`2e-6` LoRA, `2e-5` head). Only existing LoRA parameters in layers 20–23 and the head are trainable (2,328,576 parameters). Earlier adapters remain active, frozen and present in every export. R21 head epochs 1–5 and R22 full-LoRA epochs 1–3 are reused as matched controls; no full-LoRA epoch 4–5 at this learning rate is invented or rerun.

The first three epochs are unconditional. A preregistered gate checks canonical development cost and severe mistakes, with overall and maximum-tile-64 baseline guards, then allows improvement or stability. It seals the decision after update 750 before any further update. A passing run continues from the same Adam state to fixed epoch five; otherwise epoch three is the endpoint. Same-command resume validates parameter names/order, scope, learning rates, input hashes and the sealed gate. Every epoch checks the frozen adapter tensors. Only the terminal checkpoint gets full-training-set and native single-board reads. Three focused tests replace the full regression suite. Final test seeds and gameplay remain unused. The exact gate and results are in [the R23 experiment record](experiments/round23-last4-lora-4k-2026-11-24.md).
