"""P2 ExIt / DAgger-R3 driver:
On-policy high-tile collection from RL champion -> D4-leakage-free multi-depth (depth-3 early/mid + depth-4 late)
Expectimax relabeling -> Champion-KL-anchored Full24 LoRA + training-only AuxWorldModelHead (zero inference cost)
-> RL_VAL(30) selection + 150-seed cross-cohort blind replication.
Strict native prompt, canonBL frame, CUDA FP32 deterministic, final_test_seeds_used=0.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan
from ..data import digest, read, write
from ..game import d4, flatten, legal, nested
from ..prepared_data import stage_for
from ..teacher import Teacher, labels as teacher_labels
from ..training_progress import TrainingProgress
from .aux_prethink_r2 import BLIND_DEV50_SEEDS, DEFAULT_PLAN_DIR
from .aux_rowcol_ablation import (
    AuxWorldModelHead,
    _configure_runtime,
    compute_aux_loss,
    compute_aux_slide_targets,
    live_hidden_and_logits,
)
from .canonical_d4 import DIRECTIONS, canonicalize_board_bl, canonicalize_row_bl, inverse_action
from .continue30 import BASE_DIR, _collect_environment
from .dagger_bl import (
    DAGGER_DEV_SEEDS,
    DAGGER_R2_DEV_SEEDS,
    DAGGER_R2_TRAIN_SEEDS,
    DAGGER_TRAIN_SEEDS,
    EXPECTED_BASE_SHA256,
    FRESH_DEV50_SEEDS,
    TEACHER_DIR,
    _trace_teacher_stage_metrics,
)
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP, compute_row_objective_p2
from .explore_8h_p3 import FINAL_TEST_IDENTITY
from .explore_ab import (
    ENCODE_BATCH_FAST_FP32,
    INFER_BATCH_GAMEPLAY,
    _check_disk_free,
    _play_arm_over_seeds_ab,
)
from .final_test_500 import compute_paired_final_stats, compute_rich_arm_stats
from .full24_lora import (
    _evaluate_live_split,
    _partition_trainable_parameters,
    _resolve_init_ckpt,
    lr_multiplier_full24,
    save_full24_lora_checkpoint,
)
from .gameplay_eval import GAME_CAP
from .metrics import evaluate_predictions
from .models import load_arm_checkpoint
from .online_rl_grpo import (
    DEFAULT_ITER4_CKPT,
    RL_BLIND_DEV50_SEEDS,
    RL_TRAIN_SEEDS,
    RL_VAL_SEEDS,
    SHORT_VAL_SEEDS,
    _val_corner_rate,
    assert_all_dropout_zero,
    verify_checkpoint_reload_parity,
)
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .rl_grpo_v2 import HIST_REP150_BLIND50, HIST_REP150_FRESH50
from .rl_replication_150 import (
    HIST_BLIND50_GAMES,
    HIST_FRESH50_GAMES,
    HIST_RL_BLIND50_GAMES,
    aggregate_teacher_stage_metrics,
    compute_rich_stats_multi_root,
    load_verified_historical_episodes,
)
from .trainer import BETAS, EPS, GRAD_CLIP, WEIGHT_DECAY, _append_jsonl, _write_jsonl_atomic, now_iso

PROTOCOL_ID = "p2-exit-dagger-r3-v1"
TRIAL_LABEL = "P2_ExIt_DAggerR3_AuxWM"
TRAIN_SEED = 96730801

EXIT_R3_TRAIN_SEEDS: list[int] = list(range(3111310000, 3111310150))
EXIT_R3_DEV_SEEDS: list[int] = list(range(3111318000, 3111318012))

DEFAULT_REPLAY_SOURCE = Path("runs/explore-ab-20261125/data/canon-train-20000.jsonl")
DEFAULT_DEV512_PATH = Path("runs/explore-ab-20261125/data/canon-dev-full-512.jsonl")
DEFAULT_HIST256_PATH = Path("runs/explore-ab-20261125/data/canon-dev-historical-256.jsonl")

NEW_STAGE_QUOTAS: dict[str, int] = {"early": 2500, "middle": 4500, "late": 5000}
REPLAY_STAGE_QUOTAS: dict[str, int] = {"early": 2500, "middle": 2500, "late": 3000}


def _snapshot_p2_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.exit_dagger_r3", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def verify_p2_seed_isolation(
    train_seeds: list[int],
    dev_seeds: list[int],
    val_seeds: list[int],
    *,
    plan_dir: Path = DEFAULT_PLAN_DIR,
) -> dict[str, Any]:
    """Verify P2 train/dev/val seeds are pairwise disjoint and 0-overlap with final_test and all prior runs."""
    plan = load_plan(plan_dir)
    final_seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(final_seeds) != 500 or identity(final_seeds) != FINAL_TEST_IDENTITY:
        raise RuntimeError("Sealed final_test split verification failed")

    t_set = {int(s) for s in train_seeds}
    d_set = {int(s) for s in dev_seeds}
    v_set = {int(s) for s in val_seeds}
    if len(t_set) != len(train_seeds) or len(d_set) != len(dev_seeds) or len(v_set) != len(val_seeds):
        raise RuntimeError("Duplicate seeds detected in P2 splits")
    if t_set & d_set or t_set & v_set or d_set & v_set:
        raise RuntimeError("Overlap among P2 train/dev/val seed pools")

    new_all = t_set | d_set
    all_used = new_all | v_set
    if all_used & set(final_seeds):
        raise RuntimeError("Forbidden overlap with sealed final_test seeds")

    for split_name, split_vals in plan["seeds"].items():
        if split_name == "final_test":
            continue
        if new_all & {int(s) for s in split_vals}:
            raise RuntimeError(f"P2 collection seeds overlap plan split {split_name}")

    prior_pools = {
        "DAGGER_TRAIN_SEEDS": DAGGER_TRAIN_SEEDS,
        "DAGGER_DEV_SEEDS": DAGGER_DEV_SEEDS,
        "DAGGER_R2_TRAIN_SEEDS": DAGGER_R2_TRAIN_SEEDS,
        "DAGGER_R2_DEV_SEEDS": DAGGER_R2_DEV_SEEDS,
        "FRESH_DEV50_SEEDS": FRESH_DEV50_SEEDS,
        "BLIND_DEV50_SEEDS": BLIND_DEV50_SEEDS,
        "RL_TRAIN_SEEDS": RL_TRAIN_SEEDS,
        "RL_BLIND_DEV50_SEEDS": RL_BLIND_DEV50_SEEDS,
    }
    for pname, pvals in prior_pools.items():
        if new_all & {int(s) for s in pvals}:
            raise RuntimeError(f"P2 collection seeds overlap prior cohort {pname}")

    return {
        "final_test_identity": FINAL_TEST_IDENTITY,
        "final_test_count": len(final_seeds),
        "p2_train_seed_count": len(train_seeds),
        "p2_dev_seed_count": len(dev_seeds),
        "p2_val_seed_count": len(val_seeds),
        "overlap_with_final_test": 0,
        "overlap_with_prior_cohorts": 0,
        "final_test_seeds_used": 0,
    }


def _d4_key(board: list[list[int]] | tuple[int, ...]) -> tuple[int, ...]:
    flat = tuple(int(v) for v in board) if isinstance(board[0], int) else flatten(board)
    return d4(flat)


def extract_unique_boards_from_traces(
    episodes: list[dict[str, Any]],
    games_dir: Path,
    *,
    forbidden_d4: set[tuple[int, ...]],
) -> list[dict[str, Any]]:
    """Extract unique, >=2-legal-move boards in canonBL frame from gameplay traces, strictly excluding forbidden D4 keys."""
    seen: set[tuple[int, ...]] = set(forbidden_d4)
    extracted: list[dict[str, Any]] = []
    for ep in episodes:
        tp = games_dir / ep["trace_rel"]
        for rec in _strict_parse_jsonl(tp):
            raw_board = rec["before"]
            flat = flatten(raw_board)
            orig_legal = list(legal(flat))
            if len(orig_legal) < 2:
                continue
            dk = d4(flat)
            if dk in seen:
                continue
            seen.add(dk)
            canon_board, tid = canonicalize_board_bl(raw_board)
            orig_set = set(orig_legal)
            canon_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
            canon_flat = flatten(canon_board)
            mx = max(canon_flat)
            extracted.append(
                {
                    "board": canon_board,
                    "valid_moves": canon_valid,
                    "d4_key": dk,
                    "stage": stage_for(canon_flat),
                    "max_tile": int(mx),
                    "empty_cells": int(sum(1 for v in canon_flat if v == 0)),
                    "source_seed": int(ep["seed"]),
                    "source_turn": int(rec.get("step", rec.get("turn", -1))),
                    "source_action_orig": str(rec.get("chosen_action", rec.get("action", ""))),
                }
            )
    return extracted


def select_stage_balanced_candidates(
    candidates: list[dict[str, Any]],
    quotas: dict[str, int],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Select unbiased stage-balanced rows up to quotas; top up shortfalls from remaining unique boards."""
    rng = random.Random(seed)
    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_stage[str(row["stage"])].append(row)
    for st in by_stage:
        rng.shuffle(by_stage[st])

    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    target_total = sum(int(v) for v in quotas.values())

    for st in ("late", "middle", "early"):
        q = int(quotas.get(st, 0))
        pool = by_stage.get(st, [])
        take = min(len(pool), q)
        selected.extend(pool[:take])
        leftovers.extend(pool[take:])

    rem = target_total - len(selected)
    if rem > 0 and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[:rem])
    return selected


def label_candidates_multidepth(
    candidates: list[dict[str, Any]],
    *,
    teacher_dir: Path = TEACHER_DIR,
    late_depth: int = 4,
    source_policy: str = "p2_exit_r3_onpolicy",
    watch: TrainingProgress | None = None,
    stage_label: str = "p2-teacher-label",
) -> list[dict[str, Any]]:
    """Relabel canonBL boards using depth-3 for early/middle and depth-4 for late (max_tile >= 256)."""
    t3 = Teacher(teacher_dir, depth=3)
    t_late = Teacher(teacher_dir, depth=late_depth) if late_depth != 3 else t3

    labeled: list[dict[str, Any]] = []
    total = len(candidates)
    for idx, item in enumerate(candidates, start=1):
        canon_board = item["board"]
        canon_flat = flatten(canon_board)
        use_late = int(item.get("max_tile", max(canon_flat))) >= 256
        teacher = t_late if use_late else t3
        depth_used = late_depth if use_late else 3
        vals = teacher.values(canon_flat)
        best_act, best_set, tol = teacher_labels(vals)
        valid_moves = list(legal(canon_flat))
        if valid_moves != item["valid_moves"]:
            raise RuntimeError(f"Legal moves mismatch on candidate {idx}: {valid_moves} vs {item['valid_moves']}")
        labeled.append(
            {
                "row_id": f"{source_policy}:{idx:06d}",
                "board": canon_board,
                "board_sha256": identity({"board": canon_board}),
                "valid_moves": valid_moves,
                "action_values": {m: float(vals[m]) for m in valid_moves},
                "action": best_act,
                "best_actions": best_set,
                "tie_tolerance": float(tol),
                "teacher_depth": int(depth_used),
                "stage": str(item["stage"]),
                "max_tile": int(item["max_tile"]),
                "empty_cells": int(item["empty_cells"]),
                "source_policy": source_policy,
                "episode_seed": int(item.get("source_seed", -1)),
                "ply": int(item.get("source_turn", -1)),
                "source_seed": int(item.get("source_seed", -1)),
                "source_turn": int(item.get("source_turn", -1)),
            }
        )
        if watch is not None and (idx % 256 == 0 or idx == total):
            watch.emit_teacher_labeling(step=idx, total=total, stage=stage_label)
    return labeled


@torch.no_grad()
def extract_champion_anchor_probs(
    ckpt_dir: Path,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 32,
    watch: TrainingProgress | None = None,
) -> list[dict[str, Any]]:
    """Compute merged FP32 anchor probabilities of the champion checkpoint on all mix rows."""
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=True)
    fit.no_dropout(reloaded.model)
    reloaded.model.eval().requires_grad_(False)
    out: list[dict[str, Any]] = []
    n = len(rows)
    try:
        done = 0
        for start in range(0, n, batch_size * 8):
            chunk = rows[start : start + batch_size * 8]
            preds = reloaded.predict_rows(chunk, batch_size=batch_size)
            for row, pred in zip(chunk, preds, strict=True):
                out.append(
                    {
                        "row_id": row["row_id"],
                        "valid_moves": row["valid_moves"],
                        "probabilities": [float(v) for v in pred["probabilities"]],
                    }
                )
            done += len(chunk)
            if watch is not None:
                watch.emit_cache(split="champion-anchor-probs", done=done, total=n)
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()
    return out


def train_exit_r3_with_aux(
    *,
    run_root: Path,
    init_ckpt: Path,
    mix_rows: list[dict[str, Any]],
    anchor_probs: list[list[float]],
    dev512_rows: list[dict[str, Any]],
    onpolicy_dev_rows: list[dict[str, Any]],
    batch_size: int,
    microbatch: int,
    head_lr: float,
    adapter_lr: float,
    aux_lr: float,
    aux_weight: float,
    kl_anchor_weight: float,
    mid_eval_step: int,
    trial_label: str = TRIAL_LABEL,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Train 1 epoch of Champion-KL-anchored Full24 LoRA + training-only AuxWorldModelHead (discarded on export)."""
    tok, model, meta = improve_lora._unmerged(BASE_DIR, init_ckpt)
    aux_head = AuxWorldModelHead(hidden_dim=1024, mlp_dim=256).to("cuda", dtype=torch.float32)

    objective_cfg = {
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "quad_cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": float(kl_anchor_weight),
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
    }

    try:
        fit.no_dropout(model)
        dropout_checked = assert_all_dropout_zero(model)
        parts = _partition_trainable_parameters(model)
        model.requires_grad_(False)
        for p in parts["head_params"] + parts["adapter_params"]:
            p.requires_grad_(True)
        aux_params = list(aux_head.parameters())
        policy_params = parts["head_params"] + parts["adapter_params"]
        all_params = policy_params + aux_params

        opt = torch.optim.AdamW(
            [
                {"params": parts["head_params"], "lr": head_lr},
                {"params": parts["adapter_params"], "lr": adapter_lr},
                {"params": aux_params, "lr": aux_lr},
            ],
            betas=BETAS,
            eps=EPS,
            weight_decay=WEIGHT_DECAY,
        )

        n_rows = (len(mix_rows) // batch_size) * batch_size
        total_steps = max(1, n_rows // batch_size)
        encoded_mix = [native.record(tok, model, r) for r in mix_rows[:n_rows]]
        aux_targets_all = [compute_aux_slide_targets(r) for r in mix_rows[:n_rows]]
        encoded_dev512 = [native.record(tok, model, r) for r in dev512_rows]
        encoded_onp = [native.record(tok, model, r) for r in onpolicy_dev_rows]

        def eval_static(tag: str) -> dict[str, Any]:
            model.eval()
            p512 = _evaluate_live_split(
                model,
                tok,
                dev512_rows,
                encoded=encoded_dev512,
                batch_size=ENCODE_BATCH_FAST_FP32,
                run_id=run_root.name,
                checkpoint_id=tag,
                split_name="canon-dev-full-512",
            )
            ponp = _evaluate_live_split(
                model,
                tok,
                onpolicy_dev_rows,
                encoded=encoded_onp,
                batch_size=ENCODE_BATCH_FAST_FP32,
                run_id=run_root.name,
                checkpoint_id=tag,
                split_name="exit-r3-onpolicy-dev",
            )
            m512 = evaluate_predictions(dev512_rows, p512)
            monp = evaluate_predictions(onpolicy_dev_rows, ponp)
            model.train()
            fit.no_dropout(model)
            return {
                "tag": tag,
                "dev512": m512["all"],
                "dev512_by_stage": m512["by_stage"],
                "onpolicy_dev": monp["all"],
            }

        static_evals: dict[str, Any] = {"init": eval_static("init")}
        saved_ckpts: dict[str, Any] = {}

        def export_and_probe(tag: str) -> dict[str, Any]:
            ckpt_dir = run_root / "checkpoints" / tag
            info = save_full24_lora_checkpoint(
                ckpt_dir,
                model,
                meta,
                init_ckpt,
                extra_meta={
                    "checkpoint_id": tag,
                    "protocol_id": PROTOCOL_ID,
                    "aux_head_discarded": True,
                },
            )
            # Assert zero aux files exported
            for f in ckpt_dir.rglob("*"):
                if f.is_file() and "aux" in f.name.lower():
                    raise RuntimeError(f"Aux weight leaked into exported checkpoint: {f}")
            probe_n = min(8, len(dev512_rows))
            probe_rows = [{"board": r["board"], "valid_moves": r["valid_moves"]} for r in dev512_rows[:probe_n]]
            probe_encs = encoded_dev512[:probe_n]
            model.eval()
            with torch.no_grad():
                mem_z = [[float(v) for v in z.float().cpu().tolist()] for z, _, _ in live_hidden_and_logits(model, probe_encs)]
            model.train()
            fit.no_dropout(model)
            return {"info": info, "probe_rows": probe_rows, "mem_z": mem_z}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        running_loss_sum = 0.0
        active_micro = min(microbatch, batch_size)
        final_aux_stats: dict[str, float] = {}
        export_pending: dict[str, dict[str, Any]] = {}

        for step_idx in range(1, total_steps + 1):
            start_i = (step_idx - 1) * batch_size
            end_i = step_idx * batch_size
            batch_rows = mix_rows[start_i:end_i]
            batch_encs = encoded_mix[start_i:end_i]
            batch_anchors = anchor_probs[start_i:end_i]
            batch_aux_t = aux_targets_all[start_i:end_i]
            batch_indices = list(range(start_i, end_i))

            mult = lr_multiplier_full24(step_idx, total_steps, schedule="warmup_cosine")
            opt.param_groups[0]["lr"] = head_lr * mult
            opt.param_groups[1]["lr"] = adapter_lr * mult
            opt.param_groups[2]["lr"] = aux_lr * mult

            ladder = [m for m in MICROBATCH_LADDER if m <= active_micro] or [1]
            last_exc: Exception | None = None
            pre_update_logits: list[list[float]] = []
            batch_loss_val = 0.0
            pol_loss_val = 0.0
            aux_loss_val = 0.0
            aux_diags: list[dict[str, float]] = []

            for mb in ladder:
                try:
                    opt.zero_grad(set_to_none=True)
                    pre_update_logits = []
                    aux_diags = []
                    tot_sum = 0.0
                    pol_sum = 0.0
                    aux_sum = 0.0
                    for sub_s in range(0, batch_size, mb):
                        sub_r = batch_rows[sub_s : sub_s + mb]
                        sub_e = batch_encs[sub_s : sub_s + mb]
                        sub_a = batch_anchors[sub_s : sub_s + mb]
                        sub_t = batch_aux_t[sub_s : sub_s + mb]
                        outs = live_hidden_and_logits(model, sub_e)
                        micro_losses: list[torch.Tensor] = []
                        for row, anch, atgt, (z, h_d, h_o) in zip(sub_r, sub_a, sub_t, outs, strict=True):
                            pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
                            a_tensor = torch.tensor(anch, dtype=torch.float32, device=z.device)
                            l_pol = compute_row_objective_p2(
                                z,
                                row,
                                objective_cfg=objective_cfg,
                                s0_probs=a_tensor,
                            )
                            if aux_weight > 0.0:
                                aux_preds = aux_head(h_d, h_o)
                                aux_tgt_t = torch.tensor(atgt, dtype=torch.float32, device=z.device)
                                l_aux, d_aux = compute_aux_loss(aux_preds, aux_tgt_t)
                                aux_diags.append(d_aux)
                                l_tot = l_pol + float(aux_weight) * l_aux
                                aux_sum += float(l_aux.detach().item())
                            else:
                                l_tot = l_pol
                            if not bool(torch.isfinite(l_tot)):
                                raise RuntimeError(f"Non-finite P2 loss at step {step_idx}")
                            micro_losses.append(l_tot)
                            pol_sum += float(l_pol.detach().item())
                        msum = torch.stack(micro_losses).sum()
                        (msum / float(batch_size)).backward()
                        tot_sum += float(msum.detach().item())
                    batch_loss_val = tot_sum / float(batch_size)
                    pol_loss_val = pol_sum / float(batch_size)
                    aux_loss_val = aux_sum / float(batch_size)
                    active_micro = mb
                    last_exc = None
                    break
                except torch.OutOfMemoryError as exc:
                    last_exc = exc
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
            if last_exc is not None:
                raise last_exc

            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP, error_if_nonfinite=True).item())
            if not math.isfinite(grad_norm) or grad_norm <= 0.0:
                raise RuntimeError(f"Invalid grad norm at step {step_idx}: {grad_norm}")
            opt.step()
            opt.zero_grad(set_to_none=True)

            running_loss_sum += batch_loss_val
            mean_running_loss = running_loss_sum / float(step_idx)
            c_acc = float(statistics.mean(d["corner_acc"] for d in aux_diags)) if aux_diags else None
            e_mae = float(statistics.mean(d["empty_mae"] for d in aux_diags)) if aux_diags else None
            if aux_diags:
                final_aux_stats = {
                    "aux_loss": aux_loss_val,
                    "corner_acc": c_acc or 0.0,
                    "empty_mae": e_mae or 0.0,
                }
            peak_vram = float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
            _append_jsonl(
                run_root / "train.jsonl",
                {
                    "step": step_idx,
                    "total_steps": total_steps,
                    "samples_seen": end_i,
                    "loss": batch_loss_val,
                    "mean_loss": mean_running_loss,
                    "policy_loss": pol_loss_val,
                    "aux_loss": aux_loss_val,
                    "aux_corner_acc": c_acc,
                    "aux_empty_mae": e_mae,
                    "grad_norm": grad_norm,
                    "head_lr": head_lr * mult,
                    "adapter_lr": adapter_lr * mult,
                    "peak_vram_gb": peak_vram,
                    "microbatch": active_micro,
                    "timestamp": now_iso(),
                },
            )
            if watch is not None:
                watch.emit_optimizer(
                    trial=trial_label,
                    epoch=1,
                    optimizer_step=step_idx,
                    steps=total_steps,
                    mean_training_loss=mean_running_loss,
                    samples_seen=end_i,
                    batch_rows=batch_rows,
                    batch_indices=batch_indices,
                    pre_update_logits=pre_update_logits,
                )

            if mid_eval_step > 0 and step_idx == mid_eval_step and step_idx < total_steps:
                tag = f"step-{step_idx:04d}"
                static_evals[tag] = eval_static(tag)
                export_pending[tag] = export_and_probe(tag)
                if watch is not None:
                    watch.emit_evaluation(
                        trial=trial_label,
                        epoch=1,
                        dev_loss=float(static_evals[tag]["dev512"]["mean_cost"]),
                        dev_best_rate=float(static_evals[tag]["dev512"]["best_rate"]),
                        stage=f"static-{tag}",
                    )

        static_evals["epoch-001"] = eval_static("epoch-001")
        export_pending["epoch-001"] = export_and_probe("epoch-001")
        if watch is not None:
            watch.emit_evaluation(
                trial=trial_label,
                epoch=1,
                dev_loss=float(static_evals["epoch-001"]["dev512"]["mean_cost"]),
                dev_best_rate=float(static_evals["epoch-001"]["dev512"]["best_rate"]),
                stage="static-epoch-001",
            )
    finally:
        del opt, aux_head, model, tok
        gc.collect()
        improve_lora._free_cuda()

    # Verify independent reload parity after freeing training GPU memory
    for tag, item in export_pending.items():
        parity = verify_checkpoint_reload_parity(
            ckpt_dir=Path(item["info"]["path"]),
            probe_rows=item["probe_rows"],
            in_memory_logits=item["mem_z"],
        )
        saved_ckpts[tag] = {
            "dir": item["info"]["path"],
            "hashes": item["info"]["files"],
            "reload_parity": parity,
        }

    return {
        "steps_completed": total_steps,
        "dropout_modules_zero": dropout_checked,
        "final_aux_stats": final_aux_stats,
        "static_evals": static_evals,
        "checkpoints": saved_ckpts,
    }


def run_p2_exit_dagger(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    if args.simulate_error:
        with TrainingProgress(run_root) as progress:
            progress.emit_data_collection(step=1, total=2, stage="p2-simulate-error", complete_games=1, requested_games=2)
            raise RuntimeError("Deliberate error injection for P2 workbench error-state verification")

    _check_disk_free(MIN_FREE_BYTES_STOP, "p2-exit-r3-start")
    _configure_runtime(TRAIN_SEED)
    code_hashes = _snapshot_p2_code(run_root)

    resolved_init, init_hashes = _resolve_init_ckpt(Path(args.init_ckpt))

    if args.short_trial:
        train_seeds = EXIT_R3_TRAIN_SEEDS[:3]
        dev_seeds = EXIT_R3_DEV_SEEDS[:1]
        val_seeds = list(SHORT_VAL_SEEDS)
        collect_cap = 20
        val_cap = 20
        new_quotas = {"early": 4, "middle": 4, "late": 4}
        replay_quotas = {"early": 4, "middle": 4, "late": 4}
        onp_dev_target = 6
        batch_size = 4
        microbatch = 4
        mid_eval_step = 3
        dev512_limit = 8
        run_rep150 = False
    else:
        train_seeds = list(EXIT_R3_TRAIN_SEEDS[: int(args.collect_train_games)])
        dev_seeds = list(EXIT_R3_DEV_SEEDS[: int(args.collect_dev_games)])
        val_seeds = list(RL_VAL_SEEDS)
        collect_cap = GAME_CAP
        val_cap = GAME_CAP
        new_quotas = dict(NEW_STAGE_QUOTAS)
        replay_quotas = dict(REPLAY_STAGE_QUOTAS)
        onp_dev_target = 256
        batch_size = int(args.batch_size)
        microbatch = int(args.microbatch)
        mid_eval_step = int(args.mid_eval_step)
        dev512_limit = 512
        run_rep150 = not bool(args.skip_rep150)

    seed_iso = verify_p2_seed_isolation(train_seeds, dev_seeds, val_seeds)

    env_info = _collect_environment()
    resolved_cfg = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "short_trial": bool(args.short_trial),
        "init_ckpt": str(resolved_init),
        "init_label": str(args.init_label),
        "init_hashes": init_hashes,
        "dtype": "float32",
        "tf32": False,
        "autocast": False,
        "deterministic_algorithms": True,
        "lora_dropout_forced": 0.0,
        "late_teacher_depth": int(args.late_depth),
        "collect_train_games": len(train_seeds),
        "collect_dev_games": len(dev_seeds),
        "new_stage_quotas": new_quotas,
        "replay_stage_quotas": replay_quotas,
        "batch_size": batch_size,
        "microbatch": microbatch,
        "head_lr": float(args.head_lr),
        "adapter_lr": float(args.adapter_lr),
        "aux_lr": float(args.aux_lr),
        "aux_weight": float(args.aux_weight),
        "kl_anchor_weight": float(args.kl_anchor_weight),
        "mid_eval_step": mid_eval_step,
        "final_test_seeds_used": 0,
        "code_hashes": code_hashes,
    }
    write(run_root / "environment.json", env_info)
    write(run_root / "resolved-config.json", resolved_cfg)
    data_dir = run_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    collect_dir = run_root / "games_collect"
    collect_dir.mkdir(parents=True, exist_ok=True)
    val_dir = run_root / "games_val"
    val_dir.mkdir(parents=True, exist_ok=True)

    dev512_all = read(DEFAULT_DEV512_PATH)
    hist256_all = read(DEFAULT_HIST256_PATH)
    dev512_rows = dev512_all[:dev512_limit]

    with TrainingProgress(run_root) as progress:
        # Stage 1: On-policy collection from champion
        progress.emit_data_collection(step=0, total=len(train_seeds) + len(dev_seeds), stage="p2-collect-train", complete_games=0, requested_games=len(train_seeds) + len(dev_seeds))
        train_eps = _play_arm_over_seeds_ab(
            arm_label=f"{args.init_label}_collect_train",
            ckpt_dir=resolved_init,
            canonical_bl=True,
            seeds=train_seeds,
            games_dir=collect_dir,
            run_id=run_id,
            stage_name="p2-collect-train",
            cap=collect_cap,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            watch=None,
        )
        progress.emit_data_collection(step=len(train_eps), total=len(train_seeds) + len(dev_seeds), stage="p2-collect-dev", complete_games=len(train_eps), requested_games=len(train_seeds) + len(dev_seeds))
        dev_eps = _play_arm_over_seeds_ab(
            arm_label=f"{args.init_label}_collect_dev",
            ckpt_dir=resolved_init,
            canonical_bl=True,
            seeds=dev_seeds,
            games_dir=collect_dir,
            run_id=run_id,
            stage_name="p2-collect-dev",
            cap=collect_cap,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            watch=None,
        )
        progress.emit_data_collection(step=len(train_eps) + len(dev_eps), total=len(train_seeds) + len(dev_seeds), stage="p2-collect-done", complete_games=len(train_eps) + len(dev_eps), requested_games=len(train_seeds) + len(dev_seeds))

        # Stage 2: Strict D4 leakage-free extraction & multi-depth teacher labeling
        base_forbidden_d4 = {_d4_key(r["board"]) for r in dev512_all} | {_d4_key(r["board"]) for r in hist256_all}

        onp_dev_cands = extract_unique_boards_from_traces(dev_eps, collect_dir, forbidden_d4=base_forbidden_d4)
        rng_dev = random.Random(TRAIN_SEED + 11)
        rng_dev.shuffle(onp_dev_cands)
        onp_dev_sel = onp_dev_cands[:onp_dev_target]
        onp_dev_rows = label_candidates_multidepth(
            onp_dev_sel,
            late_depth=int(args.late_depth),
            source_policy="p2_exit_r3_onpolicy_dev",
            watch=progress,
            stage_label="p2-label-onpolicy-dev",
        )
        all_forbidden_d4 = base_forbidden_d4 | {_d4_key(r["board"]) for r in onp_dev_rows}

        fresh_train_cands = extract_unique_boards_from_traces(train_eps, collect_dir, forbidden_d4=all_forbidden_d4)
        fresh_selected = select_stage_balanced_candidates(fresh_train_cands, new_quotas, seed=TRAIN_SEED + 23)
        fresh_labeled = label_candidates_multidepth(
            fresh_selected,
            late_depth=int(args.late_depth),
            source_policy="p2_exit_r3_onpolicy",
            watch=progress,
            stage_label="p2-label-train",
        )
        fresh_d4_keys = {_d4_key(r["board"]) for r in fresh_labeled}

        # Historical replay rows strictly filtered against dev AND fresh boards
        replay_pool_raw = read(DEFAULT_REPLAY_SOURCE)
        replay_filtered: list[dict[str, Any]] = []
        replay_seen = set(all_forbidden_d4) | fresh_d4_keys
        for r in replay_pool_raw:
            dk = _d4_key(r["board"])
            if dk in replay_seen:
                continue
            replay_seen.add(dk)
            replay_filtered.append(r)
        replay_selected = select_stage_balanced_candidates(replay_filtered, replay_quotas, seed=TRAIN_SEED + 37)

        mix_rows = fresh_labeled + replay_selected
        rng_mix = random.Random(TRAIN_SEED + 53)
        rng_mix.shuffle(mix_rows)

        # Verify zero D4 leakage between mix_rows and all dev splits
        dev_leakage = sum(1 for r in mix_rows if _d4_key(r["board"]) in all_forbidden_d4)
        if dev_leakage != 0:
            raise RuntimeError(f"D4 dev leakage detected in P2 mix: {dev_leakage}")

        _write_jsonl_atomic(data_dir / "exit-r3-mix-20000.jsonl", mix_rows)
        _write_jsonl_atomic(data_dir / "exit-r3-onpolicy-dev-256.jsonl", onp_dev_rows)

        collect_stats = compute_rich_arm_stats(train_eps, collect_dir, canonical_bl=True)
        stage_dist = defaultdict(int)
        depth_dist = defaultdict(int)
        for r in mix_rows:
            stage_dist[str(r["stage"])] += 1
            depth_dist[str(r.get("teacher_depth", 3))] += 1
        write(
            data_dir / "manifest.json",
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                **seed_iso,
                "collect_train_stats": {
                    "n_games": collect_stats["n_games"],
                    "mean_score": collect_stats["mean_score"],
                    "median_score": collect_stats["median_score"],
                    "tile_reach": collect_stats["tile_reach"],
                },
                "unique_fresh_pool": len(fresh_train_cands),
                "fresh_labeled_count": len(fresh_labeled),
                "replay_count": len(replay_selected),
                "mix_total": len(mix_rows),
                "mix_stage_counts": dict(stage_dist),
                "mix_teacher_depth_counts": dict(depth_dist),
                "onpolicy_dev_count": len(onp_dev_rows),
                "dev_d4_leakage": dev_leakage,
                "final_test_seeds_used": 0,
            },
        )

        # Stage 3: Champion KL anchor probs
        anchor_records = extract_champion_anchor_probs(resolved_init, mix_rows, batch_size=32, watch=progress)
        _write_jsonl_atomic(data_dir / "ref-probs-champion-20000.jsonl", anchor_records)
        anchor_probs = [rec["probabilities"] for rec in anchor_records]

        # Stage 4: ExIt Joint Distillation + AuxWorldModelHead
        train_res = train_exit_r3_with_aux(
            run_root=run_root,
            init_ckpt=resolved_init,
            mix_rows=mix_rows,
            anchor_probs=anchor_probs,
            dev512_rows=dev512_rows,
            onpolicy_dev_rows=onp_dev_rows,
            batch_size=batch_size,
            microbatch=microbatch,
            head_lr=float(args.head_lr),
            adapter_lr=float(args.adapter_lr),
            aux_lr=float(args.aux_lr),
            aux_weight=float(args.aux_weight),
            kl_anchor_weight=float(args.kl_anchor_weight),
            mid_eval_step=mid_eval_step,
            trial_label=str(args.trial_label),
            watch=progress,
        )

        ckpt_manifest = {"init": {"dir": str(resolved_init), "hashes": init_hashes}}
        ckpt_manifest.update(train_res["checkpoints"])
        write(run_root / "checkpoints/manifest.json", {"schema_version": 1, "checkpoints": ckpt_manifest})

        # Stage 5: RL_VAL_SEEDS (30) greedy evaluation of init vs step-mid vs epoch-001
        val_records: list[dict[str, Any]] = []
        eval_arms = [("init", resolved_init)] + [(tag, Path(info["dir"])) for tag, info in train_res["checkpoints"].items()]
        for tag, cdir in eval_arms:
            eps = _play_arm_over_seeds_ab(
                arm_label=tag,
                ckpt_dir=cdir,
                canonical_bl=True,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name=f"p2-val-{tag}",
                cap=val_cap,
                infer_batch_size=INFER_BATCH_GAMEPLAY,
                merge_for_inference=True,
                watch=None,
            )
            vs = compute_rich_arm_stats(eps, val_dir, canonical_bl=True)
            rec = {
                "checkpoint_id": tag,
                "checkpoint_dir": str(cdir),
                "static_eval": train_res["static_evals"].get(tag),
                "val_stats": vs,
                "final_test_seeds_used": 0,
            }
            _append_jsonl(run_root / "epochs.jsonl", rec)
            val_records.append(rec)

        trained_only = [r for r in val_records if r["checkpoint_id"] != "init"]
        eligible = [r for r in trained_only if _val_corner_rate(r["val_stats"]) >= 0.90] or trained_only
        best_rec = max(eligible, key=lambda r: (r["val_stats"]["mean_score"], r["val_stats"]["median_score"]))
        _append_jsonl(
            run_root / "decisions.jsonl",
            {
                "timestamp": now_iso(),
                "event": "best_p2_checkpoint_selected",
                "best_checkpoint_id": best_rec["checkpoint_id"],
                "best_checkpoint_dir": best_rec["checkpoint_dir"],
                "val_mean_score": best_rec["val_stats"]["mean_score"],
                "init_val_mean_score": val_records[0]["val_stats"]["mean_score"],
                "final_test_seeds_used": 0,
            },
        )

        # Stage 6: 150-seed cross-cohort replication (reusing verified R2 & RL_GRPO_iter4)
        rep150_summary: dict[str, Any] | None = None
        if run_rep150:
            rep_dir = run_root / "games_rep150"
            rep_dir.mkdir(parents=True, exist_ok=True)
            cohorts = {
                "fresh50": list(FRESH_DEV50_SEEDS),
                "blind50": list(BLIND_DEV50_SEEDS),
                "rl_blind50": list(RL_BLIND_DEV50_SEEDS),
            }
            iter4_pairs = {
                "fresh50": [(e, HIST_REP150_FRESH50) for e in load_verified_historical_episodes(HIST_REP150_FRESH50, "RL_GRPO_iter4", cohorts["fresh50"])],
                "blind50": [(e, HIST_REP150_BLIND50) for e in load_verified_historical_episodes(HIST_REP150_BLIND50, "RL_GRPO_iter4", cohorts["blind50"])],
                "rl_blind50": [(e, HIST_RL_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "iter-004", cohorts["rl_blind50"])],
            }
            r2_pairs = {
                "fresh50": [(e, HIST_FRESH50_GAMES) for e in load_verified_historical_episodes(HIST_FRESH50_GAMES, "DAgger_BL_R2_Full24_1ep", cohorts["fresh50"])],
                "blind50": [(e, HIST_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_BLIND50_GAMES, "DAgger_BL_R2_Full24_1ep", cohorts["blind50"])],
                "rl_blind50": [(e, HIST_RL_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "DAgger_BL_R2", cohorts["rl_blind50"])],
            }
            best_label = f"P2_{best_rec['checkpoint_id']}"
            cand_pairs: dict[str, list[tuple[dict[str, Any], Path]]] = {}
            for cname, cseeds in cohorts.items():
                eps = _play_arm_over_seeds_ab(
                    arm_label=best_label,
                    ckpt_dir=Path(best_rec["checkpoint_dir"]),
                    canonical_bl=True,
                    seeds=cseeds,
                    games_dir=rep_dir,
                    run_id=run_id,
                    stage_name=f"p2-rep150-{cname}",
                    cap=GAME_CAP,
                    infer_batch_size=INFER_BATCH_GAMEPLAY,
                    merge_for_inference=True,
                    watch=None,
                )
                cand_pairs[cname] = [(e, rep_dir) for e in eps]

            teacher3 = Teacher(TEACHER_DIR, depth=3)
            pooled_iter4 = [p for c in cohorts for p in iter4_pairs[c]]
            pooled_r2 = [p for c in cohorts for p in r2_pairs[c]]
            pooled_cand = [p for c in cohorts for p in cand_pairs[c]]
            t_cand = _trace_teacher_stage_metrics(games_dir=rep_dir, episodes=[e for e, _ in pooled_cand], teacher=teacher3)
            t_iter4 = aggregate_teacher_stage_metrics(
                [
                    _trace_teacher_stage_metrics(games_dir=HIST_REP150_FRESH50, episodes=[e for e, _ in iter4_pairs["fresh50"]], teacher=teacher3),
                    _trace_teacher_stage_metrics(games_dir=HIST_REP150_BLIND50, episodes=[e for e, _ in iter4_pairs["blind50"]], teacher=teacher3),
                    _trace_teacher_stage_metrics(games_dir=HIST_RL_BLIND50_GAMES, episodes=[e for e, _ in iter4_pairs["rl_blind50"]], teacher=teacher3),
                ]
            )
            rep150_summary = {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "best_label": best_label,
                "best_ckpt": best_rec["checkpoint_dir"],
                "n_total": 150,
                "final_test_seeds_used": 0,
                "stats": {
                    "DAgger_BL_R2": compute_rich_stats_multi_root(pooled_r2),
                    "RL_GRPO_iter4": compute_rich_stats_multi_root(pooled_iter4),
                    best_label: compute_rich_stats_multi_root(pooled_cand),
                },
                "paired_vs_iter4": compute_paired_final_stats([e for e, _ in pooled_cand], [e for e, _ in pooled_iter4], "p2_rep150_vs_iter4"),
                "paired_vs_r2": compute_paired_final_stats([e for e, _ in pooled_cand], [e for e, _ in pooled_r2], "p2_rep150_vs_r2"),
                "teacher_traces": {"RL_GRPO_iter4": t_iter4, best_label: t_cand},
            }
            write(run_root / "rep150-summary.json", rep150_summary)

        # Write REPORT.md
        lines = [
            f"# P2 ExIt / DAgger-R3 实验报告（{PROTOCOL_ID}）",
            "",
            f"- 运行目录：`{run_root}`",
            f"- 起点 / 锚点：`{args.init_label}`（`{resolved_init}`）",
            f"- 老师标注：早/中盘 `depth=3`，后期高块（`>=256`）`depth={args.late_depth}`；`AuxWorldModelHead` 仅训练期启用、导出彻底丢弃",
            f"- 采集统计：`{len(train_eps)}` 训练局（均分 `{collect_stats['mean_score']:.1f}`, `512+={collect_stats['tile_reach']['512']}`），`mix={len(mix_rows)}`（`fresh={len(fresh_labeled)}`, `replay={len(replay_selected)}`, `dev_d4_leakage=0`）",
            "- `final_test_seeds_used = 0`",
            "",
            "## 1. 静态开发集与 `RL_VAL_SEEDS` 验证曲线",
            "",
            "| Ckpt | dev512 Cost | dev512 Hit% | onpDev Cost | Val Mean | Val Med | <128 | 256+ | 512+ | 1024+ | Corner% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in val_records:
            se = r["static_eval"] or {}
            d5 = se.get("dev512") or {}
            od = se.get("onpolicy_dev") or {}
            vs = r["val_stats"]
            tr = vs["tile_reach"]
            lines.append(
                f"| {r['checkpoint_id']} | {d5.get('mean_cost', 0.0):.4f} | {d5.get('best_rate', 0.0)*100:.1f}% | "
                f"{od.get('mean_cost', 0.0):.4f} | {vs['mean_score']:.2f} | {vs['median_score']:.1f} | "
                f"{vs['under_128_count']} | {tr['256']} | {tr['512']} | {tr['1024']} | {_val_corner_rate(vs)*100:.2f}% |"
            )
        lines.extend(["", f"- 选中检查点：**`{best_rec['checkpoint_id']}`**（Val Mean = **{best_rec['val_stats']['mean_score']:.2f}**）"])

        if rep150_summary is not None:
            bl = rep150_summary["best_label"]
            st = rep150_summary["stats"]
            p_i4 = rep150_summary["paired_vs_iter4"]
            b_i4 = p_i4["paired_bootstrap_score_diff"]
            t_i4 = rep150_summary["teacher_traces"]["RL_GRPO_iter4"]["all"]
            t_ca = rep150_summary["teacher_traces"][bl]["all"]
            lines.extend(
                [
                    "",
                    "## 2. 150 粒跨开发盲测池复核（`final_test_seeds_used = 0`）",
                    "",
                    "| Arm | Mean | Median | <128 | 256+ | 512+ | 1024+ | Corner% | D3 Cost | D3 Sev>=0.25 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, trow in (("DAgger_BL_R2", None), ("RL_GRPO_iter4", t_i4), (bl, t_ca)):
                s = st[name]
                dc = f"{trow['mean_cost']:.4f}" if trow else "0.1422"
                ds = f"{trow['cost_ge_025_rate']*100:.2f}%" if trow else "17.35%"
                lines.append(
                    f"| {name} | {s['mean_score']:.2f} | {s['median_score']:.1f} | "
                    f"{s['under_128_count']}/150 | {s['tile_reach']['256']}/150 | {s['tile_reach']['512']}/150 | "
                    f"{s['tile_reach']['1024']}/150 | {_val_corner_rate(s)*100:.2f}% | {dc} | {ds} |"
                )
            lines.append(
                f"\n- **vs `RL_GRPO_iter4`**：**{p_i4['paired_wins']}W–{p_i4['paired_losses']}L–{p_i4['paired_ties']}T**，"
                f"均分差 **`{b_i4['mean_diff']:+.2f}`**，95% CI `[{b_i4['ci95_low']:+.2f}, {b_i4['ci95_high']:+.2f}]`，p=`{b_i4['bootstrap_p_two_sided']:.4f}`"
            )
        (run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Strict audit
        errors: list[str] = []
        json_checked = 0
        jsonl_checked = 0
        traces_verified = 0
        for p in sorted(run_root.rglob("*.json")):
            if "code-snapshot" in p.parts:
                continue
            try:
                obj = _strict_parse_json(p)
                json_checked += 1
                if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
                    errors.append(f"Non-zero final_test_seeds_used in {p}")
            except Exception as exc:
                errors.append(f"Invalid JSON {p}: {exc}")
        for p in sorted(run_root.rglob("*.jsonl")):
            if "code-snapshot" in p.parts or p.name == "progress.jsonl":
                continue
            try:
                _strict_parse_jsonl(p)
                jsonl_checked += 1
            except Exception as exc:
                errors.append(f"Invalid JSONL {p}: {exc}")
        for gdir_name in ("games_collect", "games_val", "games_rep150"):
            gdir = run_root / gdir_name
            ep_file = gdir / "episodes.jsonl"
            if not ep_file.is_file():
                continue
            for rec in _strict_parse_jsonl(ep_file):
                tp = gdir / rec["trace_rel"]
                if rec.get("exception") is not None or not tp.is_file() or digest(tp) != rec["trace_sha256"]:
                    errors.append(f"Corrupted trace {tp}")
                else:
                    traces_verified += 1
        for f in (run_root / "checkpoints").rglob("*"):
            if f.is_file() and "aux" in f.name.lower():
                errors.append(f"Leaked aux file: {f}")

        audit = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "audited_at": now_iso(),
            "strict_json_files_checked": json_checked,
            "strict_jsonl_files_checked": jsonl_checked,
            "gameplay_traces_verified": traces_verified,
            "final_test_seeds_used": 0,
            "errors": errors,
            "passed": len(errors) == 0,
        }
        write(run_root / "audit.json", audit)
        if not audit["passed"]:
            raise RuntimeError(f"P2 audit failed: {errors}")
        write_artifacts_sha256(run_root)

    return {
        "run_root": str(run_root),
        "best_checkpoint_id": best_rec["checkpoint_id"],
        "best_checkpoint_dir": best_rec["checkpoint_dir"],
        "best_val_mean": best_rec["val_stats"]["mean_score"],
        "rep150_mean": rep150_summary["stats"][rep150_summary["best_label"]]["mean_score"] if rep150_summary else None,
        "audit_passed": audit["passed"],
        "final_test_seeds_used": 0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="P2 ExIt / DAgger-R3 driver with Multi-Depth Teacher + Training-Only AuxWM")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--init-ckpt", type=str, default=str(DEFAULT_ITER4_CKPT))
    p.add_argument("--init-label", type=str, default="RL_GRPO_iter4")
    p.add_argument("--trial-label", type=str, default=TRIAL_LABEL)
    p.add_argument("--collect-train-games", type=int, default=150)
    p.add_argument("--collect-dev-games", type=int, default=12)
    p.add_argument("--late-depth", type=int, default=4, choices=(3, 4))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--head-lr", type=float, default=6.0e-6)
    p.add_argument("--adapter-lr", type=float, default=1.5e-6)
    p.add_argument("--aux-lr", type=float, default=3.0e-4)
    p.add_argument("--aux-weight", type=float, default=0.12)
    p.add_argument("--kl-anchor-weight", type=float, default=0.35)
    p.add_argument("--mid-eval-step", type=int, default=625)
    p.add_argument("--short-trial", action="store_true")
    p.add_argument("--simulate-error", action="store_true")
    p.add_argument("--skip-rep150", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_p2_exit_dagger(args)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
