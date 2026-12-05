"""8-hour exploration driver: Phase 1 objective calibration on U1 20k with live workbench logging."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from .cache import FullSequenceCache
from .continue30 import (
    BASE_DIR,
    DEFAULT_PARENT_ROOT,
    FINAL_TEST_PLAN,
    S0_DIR,
    S0_HEAD_SHA256,
    SCALE_N,
    TRAIN_SEED,
    _collect_environment,
    _open_verified_caches,
    _restore_rngs,
    _verify_seed_isolation,
)
from .decisions import lr_multiplier
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .metrics import evaluate_predictions, score_single_row
from .models import LOADER_VERSION, load_arm_checkpoint
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import (
    ARM_LRS,
    BETAS,
    EFFECTIVE_BATCH,
    EPS,
    GRAD_CLIP,
    MICROBATCH_LADDER,
    WEIGHT_DECAY,
    ArmRunner,
    _append_jsonl,
    _atomic_torch,
    _group_delta_norm,
    _group_grad_norm,
    _set_optimizer_lrs,
    _write_jsonl_atomic,
    now_iso,
    verify_independent_reload_full512,
)
from .watch import HeadCapacityWatch


PROTOCOL_ID = "explore-8h-phase1-v1"
DATASET_ID = "train-20000"
DEFAULT_CONTINUE30_ROOT = Path("runs/u1-20k-continue30-20261125-0045")
GAMEPLAY_SCREEN_SEEDS = list(range(3011242000, 3011242009 + 1))

PHASE1_TRIALS: dict[str, dict[str, Any]] = {
    "P1_cost_ce_lam1": {
        "trial_id": "P1_cost_ce_lam1",
        "arm": "U1",
        "epochs": 5,
        "ce_weight": 1.0,
        "cost_weight": 1.0,
        "soft_kl_weight": 0.0,
        "tau": None,
        "s0_kl_weight": 0.0,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 1.0},
        "description": "Best-set CE + 1.0 * expected normalized teacher cost",
    },
    "P1_cost_ce_lam2": {
        "trial_id": "P1_cost_ce_lam2",
        "arm": "U1",
        "epochs": 5,
        "ce_weight": 1.0,
        "cost_weight": 2.0,
        "soft_kl_weight": 0.0,
        "tau": None,
        "s0_kl_weight": 0.0,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 1.0},
        "description": "Best-set CE + 2.0 * expected normalized teacher cost",
    },
    "P1_soft_kl_t020": {
        "trial_id": "P1_soft_kl_t020",
        "arm": "U1",
        "epochs": 5,
        "ce_weight": 0.0,
        "cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.0,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 1.0},
        "description": "Soft teacher KL(softmax(-cost / 0.20) || p)",
    },
    "P1_soft_kl_t015_cost1": {
        "trial_id": "P1_soft_kl_t015_cost1",
        "arm": "U1",
        "epochs": 5,
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "soft_kl_weight": 1.0,
        "tau": 0.15,
        "s0_kl_weight": 0.0,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 1.0},
        "description": "Soft teacher KL(tau=0.15) + 1.0 * expected normalized cost",
    },
    "P1_anchored_balanced": {
        "trial_id": "P1_anchored_balanced",
        "arm": "U1",
        "epochs": 5,
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.25,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
        "description": "Soft teacher KL(tau=0.20) + 1.0 * expected cost + 0.25 * KL(S0||p) + 2x late weight",
    },
}


def safe_trial_label(arm: str, trial_id: str, train_seed: int) -> str:
    return f"{arm} {trial_id} s{train_seed}"


def compute_row_objective(
    logits: torch.Tensor,
    row: dict[str, Any],
    *,
    objective_cfg: dict[str, Any],
    s0_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute strictly finite FP32 per-board objective combining CE, expected cost, soft teacher KL, and S0 KL."""
    moves = row["valid_moves"]
    vals = row["action_values"]
    best = set(row["best_actions"])
    hi = max(vals.values())
    lo = min(vals.values())
    span = float(hi - lo)

    costs = [
        0.0 if (m in best or span <= 0.0) else float((hi - vals[m]) / span)
        for m in moves
    ]
    c_tensor = torch.tensor(costs, dtype=torch.float32, device=logits.device)
    log_p = torch.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()

    total = logits.sum() * 0.0

    ce_w = float(objective_cfg.get("ce_weight", 0.0))
    if ce_w != 0.0:
        total = total + ce_w * fit.teacher_loss(logits.float(), row)

    cost_w = float(objective_cfg.get("cost_weight", 0.0))
    if cost_w != 0.0 and span > 0.0:
        total = total + cost_w * (p * c_tensor).sum()

    soft_w = float(objective_cfg.get("soft_kl_weight", 0.0))
    if soft_w != 0.0 and span > 0.0 and len(moves) > 1:
        tau = float(objective_cfg["tau"])
        q = torch.softmax(-c_tensor / tau, dim=-1)
        soft_kl = (q * (torch.log(q.clamp_min(1e-12)) - log_p)).sum()
        total = total + soft_w * soft_kl

    s0_w = float(objective_cfg.get("s0_kl_weight", 0.0))
    if s0_w != 0.0:
        if s0_probs is None:
            raise ValueError("s0_probs required when s0_kl_weight > 0")
        s0_p = s0_probs.to(device=logits.device, dtype=torch.float32)
        s0_kl = (s0_p * (torch.log(s0_p.clamp_min(1e-12)) - log_p)).sum()
        total = total + s0_w * s0_kl

    return total


def evaluate_extended_dev512(
    rows: list[dict],
    preds: list[dict],
    *,
    ref_preds: list[dict] | None = None,
    prev_preds: list[dict] | None = None,
    checkpoint_id: str,
    reference_checkpoint_id: str | None = "S0",
) -> dict[str, Any]:
    """Standard head_capacity metrics plus wrong_mean_cost, expected_cost, cost>=0.8, and by_source."""
    base = evaluate_predictions(
        rows,
        preds,
        ref_predictions=ref_preds,
        prev_predictions=prev_preds,
        checkpoint_id=checkpoint_id,
        reference_checkpoint_id=reference_checkpoint_id,
    )
    scored = [score_single_row(r, p) for r, p in zip(rows, preds, strict=True)]
    wrong = [s for s in scored if not s["hit"]]
    exp_costs = []
    entropies = []
    max_probs = []
    for r, p in zip(rows, preds, strict=True):
        vals = r["action_values"]
        best = set(r["best_actions"])
        hi, lo = max(vals.values()), min(vals.values())
        span = hi - lo
        ec = 0.0
        ent = 0.0
        for mv, pr in zip(r["valid_moves"], p["probabilities"], strict=True):
            c = 0.0 if (mv in best or span <= 0.0) else float((hi - vals[mv]) / span)
            ec += pr * c
            if pr > 1e-12:
                ent -= pr * math.log(pr)
        exp_costs.append(ec)
        entropies.append(ent)
        max_probs.append(max(p["probabilities"]))

    by_src: dict[str, dict[str, Any]] = {}
    src_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r, s in zip(rows, scored, strict=True):
        src_buckets[str(r.get("source_policy", "unknown"))].append(s)
    for src_k, items in sorted(src_buckets.items()):
        by_src[src_k] = {
            "n_rows": len(items),
            "best_hits": sum(1 for x in items if x["hit"]),
            "best_rate": sum(1 for x in items if x["hit"]) / len(items),
            "mean_cost": sum(x["cost"] for x in items) / len(items),
            "severe_count": sum(1 for x in items if x["severe"] is True),
            "severe_eligible_count": sum(1 for x in items if x["severe"] is not None),
        }

    base["diagnostics"] = {
        "wrong_count": len(wrong),
        "wrong_mean_cost": (sum(x["cost"] for x in wrong) / len(wrong)) if wrong else 0.0,
        "catastrophic_cost_ge_08_count": sum(1 for x in wrong if x["cost"] >= 0.8),
        "expected_cost_mean": sum(exp_costs) / len(exp_costs),
        "mean_entropy": sum(entropies) / len(entropies),
        "mean_max_prob": sum(max_probs) / len(max_probs),
        "by_source": by_src,
    }
    return base


def _run_objective_step(
    runner: ArmRunner,
    opt: torch.optim.Optimizer,
    cache: FullSequenceCache,
    rows: list[dict],
    group_indices: list[int],
    microbatch: int,
    optimizer_step: int,
    objective_cfg: dict[str, Any],
    s0_head: torch.nn.Module | None,
) -> dict[str, Any]:
    """Execute one optimizer update in FP32 with configurable objective and stage weighting."""
    runner.module.train()
    mult = lr_multiplier(optimizer_step)
    current_lrs = _set_optimizer_lrs(opt, runner.base_lrs, mult)
    opt.zero_grad(set_to_none=True)

    stage_weights = objective_cfg.get("stage_weights", {})
    row_weights = [float(stage_weights.get(rows[idx]["stage"], 1.0)) for idx in group_indices]
    total_weight = sum(row_weights)
    if total_weight <= 0.0:
        raise ValueError(f"Non-positive batch stage weight sum: {total_weight}")

    need_s0 = float(objective_cfg.get("s0_kl_weight", 0.0)) != 0.0
    if need_s0 and s0_head is None:
        raise ValueError("s0_head must be provided when s0_kl_weight != 0")

    weighted_loss_sum = 0.0
    unweighted_ce_sum = 0.0
    microsteps = 0
    all_tied_count = 0
    pre_update_logits: list[list[float]] = []

    cursor = 0
    for start in range(0, len(group_indices), microbatch):
        sub = group_indices[start : start + microbatch]
        sub_weights = row_weights[cursor : cursor + len(sub)]
        cursor += len(sub)
        microsteps += 1

        s0_probs_list: list[torch.Tensor | None]
        if need_s0:
            assert s0_head is not None
            with torch.no_grad():
                s0_feats = cache.load_h0_batch(sub, runner.device)
                s0_probs_list = [s0_head(q, k).float().softmax(-1) for q, k in s0_feats]
        else:
            s0_probs_list = [None] * len(sub)

        logits, _ = runner.forward_cached(cache, sub, return_h1_components=False)
        losses = []
        for idx, z, w, s0_p in zip(sub, logits, sub_weights, s0_probs_list, strict=True):
            row = rows[idx]
            if len(row["best_actions"]) == len(row["valid_moves"]):
                all_tied_count += 1
            pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
            l_row = compute_row_objective(z, row, objective_cfg=objective_cfg, s0_probs=s0_p)
            if not bool(torch.isfinite(l_row)):
                raise RuntimeError(f"Nonfinite objective at step {optimizer_step}, row {row['row_id']}")
            losses.append(w * l_row)
            with torch.no_grad():
                unweighted_ce_sum += float(fit.teacher_loss(z.detach().float(), row).item())

        loss_micro = torch.stack(losses).sum() / float(total_weight)
        loss_micro.backward()
        weighted_loss_sum += float(torch.stack([l.detach() for l in losses]).sum().item())

    grad_norms = {
        g: _group_grad_norm([p for _, p in runner.groups[g]]) for g in runner.group_names
    }
    total_grad_norm = float(
        torch.nn.utils.clip_grad_norm_(runner.all_trainable, GRAD_CLIP, error_if_nonfinite=True).item()
    )
    clipped = total_grad_norm > GRAD_CLIP
    opt.step()

    return {
        "optimizer_step": optimizer_step,
        "microsteps": microsteps,
        "batch_rows": len(group_indices),
        "batch_weight_sum": total_weight,
        "weighted_loss_sum": weighted_loss_sum,
        "unweighted_ce_sum": unweighted_ce_sum,
        "lr_multiplier": mult,
        "current_lrs": dict(zip(runner.group_names, current_lrs, strict=True)),
        "grad_norm_total_before_clip": total_grad_norm,
        "grad_norms_by_group": grad_norms,
        "clipped": clipped,
        "nonfinite_count": 0,
        "all_tied_rows_in_batch": all_tied_count,
        "pre_update_logits": pre_update_logits,
    }


def _build_and_verify_s0_head(
    dev_full_cache: FullSequenceCache,
    dev_full_rows: list[dict],
    s0_dev_full_preds: list[dict],
) -> torch.nn.Module:
    from kev.checkpoint import read_meta
    from kev.model import PointerHead

    meta = read_meta(str(S0_DIR.resolve()))
    s0_head = PointerHead(1024, 256).to(device="cuda", dtype=torch.float32)
    s0_head.load_state_dict({k: v.detach().cpu().clone() for k, v in meta.head.items()})
    s0_head.temperature = 1.0
    s0_head.eval().requires_grad_(False)

    with torch.no_grad():
        feats = dev_full_cache.load_h0_batch(list(range(32)), "cuda")
        max_diff = 0.0
        for row, (q, k), ref in zip(dev_full_rows[:32], feats, s0_dev_full_preds[:32], strict=True):
            probs = s0_head(q, k).float().softmax(-1).cpu().tolist()
            d = max(abs(a - b) for a, b in zip(probs, ref["probabilities"], strict=True))
            max_diff = max(max_diff, d)
            pred_act = row["valid_moves"][max(range(len(probs)), key=probs.__getitem__)]
            if pred_act != ref["predicted_action"]:
                raise RuntimeError(f"S0 head argmax mismatch on {row['row_id']}")
        if max_diff > 1e-5:
            raise RuntimeError(f"S0 head parity diff {max_diff} > 1e-5")
    return s0_head


def _record_phase0_diagnosis(parent_root: Path, c30_root: Path, run_root: Path) -> dict[str, Any]:
    """Persist Phase 0 root-cause quantitative findings cleanly inside run_root/phase0-diagnosis.json."""
    dev512 = read(parent_root / "data" / "dev-full-512.jsonl")
    refs = {
        "S0": read(parent_root / "s0-dev-full-512-preds.jsonl"),
        "parent_U1_ep15": read(parent_root / "U1" / "n-20000" / f"seed-{TRAIN_SEED}" / "predictions" / "dev-full-512-epoch-015.jsonl"),
    }
    u1_30_p = c30_root / "U1" / "n-20000" / f"seed-{TRAIN_SEED}" / "predictions" / "dev-full-512-epoch-030.jsonl"
    h0_30_p = c30_root / "H0" / "n-20000" / f"seed-{TRAIN_SEED}" / "predictions" / "dev-full-512-epoch-030.jsonl"
    if u1_30_p.is_file():
        refs["continue30_U1_ep30"] = read(u1_30_p)
    if h0_30_p.is_file():
        refs["continue30_H0_ep30"] = read(h0_30_p)

    diag = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "qwen_layout": {
            "num_hidden_layers": 24,
            "hidden_size": 1024,
            "full_attention_layers": [3, 7, 11, 15, 19, 23],
            "linear_attention_layers": [i for i in range(24) if i not in (3, 7, 11, 15, 19, 23)],
        },
        "dev_full_512_baselines": {
            name: evaluate_extended_dev512(
                dev512, plist, ref_preds=refs["S0"], checkpoint_id=name, reference_checkpoint_id="S0"
            )
            for name, plist in refs.items()
        },
        "final_test_seeds_used": 0,
    }
    write(run_root / "phase0-diagnosis.json", diag)
    return diag


def run_single_trial(
    *,
    trial_cfg: dict[str, Any],
    run_root: Path,
    run_id: str,
    parent_root: Path,
    code_hashes: dict[str, str],
    train_rows: list[dict],
    train_cache: FullSequenceCache,
    dev_full_rows: list[dict],
    dev_fast_rows: list[dict],
    dev_fast_indices: list[int],
    dev_full_cache: FullSequenceCache,
    dev_hist_rows: list[dict],
    dev_hist_cache: FullSequenceCache,
    probe_rows: list[dict],
    probe_orig_indices: list[int],
    s0_refs: dict[str, list[dict]],
    s0_head: torch.nn.Module,
    short_trial_steps: int | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run one 5-epoch (or short-trial) U1 20k trial from S0 with full logging & atomic recovery."""
    trial_id = trial_cfg["trial_id"]
    arm = trial_cfg["arm"]
    target_epochs = 1 if short_trial_steps is not None else int(trial_cfg["epochs"])
    trial_dir = run_root / "trials" / trial_id
    pred_dir = trial_dir / "predictions"
    ckpt_dir = trial_dir / "checkpoints"
    trial_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    summary_path = trial_dir / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "completed":
            print(f"[{trial_id}] Already completed; reusing verified summary.", flush=True)
            return saved

    train_log = trial_dir / "train.jsonl"
    epochs_log = trial_dir / "epochs.jsonl"
    stdout_log = trial_dir / "stdout.log"

    def _log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    runner = ArmRunner(arm, TRAIN_SEED, BASE_DIR, S0_DIR, "cuda")
    opt = runner.make_optimizer()
    micro = EFFECTIVE_BATCH
    is_short = short_trial_steps is not None
    updates_per_epoch = short_trial_steps if is_short else (SCALE_N // EFFECTIVE_BATCH)
    trial_label = safe_trial_label(arm, trial_id, TRAIN_SEED)

    cfg_path = trial_dir / "resolved-config.json"
    if cfg_path.is_file():
        resolved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        resolved_cfg = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "trial_id": trial_id,
            "trial_label": trial_label,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "scale_n": SCALE_N,
            "train_seed": TRAIN_SEED,
            "is_short_trial": is_short,
            "short_trial_steps": short_trial_steps,
            "created_at": now_iso(),
            "objective": trial_cfg,
            "optimization": {
                "optimizer": "AdamW",
                "betas": list(BETAS),
                "eps": EPS,
                "weight_decay": WEIGHT_DECAY,
                "base_lrs": ARM_LRS[arm],
                "lr_multiplier_formula": "max(0.1, min(1.0, sqrt(1250/t)))",
                "effective_batch_size": EFFECTIVE_BATCH,
                "preferred_microbatch": EFFECTIVE_BATCH,
                "gradient_clip_norm": GRAD_CLIP,
                "row_order_function": "round21_lora_fit.order(n, train_seed, epoch)",
            },
            "numeric_path": {
                "weights": "float32",
                "forward": "float32",
                "loss": "float32",
                "cache": "float32",
                "autocast": False,
                "tf32": False,
                "dropout": 0.0,
                "deterministic_algorithms": True,
            },
            "parameter_manifest": runner.param_manifest,
            "code_files_and_sha256": code_hashes,
            "final_test_seeds_used": 0,
        }
        resolved_cfg["config_sha256"] = identity(resolved_cfg)
        write(cfg_path, resolved_cfg)

    config_sha = resolved_cfg["config_sha256"]

    rec_ptr_path = ckpt_dir / "recovery-pointer.json"
    attempt_id = 1
    epoch = 1
    resume_offset = 0
    opt_step = 0
    examples_seen = 0
    cum_train_sec = 0.0
    cum_eval_sec = 0.0
    recovery_gen = 0
    last_recovery_file: str | None = None
    event_id = 0
    epoch_records: list[dict[str, Any]] = []
    ckpt_manifest: list[dict[str, Any]] = []
    prev_full_preds: list[dict] = s0_refs["dev_full"]
    resumed_ep_loss_sum = 0.0
    resumed_ep_weight_sum = 0.0
    resumed_ep_seen = 0
    oom_events: list[dict[str, Any]] = []

    if rec_ptr_path.is_file():
        ptr = json.loads(rec_ptr_path.read_text(encoding="utf-8"))
        slot_path = ckpt_dir / ptr["file"]
        if digest(slot_path) != ptr["sha256"]:
            raise RuntimeError(f"{trial_id} recovery SHA-256 mismatch: {slot_path}")
        pl = torch.load(slot_path, map_location="cpu", weights_only=False)
        if pl["config_sha256"] != config_sha or pl["trial_id"] != trial_id:
            raise RuntimeError(f"{trial_id} recovery config mismatch")
        runner.load_trainable_state_dict(pl["trainable_state"])
        opt.load_state_dict(pl["optimizer_state"])
        _restore_rngs(pl)
        epoch = int(pl["epoch"])
        resume_offset = int(pl["offset"])
        opt_step = int(pl["optimizer_step"])
        examples_seen = int(pl["examples_seen_total"])
        cum_train_sec = float(pl.get("cumulative_train_seconds", 0.0))
        cum_eval_sec = float(pl.get("cumulative_eval_seconds", 0.0))
        resumed_ep_loss_sum = float(pl.get("epoch_loss_sum", 0.0))
        resumed_ep_weight_sum = float(pl.get("epoch_weight_sum", 0.0))
        resumed_ep_seen = int(pl.get("epoch_samples_seen", 0))
        recovery_gen = int(pl["generation"])
        last_recovery_file = slot_path.name
        if epochs_log.is_file():
            existing_eps = [r for r in read(epochs_log) if int(r["optimizer_step"]) <= opt_step]
            _write_jsonl_atomic(epochs_log, existing_eps)
            epoch_records.extend(existing_eps)
            if existing_eps:
                p512_p = pred_dir / f"dev-full-512-{existing_eps[-1]['checkpoint_id']}.jsonl"
                if p512_p.is_file():
                    prev_full_preds = read(p512_p)
        if train_log.is_file():
            existing_tr = [r for r in read(train_log) if int(r["optimizer_step"]) <= opt_step]
            _write_jsonl_atomic(train_log, existing_tr)
            attempt_id = max((int(r.get("attempt_id", 1)) for r in existing_tr), default=1) + 1
        event_id = max(
            [0]
            + [int(r.get("event_id", 0)) for r in epoch_records]
            + ([int(r.get("event_id", 0)) for r in read(train_log)] if train_log.is_file() else [0])
        )
        _log(f"[{trial_id}] RESUMED attempt={attempt_id}: ep={epoch}, offset={resume_offset}, step={opt_step}")
    else:
        _log(f"[{trial_id}] STARTED {trial_cfg['description']}")

    def _save_recovery(
        cur_ep: int,
        cur_off: int,
        step_n: int,
        ex_n: int,
        order_sha: str,
        ep_ls: float,
        ep_ws: float,
        ep_sn: int,
    ) -> str:
        nonlocal recovery_gen
        recovery_gen += 1
        slot = ckpt_dir / f"recovery-slot-{recovery_gen % 2}.pt"
        pl = {
            "schema_version": 1,
            "run_id": run_id,
            "trial_id": trial_id,
            "config_sha256": config_sha,
            "epoch": cur_ep,
            "offset": cur_off,
            "optimizer_step": step_n,
            "examples_seen_total": ex_n,
            "order_sha256": order_sha,
            "epoch_loss_sum": ep_ls,
            "epoch_weight_sum": ep_ws,
            "epoch_samples_seen": ep_sn,
            "cumulative_train_seconds": cum_train_sec,
            "cumulative_eval_seconds": cum_eval_sec,
            "trainable_state": runner.trainable_state_dict(),
            "optimizer_state": opt.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_cpu_rng": torch.random.get_rng_state(),
            "torch_cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "generation": recovery_gen,
        }
        _atomic_torch(slot, pl)
        write(
            ckpt_dir / "recovery-pointer.json",
            {
                "file": slot.name,
                "sha256": digest(slot),
                "epoch": cur_ep,
                "offset": cur_off,
                "optimizer_step": step_n,
                "generation": recovery_gen,
            },
        )
        return slot.name

    while epoch <= target_epochs:
        seq = fit.order(SCALE_N, TRAIN_SEED, epoch)
        order_sha = identity(seq)
        epoch_end_offset = min(SCALE_N, short_trial_steps * EFFECTIVE_BATCH) if is_short else SCALE_N

        if resume_offset == 0:
            torch.manual_seed(TRAIN_SEED + epoch)
            epoch_loss_sum = 0.0
            epoch_weight_sum = 0.0
            epoch_samples_seen = 0
        else:
            epoch_loss_sum = resumed_ep_loss_sum
            epoch_weight_sum = resumed_ep_weight_sum
            epoch_samples_seen = resumed_ep_seen
            resumed_ep_loss_sum = 0.0
            resumed_ep_weight_sum = 0.0
            resumed_ep_seen = 0

        win_examples = 0
        win_wsum = 0.0
        win_loss_sum = 0.0
        win_ce_sum = 0.0
        win_microsteps = 0
        win_t0 = time.perf_counter()
        epoch_step = resume_offset // EFFECTIVE_BATCH
        torch.cuda.reset_peak_memory_stats()

        offset = resume_offset
        resume_offset = 0

        while offset < epoch_end_offset:
            grp = seq[offset : offset + EFFECTIVE_BATCH]
            opt_step += 1
            epoch_step += 1

            t_st0 = time.perf_counter()
            while True:
                try:
                    st = _run_objective_step(
                        runner, opt, train_cache, train_rows, grp, micro, opt_step, trial_cfg, s0_head
                    )
                    break
                except torch.OutOfMemoryError:
                    idx_m = MICROBATCH_LADDER.index(micro)
                    if idx_m + 1 >= len(MICROBATCH_LADDER):
                        raise
                    micro = MICROBATCH_LADDER[idx_m + 1]
                    oom_events.append({"epoch": epoch, "step": opt_step, "new_microbatch": micro})
                    _log(f"[{trial_id}] CUDA OOM at step {opt_step}; reducing microbatch to {micro}")
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
            torch.cuda.synchronize()
            cum_train_sec += time.perf_counter() - t_st0

            offset += len(grp)
            examples_seen += len(grp)
            epoch_samples_seen += len(grp)
            epoch_loss_sum += st["weighted_loss_sum"]
            epoch_weight_sum += st["batch_weight_sum"]
            win_examples += len(grp)
            win_wsum += st["batch_weight_sum"]
            win_loss_sum += st["weighted_loss_sum"]
            win_ce_sum += st["unweighted_ce_sum"]
            win_microsteps += st["microsteps"]

            if watch is not None:
                super(HeadCapacityWatch, watch).emit_optimizer(
                    trial=trial_label,
                    epoch=epoch,
                    optimizer_step=epoch_step,
                    steps=updates_per_epoch,
                    mean_training_loss=epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                    samples_seen=offset,
                    batch_rows=[train_rows[i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )

            if opt_step % 250 == 0:
                last_recovery_file = _save_recovery(
                    epoch, offset, opt_step, examples_seen, order_sha, epoch_loss_sum, epoch_weight_sum, epoch_samples_seen
                )

            is_epoch_end = offset >= epoch_end_offset
            if (opt_step in (1, 2, 3)) or (opt_step % 50 == 0) or is_epoch_end:
                win_sec = time.perf_counter() - win_t0
                deltas = None
                if opt_step in (1, 2, 3) or is_epoch_end:
                    deltas = {
                        g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
                        for g in runner.group_names
                    }
                event_id += 1
                _append_jsonl(
                    train_log,
                    {
                        "schema_version": 1,
                        "event_id": event_id,
                        "run_id": run_id,
                        "trial_id": trial_id,
                        "attempt_id": attempt_id,
                        "timestamp": now_iso(),
                        "epoch": epoch,
                        "epoch_step": epoch_step,
                        "optimizer_step": opt_step,
                        "examples_seen_total": examples_seen,
                        "window_examples": win_examples,
                        "window_objective_mean": win_loss_sum / max(win_wsum, 1e-12),
                        "window_teacher_ce_mean": win_ce_sum / win_examples,
                        "current_lrs": st["current_lrs"],
                        "lr_multiplier": st["lr_multiplier"],
                        "grad_norm_total_before_clip": st["grad_norm_total_before_clip"],
                        "grad_norms_by_group": st["grad_norms_by_group"],
                        "clipped": st["clipped"],
                        "nonfinite_count": 0,
                        "param_delta_norms_from_s0": deltas,
                        "window_train_seconds": win_sec,
                        "cumulative_train_seconds": cum_train_sec,
                        "cumulative_eval_seconds": cum_eval_sec,
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                        "actual_microbatch": micro,
                        "latest_recovery_checkpoint": last_recovery_file,
                        "order_sha256": order_sha,
                    },
                )
                win_examples = 0
                win_wsum = 0.0
                win_loss_sum = 0.0
                win_ce_sum = 0.0
                win_microsteps = 0
                win_t0 = time.perf_counter()

        runner.verify_frozen_unchanged()
        last_recovery_file = _save_recovery(epoch + 1, 0, opt_step, examples_seen, order_sha, 0.0, 0.0, 0)

        cid = f"epoch-{epoch:03d}"
        t_ev0 = time.perf_counter()
        full_preds = runner.predict_cached(
            dev_full_cache,
            dev_full_rows,
            None,
            batch_size=16,
            run_id=run_id,
            dataset_id=DATASET_ID,
            checkpoint_id=cid,
            split_name="dev-full-512",
        )
        fast_preds = [full_preds[i] for i in dev_fast_indices]
        probe_preds = runner.predict_cached(
            train_cache,
            probe_rows,
            probe_orig_indices,
            batch_size=16,
            run_id=run_id,
            dataset_id=DATASET_ID,
            checkpoint_id=cid,
            split_name="train-probe-128",
        )
        hist_preds = None
        if epoch == target_epochs:
            hist_preds = runner.predict_cached(
                dev_hist_cache,
                dev_hist_rows,
                None,
                batch_size=16,
                run_id=run_id,
                dataset_id=DATASET_ID,
                checkpoint_id=cid,
                split_name="dev-historical-256",
            )
        torch.cuda.synchronize()
        ev_sec = time.perf_counter() - t_ev0
        cum_eval_sec += ev_sec

        full_m = evaluate_extended_dev512(
            dev_full_rows,
            full_preds,
            ref_preds=s0_refs["dev_full"],
            prev_preds=prev_full_preds,
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        fast_m = evaluate_predictions(
            dev_fast_rows,
            fast_preds,
            ref_predictions=s0_refs["dev_fast"],
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        probe_m = evaluate_predictions(
            probe_rows,
            probe_preds,
            ref_predictions=s0_refs["train_probe"],
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        hist_m = (
            evaluate_predictions(
                dev_hist_rows,
                hist_preds,
                ref_predictions=s0_refs["dev_hist"],
                checkpoint_id=cid,
                reference_checkpoint_id="S0",
            )
            if hist_preds is not None
            else None
        )
        prev_full_preds = full_preds

        _write_jsonl_atomic(pred_dir / f"dev-full-512-{cid}.jsonl", full_preds)
        _write_jsonl_atomic(pred_dir / f"dev-fast-128-{cid}.jsonl", fast_preds)
        _write_jsonl_atomic(pred_dir / f"train-probe-128-{cid}.jsonl", probe_preds)
        if hist_preds is not None:
            _write_jsonl_atomic(pred_dir / f"dev-historical-256-{cid}.jsonl", hist_preds)

        # Save every epoch checkpoint briefly or save epoch 5 + best cost; saving every epoch is tiny (~75MB each) and ensures no regret!
        ckpt_info = runner.save_checkpoint(
            ckpt_dir / cid,
            extra_meta={
                "protocol_id": PROTOCOL_ID,
                "run_id": run_id,
                "trial_id": trial_id,
                "train_seed": TRAIN_SEED,
                "checkpoint_id": cid,
                "epoch": epoch,
                "optimizer_step": opt_step,
                "examples_seen_total": examples_seen,
                "config_sha256": config_sha,
            },
        )
        ckpt_manifest.append(
            {
                "checkpoint_id": cid,
                "path": ckpt_info["path"],
                "arm": arm,
                "trial_id": trial_id,
                "loader_version": LOADER_VERSION,
                "epoch": epoch,
                "optimizer_step": opt_step,
                "examples_seen_total": examples_seen,
                "is_fixed_endpoint": (epoch == target_epochs),
                "total_bytes": ckpt_info["total_bytes"],
                "files_sha256": ckpt_info["files"],
                "independent_reload_verified": False,
            }
        )

        if watch is not None:
            watch.emit(
                "evaluate",
                "running",
                trial=trial_label,
                epoch=epoch,
                dev_loss=float(full_m["all"]["teacher_ce_mean"]),
                dev_best_rate=float(full_m["all"]["best_rate"]),
                stage="dev-full-512",
            )

        deltas_s0 = {
            g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
            for g in runner.group_names
        }
        event_id += 1
        ep_rec = {
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "trial_id": trial_id,
            "attempt_id": attempt_id,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": TRAIN_SEED,
            "timestamp": now_iso(),
            "checkpoint_id": cid,
            "epoch": epoch,
            "optimizer_step": opt_step,
            "examples_seen_total": examples_seen,
            "order_sha256": order_sha,
            "param_delta_norms_from_s0": deltas_s0,
            "dev_full_512": full_m,
            "fast_dev": fast_m,
            "train_probe": probe_m,
            "dev_historical_256": hist_m,
            "eval_seconds": ev_sec,
            "cumulative_train_seconds": cum_train_sec,
            "cumulative_eval_seconds": cum_eval_sec,
        }
        _append_jsonl(epochs_log, ep_rec)
        epoch_records.append(ep_rec)

        d5 = full_m["all"]
        dg = full_m["diagnostics"]
        _log(
            f"[{trial_id}] ep={epoch} (step={opt_step}): dev512 cost={d5['mean_cost']:.4f} "
            f"(wrong={dg['wrong_mean_cost']:.4f}, >=0.8={dg['catastrophic_cost_ge_08_count']}, exp={dg['expected_cost_mean']:.4f}) "
            f"sev={d5['severe_count']}/416 hit={d5['best_hits']}/512 ({d5['best_rate']:.3f}) ce={d5['teacher_ce_mean']:.4f} "
            f"| s0_src={dg['by_source']['s0']['mean_cost']:.4f} t_src={dg['by_source']['teacher']['mean_cost']:.4f}"
        )
        epoch += 1

    write(
        ckpt_dir / "manifest.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "trial_id": trial_id,
            "arm": arm,
            "train_seed": TRAIN_SEED,
            "checkpoints": ckpt_manifest,
        },
    )

    del opt, runner
    improve_lora._free_cuda()

    best_ep = min(
        epoch_records,
        key=lambda r: (
            r["dev_full_512"]["all"]["mean_cost"],
            r["dev_full_512"]["all"]["severe_count"],
            r["optimizer_step"],
        ),
    )
    endpoint_rec = epoch_records[-1]

    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "completed",
        "is_short_trial": is_short,
        "run_id": run_id,
        "trial_id": trial_id,
        "trial_label": trial_label,
        "arm": arm,
        "dataset_id": DATASET_ID,
        "train_seed": TRAIN_SEED,
        "completed_at": now_iso(),
        "config_sha256": config_sha,
        "objective": trial_cfg,
        "completed_epochs": int(endpoint_rec["epoch"]),
        "total_optimizer_updates": opt_step,
        "total_examples_seen": examples_seen,
        "actual_microbatch": micro,
        "oom_events": oom_events,
        "fixed_endpoint_checkpoint": endpoint_rec["checkpoint_id"],
        "fixed_endpoint_dev_full_512": endpoint_rec["dev_full_512"],
        "fixed_endpoint_dev_historical_256": endpoint_rec["dev_historical_256"],
        "supplementary_best_cost_checkpoint": best_ep["checkpoint_id"],
        "supplementary_best_cost_dev_full_512": best_ep["dev_full_512"],
        "timing": {
            "cumulative_train_seconds": cum_train_sec,
            "cumulative_eval_seconds": cum_eval_sec,
        },
        "final_test_seeds_used": 0,
    }
    write(summary_path, summary)
    return summary


def _verify_and_load_reused_s0_games(c30_root: Path) -> list[dict[str, Any]]:
    """Verify S0 10-game episodes & traces from continue30 run so we never re-run identical S0 games."""
    gp_dir = c30_root / "games"
    rcfg = _strict_parse_json(gp_dir / "resolved-config.json")
    if (
        rcfg.get("dtype") != "float32"
        or float(rcfg.get("temperature", 0.0)) != 1.0
        or rcfg.get("action_policy") != "legal_argmax_without_teacher_search"
        or rcfg.get("cap") != GAME_CAP
        or rcfg.get("target_tile") != STOP_ON_TARGET
        or rcfg.get("arms", {}).get("S0", {}).get("head_sha256") != S0_HEAD_SHA256
    ):
        raise RuntimeError("continue30 S0 gameplay protocol/weight mismatch; cannot reuse")
    eps = [e for e in _strict_parse_jsonl(gp_dir / "episodes.jsonl") if e["arm_label"] == "S0"]
    by_seed = {int(e["seed"]): e for e in eps}
    out = []
    for s in GAMEPLAY_SCREEN_SEEDS:
        e = by_seed.get(s)
        if e is None or e.get("exception") is not None:
            raise RuntimeError(f"Missing/invalid S0 episode for seed {s}")
        tpath = gp_dir / e["trace_rel"]
        if digest(tpath) != e["trace_sha256"]:
            raise RuntimeError(f"S0 trace SHA-256 mismatch for seed {s}")
        out.append(e)
    return out


def _compute_trace_behavior(trace_paths: list[Path]) -> dict[str, Any]:
    move_counts = Counter()
    ent_list = []
    maxp_list = []
    corner_kept = 0
    mx32_steps = 0
    total_moves = 0
    for tp in trace_paths:
        for m in read(tp):
            act = m["chosen_action"]
            move_counts[act] += 1
            total_moves += 1
            probs = m["probabilities"]
            maxp_list.append(max(probs))
            ent_list.append(-sum(p * math.log(p) for p in probs if p > 1e-12))
            b = m["before"]
            mx = max(v for row in b for v in row)
            if mx >= 32:
                mx32_steps += 1
                if mx in (b[0][0], b[0][3], b[3][0], b[3][3]):
                    corner_kept += 1
    return {
        "total_moves": total_moves,
        "corner_rate_tile_ge_32": (corner_kept / mx32_steps) if mx32_steps > 0 else None,
        "mean_entropy": statistics.mean(ent_list) if ent_list else None,
        "mean_max_prob": statistics.mean(maxp_list) if maxp_list else None,
        "direction_pct": {
            d: round(100.0 * move_counts[d] / max(total_moves, 1), 2) for d in ("up", "down", "left", "right")
        },
    }


def run_phase1_gameplay(
    *,
    run_root: Path,
    run_id: str,
    parent_root: Path,
    c30_root: Path,
    dev_full_rows: list[dict],
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Select top 1-2 Phase-1 winners, independently reload-verify on dev-512, and play 10-seed diagnostic vs S0."""
    summaries = {}
    for tid in PHASE1_TRIALS:
        sp = run_root / "trials" / tid / "summary.json"
        if sp.is_file():
            summaries[tid] = _strict_parse_json(sp)

    if not summaries:
        raise RuntimeError("No completed Phase-1 trials found for phase1-gameplay")

    ordered = sorted(
        summaries.values(),
        key=lambda s: (
            s["fixed_endpoint_dev_full_512"]["all"]["mean_cost"],
            s["fixed_endpoint_dev_full_512"]["all"]["severe_count"],
        ),
    )
    under_s0 = [s for s in ordered if s["fixed_endpoint_dev_full_512"]["all"]["mean_cost"] < 0.14129014664422265]
    selected = under_s0[:2] if under_s0 else ordered[:1]

    s0_eps = _verify_and_load_reused_s0_games(c30_root)
    s0_traces = [c30_root / "games" / e["trace_rel"] for e in s0_eps]
    s0_behavior = _compute_trace_behavior(s0_traces)

    games_dir = run_root / "games_phase1"
    moves_dir = games_dir / "moves"
    moves_dir.mkdir(parents=True, exist_ok=True)
    episodes_log = games_dir / "episodes.jsonl"

    stop_map = {"target": "target_2048", "terminal": "natural_terminal", "capped": "cap_5000"}
    gameplay_results: dict[str, Any] = {
        "S0_reused": {
            "reused_from": str(c30_root / "games"),
            "mean_score": float(statistics.mean(e["score"] for e in s0_eps)),
            "median_score": float(statistics.median(e["score"] for e in s0_eps)),
            "tile_reach": {str(t): sum(1 for e in s0_eps if e["max_tile"] >= t) for t in MILESTONE_TILES},
            "behavior": s0_behavior,
        }
    }

    existing_eps: dict[tuple[str, int], dict[str, Any]] = {}
    if episodes_log.is_file():
        for r in _strict_parse_jsonl(episodes_log):
            tp = games_dir / r["trace_rel"]
            if r.get("exception") is None and tp.is_file() and digest(tp) == r.get("trace_sha256"):
                existing_eps[(r["trial_id"], int(r["seed"]))] = r

    for s in selected:
        tid = s["trial_id"]
        cid = s["fixed_endpoint_checkpoint"]
        trial_dir = run_root / "trials" / tid
        ckpt_dir = trial_dir / "checkpoints" / cid
        val_path = trial_dir / "validation.json"
        cm_path = trial_dir / "checkpoints" / "manifest.json"
        preds_path = trial_dir / "predictions" / f"dev-full-512-{cid}.jsonl"

        cm = _strict_parse_json(cm_path)
        already_rel = any(c["checkpoint_id"] == cid and c.get("independent_reload_verified") for c in cm["checkpoints"])
        if not already_rel:
            if watch is not None:
                watch.emit("evaluate", "running", trial=s["trial_label"], epoch=s["completed_epochs"], stage="independent-reload-512")
            rel_res = verify_independent_reload_full512(
                base_dir=BASE_DIR,
                ckpt_dir=ckpt_dir,
                dev_full_rows=dev_full_rows,
                cached_preds_path=preds_path,
                validation_json_path=val_path,
                ckpt_manifest_path=cm_path,
                checkpoint_id=cid,
            )
            print(f"[{tid}] Independent reload PASSED on 512 dev: max_diff={rel_res['max_abs_prob_diff_vs_cached_training_path']:.2e}, flips={rel_res['argmax_flips']}", flush=True)

        needed = [seed for seed in GAMEPLAY_SCREEN_SEEDS if (tid, seed) not in existing_eps]
        t_arm0 = time.perf_counter()
        if needed:
            if watch is not None:
                watch.emit("gameplay", "running", stage=f"gameplay_{tid}", games=0, total_games=len(GAMEPLAY_SCREEN_SEEDS))
            reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
            try:
                for idx_g, seed in enumerate(needed, start=1):
                    trace_path = moves_dir / f"{tid}_seed_{seed}.jsonl"
                    g = Game.seeded(seed)
                    start_board = nested(g.state)
                    first_reach: dict[str, int | None] = {str(t): None for t in MILESTONE_TILES}
                    t_ep0 = time.perf_counter()
                    infer_sec = 0.0
                    exc_str = None
                    reason = "natural_terminal"
                    with trace_path.open("w", encoding="utf-8", newline="\n") as tf:
                        try:
                            while (sr := game_stop_reason(g, GAME_CAP)) is None:
                                opts = legal(g.state)
                                before = nested(g.state)
                                t_i0 = time.perf_counter()
                                pred = reloaded.predict_rows([{"board": before, "valid_moves": opts}], batch_size=1)[0]
                                torch.cuda.synchronize()
                                infer_sec += time.perf_counter() - t_i0
                                act = pred["predicted"]
                                if act not in opts:
                                    raise RuntimeError(f"Illegal action {act}")
                                after_slide_flat, _ = slide(g.state, act)
                                gained, spawn = g.step(act)
                                cur_max = max(g.state)
                                for t in MILESTONE_TILES:
                                    if cur_max >= t and first_reach[str(t)] is None:
                                        first_reach[str(t)] = g.turn
                                tf.write(
                                    json.dumps(
                                        {
                                            "step": g.turn,
                                            "before": before,
                                            "valid_moves": opts,
                                            "probabilities": pred["probabilities"],
                                            "chosen_action": act,
                                            "after_slide": nested(after_slide_flat),
                                            "after_spawn": nested(g.state),
                                            "spawn": spawn,
                                            "gained": gained,
                                            "cumulative_score": g.score,
                                        },
                                        allow_nan=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                            reason = stop_map[sr]
                        except Exception as exc:
                            exc_str = f"{type(exc).__name__}: {exc}"
                            reason = "exception"
                    ep_rec = {
                        "schema_version": 1,
                        "protocol_id": PROTOCOL_ID,
                        "run_id": run_id,
                        "trial_id": tid,
                        "checkpoint_id": cid,
                        "seed": seed,
                        "start_board": start_board,
                        "score": g.score,
                        "max_tile": max(g.state),
                        "steps": g.turn,
                        "first_reach_step": first_reach,
                        "stop_reason": reason,
                        "total_seconds": time.perf_counter() - t_ep0,
                        "inference_seconds": infer_sec,
                        "exception": exc_str,
                        "trace_rel": trace_path.relative_to(games_dir).as_posix(),
                        "trace_sha256": digest(trace_path),
                    }
                    _append_jsonl(episodes_log, ep_rec)
                    existing_eps[(tid, seed)] = ep_rec
                    print(f"[phase1-gameplay {tid} {idx_g}/{len(needed)}] seed={seed}: score={g.score}, tile={max(g.state)}, steps={g.turn}", flush=True)
                    if watch is not None:
                        watch.emit("gameplay", "running", stage=f"gameplay_{tid}", games=idx_g, total_games=len(GAMEPLAY_SCREEN_SEEDS), seed=seed, score=g.score, tile=max(g.state), turn=g.turn)
            finally:
                reloaded.close()

        cand_eps = [existing_eps[(tid, seed)] for seed in GAMEPLAY_SCREEN_SEEDS]
        co = _summarize_cohort(cand_eps, s0_eps, f"{tid}_vs_S0")
        behavior = _compute_trace_behavior([games_dir / e["trace_rel"] for e in cand_eps])
        gameplay_results[tid] = {
            "checkpoint_id": cid,
            "wall_seconds": time.perf_counter() - t_arm0,
            "mean_score": co["cand_mean_score"],
            "median_score": co["cand_median_score"],
            "paired_vs_S0": {
                "wins": co["paired_wins"],
                "losses": co["paired_losses"],
                "ties": co["paired_ties"],
                "mean_diff": co["paired_bootstrap_score_diff"]["mean_diff"],
                "median_diff": co["paired_bootstrap_score_diff"]["median_diff"],
                "ci95_low": co["paired_bootstrap_score_diff"]["ci95_low"],
                "ci95_high": co["paired_bootstrap_score_diff"]["ci95_high"],
                "crosses_zero": co["paired_bootstrap_score_diff"]["crosses_zero"],
            },
            "tile_reach": co["cand_tile_reach"],
            "behavior": behavior,
            "per_seed": co["per_seed"],
        }

    # Write combined Phase 1 summary table
    p0_diag = _strict_parse_json(run_root / "phase0-diagnosis.json")
    rows_table = []
    for ref_name, m in p0_diag["dev_full_512_baselines"].items():
        rows_table.append(
            {
                "name": ref_name,
                "epochs": 0 if ref_name == "S0" else (15 if "15" in ref_name else 30),
                "mean_cost": m["all"]["mean_cost"],
                "wrong_mean_cost": m["diagnostics"]["wrong_mean_cost"],
                "catastrophic_ge_08": m["diagnostics"]["catastrophic_cost_ge_08_count"],
                "expected_cost": m["diagnostics"]["expected_cost_mean"],
                "severe": m["all"]["severe_count"],
                "best_hits": m["all"]["best_hits"],
                "best_rate": m["all"]["best_rate"],
                "teacher_ce": m["all"]["teacher_ce_mean"],
                "early_cost": m["by_stage"]["early"]["mean_cost"],
                "middle_cost": m["by_stage"]["middle"]["mean_cost"],
                "late_cost": m["by_stage"]["late"]["mean_cost"],
                "s0_src_cost": m["diagnostics"]["by_source"]["s0"]["mean_cost"],
                "teacher_src_cost": m["diagnostics"]["by_source"]["teacher"]["mean_cost"],
            }
        )
    for tid, s in summaries.items():
        m = s["fixed_endpoint_dev_full_512"]
        rows_table.append(
            {
                "name": tid,
                "epochs": s["completed_epochs"],
                "mean_cost": m["all"]["mean_cost"],
                "wrong_mean_cost": m["diagnostics"]["wrong_mean_cost"],
                "catastrophic_ge_08": m["diagnostics"]["catastrophic_cost_ge_08_count"],
                "expected_cost": m["diagnostics"]["expected_cost_mean"],
                "severe": m["all"]["severe_count"],
                "best_hits": m["all"]["best_hits"],
                "best_rate": m["all"]["best_rate"],
                "teacher_ce": m["all"]["teacher_ce_mean"],
                "early_cost": m["by_stage"]["early"]["mean_cost"],
                "middle_cost": m["by_stage"]["middle"]["mean_cost"],
                "late_cost": m["by_stage"]["late"]["mean_cost"],
                "s0_src_cost": m["diagnostics"]["by_source"]["s0"]["mean_cost"],
                "teacher_src_cost": m["diagnostics"]["by_source"]["teacher"]["mean_cost"],
                "hist256_cost": s["fixed_endpoint_dev_historical_256"]["all"]["mean_cost"],
                "hist256_severe": s["fixed_endpoint_dev_historical_256"]["all"]["severe_count"],
                "train_seconds": s["timing"]["cumulative_train_seconds"],
                "best_epoch_within_5": s["supplementary_best_cost_checkpoint"],
                "best_epoch_mean_cost": s["supplementary_best_cost_dev_full_512"]["all"]["mean_cost"],
            }
        )

    phase1_summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "selected_for_gameplay": [s["trial_id"] for s in selected],
        "comparison_table": rows_table,
        "gameplay_10_vs_s0": gameplay_results,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "phase1-summary.json", phase1_summary)
    return phase1_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--c30-root", type=Path, default=DEFAULT_CONTINUE30_ROOT)
    parser.add_argument("--stage", choices=("phase1", "phase1-gameplay", "all"), default="phase1")
    parser.add_argument("--trials", type=str, default=",".join(PHASE1_TRIALS.keys()))
    parser.add_argument("--short-trial", action="store_true")
    parser.add_argument("--short-trial-steps", type=int, default=3)
    args = parser.parse_args(argv)

    trial_ids = [t.strip() for t in args.trials.split(",") if t.strip()]
    for tid in trial_ids:
        if tid not in PHASE1_TRIALS:
            parser.error(f"Unknown trial_id: {tid}")

    run_root = args.run_root.resolve()
    parent_root = args.parent_root.resolve()
    c30_root = args.c30_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "data").mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    with HeadCapacityWatch(run_root) as watch:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        if digest(S0_DIR / "head.pt") != S0_HEAD_SHA256:
            raise ValueError("S0 head.pt SHA-256 mismatch!")

        if not (run_root / "environment.json").is_file():
            write(run_root / "environment.json", _collect_environment())

        hc_dir = Path(__file__).parent
        code_files = [*sorted(hc_dir.glob("*.py")), hc_dir.parent / "artifacts.py", hc_dir.parent / "training_progress.py"]
        code_hashes = snapshot_code(
            run_root,
            code_files,
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.explore_8h", *(argv if argv is not None else sys.argv[1:])]),
        )

        seed_iso = _verify_seed_isolation(
            parent_root,
            GAMEPLAY_SCREEN_SEEDS,
            "e42cf2e5a4d946c0b057304b97a8d2405a494cbcce1d8d4ef652001c889b932d",
        )
        if not (run_root / "phase0-diagnosis.json").is_file():
            _record_phase0_diagnosis(parent_root, c30_root, run_root)

        parent_manifest = _strict_parse_json(parent_root / "data" / "manifest.json")
        tpl_like = {
            "data": {
                "cache_root": ".cache/head-capacity-features",
                "train_sha256": parent_manifest["files_sha256"]["train-20000.jsonl"],
                "full_dev_sha256": parent_manifest["files_sha256"]["dev-full-512.jsonl"],
                "historical_dev_sha256": parent_manifest["files_sha256"]["dev-historical-256.jsonl"],
                "cache_keys": {
                    "train": "505cebb5d3939815c7ab802cdc4fe5b019ce53e650f9e0fb4f251a37e6b96df8",
                    "dev_full": "25b103e39bd87ebb10f6390c3ad96d032d33e66260732e01193a5a989850e2a5",
                    "dev_hist": "627d29e734323ef5fdc243c83c2df76a54e4a744759118f27bfe239a2de691ea",
                },
            }
        }
        train_rows = read(parent_root / "data" / "train-20000.jsonl")
        dev_full_rows = read(parent_root / "data" / "dev-full-512.jsonl")
        dev_fast_rows = read(parent_root / "data" / "dev-fast-128.jsonl")
        dev_hist_rows = read(parent_root / "data" / "dev-historical-256.jsonl")
        probe_rows = read(parent_root / "data" / "train-probe-128.jsonl")
        dev_fast_indices = parent_manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"]
        probe_orig_indices = [int(r["orig_train_index"]) for r in probe_rows]
        s0_refs = {
            "dev_full": read(parent_root / "s0-dev-full-512-preds.jsonl"),
            "dev_fast": read(parent_root / "s0-dev-fast-128-preds.jsonl"),
            "dev_hist": read(parent_root / "s0-dev-historical-256-preds.jsonl"),
            "train_probe": read(parent_root / "s0-train-probe-128-preds.jsonl"),
        }

        caches, cache_summary = _open_verified_caches(tpl_like, parent_root, watch=watch)
        write(run_root / "cache-reuse-summary.json", cache_summary)

        try:
            s0_head = _build_and_verify_s0_head(caches["dev_full"], dev_full_rows, s0_refs["dev_full"])
            if args.stage in ("phase1", "all"):
                for tid in trial_ids:
                    run_single_trial(
                        trial_cfg=PHASE1_TRIALS[tid],
                        run_root=run_root,
                        run_id=run_id,
                        parent_root=parent_root,
                        code_hashes=code_hashes,
                        train_rows=train_rows,
                        train_cache=caches["train"],
                        dev_full_rows=dev_full_rows,
                        dev_fast_rows=dev_fast_rows,
                        dev_fast_indices=dev_fast_indices,
                        dev_full_cache=caches["dev_full"],
                        dev_hist_rows=dev_hist_rows,
                        dev_hist_cache=caches["dev_hist"],
                        probe_rows=probe_rows,
                        probe_orig_indices=probe_orig_indices,
                        s0_refs=s0_refs,
                        s0_head=s0_head,
                        short_trial_steps=(args.short_trial_steps if args.short_trial else None),
                        watch=watch,
                    )
        finally:
            for c in caches.values():
                c.close()

        if args.stage in ("phase1-gameplay", "all") and not args.short_trial:
            run_phase1_gameplay(
                run_root=run_root,
                run_id=run_id,
                parent_root=parent_root,
                c30_root=c30_root,
                dev_full_rows=dev_full_rows,
                seed_isolation=seed_iso,
                watch=watch,
            )

        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
