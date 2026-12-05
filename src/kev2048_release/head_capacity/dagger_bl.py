"""DAgger-BL-R1: On-policy self-play collection, depth-3 teacher relabeling, ep3-anchored Full24_LoRA fine-tuning."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .. import improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan
from ..data import digest, read, write
from ..game import d4, flatten, legal, nested
from ..prepared_data import stage_for
from ..teacher import Teacher, labels as teacher_labels
from .canonical_d4 import canonicalize_row_bl
from .continue30 import (
    BASE_DIR,
    S0_DIR,
    S0_HEAD_SHA256,
    _collect_environment,
    _restore_rngs,
)
from .explore_8h import (
    DATASET_ID,
    GAMEPLAY_SCREEN_SEEDS,
    evaluate_extended_dev512,
    safe_trial_label,
)
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP, compute_row_objective_p2
from .explore_8h_p3 import CONFIRM_SEEDS, FINAL_TEST_IDENTITY
from .explore_ab import (
    ENCODE_BATCH_FAST_FP32,
    INFER_BATCH_GAMEPLAY,
    _arm_stats_from_episodes,
    _check_disk_free,
    _merge_reloaded_for_fast_fp32_inference,
    _play_arm_over_seeds_ab,
    _verify_and_load_reused_s0_confirm30,
)
from .full24_lora import (
    ARM_NAME,
    RECOVERY_INTERVAL_STEPS,
    _evaluate_live_split,
    _partition_trainable_parameters,
    _resolve_init_ckpt,
    lr_multiplier_full24,
    save_full24_lora_checkpoint,
    verify_full24_independent_reload,
)
from .gameplay_eval import GAME_CAP, STOP_ON_TARGET, _summarize_cohort
from .h1_scaled_ablation import (
    DEFAULT_AB_ROOT,
    DEFAULT_P3_ROOT,
    DEFAULT_PARENT_ROOT,
    OBJECTIVE_CFG,
    _canon_bl_behavior,
    _load_ab_canonical_context,
    _load_verified_ab_arm_episodes,
)
from .metrics import EMPTY_BUCKETS, STAGES, empty_bucket, evaluate_predictions
from .models import load_arm_checkpoint
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import (
    BETAS,
    EFFECTIVE_BATCH,
    EPS,
    GRAD_CLIP,
    WEIGHT_DECAY,
    _append_jsonl,
    _atomic_torch,
    _group_delta_norm,
    _group_grad_norm,
    _write_jsonl_atomic,
    now_iso,
)
from .watch import HeadCapacityWatch


PROTOCOL_ID = "dagger-bl-r1-v1"
TRIAL_ID = "DAgger_BL_R1_Full24_1ep"
TEACHER_DIR = Path(".cache/teacher-build-v2")
DEFAULT_EP2_RUN = Path("runs/full24-lora-canonbl-20261125")
DEFAULT_EP3_RUN = Path("runs/full24-lora-ep3-canonbl-20261125")
DEFAULT_EP3_CKPT = DEFAULT_EP3_RUN / "trials/Full24_LoRA_bal_ep3/checkpoints/epoch-003"
DEFAULT_EP3_REF_PREDS = DEFAULT_EP3_RUN / "trials/Full24_LoRA_bal_ep3/predictions/dev-full-512-epoch-003.jsonl"
EXPECTED_EP3_HEAD_SHA256 = "a89efc0204fc4eee8309291eee3318d3758c5fd5bdf398899a1e152697b60315"
EXPECTED_EP3_ADAPTER_SHA256 = "e60564337836d75a6fffda860ae0efae4b672e385bfd07991a2eaecd432133e5"

DEFAULT_R1_RUN = Path("runs/dagger-bl-r1-20261125")
DEFAULT_R1_CKPT = DEFAULT_R1_RUN / "trials/DAgger_BL_R1_Full24_1ep/checkpoints/epoch-001"
DEFAULT_R1_REF_PREDS = DEFAULT_R1_RUN / "trials/DAgger_BL_R1_Full24_1ep/predictions/dev-full-512-epoch-001.jsonl"
EXPECTED_R1_HEAD_SHA256 = "f4cca38a015e442fbf784c597b6d464bb39eca297b9fedfcd7202d4da9937ca3"
EXPECTED_R1_ADAPTER_SHA256 = "e8fb777eabde93eac3748ed03096bd77f6c8aae1fc9c822e1408c31244da5ae6"
EXPECTED_BASE_SHA256 = "dc3533967e638fd31be54f884778d661ef19d9ce1f6edef305b07d539034cdfc"

DAGGER_TRAIN_SEEDS: list[int] = list(range(3111250000, 3111250090))
DAGGER_DEV_SEEDS: list[int] = list(range(3111250090, 3111250100))
DAGGER_SAMPLE_SEED = 96730200
DAGGER_TRAIN_SEED = 96730201

DAGGER_R2_TRAIN_SEEDS: list[int] = list(range(3111260000, 3111260120))
DAGGER_R2_DEV_SEEDS: list[int] = list(range(3111260120, 3111260130))
FRESH_DEV50_SEEDS: list[int] = list(range(3111269000, 3111269050))
DAGGER_R2_SAMPLE_SEED = 96730300
DAGGER_R2_TRAIN_SEED = 96730301

DAGGER_NEW_TARGET = 8000
REPLAY_TARGET = 12000
MIX_TOTAL = 20000
ONPOLICY_DEV_TARGET = 256
DAGGER_STAGE_QUOTAS: dict[str, int] = {"early": 3600, "middle": 3200, "late": 1200}
REPLAY_STAGE_QUOTAS: dict[str, int] = {"early": 5520, "middle": 4560, "late": 1920}

DAGGER_R2_NEW_TARGET = 10000
DAGGER_R2_REPLAY_TARGET = 10000
DAGGER_R2_STAGE_QUOTAS: dict[str, int] = {"early": 2500, "middle": 4500, "late": 3000}
REPLAY_R2_STAGE_QUOTAS: dict[str, int] = {"early": 3500, "middle": 3500, "late": 3000}

HEAD_LR = 1e-5
ADAPTER_LR = 2.5e-6
LR_SCHEDULE = "warmup_cosine"
MID_EVAL_STEP = 625

ROUND_PRESETS: dict[str, dict[str, Any]] = {
    "r1": {
        "round_tag": "r1",
        "protocol_id": PROTOCOL_ID,
        "trial_id": TRIAL_ID,
        "init_ckpt": DEFAULT_EP3_CKPT,
        "init_ref_preds": DEFAULT_EP3_REF_PREDS,
        "expected_head_sha256": EXPECTED_EP3_HEAD_SHA256,
        "expected_adapter_sha256": EXPECTED_EP3_ADAPTER_SHA256,
        "source_policy": "full24_ep3_dagger_r1",
        "sampling_category": "dagger_r1_onpolicy",
        "anchor_label": "ep3",
        "anchor_ckpt_id": "epoch-003",
        "train_seeds": DAGGER_TRAIN_SEEDS,
        "dev_seeds": DAGGER_DEV_SEEDS,
        "sample_seed": DAGGER_SAMPLE_SEED,
        "train_seed": DAGGER_TRAIN_SEED,
        "new_target": DAGGER_NEW_TARGET,
        "replay_target": REPLAY_TARGET,
        "onpolicy_dev_target": ONPOLICY_DEV_TARGET,
        "new_stage_quotas": DAGGER_STAGE_QUOTAS,
        "replay_stage_quotas": REPLAY_STAGE_QUOTAS,
        "miss_frac": 0.60,
        "head_lr": HEAD_LR,
        "adapter_lr": ADAPTER_LR,
        "lr_schedule": LR_SCHEDULE,
        "mid_eval_step": MID_EVAL_STEP,
        "new_file_name": "dagger-r1-8000.jsonl",
        "mix_file_name": "dagger-r1-mix-20000.jsonl",
        "anchor_file_name": "ref-probs-ep3-20000.jsonl",
        "baseline_dev_preds_name": "ep3-onpolicy-dev-256-preds.jsonl",
    },
    "r2": {
        "round_tag": "r2",
        "protocol_id": "dagger-bl-r2-v1",
        "trial_id": "DAgger_BL_R2_Full24_1ep",
        "init_ckpt": DEFAULT_R1_CKPT,
        "init_ref_preds": DEFAULT_R1_REF_PREDS,
        "expected_head_sha256": EXPECTED_R1_HEAD_SHA256,
        "expected_adapter_sha256": EXPECTED_R1_ADAPTER_SHA256,
        "source_policy": "dagger_r1_full24_ep1",
        "sampling_category": "dagger_r2_onpolicy",
        "anchor_label": "r1-epoch-001",
        "anchor_ckpt_id": "epoch-001",
        "train_seeds": DAGGER_R2_TRAIN_SEEDS,
        "dev_seeds": DAGGER_R2_DEV_SEEDS,
        "sample_seed": DAGGER_R2_SAMPLE_SEED,
        "train_seed": DAGGER_R2_TRAIN_SEED,
        "new_target": DAGGER_R2_NEW_TARGET,
        "replay_target": DAGGER_R2_REPLAY_TARGET,
        "onpolicy_dev_target": ONPOLICY_DEV_TARGET,
        "new_stage_quotas": DAGGER_R2_STAGE_QUOTAS,
        "replay_stage_quotas": REPLAY_R2_STAGE_QUOTAS,
        "miss_frac": None,
        "head_lr": 7.5e-6,
        "adapter_lr": 2.0e-6,
        "lr_schedule": LR_SCHEDULE,
        "mid_eval_step": MID_EVAL_STEP,
        "new_file_name": "dagger-r2-10000.jsonl",
        "mix_file_name": "dagger-r2-mix-20000.jsonl",
        "anchor_file_name": "ref-probs-r1-epoch-001-20000.jsonl",
        "baseline_dev_preds_name": "r1-epoch-001-onpolicy-dev-256-preds.jsonl",
    },
}


def get_round_preset(round_name: str) -> dict[str, Any]:
    """Return a shallow copy of the configuration preset for DAgger round ('r1' or 'r2')."""
    if round_name not in ROUND_PRESETS:
        raise ValueError(f"Unknown DAgger round {round_name!r}; expected one of {sorted(ROUND_PRESETS)}")
    return dict(ROUND_PRESETS[round_name])


def _board_sha256(board: Any) -> str:
    flat = tuple(board) if isinstance(board[0], int) else flatten(board)
    return hashlib.sha256(",".join(str(v) for v in flat).encode("ascii")).hexdigest()


def _d4_sha256(board: Any) -> str:
    flat = tuple(board) if isinstance(board[0], int) else flatten(board)
    canon = d4(flat)
    return hashlib.sha256(",".join(str(v) for v in canon).encode("ascii")).hexdigest()


def verify_dagger_seed_isolation(
    *,
    parent_root: Path,
    ab_ctx: dict[str, Any],
    train_seeds: list[int],
    dev_seeds: list[int],
    eval_seeds: list[int] | None = None,
    extra_forbidden_seeds: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Verify strict disjointness across final_test (500), plan splits, historical/canon splits, and DAgger splits."""
    plan = load_plan(Path("runs/preparation-20261123"))
    final_test_list = [int(s) for s in plan["seeds"]["final_test"]]
    actual_final_id = identity(final_test_list)
    if len(final_test_list) != 500 or actual_final_id != FINAL_TEST_IDENTITY:
        raise ValueError(f"Final test seed identity mismatch: len={len(final_test_list)}, id={actual_final_id}")

    final_set = set(final_test_list)
    plan_all_seeds: set[int] = set()
    for val in plan["seeds"].values():
        if isinstance(val, list):
            plan_all_seeds.update(int(s) for s in val)

    train_s = {int(s) for s in train_seeds}
    dev_s = {int(s) for s in dev_seeds}
    eval_s = {int(s) for s in (eval_seeds if eval_seeds is not None else (CONFIRM_SEEDS + GAMEPLAY_SCREEN_SEEDS))}
    dagger_all = train_s | dev_s

    canon_train_seeds = {int(r["episode_seed"]) for r in ab_ctx["train_rows"] if r.get("episode_seed") is not None}
    canon_dev_seeds = {int(r["episode_seed"]) for r in ab_ctx["dev_full_rows"] if r.get("episode_seed") is not None}
    canon_hist_seeds = {int(r["episode_seed"]) for r in ab_ctx["dev_hist_rows"] if r.get("episode_seed") is not None}

    parent_train_seeds = {
        int(r["episode_seed"])
        for r in read(parent_root / "data" / "train-20000.jsonl")
        if r.get("episode_seed") is not None
    }

    overlaps: dict[str, int] = {
        "dagger_train_vs_dagger_dev": len(train_s & dev_s),
        "dagger_vs_final_test": len(dagger_all & final_set),
        "dagger_vs_all_plan_seeds": len(dagger_all & plan_all_seeds),
        "dagger_vs_confirm_and_screen": len(dagger_all & eval_s),
        "dagger_vs_canon_train_20k": len(dagger_all & canon_train_seeds),
        "dagger_vs_canon_dev_512": len(dagger_all & canon_dev_seeds),
        "dagger_vs_canon_hist_256": len(dagger_all & canon_hist_seeds),
        "dagger_vs_parent_train_20k": len(dagger_all & parent_train_seeds),
        "eval_vs_final_test": len(eval_s & final_set),
        "canon_train_vs_final_test": len(canon_train_seeds & final_set),
        "canon_dev_vs_final_test": len(canon_dev_seeds & final_set),
    }
    extra_meta: dict[str, Any] = {}
    if extra_forbidden_seeds:
        seen_extras: list[tuple[str, set[int]]] = []
        for label, seeds in extra_forbidden_seeds.items():
            fset = {int(s) for s in seeds}
            overlaps[f"dagger_vs_{label}"] = len(dagger_all & fset)
            overlaps[f"{label}_vs_final_test"] = len(fset & final_set)
            overlaps[f"{label}_vs_all_plan_seeds"] = len(fset & plan_all_seeds)
            overlaps[f"{label}_vs_confirm_and_screen"] = len(fset & eval_s)
            overlaps[f"{label}_vs_canon_train_20k"] = len(fset & canon_train_seeds)
            overlaps[f"{label}_vs_canon_dev_512"] = len(fset & canon_dev_seeds)
            overlaps[f"{label}_vs_canon_hist_256"] = len(fset & canon_hist_seeds)
            for prev_label, prev_set in seen_extras:
                overlaps[f"{label}_vs_{prev_label}"] = len(fset & prev_set)
            seen_extras.append((label, fset))
            extra_meta[label] = {"count": len(fset), "range": [min(fset), max(fset)] if fset else []}

    if any(v != 0 for v in overlaps.values()):
        raise RuntimeError(f"DAgger seed isolation violated: {overlaps}")

    return {
        "verified_at": now_iso(),
        "final_test_reserved_count": len(final_set),
        "final_test_identity": actual_final_id,
        "final_test_seeds_used": 0,
        "dagger_train_seed_count": len(train_s),
        "dagger_dev_seed_count": len(dev_s),
        "dagger_train_seed_range": [min(train_s), max(train_s)] if train_s else [],
        "dagger_dev_seed_range": [min(dev_s), max(dev_s)] if dev_s else [],
        "extra_disjoint_sets": extra_meta,
        "overlaps": overlaps,
        "passed": True,
    }


def _rebalance_stage_quotas(desired: dict[str, int], avail: dict[str, int], target_total: int) -> dict[str, int]:
    """Allocate target_total across stages without exceeding availability."""
    total_avail = sum(avail.get(s, 0) for s in STAGES)
    effective_target = min(int(target_total), total_avail)
    alloc = {s: min(int(desired.get(s, 0)), int(avail.get(s, 0))) for s in STAGES}
    shortfall = effective_target - sum(alloc.values())
    if shortfall > 0:
        while shortfall > 0:
            surplus = {s: int(avail.get(s, 0)) - alloc[s] for s in STAGES if int(avail.get(s, 0)) > alloc[s]}
            if not surplus:
                break
            surplus_sum = sum(surplus.values())
            added_any = 0
            for s in sorted(surplus, key=lambda k: (-surplus[k], k)):
                give = min(surplus[s], max(1, (shortfall * surplus[s]) // max(surplus_sum, 1)))
                give = min(give, shortfall)
                alloc[s] += give
                shortfall -= give
                added_any += give
                if shortfall <= 0:
                    break
            if added_any == 0:
                break
    elif shortfall < 0:
        excess = -shortfall
        for s in sorted(STAGES, key=lambda k: (-alloc[k], k)):
            take = min(alloc[s], excess)
            alloc[s] -= take
            excess -= take
            if excess <= 0:
                break
    return alloc


def curate_dagger_split(
    rows: list[dict[str, Any]],
    *,
    target_total: int,
    stage_quotas: dict[str, int],
    miss_frac: float | None = 0.60,
    seed: int = DAGGER_SAMPLE_SEED,
) -> list[dict[str, Any]]:
    """Deterministically curate a stage-stratified split with optional miss/hit weighting (severe prioritized)."""
    rng = random.Random(seed)
    by_stage: dict[str, list[dict[str, Any]]] = {s: [] for s in STAGES}
    for r in rows:
        st = r.get("stage")
        if st in by_stage:
            by_stage[st].append(r)

    avail = {s: len(by_stage[s]) for s in STAGES}
    alloc = _rebalance_stage_quotas(stage_quotas, avail, target_total)

    selected: list[dict[str, Any]] = []
    for st in STAGES:
        q = alloc[st]
        pool = list(by_stage[st])
        if q <= 0 or not pool:
            continue
        if miss_frac is None:
            pool_sorted = sorted(pool, key=lambda r: (str(r.get("d4_sha256", "")), str(r.get("row_id", ""))))
            rng.shuffle(pool_sorted)
            selected.extend(pool_sorted[:q])
            continue

        misses_big = [
            r
            for r in pool
            if (not bool(r.get("source_best_hit", True))) and float(r.get("normalized_teacher_regret", 0.0)) >= 0.25
        ]
        misses_small = [
            r
            for r in pool
            if (not bool(r.get("source_best_hit", True))) and float(r.get("normalized_teacher_regret", 0.0)) < 0.25
        ]
        hits = [r for r in pool if bool(r.get("source_best_hit", True))]
        for bucket in (misses_big, misses_small, hits):
            bucket.sort(key=lambda r: (str(r.get("d4_sha256", "")), str(r.get("row_id", ""))))
            rng.shuffle(bucket)

        ordered_misses = misses_big + misses_small
        miss_target = min(len(ordered_misses), int(round(q * float(miss_frac))))
        hit_target = min(len(hits), q - miss_target)
        rem = q - (miss_target + hit_target)
        if rem > 0 and len(ordered_misses) > miss_target:
            add_m = min(rem, len(ordered_misses) - miss_target)
            miss_target += add_m
            rem -= add_m
        if rem > 0 and len(hits) > hit_target:
            add_h = min(rem, len(hits) - hit_target)
            hit_target += add_h
            rem -= add_h

        selected.extend(ordered_misses[:miss_target])
        selected.extend(hits[:hit_target])

    rng.shuffle(selected)
    return selected


def _proportional_stage_quotas(rows: list[dict[str, Any]], target_total: int) -> dict[str, int]:
    counts = {s: sum(1 for r in rows if r.get("stage") == s) for s in STAGES}
    tot = sum(counts.values())
    if tot == 0 or target_total <= 0:
        return {s: 0 for s in STAGES}
    eff = min(target_total, tot)
    quotas = {s: (eff * counts[s]) // tot for s in STAGES}
    rem = eff - sum(quotas.values())
    if rem > 0:
        rems = sorted(STAGES, key=lambda s: (-(eff * counts[s] % tot), -counts[s], s))
        for s in rems[:rem]:
            quotas[s] += 1
    return quotas


def _rollout_summary_stats(eps: list[dict[str, Any]], games_dir: Path) -> dict[str, Any]:
    stats = _arm_stats_from_episodes(eps, games_dir)
    stats["canon_bl_behavior"] = _canon_bl_behavior(games_dir, eps[0]["arm_label"], [int(e["seed"]) for e in eps]) if eps else {}
    stats["under_128_count"] = sum(1 for e in eps if int(e["max_tile"]) < 128)
    return stats


def collect_dagger_rollouts(
    *,
    run_root: Path,
    run_id: str,
    ep3_ckpt: Path,
    train_seeds: list[int],
    dev_seeds: list[int],
    cap: int = GAME_CAP,
    infer_batch_size: int = INFER_BATCH_GAMEPLAY,
    preset: dict[str, Any] | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Stage 1: Collect on-policy BL-canonicalized rollouts using merged FP32 policy."""
    cfg = preset or get_round_preset("r1")
    round_tag = str(cfg["round_tag"])
    protocol_id = str(cfg["protocol_id"])
    data_dir = run_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_path = data_dir / "rollouts-summary.json"
    if summary_path.is_file():
        saved = _strict_parse_json(summary_path)
        if (
            saved.get("status") == "completed"
            and saved.get("train_seed_count") == len(train_seeds)
            and saved.get("dev_seed_count") == len(dev_seeds)
        ):
            print(f"[DAgger-BL-{round_tag.upper()}] Reusing completed rollout traces.", flush=True)
            return saved

    _check_disk_free(MIN_FREE_BYTES_STOP, "before DAgger collect")
    if watch is not None:
        watch.emit("collect", "running", stage=f"rollouts_{cfg['anchor_label']}_train_dev", train_seeds=len(train_seeds), dev_seeds=len(dev_seeds))

    t0 = time.perf_counter()
    train_dir = run_root / "rollouts_train"
    dev_dir = run_root / "rollouts_dev"
    arm_prefix = f"DAgger_{round_tag}"
    train_eps = _play_arm_over_seeds_ab(
        arm_label=f"{arm_prefix}_train" if round_tag != "r1" else "DAgger_ep3_train",
        ckpt_dir=ep3_ckpt,
        seeds=train_seeds,
        games_dir=train_dir,
        run_id=run_id,
        stage_name="dagger_collect_train",
        canonical_bl=True,
        cap=cap,
        infer_batch_size=min(infer_batch_size, max(1, len(train_seeds))),
        merge_for_inference=True,
        watch=watch,
    )
    dev_eps = _play_arm_over_seeds_ab(
        arm_label=f"{arm_prefix}_dev" if round_tag != "r1" else "DAgger_ep3_dev",
        ckpt_dir=ep3_ckpt,
        seeds=dev_seeds,
        games_dir=dev_dir,
        run_id=run_id,
        stage_name="dagger_collect_dev",
        canonical_bl=True,
        cap=cap,
        infer_batch_size=min(infer_batch_size, max(1, len(dev_seeds))),
        merge_for_inference=True,
        watch=watch,
    )
    out = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "status": "completed",
        "generated_at": now_iso(),
        "run_id": run_id,
        "round_tag": round_tag,
        "source_ckpt": str(ep3_ckpt.resolve()),
        "train_seed_count": len(train_eps),
        "dev_seed_count": len(dev_eps),
        "train_rollout_stats": _rollout_summary_stats(train_eps, train_dir),
        "dev_rollout_stats": _rollout_summary_stats(dev_eps, dev_dir),
        "collect_seconds": time.perf_counter() - t0,
        "final_test_seeds_used": 0,
    }
    write(summary_path, out)
    return out


def _label_episodes_pool(
    *,
    games_dir: Path,
    episodes: list[dict[str, Any]],
    teacher: Teacher,
    source_policy: str,
    sampling_category: str,
    source_weight_sha256: str,
    forbidden_d4: set[str],
    split_tag: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dll_sha = teacher.manifest["dll_sha256"]
    best_by_d4: dict[str, dict[str, Any]] = {}
    raw_eligible = 0
    excluded_forbidden = 0
    dedup_dropped = 0
    failures = 0

    for ep in episodes:
        tpath = games_dir / ep["trace_rel"]
        for step in _strict_parse_jsonl(tpath):
            raw_before = step["before"]
            bflat = tuple(raw_before) if isinstance(raw_before[0], int) else flatten(raw_before)
            opts = legal(bflat)
            if len(opts) < 2:
                continue
            st = stage_for(bflat)
            if st not in STAGES:
                continue
            raw_eligible += 1
            d4_hash = _d4_sha256(bflat)
            if d4_hash in forbidden_d4:
                excluded_forbidden += 1
                continue
            try:
                vals = teacher.values(bflat)
                best, best_set, eps = teacher_labels(vals)
            except Exception:
                failures += 1
                continue

            chosen = str(step["chosen_action"])
            mx = max(vals.values())
            mn = min(vals.values())
            span = mx - mn
            raw_gap = float(mx - vals[chosen])
            norm_cost = 0.0 if (chosen in best_set or span <= 0.0) else float(raw_gap / span)
            ecount = int(bflat.count(0))
            row = {
                "row_id": f"{split_tag}:{int(ep['seed'])}:{int(step['step'])}",
                "board": nested(bflat),
                "board_sha256": _board_sha256(bflat),
                "d4_canonical": list(d4(bflat)),
                "d4_sha256": d4_hash,
                "valid_moves": list(opts),
                "action_values": vals,
                "action": best,
                "best_actions": best_set,
                "tie_epsilon": float(eps),
                "teacher_identity": {
                    "source": "local_dll",
                    "depth": int(teacher.depth),
                    "teacher_dll_sha256": dll_sha,
                },
                "source_policy": source_policy,
                "source_weight_sha256": source_weight_sha256,
                "source_action": chosen,
                "source_best_hit": bool(chosen in best_set),
                "teacher_regret": raw_gap,
                "normalized_teacher_regret": norm_cost,
                "episode_seed": int(ep["seed"]),
                "episode_id": str(ep["trace_rel"]),
                "ply": int(step["step"]),
                "stage": st,
                "max_tile": int(max(bflat)),
                "empty_count": ecount,
                "empty_bucket": empty_bucket(ecount),
                "sampling_category": sampling_category,
                "split": split_tag,
            }
            canon_row = canonicalize_row_bl(row)

            prev = best_by_d4.get(d4_hash)
            if prev is None:
                best_by_d4[d4_hash] = canon_row
            else:
                dedup_dropped += 1
                new_key = (float(canon_row["normalized_teacher_regret"]), -int(canon_row["episode_seed"]), -int(canon_row["ply"]))
                old_key = (float(prev["normalized_teacher_regret"]), -int(prev["episode_seed"]), -int(prev["ply"]))
                if new_key > old_key:
                    best_by_d4[d4_hash] = canon_row

    unique_rows = sorted(best_by_d4.values(), key=lambda r: (int(r["episode_seed"]), int(r["ply"])))
    stats = {
        "raw_eligible_steps": raw_eligible,
        "excluded_forbidden_dev_overlap": excluded_forbidden,
        "dedup_dropped": dedup_dropped,
        "label_failures": failures,
        "unique_rows": len(unique_rows),
        "by_stage": {
            st: {
                "n": sum(1 for r in unique_rows if r["stage"] == st),
                "miss": sum(1 for r in unique_rows if r["stage"] == st and not r["source_best_hit"]),
                "mean_cost": float(
                    sum(float(r["normalized_teacher_regret"]) for r in unique_rows if r["stage"] == st)
                    / max(1, sum(1 for r in unique_rows if r["stage"] == st))
                ),
            }
            for st in STAGES
        },
    }
    return unique_rows, stats


def _summarize_curated_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n_rows": len(rows),
        "by_stage": {st: sum(1 for r in rows if r.get("stage") == st) for st in STAGES},
        "by_source_policy": {
            sp: sum(1 for r in rows if r.get("source_policy") == sp)
            for sp in sorted({str(r.get("source_policy")) for r in rows})
        },
        "source_best_hits": sum(1 for r in rows if bool(r.get("source_best_hit"))),
        "source_misses": sum(1 for r in rows if not bool(r.get("source_best_hit"))),
        "source_cost_ge_025": sum(1 for r in rows if float(r.get("normalized_teacher_regret", 0.0)) >= 0.25),
        "source_mean_cost": float(sum(float(r.get("normalized_teacher_regret", 0.0)) for r in rows) / n),
    }


def label_and_curate_dagger_data(
    *,
    run_root: Path,
    ab_ctx: dict[str, Any],
    teacher_dir: Path = TEACHER_DIR,
    new_target: int | None = None,
    replay_target: int | None = None,
    onpolicy_dev_target: int | None = None,
    preset: dict[str, Any] | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Stage 2: Depth-3 teacher relabel traces, verify 0 dev leakage, curate DAgger + replay + onpolicy dev."""
    cfg = preset or get_round_preset("r1")
    round_tag = str(cfg["round_tag"])
    protocol_id = str(cfg["protocol_id"])
    eff_new_target = int(cfg["new_target"] if new_target is None else new_target)
    eff_replay_target = int(cfg["replay_target"] if replay_target is None else replay_target)
    eff_dev_target = int(cfg["onpolicy_dev_target"] if onpolicy_dev_target is None else onpolicy_dev_target)
    sample_seed = int(cfg["sample_seed"])

    data_dir = run_root / "data"
    sum_path = data_dir / "curation-summary.json"
    p_new = data_dir / str(cfg["new_file_name"])
    p_dev = data_dir / "dagger-onpolicy-dev-256.jsonl"
    p_mix = data_dir / str(cfg["mix_file_name"])
    if sum_path.is_file() and p_new.is_file() and p_mix.is_file() and p_dev.is_file():
        saved = _strict_parse_json(sum_path)
        if saved.get("status") == "completed":
            print(f"[DAgger-BL-{round_tag.upper()}] Reusing curated DAgger datasets.", flush=True)
            return saved

    t0 = time.perf_counter()
    if watch is not None:
        watch.emit("label", "running", stage="teacher_depth3_relabel")

    teacher = Teacher(teacher_dir, depth=3)
    forbidden_d4 = {_d4_sha256(r["board"]) for r in ab_ctx["dev_full_rows"] + ab_ctx["dev_hist_rows"]}

    train_dir = run_root / "rollouts_train"
    dev_dir = run_root / "rollouts_dev"
    train_eps = _strict_parse_jsonl(train_dir / "episodes.jsonl")
    dev_eps = _strict_parse_jsonl(dev_dir / "episodes.jsonl")

    train_pool, train_pool_stats = _label_episodes_pool(
        games_dir=train_dir,
        episodes=train_eps,
        teacher=teacher,
        source_policy=str(cfg["source_policy"]),
        sampling_category=str(cfg["sampling_category"]),
        source_weight_sha256=str(cfg["expected_adapter_sha256"]),
        forbidden_d4=forbidden_d4,
        split_tag=f"dagger-{round_tag}-train",
    )
    train_pool_d4 = {r["d4_sha256"] for r in train_pool}
    dev_pool, dev_pool_stats = _label_episodes_pool(
        games_dir=dev_dir,
        episodes=dev_eps,
        teacher=teacher,
        source_policy=str(cfg["source_policy"]),
        sampling_category=str(cfg["sampling_category"]),
        source_weight_sha256=str(cfg["expected_adapter_sha256"]),
        forbidden_d4=forbidden_d4 | train_pool_d4,
        split_tag=f"dagger-{round_tag}-dev",
    )
    dev_pool_d4 = {r["d4_sha256"] for r in dev_pool}

    curated_new = curate_dagger_split(
        train_pool,
        target_total=eff_new_target,
        stage_quotas=dict(cfg["new_stage_quotas"]),
        miss_frac=cfg["miss_frac"],
        seed=sample_seed,
    )
    for i, r in enumerate(curated_new):
        r["row_id"] = f"dagger-{round_tag}:{i:06d}"

    dev_quotas = _proportional_stage_quotas(dev_pool, eff_dev_target)
    curated_dev = curate_dagger_split(
        dev_pool,
        target_total=min(eff_dev_target, len(dev_pool)),
        stage_quotas=dev_quotas,
        miss_frac=None,
        seed=sample_seed + 1,
    )
    for i, r in enumerate(curated_dev):
        r["row_id"] = f"dagger-{round_tag}-dev:{i:06d}"

    forbidden_replay = forbidden_d4 | train_pool_d4 | dev_pool_d4
    replay_candidates = [r for r in ab_ctx["train_rows"] if _d4_sha256(r["board"]) not in forbidden_replay]
    curated_replay = curate_dagger_split(
        replay_candidates,
        target_total=eff_replay_target,
        stage_quotas=dict(cfg["replay_stage_quotas"]),
        miss_frac=None,
        seed=sample_seed + 2,
    )

    mix_rows = list(curated_new) + list(curated_replay)
    random.Random(sample_seed + 3).shuffle(mix_rows)

    mix_ids = [r["row_id"] for r in mix_rows]
    if len(set(mix_ids)) != len(mix_ids):
        raise RuntimeError(f"Duplicate row_id detected in {p_mix.name}")

    new_d4 = {r["d4_sha256"] for r in curated_new}
    mix_d4 = {_d4_sha256(r["board"]) for r in mix_rows}
    if len(new_d4 & forbidden_d4) != 0 or len(mix_d4 & forbidden_d4) != 0:
        raise RuntimeError("Dev-board d4_sha256 leakage detected in curated training rows!")

    _write_jsonl_atomic(p_new, curated_new)
    _write_jsonl_atomic(p_dev, curated_dev)
    _write_jsonl_atomic(p_mix, mix_rows)

    summary = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "status": "completed",
        "generated_at": now_iso(),
        "round_tag": round_tag,
        "miss_frac": cfg["miss_frac"],
        "teacher_depth": int(teacher.depth),
        "teacher_dll_sha256": teacher.manifest["dll_sha256"],
        "forbidden_dev_d4_count": len(forbidden_d4),
        "dev_leakage_in_new": len(new_d4 & forbidden_d4),
        "dev_leakage_in_mix": len(mix_d4 & forbidden_d4),
        "train_pool_stats": train_pool_stats,
        "dev_pool_stats": dev_pool_stats,
        "curated_new_summary": _summarize_curated_rows(curated_new),
        "curated_replay_summary": _summarize_curated_rows(curated_replay),
        "curated_mix_summary": _summarize_curated_rows(mix_rows),
        "curated_onpolicy_dev_summary": _summarize_curated_rows(curated_dev),
        "files_sha256": {
            p_new.name: digest(p_new),
            p_dev.name: digest(p_dev),
            p_mix.name: digest(p_mix),
        },
        "label_and_curate_seconds": time.perf_counter() - t0,
        "final_test_seeds_used": 0,
    }
    write(sum_path, summary)
    return summary


def precompute_ep3_anchor_probs(
    *,
    run_root: Path,
    ab_ctx: dict[str, Any],
    ep3_ckpt: Path,
    ep3_ref_preds_path: Path,
    run_id: str,
    preset: dict[str, Any] | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Stage 3: Precompute FP32 merged anchor KL probs on mix rows + baseline on onpolicy dev 256."""
    cfg = preset or get_round_preset("r1")
    round_tag = str(cfg["round_tag"])
    protocol_id = str(cfg["protocol_id"])
    anchor_label = str(cfg["anchor_label"])
    anchor_ckpt_id = str(cfg["anchor_ckpt_id"])
    train_seed = int(cfg["train_seed"])

    data_dir = run_root / "data"
    sum_path = data_dir / "anchor-summary.json"
    anchor_path = data_dir / str(cfg["anchor_file_name"])
    base_dev_path = data_dir / str(cfg["baseline_dev_preds_name"])
    mix_rows = read(data_dir / str(cfg["mix_file_name"]))
    dev_rows = read(data_dir / "dagger-onpolicy-dev-256.jsonl")

    if sum_path.is_file() and anchor_path.is_file() and base_dev_path.is_file():
        saved = _strict_parse_json(sum_path)
        if saved.get("passed") and saved.get("mix_row_count") == len(mix_rows) and saved.get("onpolicy_dev_count") == len(dev_rows):
            print(f"[DAgger-BL-{round_tag.upper()}] Reusing precomputed {anchor_label} anchor probabilities.", flush=True)
            return saved

    t0 = time.perf_counter()
    resolved_init, init_hashes = _resolve_init_ckpt(ep3_ckpt)
    init_dev_refs = read(ep3_ref_preds_path.resolve())
    reloaded = load_arm_checkpoint(BASE_DIR, resolved_init, device="cuda", merge_adapter=False)
    try:
        actual_base = improve_lora._base_digest(reloaded.model)
        if actual_base != EXPECTED_BASE_SHA256:
            raise RuntimeError(f"Frozen base SHA mismatch in {anchor_label} anchor load: {actual_base}")
        if not _merge_reloaded_for_fast_fp32_inference(reloaded):
            raise RuntimeError(f"Failed to merge {anchor_label} LoRA adapter for FP32 anchor precompute")

        check_rows = ab_ctx["dev_full_rows"][:64]
        check_preds = reloaded.predict_rows(check_rows, batch_size=ENCODE_BATCH_FAST_FP32)
        parity_diffs = [
            max(abs(a - b) for a, b in zip(lp["probabilities"], cp["probabilities"], strict=True))
            for lp, cp in zip(check_preds, init_dev_refs[:64], strict=True)
        ]
        parity_flips = sum(
            1 for lp, cp in zip(check_preds, init_dev_refs[:64], strict=True) if lp["predicted"] != cp["predicted_action"]
        )
        parity_max = max(parity_diffs) if parity_diffs else 0.0
        if parity_max > 1e-4 or parity_flips != 0:
            raise RuntimeError(f"{anchor_label} merged parity failed before anchor precompute: max_diff={parity_max}, flips={parity_flips}")

        anchor_rows: list[dict[str, Any]] = []
        chunk_sz = 512
        for start in range(0, len(mix_rows), chunk_sz):
            sub = mix_rows[start : start + chunk_sz]
            if watch is not None:
                watch.emit("prepare", "running", stage=f"precompute_{anchor_label}_anchor", done=start, total=len(mix_rows))
            preds = reloaded.predict_rows(sub, batch_size=32)
            for row, pred in zip(sub, preds, strict=True):
                anchor_rows.append({"row_id": row["row_id"], "probabilities": [float(v) for v in pred["probabilities"]]})
        if watch is not None:
            watch.emit("prepare", "running", stage=f"precompute_{anchor_label}_anchor", done=len(mix_rows), total=len(mix_rows))

        base_onpolicy_raw = reloaded.predict_rows(dev_rows, batch_size=ENCODE_BATCH_FAST_FP32)
        base_onpolicy_preds = [
            {
                "schema_version": 1,
                "run_id": run_id,
                "arm": ARM_NAME,
                "dataset_id": "dagger-onpolicy-dev-256",
                "train_seed": train_seed,
                "checkpoint_id": f"{anchor_ckpt_id}-{anchor_label}",
                "split": "dagger_onpolicy_dev_256",
                "row_id": row["row_id"],
                "valid_moves": row["valid_moves"],
                "probabilities": [float(v) for v in p["probabilities"]],
                "predicted_action": str(p["predicted"]),
            }
            for row, p in zip(dev_rows, base_onpolicy_raw, strict=True)
        ]
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()

    _write_jsonl_atomic(anchor_path, anchor_rows)
    _write_jsonl_atomic(base_dev_path, base_onpolicy_preds)
    base_onpolicy_m = evaluate_predictions(dev_rows, base_onpolicy_preds, checkpoint_id=anchor_ckpt_id)

    out = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "generated_at": now_iso(),
        "round_tag": round_tag,
        "anchor_ckpt": str(resolved_init),
        "anchor_ckpt_hashes": init_hashes,
        "ep3_ckpt": str(resolved_init),
        "ep3_ckpt_hashes": init_hashes,
        "frozen_base_sha256": EXPECTED_BASE_SHA256,
        "merged_parity_64_max_diff": parity_max,
        "merged_parity_64_flips": parity_flips,
        "mix_row_count": len(anchor_rows),
        "onpolicy_dev_count": len(base_onpolicy_preds),
        "baseline_onpolicy_dev_256": base_onpolicy_m,
        "ep3_onpolicy_dev_256": base_onpolicy_m,
        "files_sha256": {
            anchor_path.name: digest(anchor_path),
            base_dev_path.name: digest(base_dev_path),
        },
        "anchor_seconds": time.perf_counter() - t0,
        "passed": True,
        "final_test_seeds_used": 0,
    }
    write(sum_path, out)
    return out


def _run_dagger_step(
    *,
    model,
    opt: torch.optim.Optimizer,
    parts: dict[str, Any],
    init_snaps: dict[str, list[torch.Tensor]],
    train_rows: list[dict[str, Any]],
    train_encoded: list[dict],
    anchor_probs_list: list[list[float]],
    group_indices: list[int],
    microbatch: int,
    optimizer_step: int,
    total_steps: int,
    head_lr: float,
    adapter_lr: float,
    lr_schedule: str,
) -> dict[str, Any]:
    fit.no_dropout(model)
    mult = lr_multiplier_full24(optimizer_step, total_steps, lr_schedule)
    lrs = [head_lr * mult, adapter_lr * mult]
    for pg, lr_val in zip(opt.param_groups, lrs, strict=True):
        pg["lr"] = lr_val
    opt.zero_grad(set_to_none=True)

    stage_w = OBJECTIVE_CFG["stage_weights"]
    row_weights = [float(stage_w.get(train_rows[idx]["stage"], 1.0)) for idx in group_indices]
    total_weight = sum(row_weights)

    weighted_loss_sum = 0.0
    unweighted_ce_sum = 0.0
    microsteps = 0
    pre_update_logits: list[list[float]] = []

    cursor = 0
    for start in range(0, len(group_indices), microbatch):
        sub = group_indices[start : start + microbatch]
        sub_w = row_weights[cursor : cursor + len(sub)]
        cursor += len(sub)
        microsteps += 1

        sub_enc = [train_encoded[i] for i in sub]
        logits = fit.live_logits(model, sub_enc)
        losses = []
        for idx, z, w in zip(sub, logits, sub_w, strict=True):
            row = train_rows[idx]
            pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
            anchor_p = torch.tensor(anchor_probs_list[idx], dtype=torch.float32, device=z.device)
            l_row = compute_row_objective_p2(z, row, objective_cfg=OBJECTIVE_CFG, s0_probs=anchor_p)
            if not bool(torch.isfinite(l_row)):
                raise RuntimeError(f"Nonfinite objective at step {optimizer_step}, row {row['row_id']}")
            losses.append(w * l_row)
            with torch.no_grad():
                unweighted_ce_sum += float(fit.teacher_loss(z.detach().float(), row).item())

        loss_micro_sum = torch.stack(losses).sum()
        (loss_micro_sum / float(total_weight)).backward()
        weighted_loss_sum += float(loss_micro_sum.detach().item())

    grad_norms = {
        "head": _group_grad_norm(parts["head_params"]),
        "adapter_all": _group_grad_norm(parts["adapter_params"]),
        **{bk: _group_grad_norm([p for _, p in items]) for bk, items in parts["bands"].items()},
    }
    if grad_norms["head"] <= 0.0 or grad_norms["adapter_all"] <= 0.0:
        raise RuntimeError(f"Zero gradient in head or adapter at step {optimizer_step}: {grad_norms}")

    total_grad_norm = float(
        torch.nn.utils.clip_grad_norm_(parts["head_params"] + parts["adapter_params"], GRAD_CLIP, error_if_nonfinite=True).item()
    )
    opt.step()

    delta_norms = {
        "head": _group_delta_norm(parts["head_params"], init_snaps["head"]),
        "adapter_all": _group_delta_norm(parts["adapter_params"], init_snaps["adapter_all"]),
        **{bk: _group_delta_norm([p for _, p in items], init_snaps[bk]) for bk, items in parts["bands"].items()},
    }
    return {
        "optimizer_step": optimizer_step,
        "microsteps": microsteps,
        "batch_weight_sum": total_weight,
        "weighted_loss_sum": weighted_loss_sum,
        "unweighted_ce_sum": unweighted_ce_sum,
        "lr_multiplier": mult,
        "current_lrs": {"head": lrs[0], "adapter": lrs[1]},
        "grad_norm_total_before_clip": total_grad_norm,
        "grad_norms_by_group": grad_norms,
        "clipped": total_grad_norm > GRAD_CLIP,
        "delta_norms_from_init": delta_norms,
        "pre_update_logits": pre_update_logits,
    }


def run_dagger_training(
    *,
    run_root: Path,
    ab_ctx: dict[str, Any],
    ep3_ckpt: Path,
    ep3_ref_preds_path: Path,
    run_id: str,
    code_hashes: dict[str, str],
    trial_id: str = TRIAL_ID,
    head_lr: float = HEAD_LR,
    adapter_lr: float = ADAPTER_LR,
    lr_schedule: str = LR_SCHEDULE,
    mid_eval_step: int = MID_EVAL_STEP,
    preset: dict[str, Any] | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Stage 4: Train 1 epoch of Full24_LoRA from init_ckpt on DAgger 20k mix with KL anchor."""
    cfg = preset or get_round_preset("r1")
    protocol_id = str(cfg["protocol_id"])
    anchor_label = str(cfg["anchor_label"])
    anchor_ckpt_id = str(cfg["anchor_ckpt_id"])
    train_seed = int(cfg["train_seed"])

    tdir = run_root / "trials" / trial_id
    summary_path = tdir / "summary.json"
    if summary_path.is_file():
        saved = _strict_parse_json(summary_path)
        if saved.get("status") == "completed":
            print(f"[{trial_id}] Already completed; reusing verified summary.", flush=True)
            return saved

    _check_disk_free(MIN_FREE_BYTES_STOP, f"before {trial_id}")
    resolved_init_ckpt, init_ckpt_hashes = _resolve_init_ckpt(ep3_ckpt)
    data_dir = run_root / "data"
    mix_rows = read(data_dir / str(cfg["mix_file_name"]))
    anchor_rows = read(data_dir / str(cfg["anchor_file_name"]))
    onpolicy_dev_rows = read(data_dir / "dagger-onpolicy-dev-256.jsonl")
    base_onpolicy_preds = read(data_dir / str(cfg["baseline_dev_preds_name"]))
    if len(mix_rows) != len(anchor_rows):
        raise RuntimeError(f"mix_rows ({len(mix_rows)}) != anchor_rows ({len(anchor_rows)})")
    for mr, ar in zip(mix_rows, anchor_rows, strict=True):
        if mr["row_id"] != ar["row_id"]:
            raise RuntimeError(f"Anchor row_id mismatch: {mr['row_id']} != {ar['row_id']}")
    anchor_probs_list = [list(ar["probabilities"]) for ar in anchor_rows]

    ckpt_dir = tdir / "checkpoints"
    pred_dir = tdir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(exist_ok=True)
    train_log = tdir / "train.jsonl"
    epochs_log = tdir / "epochs.jsonl"
    mid_evals_log = tdir / "mid_evals.jsonl"
    stdout_log = tdir / "stdout.log"

    def _log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
    try:
        fit.no_dropout(model)
        base_digest0 = improve_lora._base_digest(model)
        if base_digest0 != EXPECTED_BASE_SHA256:
            raise RuntimeError(f"Frozen base digest mismatch: {base_digest0}")

        parts = _partition_trainable_parameters(model)
        model.requires_grad_(False)
        for p in parts["head_params"] + parts["adapter_params"]:
            p.requires_grad_(True)
        init_snaps = {
            "head": [p.detach().cpu().clone() for p in parts["head_params"]],
            "adapter_all": [p.detach().cpu().clone() for p in parts["adapter_params"]],
            **{bk: [p.detach().cpu().clone() for _, p in items] for bk, items in parts["bands"].items()},
        }
        opt = torch.optim.AdamW(
            [{"params": parts["head_params"], "lr": head_lr}, {"params": parts["adapter_params"], "lr": adapter_lr}],
            betas=BETAS,
            eps=EPS,
            weight_decay=WEIGHT_DECAY,
        )

        trial_label = safe_trial_label(ARM_NAME, trial_id, train_seed)
        scale_n = len(mix_rows)
        updates_per_epoch = scale_n // EFFECTIVE_BATCH
        total_steps = updates_per_epoch

        cfg_path = tdir / "resolved-config.json"
        if cfg_path.is_file():
            resolved_cfg = _strict_parse_json(cfg_path)
        else:
            resolved_cfg = {
                "schema_version": 1,
                "protocol_id": protocol_id,
                "run_id": run_id,
                "trial_id": trial_id,
                "trial_label": trial_label,
                "arm": ARM_NAME,
                "dataset_id": Path(str(cfg["mix_file_name"])).stem,
                "scale_n": scale_n,
                "train_seed": train_seed,
                "epochs": 1,
                "mid_eval_step": mid_eval_step,
                "init_ckpt": str(resolved_init_ckpt),
                "init_ckpt_hashes": init_ckpt_hashes,
                "kl_anchor": anchor_ckpt_id,
                "objective": OBJECTIVE_CFG,
                "optimization": {
                    "optimizer": "AdamW",
                    "betas": list(BETAS),
                    "eps": EPS,
                    "weight_decay": WEIGHT_DECAY,
                    "base_lrs": {"head": head_lr, "adapter": adapter_lr},
                    "lr_schedule": lr_schedule,
                    "effective_batch_size": EFFECTIVE_BATCH,
                    "preferred_microbatch": EFFECTIVE_BATCH,
                    "gradient_clip_norm": GRAD_CLIP,
                },
                "numeric_path": {
                    "weights": "float32",
                    "forward": "float32",
                    "loss": "float32",
                    "autocast": False,
                    "tf32": False,
                    "dropout": 0.0,
                    "deterministic_algorithms": True,
                    "gradient_checkpointing": True,
                },
                "param_manifest": parts["param_manifest"],
                "initial_base_sha256": base_digest0,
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
        mid_eval_records: list[dict[str, Any]] = []
        ckpt_manifest: list[dict[str, Any]] = []
        prev_full_preds = read(ep3_ref_preds_path.resolve())
        resumed_ep_loss_sum = 0.0
        resumed_ep_weight_sum = 0.0
        micro = EFFECTIVE_BATCH

        from peft import set_peft_model_state_dict

        if rec_ptr_path.is_file():
            ptr = _strict_parse_json(rec_ptr_path)
            slot_path = ckpt_dir / ptr["file"]
            if digest(slot_path) != ptr["sha256"]:
                raise RuntimeError(f"{trial_id} recovery SHA-256 mismatch")
            pl = torch.load(slot_path, map_location="cpu", weights_only=False)
            if pl["config_sha256"] != config_sha or pl["trial_id"] != trial_id:
                raise RuntimeError(f"{trial_id} recovery config mismatch")
            model.head.load_state_dict(pl["head_state"])
            set_peft_model_state_dict(model.lm, pl["adapter_state"])
            opt.load_state_dict(pl["optimizer_state"])
            _restore_rngs(pl)
            epoch = int(pl["epoch"])
            resume_offset = int(pl["offset"])
            opt_step = int(pl["optimizer_step"])
            examples_seen = int(pl["examples_seen_total"])
            cum_train_sec = float(pl["cumulative_train_seconds"])
            cum_eval_sec = float(pl["cumulative_eval_seconds"])
            resumed_ep_loss_sum = float(pl.get("epoch_loss_sum", 0.0))
            resumed_ep_weight_sum = float(pl.get("epoch_weight_sum", 0.0))
            recovery_gen = int(pl["generation"])
            last_recovery_file = slot_path.name
            if epochs_log.is_file():
                existing_eps = [r for r in read(epochs_log) if int(r["optimizer_step"]) <= opt_step]
                _write_jsonl_atomic(epochs_log, existing_eps)
                epoch_records.extend(existing_eps)
            if mid_evals_log.is_file():
                existing_mids = [r for r in read(mid_evals_log) if int(r["optimizer_step"]) <= opt_step]
                _write_jsonl_atomic(mid_evals_log, existing_mids)
                mid_eval_records.extend(existing_mids)
                if existing_mids:
                    p512m = pred_dir / f"dev-full-512-{existing_mids[-1]['checkpoint_id']}.jsonl"
                    if p512m.is_file():
                        prev_full_preds = read(p512m)
            if train_log.is_file():
                existing_tr = [r for r in read(train_log) if int(r["optimizer_step"]) <= opt_step]
                _write_jsonl_atomic(train_log, existing_tr)
                attempt_id = max((int(r.get("attempt_id", 1)) for r in existing_tr), default=1) + 1
            event_id = max(
                [0]
                + [int(r.get("event_id", 0)) for r in epoch_records]
                + [int(r.get("event_id", 0)) for r in mid_eval_records]
                + ([int(r.get("event_id", 0)) for r in read(train_log)] if train_log.is_file() else [0])
            )
            _log(f"[{trial_id}] RESUMED attempt={attempt_id}: ep={epoch}, offset={resume_offset}, step={opt_step}")
        else:
            _log(f"[{trial_id}] STARTED: init={anchor_label}, n={scale_n}, head_lr={head_lr}, adapter_lr={adapter_lr}, schedule={lr_schedule}")

        if watch is not None:
            watch.emit("prepare", "running", stage=f"preencode_dagger_{cfg['round_tag']}_mix_20k")
        t_enc0 = time.perf_counter()
        train_encoded = [native.record(tok, model, r) for r in mix_rows]
        dev_full_encoded = [native.record(tok, model, r) for r in ab_ctx["dev_full_rows"]]
        dev_hist_encoded = [native.record(tok, model, r) for r in ab_ctx["dev_hist_rows"]]
        onpolicy_dev_encoded = [native.record(tok, model, r) for r in onpolicy_dev_rows]
        _log(f"[{trial_id}] Pre-encoded all splits in {time.perf_counter() - t_enc0:.1f}s")

        def _save_recovery(cur_ep: int, cur_off: int, step_n: int, ex_n: int, order_sha: str, ep_ls: float, ep_ws: float) -> str:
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
                "cumulative_train_seconds": cum_train_sec,
                "cumulative_eval_seconds": cum_eval_sec,
                "head_state": improve_lora._head_state(model),
                "adapter_state": improve_lora._adapter_state(model),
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
                {"file": slot.name, "sha256": digest(slot), "epoch": cur_ep, "offset": cur_off, "optimizer_step": step_n, "generation": recovery_gen},
            )
            return slot.name

        if epoch <= 1:
            seq = fit.order(scale_n, train_seed, epoch)
            order_sha = identity(seq)
            if resume_offset == 0:
                torch.manual_seed(train_seed + epoch)
                epoch_loss_sum = 0.0
                epoch_weight_sum = 0.0
            else:
                epoch_loss_sum = resumed_ep_loss_sum
                epoch_weight_sum = resumed_ep_weight_sum
                resumed_ep_loss_sum = 0.0
                resumed_ep_weight_sum = 0.0

            win_examples = 0
            win_wsum = 0.0
            win_loss_sum = 0.0
            win_ce_sum = 0.0
            win_t0 = time.perf_counter()
            epoch_step = resume_offset // EFFECTIVE_BATCH
            torch.cuda.reset_peak_memory_stats()

            offset = resume_offset
            resume_offset = 0
            while offset < scale_n:
                grp = seq[offset : offset + EFFECTIVE_BATCH]
                opt_step += 1
                epoch_step += 1
                t_st0 = time.perf_counter()
                while True:
                    try:
                        st = _run_dagger_step(
                            model=model,
                            opt=opt,
                            parts=parts,
                            init_snaps=init_snaps,
                            train_rows=mix_rows,
                            train_encoded=train_encoded,
                            anchor_probs_list=anchor_probs_list,
                            group_indices=grp,
                            microbatch=micro,
                            optimizer_step=opt_step,
                            total_steps=total_steps,
                            head_lr=head_lr,
                            adapter_lr=adapter_lr,
                            lr_schedule=lr_schedule,
                        )
                        break
                    except torch.OutOfMemoryError:
                        idx_m = MICROBATCH_LADDER.index(micro)
                        if idx_m + 1 >= len(MICROBATCH_LADDER):
                            raise
                        micro = MICROBATCH_LADDER[idx_m + 1]
                        _log(f"[{trial_id}] CUDA OOM at step {opt_step}; reducing microbatch to {micro}")
                        opt.zero_grad(set_to_none=True)
                        improve_lora._free_cuda()
                torch.cuda.synchronize()
                cum_train_sec += time.perf_counter() - t_st0

                offset += len(grp)
                examples_seen += len(grp)
                epoch_loss_sum += st["weighted_loss_sum"]
                epoch_weight_sum += st["batch_weight_sum"]
                win_examples += len(grp)
                win_wsum += st["batch_weight_sum"]
                win_loss_sum += st["weighted_loss_sum"]
                win_ce_sum += st["unweighted_ce_sum"]

                if watch is not None and (epoch_step <= 3 or epoch_step % 10 == 0 or offset >= scale_n):
                    super(HeadCapacityWatch, watch).emit_optimizer(
                        trial=trial_label,
                        epoch=epoch,
                        optimizer_step=epoch_step,
                        steps=updates_per_epoch,
                        mean_training_loss=epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                        samples_seen=offset,
                        batch_rows=[mix_rows[i] for i in grp],
                        batch_indices=grp,
                        pre_update_logits=st["pre_update_logits"],
                    )

                if opt_step % RECOVERY_INTERVAL_STEPS == 0:
                    last_recovery_file = _save_recovery(
                        epoch, offset, opt_step, examples_seen, order_sha, epoch_loss_sum, epoch_weight_sum
                    )

                is_epoch_end = offset >= scale_n
                if (opt_step in (1, 2, 3)) or (opt_step % 50 == 0) or is_epoch_end:
                    win_sec = time.perf_counter() - win_t0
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
                            "delta_norms_from_init": st["delta_norms_from_init"],
                            "clipped": st["clipped"],
                            "window_train_seconds": win_sec,
                            "cumulative_train_seconds": cum_train_sec,
                            "cumulative_eval_seconds": cum_eval_sec,
                            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                            "actual_microbatch": micro,
                            "latest_recovery_checkpoint": last_recovery_file,
                            "order_sha256": order_sha,
                        },
                    )
                    if opt_step % 100 == 0 or is_epoch_end:
                        _log(
                            f"[{trial_id}] ep=1/1 step={epoch_step}/{updates_per_epoch} "
                            f"loss={win_loss_sum / max(win_wsum, 1e-12):.4f} ce={win_ce_sum / win_examples:.4f} "
                            f"lr_m={st['lr_multiplier']:.3f} ({win_sec:.1f}s)"
                        )
                    win_examples = 0
                    win_wsum = 0.0
                    win_loss_sum = 0.0
                    win_ce_sum = 0.0
                    win_t0 = time.perf_counter()

                if mid_eval_step > 0 and epoch_step == mid_eval_step and not any(
                    r.get("epoch") == epoch and r.get("epoch_step") == epoch_step for r in mid_eval_records
                ):
                    mid_cid = f"step-{epoch_step:04d}"
                    t_mev0 = time.perf_counter()
                    mid_full_preds = _evaluate_live_split(
                        model, tok, ab_ctx["dev_full_rows"], encoded=dev_full_encoded, run_id=run_id, checkpoint_id=mid_cid, split_name="canon_dev_full_512"
                    )
                    mid_fast_preds = [mid_full_preds[i] for i in ab_ctx["dev_fast_indices"]]
                    mid_onpolicy_preds = _evaluate_live_split(
                        model, tok, onpolicy_dev_rows, encoded=onpolicy_dev_encoded, run_id=run_id, checkpoint_id=mid_cid, split_name="dagger_onpolicy_dev_256"
                    )
                    torch.cuda.synchronize()
                    cum_eval_sec += time.perf_counter() - t_mev0

                    mid_full_m = evaluate_extended_dev512(
                        ab_ctx["dev_full_rows"],
                        mid_full_preds,
                        ref_preds=ab_ctx["s0_refs"]["dev_full"],
                        prev_preds=prev_full_preds,
                        checkpoint_id=mid_cid,
                        reference_checkpoint_id="S0_canonBL",
                    )
                    mid_fast_m = evaluate_predictions(ab_ctx["dev_fast_rows"], mid_fast_preds, ref_predictions=ab_ctx["s0_refs"]["dev_fast"], checkpoint_id=mid_cid)
                    mid_onpolicy_m = evaluate_predictions(onpolicy_dev_rows, mid_onpolicy_preds, ref_predictions=base_onpolicy_preds, checkpoint_id=mid_cid)
                    prev_full_preds = mid_full_preds

                    _write_jsonl_atomic(pred_dir / f"dev-full-512-{mid_cid}.jsonl", mid_full_preds)
                    _write_jsonl_atomic(pred_dir / f"dev-fast-128-{mid_cid}.jsonl", mid_fast_preds)
                    _write_jsonl_atomic(pred_dir / f"dagger-onpolicy-dev-256-{mid_cid}.jsonl", mid_onpolicy_preds)

                    mid_ckpt_info = save_full24_lora_checkpoint(
                        ckpt_dir / mid_cid,
                        model,
                        meta,
                        resolved_init_ckpt,
                        {
                            "protocol_id": protocol_id,
                            "run_id": run_id,
                            "trial_id": trial_id,
                            "train_seed": train_seed,
                            "checkpoint_id": mid_cid,
                            "epoch": epoch,
                            "epoch_step": epoch_step,
                            "optimizer_step": opt_step,
                            "examples_seen_total": examples_seen,
                            "config_sha256": config_sha,
                        },
                    )
                    ckpt_manifest.append({"checkpoint_id": mid_cid, "path": mid_ckpt_info["path"], "files": mid_ckpt_info["files"]})
                    if watch is not None:
                        super(HeadCapacityWatch, watch).emit_evaluation(
                            trial=trial_label,
                            epoch=epoch,
                            dev_loss=mid_full_m["all"]["mean_cost"],
                            dev_best_rate=mid_full_m["all"]["best_rate"],
                            stage=f"canon_dev_full_512_step{epoch_step:04d}",
                        )
                    delta_mid = {
                        "head": _group_delta_norm(parts["head_params"], init_snaps["head"]),
                        "adapter_all": _group_delta_norm(parts["adapter_params"], init_snaps["adapter_all"]),
                        **{bk: _group_delta_norm([p for _, p in items], init_snaps[bk]) for bk, items in parts["bands"].items()},
                    }
                    event_id += 1
                    mid_rec = {
                        "schema_version": 1,
                        "event_id": event_id,
                        "run_id": run_id,
                        "trial_id": trial_id,
                        "epoch": epoch,
                        "epoch_step": epoch_step,
                        "optimizer_step": opt_step,
                        "examples_seen_total": examples_seen,
                        "checkpoint_id": mid_cid,
                        "delta_norms_from_init": delta_mid,
                        "dev_fast_128": mid_fast_m,
                        "dev_full_512": mid_full_m,
                        "onpolicy_dev_256": mid_onpolicy_m,
                        "cumulative_train_seconds": cum_train_sec,
                        "cumulative_eval_seconds": cum_eval_sec,
                    }
                    _append_jsonl(mid_evals_log, mid_rec)
                    mid_eval_records.append(mid_rec)
                    md5 = mid_full_m["all"]
                    odm = mid_onpolicy_m["all"]
                    _log(
                        f"[{trial_id}] MID-EVAL {mid_cid}: dev512_cost={md5['mean_cost']:.4f} sev={md5['severe_count']}/416 "
                        f"| onpolicy256_cost={odm['mean_cost']:.4f} hit={odm['best_hits']}/{len(onpolicy_dev_rows)} "
                        f"corr/reg={odm['corrected']}/{odm['regressed']} | deltas: head={delta_mid['head']:.3f} L0-11={delta_mid['layers_0_11']:.3f}"
                    )
                    if md5["mean_cost"] > 0.25:
                        raise RuntimeError(f"Mid-eval {mid_cid} collapsed: dev512 mean_cost={md5['mean_cost']:.4f} > 0.25")

            if improve_lora._base_digest(model) != base_digest0:
                raise RuntimeError("Frozen base digest drifted during DAgger training!")
            last_recovery_file = _save_recovery(epoch + 1, 0, opt_step, examples_seen, order_sha, 0.0, 0.0)

            cid = "epoch-001"
            t_ev0 = time.perf_counter()
            full_preds = _evaluate_live_split(
                model, tok, ab_ctx["dev_full_rows"], encoded=dev_full_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_dev_full_512"
            )
            fast_preds = [full_preds[i] for i in ab_ctx["dev_fast_indices"]]
            hist_preds = _evaluate_live_split(
                model, tok, ab_ctx["dev_hist_rows"], encoded=dev_hist_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_dev_historical_256"
            )
            onpolicy_preds = _evaluate_live_split(
                model, tok, onpolicy_dev_rows, encoded=onpolicy_dev_encoded, run_id=run_id, checkpoint_id=cid, split_name="dagger_onpolicy_dev_256"
            )
            torch.cuda.synchronize()
            cum_eval_sec += time.perf_counter() - t_ev0

            full_m = evaluate_extended_dev512(
                ab_ctx["dev_full_rows"],
                full_preds,
                ref_preds=ab_ctx["s0_refs"]["dev_full"],
                prev_preds=prev_full_preds,
                checkpoint_id=cid,
                reference_checkpoint_id="S0_canonBL",
            )
            fast_m = evaluate_predictions(ab_ctx["dev_fast_rows"], fast_preds, ref_predictions=ab_ctx["s0_refs"]["dev_fast"], checkpoint_id=cid)
            hist_m = evaluate_predictions(ab_ctx["dev_hist_rows"], hist_preds, ref_predictions=ab_ctx["s0_refs"]["dev_hist"], checkpoint_id=cid)
            onpolicy_m = evaluate_predictions(onpolicy_dev_rows, onpolicy_preds, ref_predictions=base_onpolicy_preds, checkpoint_id=cid)

            _write_jsonl_atomic(pred_dir / f"dev-full-512-{cid}.jsonl", full_preds)
            _write_jsonl_atomic(pred_dir / f"dev-fast-128-{cid}.jsonl", fast_preds)
            _write_jsonl_atomic(pred_dir / f"dev-historical-256-{cid}.jsonl", hist_preds)
            _write_jsonl_atomic(pred_dir / f"dagger-onpolicy-dev-256-{cid}.jsonl", onpolicy_preds)

            ckpt_info = save_full24_lora_checkpoint(
                ckpt_dir / cid,
                model,
                meta,
                resolved_init_ckpt,
                {
                    "protocol_id": protocol_id,
                    "run_id": run_id,
                    "trial_id": trial_id,
                    "train_seed": train_seed,
                    "checkpoint_id": cid,
                    "epoch": epoch,
                    "optimizer_step": opt_step,
                    "examples_seen_total": examples_seen,
                    "config_sha256": config_sha,
                },
            )
            ckpt_manifest.append({"checkpoint_id": cid, "path": ckpt_info["path"], "files": ckpt_info["files"]})
            if watch is not None:
                super(HeadCapacityWatch, watch).emit_evaluation(
                    trial=trial_label, epoch=epoch, dev_loss=full_m["all"]["mean_cost"], dev_best_rate=full_m["all"]["best_rate"], stage="canon_dev_full_512"
                )

            delta_ep = {
                "head": _group_delta_norm(parts["head_params"], init_snaps["head"]),
                "adapter_all": _group_delta_norm(parts["adapter_params"], init_snaps["adapter_all"]),
                **{bk: _group_delta_norm([p for _, p in items], init_snaps[bk]) for bk, items in parts["bands"].items()},
            }
            event_id += 1
            ep_rec = {
                "schema_version": 1,
                "event_id": event_id,
                "run_id": run_id,
                "trial_id": trial_id,
                "epoch": epoch,
                "optimizer_step": opt_step,
                "examples_seen_total": examples_seen,
                "checkpoint_id": cid,
                "epoch_train_objective_mean": epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                "delta_norms_from_init": delta_ep,
                "dev_fast_128": fast_m,
                "dev_full_512": full_m,
                "dev_historical_256": hist_m,
                "onpolicy_dev_256": onpolicy_m,
                "cumulative_train_seconds": cum_train_sec,
                "cumulative_eval_seconds": cum_eval_sec,
            }
            _append_jsonl(epochs_log, ep_rec)
            epoch_records.append(ep_rec)
            d5 = full_m["all"]
            od = onpolicy_m["all"]
            _log(
                f"[{trial_id}] EPOCH 1/1 DONE: dev512_cost={d5['mean_cost']:.4f} sev={d5['severe_count']}/416 "
                f"hit={d5['best_hits']}/512 ({d5['best_rate']:.3f}) ce={d5['teacher_ce_mean']:.4f} "
                f"| hist256={hist_m['all']['mean_cost']:.4f} | onpolicy256_cost={od['mean_cost']:.4f} "
                f"hit={od['best_hits']}/{len(onpolicy_dev_rows)} corr/reg={od['corrected']}/{od['regressed']}"
            )
            if d5["mean_cost"] > 0.25:
                raise RuntimeError(f"Epoch 1 collapsed: mean_cost={d5['mean_cost']:.4f} > 0.25")

        write(ckpt_dir / "manifest.json", {"schema_version": 1, "protocol_id": protocol_id, "run_id": run_id, "trial_id": trial_id, "checkpoints": ckpt_manifest})
        end_rec = epoch_records[-1]
        base_digest_final = base_digest0
    finally:
        del tok, model, opt
        gc.collect()
        improve_lora._free_cuda()

    cids = [end_rec["checkpoint_id"]]
    if mid_eval_records:
        best_mid = min(mid_eval_records, key=lambda r: (r["dev_full_512"]["all"]["mean_cost"], r["optimizer_step"]))
        if float(best_mid["dev_full_512"]["all"]["mean_cost"]) < float(end_rec["dev_full_512"]["all"]["mean_cost"]):
            cids.append(best_mid["checkpoint_id"])

    reload_res: dict[str, Any] = {}
    for cid in cids:
        if watch is not None:
            watch.emit("evaluate", "running", trial=trial_label, epoch=1, stage=f"reload_{cid}")
        reload_res[cid] = verify_full24_independent_reload(
            ckpt_dir=ckpt_dir / cid,
            eval_rows=ab_ctx["dev_full_rows"],
            cached_preds_path=pred_dir / f"dev-full-512-{cid}.jsonl",
            validation_json_path=tdir / "validation.json",
            ckpt_manifest_path=ckpt_dir / "manifest.json",
            checkpoint_id=cid,
            expected_base_digest=base_digest_final,
            endpoint_checkpoint_id=end_rec["checkpoint_id"],
        )

    summary = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "status": "completed",
        "run_id": run_id,
        "trial_id": trial_id,
        "trial_label": trial_label,
        "arm": ARM_NAME,
        "train_seed": train_seed,
        "init_ckpt": str(resolved_init_ckpt),
        "init_ckpt_hashes": init_ckpt_hashes,
        "completed_epochs": int(end_rec["epoch"]),
        "total_optimizer_updates": opt_step,
        "total_examples_seen": examples_seen,
        "fixed_endpoint_checkpoint": end_rec["checkpoint_id"],
        "fixed_endpoint_dev_full_512": end_rec["dev_full_512"],
        "fixed_endpoint_dev_historical_256": end_rec["dev_historical_256"],
        "fixed_endpoint_onpolicy_dev_256": end_rec["onpolicy_dev_256"],
        "mid_evals": [
            {
                "checkpoint_id": r["checkpoint_id"],
                "epoch": r["epoch"],
                "epoch_step": r["epoch_step"],
                "optimizer_step": r["optimizer_step"],
                "dev_full_512_all": r["dev_full_512"]["all"],
                "dev_fast_128_all": r["dev_fast_128"]["all"],
                "onpolicy_dev_256_all": r["onpolicy_dev_256"]["all"],
                "delta_norms_from_init": r["delta_norms_from_init"],
            }
            for r in mid_eval_records
        ],
        "independent_reloads": reload_res,
        "timing": {"cumulative_train_seconds": cum_train_sec, "cumulative_eval_seconds": cum_eval_sec},
        "final_test_seeds_used": 0,
    }
    write(summary_path, summary)
    return summary


def run_dagger_gameplay(
    *,
    run_root: Path,
    ab_root: Path,
    p3_root: Path,
    ep2_run: Path,
    ep3_run: Path,
    run_id: str,
    seed_isolation: dict[str, Any],
    trial_id: str = TRIAL_ID,
    r1_run: Path | None = None,
    protocol_id: str = PROTOCOL_ID,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Stage 5: Run 30-seed canonBL paired gameplay on CONFIRM_SEEDS (3011242010-3011242039)."""
    t_sum = _strict_parse_json(run_root / "trials" / trial_id / "summary.json")
    cid = t_sum["fixed_endpoint_checkpoint"]
    ckpt_dir = run_root / "trials" / trial_id / "checkpoints" / cid

    games_dir = run_root / "games_30seeds"
    games_dir.mkdir(parents=True, exist_ok=True)
    write(
        games_dir / "resolved-config.json",
        {
            "schema_version": 1,
            "protocol_id": protocol_id,
            "run_id": run_id,
            "created_at": now_iso(),
            "dtype": "float32",
            "tf32": False,
            "autocast": False,
            "deterministic_algorithms": True,
            "temperature": 1.0,
            "action_policy": "legal_argmax_without_teacher_search_canonical_bl",
            "inference_batch_size": INFER_BATCH_GAMEPLAY,
            "merge_adapter_for_inference": True,
            "cap": GAME_CAP,
            "target_tile": STOP_ON_TARGET,
            "seeds": CONFIRM_SEEDS,
            "trial_id": trial_id,
            "checkpoint_id": cid,
            "final_test_seeds_used": 0,
        },
    )

    cand_eps = _play_arm_over_seeds_ab(
        arm_label=trial_id,
        ckpt_dir=ckpt_dir,
        seeds=CONFIRM_SEEDS,
        games_dir=games_dir,
        run_id=run_id,
        stage_name=f"dagger_{trial_id}",
        canonical_bl=True,
        cap=GAME_CAP,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        watch=watch,
    )

    s0_eps = _verify_and_load_reused_s0_confirm30(p3_root)
    s0_bl_eps = _load_verified_ab_arm_episodes(ab_root / "games_planA", "S0_canonBL", CONFIRM_SEEDS)
    rep_bl_eps = _load_verified_ab_arm_episodes(ab_root / "games_planA", "Rep_s96730101_canonBL", CONFIRM_SEEDS)
    u1_eps = _load_verified_ab_arm_episodes(ab_root / "games_planB", "Canon_U1_bal_6ep", CONFIRM_SEEDS)
    l23_eps = _load_verified_ab_arm_episodes(ab_root / "games_planB", "Canon_L23_LoRA_U1_6ep", CONFIRM_SEEDS)
    ep2_eps = _load_verified_ab_arm_episodes(ep2_run / "games_30seeds", "Full24_LoRA_bal_2ep", CONFIRM_SEEDS)
    ep3_eps = _load_verified_ab_arm_episodes(ep3_run / "games_30seeds", "Full24_LoRA_bal_ep3", CONFIRM_SEEDS)

    stats: dict[str, Any] = {
        trial_id: {**_arm_stats_from_episodes(cand_eps, games_dir), "canon_bl_behavior": _canon_bl_behavior(games_dir, trial_id, CONFIRM_SEEDS)},
    }
    paired: dict[str, Any] = {}
    if r1_run is not None:
        r1_gdir = r1_run / "games_30seeds"
        r1_eps = _load_verified_ab_arm_episodes(r1_gdir, "DAgger_BL_R1_Full24_1ep", CONFIRM_SEEDS)
        stats["DAgger_BL_R1_Full24_1ep_reused"] = {
            **_arm_stats_from_episodes(r1_eps, r1_gdir),
            "canon_bl_behavior": _canon_bl_behavior(r1_gdir, "DAgger_BL_R1_Full24_1ep", CONFIRM_SEEDS),
        }
        paired[f"{trial_id}_vs_DAgger_BL_R1_Full24_1ep"] = _summarize_cohort(
            cand_eps, r1_eps, f"{trial_id}_vs_DAgger_BL_R1_Full24_1ep"
        )

    stats.update(
        {
            "Full24_LoRA_bal_ep3_reused": {**_arm_stats_from_episodes(ep3_eps, ep3_run / "games_30seeds"), "canon_bl_behavior": _canon_bl_behavior(ep3_run / "games_30seeds", "Full24_LoRA_bal_ep3", CONFIRM_SEEDS)},
            "Full24_LoRA_bal_2ep_reused": {**_arm_stats_from_episodes(ep2_eps, ep2_run / "games_30seeds"), "canon_bl_behavior": _canon_bl_behavior(ep2_run / "games_30seeds", "Full24_LoRA_bal_2ep", CONFIRM_SEEDS)},
            "Rep_s96730101_canonBL_reused": {**_arm_stats_from_episodes(rep_bl_eps, ab_root / "games_planA"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planA", "Rep_s96730101_canonBL", CONFIRM_SEEDS)},
            "Canon_U1_bal_6ep_reused": {**_arm_stats_from_episodes(u1_eps, ab_root / "games_planB"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planB", "Canon_U1_bal_6ep", CONFIRM_SEEDS)},
            "Canon_L23_LoRA_U1_6ep_reused": {**_arm_stats_from_episodes(l23_eps, ab_root / "games_planB"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planB", "Canon_L23_LoRA_U1_6ep", CONFIRM_SEEDS)},
            "S0_canonBL_reused": {**_arm_stats_from_episodes(s0_bl_eps, ab_root / "games_planA"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planA", "S0_canonBL", CONFIRM_SEEDS)},
            "S0_reused": _arm_stats_from_episodes(s0_eps, p3_root / "games_confirm30"),
        }
    )
    paired.update(
        {
            f"{trial_id}_vs_Full24_LoRA_bal_ep3": _summarize_cohort(cand_eps, ep3_eps, f"{trial_id}_vs_Full24_LoRA_bal_ep3"),
            f"{trial_id}_vs_Full24_LoRA_bal_2ep": _summarize_cohort(cand_eps, ep2_eps, f"{trial_id}_vs_Full24_LoRA_bal_2ep"),
            f"{trial_id}_vs_Rep_canonBL": _summarize_cohort(cand_eps, rep_bl_eps, f"{trial_id}_vs_Rep_canonBL"),
            f"{trial_id}_vs_Canon_U1_bal_6ep": _summarize_cohort(cand_eps, u1_eps, f"{trial_id}_vs_Canon_U1_bal_6ep"),
            f"{trial_id}_vs_Canon_L23_LoRA_U1_6ep": _summarize_cohort(cand_eps, l23_eps, f"{trial_id}_vs_Canon_L23_LoRA_U1_6ep"),
            f"{trial_id}_vs_S0_canonBL": _summarize_cohort(cand_eps, s0_bl_eps, f"{trial_id}_vs_S0_canonBL"),
            f"{trial_id}_vs_S0": _summarize_cohort(cand_eps, s0_eps, f"{trial_id}_vs_S0"),
        }
    )
    out = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "run_id": run_id,
        "generated_at": now_iso(),
        "trial_id": trial_id,
        "checkpoint_id": cid,
        "n_seeds": len(CONFIRM_SEEDS),
        "seeds": CONFIRM_SEEDS,
        "arm_stats": stats,
        "paired_comparisons": paired,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "gameplay-summary.json", out)
    return out


def _trace_teacher_stage_metrics(
    *,
    games_dir: Path,
    episodes: list[dict[str, Any]],
    teacher: Teacher,
) -> dict[str, Any]:
    """Compute depth-3 teacher on-policy stage cost & miss breakdown over a set of gameplay traces."""
    acc: dict[str, list[Any]] = {s: [0, 0, 0.0, 0] for s in STAGES}
    for ep in episodes:
        tpath = games_dir / ep["trace_rel"]
        for step in _strict_parse_jsonl(tpath):
            raw = step["before"]
            bflat = tuple(raw) if isinstance(raw[0], int) else flatten(raw)
            opts = legal(bflat)
            if len(opts) < 2:
                continue
            st = stage_for(bflat)
            if st not in acc:
                continue
            vals = teacher.values(bflat)
            _, best_set, _ = teacher_labels(vals)
            act = str(step["chosen_action"])
            mx = max(vals.values())
            mn = min(vals.values())
            span = mx - mn
            cost = 0.0 if (act in best_set or span <= 0.0) else float((mx - vals[act]) / span)
            acc[st][0] += 1
            acc[st][1] += int(act not in best_set)
            acc[st][2] += cost
            acc[st][3] += int(cost >= 0.25)

    out: dict[str, Any] = {}
    tot_n = sum(v[0] for v in acc.values())
    tot_m = sum(v[1] for v in acc.values())
    tot_c = sum(v[2] for v in acc.values())
    tot_s = sum(v[3] for v in acc.values())
    out["all"] = {
        "n_steps": tot_n,
        "misses": tot_m,
        "miss_rate": float(tot_m / max(1, tot_n)),
        "mean_cost": float(tot_c / max(1, tot_n)),
        "cost_ge_025_count": tot_s,
        "cost_ge_025_rate": float(tot_s / max(1, tot_n)),
    }
    for st, (n, m, cs, sv) in acc.items():
        out[st] = {
            "n_steps": n,
            "misses": m,
            "miss_rate": float(m / max(1, n)),
            "mean_cost": float(cs / max(1, n)),
            "cost_ge_025_count": sv,
            "cost_ge_025_rate": float(sv / max(1, n)),
        }
    return out


def run_fresh50_confirmation(
    *,
    run_root: Path,
    ep3_ckpt: Path,
    r1_ckpt: Path,
    run_id: str,
    seed_isolation: dict[str, Any],
    trial_id: str,
    protocol_id: str,
    seeds: list[int] = FRESH_DEV50_SEEDS,
    teacher_dir: Path = TEACHER_DIR,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run fresh 50-seed 3-way unseen blind-play confirmation (ep3 vs R1 vs R2) + teacher trace error audit."""
    t_sum = _strict_parse_json(run_root / "trials" / trial_id / "summary.json")
    cid = t_sum["fixed_endpoint_checkpoint"]
    r2_ckpt = run_root / "trials" / trial_id / "checkpoints" / cid

    games_dir = run_root / "games_fresh50"
    games_dir.mkdir(parents=True, exist_ok=True)
    write(
        games_dir / "resolved-config.json",
        {
            "schema_version": 1,
            "protocol_id": protocol_id,
            "run_id": run_id,
            "created_at": now_iso(),
            "dtype": "float32",
            "tf32": False,
            "autocast": False,
            "deterministic_algorithms": True,
            "temperature": 1.0,
            "action_policy": "legal_argmax_without_teacher_search_canonical_bl",
            "inference_batch_size": INFER_BATCH_GAMEPLAY,
            "merge_adapter_for_inference": True,
            "cap": GAME_CAP,
            "target_tile": STOP_ON_TARGET,
            "seeds": list(seeds),
            "arms": {
                "Full24_LoRA_bal_ep3": str(ep3_ckpt.resolve()),
                "DAgger_BL_R1_Full24_1ep": str(r1_ckpt.resolve()),
                trial_id: str(r2_ckpt.resolve()),
            },
            "final_test_seeds_used": 0,
        },
    )

    if watch is not None:
        watch.emit("confirm50", "running", stage="fresh50_3way_eval", seeds=len(seeds))

    t0 = time.perf_counter()
    ep3_eps = _play_arm_over_seeds_ab(
        arm_label="Full24_LoRA_bal_ep3",
        ckpt_dir=ep3_ckpt,
        seeds=seeds,
        games_dir=games_dir,
        run_id=run_id,
        stage_name="confirm50_ep3",
        canonical_bl=True,
        cap=GAME_CAP,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        watch=watch,
    )
    r1_eps = _play_arm_over_seeds_ab(
        arm_label="DAgger_BL_R1_Full24_1ep",
        ckpt_dir=r1_ckpt,
        seeds=seeds,
        games_dir=games_dir,
        run_id=run_id,
        stage_name="confirm50_R1",
        canonical_bl=True,
        cap=GAME_CAP,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        watch=watch,
    )
    r2_eps = _play_arm_over_seeds_ab(
        arm_label=trial_id,
        ckpt_dir=r2_ckpt,
        seeds=seeds,
        games_dir=games_dir,
        run_id=run_id,
        stage_name=f"confirm50_{trial_id}",
        canonical_bl=True,
        cap=GAME_CAP,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        watch=watch,
    )

    teacher = Teacher(teacher_dir, depth=3)
    arm_map = [
        ("Full24_LoRA_bal_ep3", ep3_eps),
        ("DAgger_BL_R1_Full24_1ep", r1_eps),
        (trial_id, r2_eps),
    ]
    arm_stats: dict[str, Any] = {}
    teacher_trace_errors: dict[str, Any] = {}
    for arm_name, eps in arm_map:
        arm_stats[arm_name] = _rollout_summary_stats(eps, games_dir)
        teacher_trace_errors[arm_name] = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=eps, teacher=teacher)

    paired = {
        f"{trial_id}_vs_DAgger_BL_R1_Full24_1ep": _summarize_cohort(r2_eps, r1_eps, f"{trial_id}_vs_DAgger_BL_R1_Full24_1ep"),
        f"{trial_id}_vs_Full24_LoRA_bal_ep3": _summarize_cohort(r2_eps, ep3_eps, f"{trial_id}_vs_Full24_LoRA_bal_ep3"),
        "DAgger_BL_R1_Full24_1ep_vs_Full24_LoRA_bal_ep3": _summarize_cohort(
            r1_eps, ep3_eps, "DAgger_BL_R1_Full24_1ep_vs_Full24_LoRA_bal_ep3"
        ),
    }
    out = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "run_id": run_id,
        "generated_at": now_iso(),
        "trial_id": trial_id,
        "checkpoint_id": cid,
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "arm_stats": arm_stats,
        "teacher_trace_errors": teacher_trace_errors,
        "paired_comparisons": paired,
        "elapsed_seconds": time.perf_counter() - t0,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "confirm50-summary.json", out)
    return out


def run_dagger_audit(
    *,
    run_root: Path,
    ab_root: Path,
    out_path: Path,
    trial_id: str = TRIAL_ID,
    new_file_name: str | None = None,
    protocol_id: str = PROTOCOL_ID,
) -> dict[str, Any]:
    """Audit JSON/JSONL, recompute dev512 & onpolicy256, verify all gameplay traces, 0 dev leakage, and final_test=0."""
    dev_rows = _strict_parse_jsonl(ab_root / "data" / "canon-dev-full-512.jsonl")
    hist_rows = _strict_parse_jsonl(ab_root / "data" / "canon-dev-historical-256.jsonl")
    forbidden_d4 = {_d4_sha256(r["board"]) for r in dev_rows + hist_rows}

    json_checked = 0
    jsonl_checked = 0
    recomp_cnt = 0
    traces_cnt = 0
    max_diff = 0.0
    errors: list[str] = []

    for p in sorted(run_root.rglob("*.json")):
        if p.name in ("artifacts.sha256.json", "audit.json"):
            continue
        obj = _strict_parse_json(p)
        json_checked += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
            errors.append(f"Non-zero final_test_seeds_used in {p}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    data_dir = run_root / "data"
    leakage_files: list[Path] = []
    if new_file_name is not None:
        p_cand = data_dir / new_file_name
        if p_cand.is_file():
            leakage_files.append(p_cand)
    elif data_dir.is_dir():
        for p_cand in sorted(data_dir.glob("dagger-r*-*.jsonl")):
            if "mix" not in p_cand.name and "dev" not in p_cand.name:
                leakage_files.append(p_cand)

    leakage_count = 0
    for new_p in leakage_files:
        new_rows = _strict_parse_jsonl(new_p)
        cnt = sum(1 for r in new_rows if _d4_sha256(r["board"]) in forbidden_d4)
        leakage_count += cnt
        if cnt != 0:
            errors.append(f"Dev-board d4_sha256 leakage in {new_p.name}: {cnt}")

    onpolicy_p = data_dir / "dagger-onpolicy-dev-256.jsonl"
    onpolicy_rows = _strict_parse_jsonl(onpolicy_p) if onpolicy_p.is_file() else []

    def _check_metric_block(split_rows: list[dict[str, Any]], preds_path: Path, logged_all: dict[str, Any], tag: str) -> None:
        nonlocal max_diff, recomp_cnt
        preds = _strict_parse_jsonl(preds_path)
        recomp = evaluate_predictions(split_rows, preds)
        for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
            d = abs(float(recomp["all"][k]) - float(logged_all[k]))
            max_diff = max(max_diff, d)
            if d > 1e-8:
                errors.append(f"{tag} mismatch ({k}): diff={d}")
        if recomp["all"]["severe_count"] != logged_all["severe_count"] or recomp["all"]["best_hits"] != logged_all["best_hits"]:
            errors.append(f"{tag} count mismatch")
        recomp_cnt += 1

    sp = run_root / "trials" / trial_id / "summary.json"
    if sp.is_file():
        s = _strict_parse_json(sp)
        cid = s["fixed_endpoint_checkpoint"]
        _check_metric_block(dev_rows, sp.parent / "predictions" / f"dev-full-512-{cid}.jsonl", s["fixed_endpoint_dev_full_512"]["all"], f"{cid}-dev512")
        if onpolicy_rows and s.get("fixed_endpoint_onpolicy_dev_256"):
            _check_metric_block(
                onpolicy_rows,
                sp.parent / "predictions" / f"dagger-onpolicy-dev-256-{cid}.jsonl",
                s["fixed_endpoint_onpolicy_dev_256"]["all"],
                f"{cid}-onpolicy256",
            )
        mid_path = sp.parent / "mid_evals.jsonl"
        if mid_path.is_file():
            for mr in _strict_parse_jsonl(mid_path):
                mcid = mr["checkpoint_id"]
                _check_metric_block(dev_rows, sp.parent / "predictions" / f"dev-full-512-{mcid}.jsonl", mr["dev_full_512"]["all"], f"{mcid}-dev512")
                if onpolicy_rows and mr.get("onpolicy_dev_256"):
                    _check_metric_block(
                        onpolicy_rows,
                        sp.parent / "predictions" / f"dagger-onpolicy-dev-256-{mcid}.jsonl",
                        mr["onpolicy_dev_256"]["all"],
                        f"{mcid}-onpolicy256",
                    )

    for ep_file in sorted(run_root.glob("games*/episodes.jsonl")):
        gdir = ep_file.parent
        for rec in _strict_parse_jsonl(ep_file):
            if rec.get("exception") is not None:
                errors.append(f"Gameplay exception: {rec['exception']}")
                continue
            tpath = gdir / rec["trace_rel"]
            if not tpath.is_file() or digest(tpath) != rec["trace_sha256"]:
                errors.append(f"Trace missing/mismatch: {tpath}")
                continue
            traces_cnt += 1

    plan = load_plan(Path("runs/preparation-20261123"))
    if len(plan["seeds"]["final_test"]) != 500 or identity(plan["seeds"]["final_test"]) != FINAL_TEST_IDENTITY:
        errors.append("Sealed final_test plan identity mismatch")

    audit = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "audited_at": now_iso(),
        "run_root": str(run_root),
        "strict_json_files_checked": json_checked,
        "strict_jsonl_files_checked": jsonl_checked,
        "independent_metric_recomputations": recomp_cnt,
        "max_metric_discrepancy": max_diff,
        "dev_board_d4_leakage": leakage_count,
        "gameplay_traces_verified": traces_cnt,
        "final_test_seeds_used": 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    write(out_path, audit)
    if not audit["passed"]:
        raise RuntimeError(f"DAgger audit FAILED: {errors[:5]}")
    return audit


def run_short_trial_dagger(
    *,
    run_root: Path,
    ab_ctx: dict[str, Any],
    ep3_ckpt: Path,
    ep3_ref_preds_path: Path,
    run_id: str,
    code_hashes: dict[str, str],
    seed_isolation: dict[str, Any],
    preset: dict[str, Any] | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Mandatory short trial: 2 rollouts (cap=40), label, 0 leakage, anchor, step-0 parity, 3-step recovery, reload, 2x5 smoke."""
    cfg = preset or get_round_preset("r1")
    protocol_id = str(cfg["protocol_id"])
    trial_id = str(cfg["trial_id"])
    train_seed = int(cfg["train_seed"])
    head_lr = float(cfg["head_lr"])
    adapter_lr = float(cfg["adapter_lr"])
    lr_schedule = str(cfg["lr_schedule"])

    short_train_seeds = list(cfg["train_seeds"])[:2]
    short_dev_seeds = list(cfg["dev_seeds"])[:1]
    collect_dagger_rollouts(
        run_root=run_root,
        run_id=run_id,
        ep3_ckpt=ep3_ckpt,
        train_seeds=short_train_seeds,
        dev_seeds=short_dev_seeds,
        cap=40,
        infer_batch_size=2,
        preset=cfg,
        watch=watch,
    )
    cur_sum = label_and_curate_dagger_data(
        run_root=run_root,
        ab_ctx=ab_ctx,
        new_target=32,
        replay_target=32,
        onpolicy_dev_target=16,
        preset=cfg,
        watch=watch,
    )
    anc_sum = precompute_ep3_anchor_probs(
        run_root=run_root,
        ab_ctx=ab_ctx,
        ep3_ckpt=ep3_ckpt,
        ep3_ref_preds_path=ep3_ref_preds_path,
        run_id=run_id,
        preset=cfg,
        watch=watch,
    )

    short_tid = f"{trial_id}_short"
    tdir = run_root / "trials" / short_tid
    ckpt_dir = tdir / "checkpoints"
    pred_dir = tdir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    trial_label = safe_trial_label(ARM_NAME, short_tid, train_seed)

    mix_rows = read(run_root / "data" / str(cfg["mix_file_name"]))
    anchor_rows = read(run_root / "data" / str(cfg["anchor_file_name"]))
    anchor_probs = [list(r["probabilities"]) for r in anchor_rows]
    init_refs = read(ep3_ref_preds_path.resolve())
    resolved_init, _ = _resolve_init_ckpt(ep3_ckpt)

    tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init)
    try:
        fit.no_dropout(model)
        base_digest0 = improve_lora._base_digest(model)
        dev32 = ab_ctx["dev_full_rows"][:32]
        step0_preds = _evaluate_live_split(
            model, tok, dev32, batch_size=ENCODE_BATCH_FAST_FP32, run_id=run_id, checkpoint_id="step-000", split_name="canon_dev_32"
        )
        step0_diff = max(
            max(abs(a - b) for a, b in zip(p["probabilities"], r["probabilities"], strict=True))
            for p, r in zip(step0_preds, init_refs[:32], strict=True)
        )
        step0_flips = sum(
            1 for p, r in zip(step0_preds, init_refs[:32], strict=True) if p["predicted_action"] != r["predicted_action"]
        )
        if step0_diff > 1e-5 or step0_flips != 0:
            raise RuntimeError(f"DAgger step-0 parity vs {cfg['anchor_label']} failed: diff={step0_diff}, flips={step0_flips}")

        parts = _partition_trainable_parameters(model)
        model.requires_grad_(False)
        for p in parts["head_params"] + parts["adapter_params"]:
            p.requires_grad_(True)
        init_snaps = {
            "head": [p.detach().cpu().clone() for p in parts["head_params"]],
            "adapter_all": [p.detach().cpu().clone() for p in parts["adapter_params"]],
            **{bk: [p.detach().cpu().clone() for _, p in items] for bk, items in parts["bands"].items()},
        }
        opt = torch.optim.AdamW(
            [{"params": parts["head_params"], "lr": head_lr}, {"params": parts["adapter_params"], "lr": adapter_lr}],
            betas=BETAS,
            eps=EPS,
            weight_decay=WEIGHT_DECAY,
        )

        train_encoded = [native.record(tok, model, r) for r in mix_rows]
        seq = fit.order(len(mix_rows), train_seed, 1)
        step_logs = []
        loss_sum = 0.0
        w_sum = 0.0
        torch.manual_seed(train_seed + 1)

        from peft import set_peft_model_state_dict

        for st_idx in (1, 2):
            grp = seq[(st_idx - 1) * EFFECTIVE_BATCH : st_idx * EFFECTIVE_BATCH]
            st = _run_dagger_step(
                model=model,
                opt=opt,
                parts=parts,
                init_snaps=init_snaps,
                train_rows=mix_rows,
                train_encoded=train_encoded,
                anchor_probs_list=anchor_probs,
                group_indices=grp,
                microbatch=EFFECTIVE_BATCH,
                optimizer_step=st_idx,
                total_steps=3,
                head_lr=head_lr,
                adapter_lr=adapter_lr,
                lr_schedule=lr_schedule,
            )
            loss_sum += st["weighted_loss_sum"]
            w_sum += st["batch_weight_sum"]
            if watch is not None:
                super(HeadCapacityWatch, watch).emit_optimizer(
                    trial=trial_label,
                    epoch=1,
                    optimizer_step=st_idx,
                    steps=3,
                    mean_training_loss=loss_sum / max(w_sum, 1e-12),
                    samples_seen=st_idx * EFFECTIVE_BATCH,
                    batch_rows=[mix_rows[i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )
            step_logs.append({"step": st_idx, "grad_norms": st["grad_norms_by_group"], "deltas": st["delta_norms_from_init"]})

        rec_path = ckpt_dir / "recovery-smoke.pt"
        _atomic_torch(
            rec_path,
            {
                "head_state": improve_lora._head_state(model),
                "adapter_state": improve_lora._adapter_state(model),
                "optimizer_state": opt.state_dict(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_cpu_rng": torch.random.get_rng_state(),
                "torch_cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        )
        pl = torch.load(rec_path, map_location="cpu", weights_only=False)
        model.head.load_state_dict(pl["head_state"])
        set_peft_model_state_dict(model.lm, pl["adapter_state"])
        opt.load_state_dict(pl["optimizer_state"])
        _restore_rngs(pl)

        grp3 = seq[2 * EFFECTIVE_BATCH : 3 * EFFECTIVE_BATCH]
        st3 = _run_dagger_step(
            model=model,
            opt=opt,
            parts=parts,
            init_snaps=init_snaps,
            train_rows=mix_rows,
            train_encoded=train_encoded,
            anchor_probs_list=anchor_probs,
            group_indices=grp3,
            microbatch=EFFECTIVE_BATCH,
            optimizer_step=3,
            total_steps=3,
            head_lr=head_lr,
            adapter_lr=adapter_lr,
            lr_schedule=lr_schedule,
        )
        for band_key in ("layers_0_11", "layers_12_19", "layers_20_23"):
            if st3["grad_norms_by_group"][band_key] <= 0.0:
                raise RuntimeError(f"Zero gradient in {band_key}: {st3['grad_norms_by_group']}")
        if improve_lora._base_digest(model) != base_digest0:
            raise RuntimeError("Frozen base digest changed during DAgger short-trial steps!")

        loss_sum += st3["weighted_loss_sum"]
        w_sum += st3["batch_weight_sum"]
        if watch is not None:
            super(HeadCapacityWatch, watch).emit_optimizer(
                trial=trial_label,
                epoch=1,
                optimizer_step=3,
                steps=3,
                mean_training_loss=loss_sum / max(w_sum, 1e-12),
                samples_seen=3 * EFFECTIVE_BATCH,
                batch_rows=[mix_rows[i] for i in grp3],
                batch_indices=grp3,
                pre_update_logits=st3["pre_update_logits"],
            )
        step_logs.append({"step": 3, "grad_norms": st3["grad_norms_by_group"], "deltas": st3["delta_norms_from_init"]})

        preds32 = _evaluate_live_split(
            model, tok, dev32, batch_size=ENCODE_BATCH_FAST_FP32, run_id=run_id, checkpoint_id="step-003", split_name="canon_dev_32"
        )
        _write_jsonl_atomic(pred_dir / "dev-full-512-step-003.jsonl", preds32)
        ev32 = evaluate_predictions(dev32, preds32, ref_predictions=ab_ctx["s0_refs"]["dev_full"][:32])
        if watch is not None:
            super(HeadCapacityWatch, watch).emit_evaluation(
                trial=trial_label, epoch=1, dev_loss=ev32["all"]["mean_cost"], dev_best_rate=ev32["all"]["best_rate"], stage="canon_dev_32"
            )
        step3_ckpt = ckpt_dir / "step-003"
        save_full24_lora_checkpoint(step3_ckpt, model, meta, resolved_init, {"checkpoint_id": "step-003", "optimizer_step": 3})
        write(ckpt_dir / "manifest.json", {"checkpoints": [{"checkpoint_id": "step-003"}]})
        param_manifest = parts["param_manifest"]
    finally:
        del tok, model
        gc.collect()
        improve_lora._free_cuda()

    rel32 = verify_full24_independent_reload(
        ckpt_dir=step3_ckpt,
        eval_rows=dev32,
        cached_preds_path=pred_dir / "dev-full-512-step-003.jsonl",
        validation_json_path=tdir / "validation.json",
        ckpt_manifest_path=ckpt_dir / "manifest.json",
        checkpoint_id="step-003",
        expected_base_digest=base_digest0,
        endpoint_checkpoint_id="step-003",
    )
    smoke_eps = _play_arm_over_seeds_ab(
        arm_label=short_tid + "_smoke",
        ckpt_dir=step3_ckpt,
        seeds=CONFIRM_SEEDS[:2],
        games_dir=run_root / "games_smoke",
        run_id=run_id,
        stage_name="dagger_smoke_2x5",
        canonical_bl=True,
        cap=5,
        infer_batch_size=2,
        merge_for_inference=True,
        watch=watch,
    )
    out = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "run_id": run_id,
        "round_tag": str(cfg["round_tag"]),
        "trial_id": short_tid,
        "is_short_trial": True,
        "curation": {
            "dev_leakage_in_new": cur_sum["dev_leakage_in_new"],
            "dev_leakage_in_mix": cur_sum["dev_leakage_in_mix"],
            "mix_rows": cur_sum["curated_mix_summary"]["n_rows"],
        },
        "anchor_parity_64": {
            "max_diff": anc_sum["merged_parity_64_max_diff"],
            "flips": anc_sum["merged_parity_64_flips"],
        },
        "param_manifest": param_manifest,
        "base_digest": base_digest0,
        "step0_parity_32": {"max_abs_prob_diff": step0_diff, "flips": step0_flips},
        "train_steps_3": step_logs,
        "reload_32": rel32,
        "smoke_gameplay_episodes": len(smoke_eps),
        "code_hashes": code_hashes,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "short-trial-summary.json", out)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--round", choices=("r1", "r2"), default="r1")
    parser.add_argument("--ab-root", type=Path, default=DEFAULT_AB_ROOT)
    parser.add_argument("--p3-root", type=Path, default=DEFAULT_P3_ROOT)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--ep2-run", type=Path, default=DEFAULT_EP2_RUN)
    parser.add_argument("--ep3-run", type=Path, default=DEFAULT_EP3_RUN)
    parser.add_argument("--r1-run", type=Path, default=DEFAULT_R1_RUN)
    parser.add_argument("--ep3-ckpt", type=Path, default=None)
    parser.add_argument("--ep3-ref-preds", type=Path, default=None)
    parser.add_argument("--trial-id", type=str, default=None)
    parser.add_argument("--mode", choices=("short-trial", "collect", "label", "anchor", "train", "gameplay", "confirm50", "audit", "all"), default="all")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    preset = get_round_preset(args.round)

    run_root = args.run_root.resolve()
    ab_root = args.ab_root.resolve()
    p3_root = args.p3_root.resolve()
    parent_root = args.parent_root.resolve()
    ep2_run = args.ep2_run.resolve()
    ep3_run = args.ep3_run.resolve()
    r1_run = args.r1_run.resolve()
    init_ckpt = (preset["init_ckpt"] if args.ep3_ckpt is None else args.ep3_ckpt).resolve()
    init_ref_preds = (preset["init_ref_preds"] if args.ep3_ref_preds is None else args.ep3_ref_preds).resolve()
    trial_id = str(preset["trial_id"] if args.trial_id is None else args.trial_id)
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    with HeadCapacityWatch(run_root) as watch:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        if digest(S0_DIR / "head.pt") != S0_HEAD_SHA256:
            raise ValueError("S0 head.pt SHA-256 mismatch!")
        if (
            digest(init_ckpt / "head.pt") != preset["expected_head_sha256"]
            or digest(init_ckpt / "adapter_model.safetensors") != preset["expected_adapter_sha256"]
        ):
            raise ValueError(f"Init checkpoint SHA-256 mismatch in {init_ckpt}")
        if not (run_root / "environment.json").is_file():
            write(run_root / "environment.json", _collect_environment())

        hc_dir = Path(__file__).parent
        code_files = [*sorted(hc_dir.glob("*.py")), hc_dir.parent / "artifacts.py", hc_dir.parent / "training_progress.py", hc_dir.parent / "teacher.py"]
        code_hashes = snapshot_code(
            run_root,
            code_files,
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.dagger_bl", *(argv if argv is not None else sys.argv[1:])]),
        )
        ab_ctx = _load_ab_canonical_context(ab_root)
        extra_forbidden = (
            {"r1_rollout": DAGGER_TRAIN_SEEDS + DAGGER_DEV_SEEDS, "fresh_dev50": FRESH_DEV50_SEEDS}
            if args.round == "r2"
            else None
        )
        seed_iso = verify_dagger_seed_isolation(
            parent_root=parent_root,
            ab_ctx=ab_ctx,
            train_seeds=list(preset["train_seeds"]),
            dev_seeds=list(preset["dev_seeds"]),
            extra_forbidden_seeds=extra_forbidden,
        )

        if args.mode == "short-trial":
            run_short_trial_dagger(
                run_root=run_root,
                ab_ctx=ab_ctx,
                ep3_ckpt=init_ckpt,
                ep3_ref_preds_path=init_ref_preds,
                run_id=run_id,
                code_hashes=code_hashes,
                seed_isolation=seed_iso,
                preset=preset,
                watch=watch,
            )
        if args.mode in ("collect", "all"):
            collect_dagger_rollouts(
                run_root=run_root,
                run_id=run_id,
                ep3_ckpt=init_ckpt,
                train_seeds=list(preset["train_seeds"]),
                dev_seeds=list(preset["dev_seeds"]),
                preset=preset,
                watch=watch,
            )
        if args.mode in ("label", "all"):
            label_and_curate_dagger_data(run_root=run_root, ab_ctx=ab_ctx, preset=preset, watch=watch)
        if args.mode in ("anchor", "all"):
            precompute_ep3_anchor_probs(
                run_root=run_root,
                ab_ctx=ab_ctx,
                ep3_ckpt=init_ckpt,
                ep3_ref_preds_path=init_ref_preds,
                run_id=run_id,
                preset=preset,
                watch=watch,
            )
        if args.mode in ("train", "all"):
            run_dagger_training(
                run_root=run_root,
                ab_ctx=ab_ctx,
                ep3_ckpt=init_ckpt,
                ep3_ref_preds_path=init_ref_preds,
                run_id=run_id,
                code_hashes=code_hashes,
                trial_id=trial_id,
                head_lr=float(preset["head_lr"]),
                adapter_lr=float(preset["adapter_lr"]),
                lr_schedule=str(preset["lr_schedule"]),
                mid_eval_step=int(preset["mid_eval_step"]),
                preset=preset,
                watch=watch,
            )
        if args.mode in ("gameplay", "all"):
            run_dagger_gameplay(
                run_root=run_root,
                ab_root=ab_root,
                p3_root=p3_root,
                ep2_run=ep2_run,
                ep3_run=ep3_run,
                run_id=run_id,
                seed_isolation=seed_iso,
                trial_id=trial_id,
                r1_run=r1_run if args.round == "r2" else None,
                protocol_id=str(preset["protocol_id"]),
                watch=watch,
            )
        if args.mode == "confirm50" or (args.mode == "all" and args.round == "r2"):
            run_fresh50_confirmation(
                run_root=run_root,
                ep3_ckpt=DEFAULT_EP3_CKPT.resolve(),
                r1_ckpt=DEFAULT_R1_CKPT.resolve(),
                run_id=run_id,
                seed_isolation=seed_iso,
                trial_id=trial_id,
                protocol_id=str(preset["protocol_id"]),
                watch=watch,
            )
        if args.mode in ("audit", "all"):
            ares = run_dagger_audit(
                run_root=run_root,
                ab_root=ab_root,
                out_path=run_root / "audit.json",
                trial_id=trial_id,
                new_file_name=str(preset["new_file_name"]),
                protocol_id=str(preset["protocol_id"]),
            )
            print(
                f"[dagger-audit] PASSED: json={ares['strict_json_files_checked']} jsonl={ares['strict_jsonl_files_checked']} "
                f"traces={ares['gameplay_traces_verified']} recomp={ares['independent_metric_recomputations']} "
                f"leakage={ares['dev_board_d4_leakage']} max_diff={ares['max_metric_discrepancy']:.2e}",
                flush=True,
            )
        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
