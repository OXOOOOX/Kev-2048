"""Plan A+B driver: D4 Bottom-Left canonical inference check, canonical training, batched FP32 gameplay, & audit."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from .. import device as device_mod, improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from .cache import FullSequenceCache, build_or_load_cache
from .canonical_d4 import (
    board_corner_stats,
    canonicalize_row_bl,
    predict_canonical_bl_batch,
)
from .continue30 import (
    BASE_DIR,
    DEFAULT_PARENT_ROOT,
    S0_DIR,
    S0_HEAD_SHA256,
    SCALE_N,
    TRAIN_SEED,
    _collect_environment,
    _verify_seed_isolation,
)
from .explore_8h import (
    DATASET_ID,
    GAMEPLAY_SCREEN_SEEDS,
    _build_and_verify_s0_head,
    _compute_trace_behavior,
    evaluate_extended_dev512,
    safe_trial_label,
)
from .explore_8h_p2 import (
    FlexArmRunner,
    MIN_FREE_BYTES_STOP,
    _run_objective_step_p2,
    load_flex_checkpoint,
    run_trial_p2,
    save_flex_checkpoint,
    verify_flex_independent_reload_full512,
)
from .explore_8h_p3 import CONFIRM_SEEDS, FINAL_TEST_IDENTITY, SECOND_TRAIN_SEED, _ckpt_hashes
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .metrics import evaluate_predictions
from .models import load_unmerged_s0
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import EFFECTIVE_BATCH, _append_jsonl, _write_jsonl_atomic, now_iso
from .watch import HeadCapacityWatch


PROTOCOL_ID = "explore-ab-canonical-bl-v1"
DEFAULT_PHASE3_ROOT = Path("runs/explore8h-p3-20261125")
CANON_CACHE_ROOT = Path(".cache/head-capacity-canon-bl")
SMOKE_CACHE_ROOT = Path(".cache/head-capacity-canon-bl-smoke")
MIN_FREE_BYTES_CANON_CACHE = 35 * (1024**3)
ENCODE_BATCH_FAST_FP32 = 16
INFER_BATCH_GAMEPLAY = 30

REP_P3_CKPT = Path("runs/explore8h-p3-20261125/trials/P3_rep_s96730101/checkpoints/epoch-005")

PLAN_B_ARM_SPECS: list[dict[str, Any]] = [
    {
        "trial_id": "Canon_U1_bal_6ep",
        "phase": "plan_b_train",
        "arm": "U1",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "quad_cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.25,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
        "lr_overrides": None,
        "description": "Canonical BL U1 (18.88M): anchored balanced + cosine_tail, 6 epochs",
    },
    {
        "trial_id": "Canon_L23_LoRA_U1_6ep",
        "phase": "plan_b_train",
        "arm": "L23_LoRA_U1",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "quad_cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.25,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
        "lr_overrides": None,
        "description": "Canonical BL L23_LoRA_U1 (19.28M): anchored balanced + cosine_tail, 6 epochs",
    },
]

# Measured pure-FP32 benchmark record on RTX 3080 Laptop GPU (task-757)
MEASURED_ACCELERATION_BENCHMARK = {
    "gpu": "NVIDIA GeForce RTX 3080 Laptop GPU",
    "torch": "2.15.0+cu132",
    "transformers": "5.24.0",
    "nvcc_system": "CUDA v12.8",
    "cl_exe": None,
    "triton_installed": False,
    "fla_installed": False,
    "causal_conv1d_installed": False,
    "benchmark_64_boards_dev_full": [
        {"mode": "FP32_strict_unmerged_bs1", "seconds": 8.481, "boards_per_sec": 7.5, "max_diff": 0.0, "flips_of_64": 0},
        {"mode": "FP32_strict_unmerged_bs8", "seconds": 3.665, "boards_per_sec": 17.5, "max_diff": 2.71e-5, "flips_of_64": 0},
        {"mode": "FP32_strict_unmerged_bs16", "seconds": 3.504, "boards_per_sec": 18.3, "max_diff": 1.96e-5, "flips_of_64": 0},
        {"mode": "FP32_strict_unmerged_bs32", "seconds": 3.523, "boards_per_sec": 18.2, "max_diff": 2.63e-5, "flips_of_64": 0},
        {"mode": "FP32_strict_MERGED_bs1", "seconds": 4.682, "boards_per_sec": 13.7, "max_diff": 2.28e-5, "flips_of_64": 0},
        {"mode": "FP32_strict_MERGED_bs16", "seconds": 3.320, "boards_per_sec": 19.3, "max_diff": 2.59e-5, "flips_of_64": 0},
        {"mode": "FP32_strict_MERGED_bs32", "seconds": 3.199, "boards_per_sec": 20.0, "max_diff": 2.56e-5, "flips_of_64": 0},
        {"mode": "FP32_TF32_MERGED_bs16_rejected", "seconds": 2.141, "boards_per_sec": 29.9, "max_diff": 5.95e-3, "flips_of_64": 1},
        {"mode": "BF16_autocast_MERGED_bs32_rejected", "seconds": 1.792, "boards_per_sec": 35.7, "max_diff": 9.05e-2, "flips_of_64": 14},
    ],
    "adopted": {
        "gameplay_lockstep_batch_size": INFER_BATCH_GAMEPLAY,
        "gameplay_merge_adapter_fp32": True,
        "cache_encode_batch_fp32": ENCODE_BATCH_FAST_FP32,
        "tf32": False,
        "autocast": False,
        "deterministic_algorithms": True,
        "speedup_gameplay_vs_bs1_unmerged": "2.67x (7.5 -> 20.0 boards/s, 0/64 flips)",
    },
}


def _check_disk_free(min_bytes: int, context: str) -> int:
    free = shutil.disk_usage(Path.cwd()).free
    if free < min_bytes:
        raise RuntimeError(
            f"Insufficient free disk ({free / (1024**3):.2f} GiB < {min_bytes / (1024**3):.2f} GiB required) at {context}"
        )
    return free


def _merge_reloaded_for_fast_fp32_inference(reloaded) -> bool:
    """Fold frozen LoRA B@A into base Linear weights in FP32 after loading checkpoint deltas."""
    if hasattr(reloaded.model.lm, "merge_and_unload"):
        reloaded.model.lm = reloaded.model.lm.merge_and_unload()
        fit.no_dropout(reloaded.model)
        reloaded.model.eval().requires_grad_(False)
        return True
    return False


def _verify_and_load_reused_s0_confirm30(p3_root: Path) -> list[dict[str, Any]]:
    """Verify and reuse S0 30-seed baseline from Phase 3 (3011242010-3011242039)."""
    gp_dir = p3_root / "games_confirm30"
    rcfg = _strict_parse_json(gp_dir / "resolved-config.json")
    s0_sha = rcfg.get("arms", {}).get("S0", {}).get("hashes_sha256", {}).get("head.pt")
    if (
        rcfg.get("dtype") != "float32"
        or float(rcfg.get("temperature", 0.0)) != 1.0
        or rcfg.get("action_policy") != "legal_argmax_without_teacher_search"
        or rcfg.get("cap") != GAME_CAP
        or rcfg.get("target_tile") != STOP_ON_TARGET
        or rcfg.get("final_test_seeds_used") != 0
        or s0_sha != S0_HEAD_SHA256
    ):
        raise RuntimeError(f"Phase 3 S0 confirm30 protocol/hash mismatch in {gp_dir}")

    eps = [e for e in _strict_parse_jsonl(gp_dir / "episodes.jsonl") if e["arm_label"] == "S0"]
    by_seed = {int(e["seed"]): e for e in eps}
    out = []
    for seed in CONFIRM_SEEDS:
        e = by_seed.get(seed)
        if e is None or e.get("exception") is not None:
            raise RuntimeError(f"Missing/invalid S0 confirm30 episode for seed {seed}")
        tpath = gp_dir / e["trace_rel"]
        if digest(tpath) != e["trace_sha256"]:
            raise RuntimeError(f"S0 confirm30 trace SHA-256 mismatch for seed {seed}")
        out.append(e)
    return out


def _arm_stats_from_episodes(eps: list[dict[str, Any]], games_dir: Path) -> dict[str, Any]:
    scores = [e["score"] for e in eps]
    steps = [e["steps"] for e in eps]
    behavior = _compute_trace_behavior([games_dir / e["trace_rel"] for e in eps])
    return {
        "n_games": len(eps),
        "mean_score": float(statistics.mean(scores)),
        "median_score": float(statistics.median(scores)),
        "std_score": float(statistics.stdev(scores)) if len(scores) > 1 else 0.0,
        "max_score": int(max(scores)),
        "min_score": int(min(scores)),
        "mean_steps": float(statistics.mean(steps)),
        "tile_reach": {str(t): sum(1 for e in eps if e["max_tile"] >= t) for t in MILESTONE_TILES},
        "behavior": behavior,
    }


def _play_arm_over_seeds_ab(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    stage_name: str,
    canonical_bl: bool,
    cap: int = GAME_CAP,
    infer_batch_size: int = INFER_BATCH_GAMEPLAY,
    merge_for_inference: bool = True,
    device: str = "cuda",
    amp_bf16: bool = False,
    watch: HeadCapacityWatch | None = None,
) -> list[dict[str, Any]]:
    """Run resumable lockstep-batched FP32 gameplay across seeds with optional D4 BL canonicalization."""
    moves_dir = games_dir / "moves"
    moves_dir.mkdir(parents=True, exist_ok=True)
    episodes_log = games_dir / "episodes.jsonl"

    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if episodes_log.is_file():
        for rec in _strict_parse_jsonl(episodes_log):
            tp = games_dir / rec["trace_rel"]
            if rec.get("exception") is None and tp.is_file() and digest(tp) == rec.get("trace_sha256"):
                existing[(rec["arm_label"], int(rec["seed"]))] = rec

    needed = [s for s in seeds if (arm_label, s) not in existing]
    stop_map = {"target": "target_2048", "terminal": "natural_terminal", "capped": "cap_5000"}

    if needed:
        if watch is not None:
            watch.emit("gameplay", "running", stage=stage_name, games=len(seeds) - len(needed), total_games=len(seeds))
        device = device_mod.require_available(device)
        reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device=device)
        merged_applied = _merge_reloaded_for_fast_fp32_inference(reloaded) if merge_for_inference else False
        t_arm0 = time.perf_counter()

        active: dict[int, dict[str, Any]] = {}
        try:
            for seed in needed:
                g = Game.seeded(seed)
                trace_path = moves_dir / f"{arm_label}_seed_{seed}.jsonl"
                active[seed] = {
                    "seed": seed,
                    "game": g,
                    "start_board": nested(g.state),
                    "first_reach": {str(t): None for t in MILESTONE_TILES},
                    "trace_path": trace_path,
                    "fh": trace_path.open("w", encoding="utf-8", newline="\n"),
                    "t0": time.perf_counter(),
                    "infer_sec": 0.0,
                    "exc_str": None,
                    "stop_reason": "natural_terminal",
                }

            done_in_run = 0
            while active:
                ready_items = []
                finished_seeds = []
                for seed, st in active.items():
                    g = st["game"]
                    sr = game_stop_reason(g, cap)
                    if sr is not None:
                        st["stop_reason"] = stop_map[sr]
                        finished_seeds.append(seed)
                    else:
                        opts = list(legal(g.state))
                        before = nested(g.state)
                        ready_items.append((seed, before, opts))

                for seed in finished_seeds:
                    st = active.pop(seed)
                    st["fh"].close()
                    st["fh"] = None
                    g = st["game"]
                    ep_rec = {
                        "schema_version": 1,
                        "protocol_id": PROTOCOL_ID,
                        "run_id": run_id,
                        "arm_label": arm_label,
                        "canonical_bl": canonical_bl,
                        "merged_fp32_inference": merged_applied,
                        "infer_batch_size": infer_batch_size,
                        "seed": seed,
                        "start_board": st["start_board"],
                        "score": g.score,
                        "max_tile": max(g.state),
                        "steps": g.turn,
                        "first_reach_step": st["first_reach"],
                        "stop_reason": st["stop_reason"],
                        "total_seconds": time.perf_counter() - st["t0"],
                        "inference_seconds": st["infer_sec"],
                        "exception": st["exc_str"],
                        "trace_rel": st["trace_path"].relative_to(games_dir).as_posix(),
                        "trace_sha256": digest(st["trace_path"]),
                    }
                    _append_jsonl(episodes_log, ep_rec)
                    existing[(arm_label, seed)] = ep_rec
                    done_in_run += 1
                    print(
                        f"[{stage_name} {len(seeds) - len(needed) + done_in_run}/{len(seeds)}] "
                        f"seed={seed}: score={g.score}, tile={max(g.state)}, steps={g.turn}, stop={st['stop_reason']}",
                        flush=True,
                    )
                    if watch is not None:
                        watch.emit(
                            "gameplay",
                            "running",
                            stage=stage_name,
                            games=len(seeds) - len(needed) + done_in_run,
                            total_games=len(seeds),
                            seed=seed,
                            score=g.score,
                            tile=max(g.state),
                            turn=g.turn,
                        )

                if not ready_items:
                    continue

                boards = [b for _, b, _ in ready_items]
                opts_list = [o for _, _, o in ready_items]
                t_i0 = time.perf_counter()
                try:
                    if canonical_bl:
                        preds = predict_canonical_bl_batch(
                            reloaded, boards, opts_list, batch_size=infer_batch_size, amp_bf16=amp_bf16
                        )
                    else:
                        preds = reloaded.predict_rows(
                            [{"board": b, "valid_moves": o} for b, o in zip(boards, opts_list, strict=True)],
                            batch_size=infer_batch_size,
                            amp_bf16=amp_bf16,
                        )
                    device_mod.sync(device)
                    batch_dt = time.perf_counter() - t_i0
                except Exception as exc:
                    for seed, _, _ in ready_items:
                        st = active.pop(seed)
                        st["exc_str"] = f"{type(exc).__name__}: {exc}"
                        st["stop_reason"] = "exception"
                        st["fh"].close()
                        st["fh"] = None
                        raise
                per_item_dt = batch_dt / max(len(ready_items), 1)

                for (seed, before, opts), pred in zip(ready_items, preds, strict=True):
                    st = active[seed]
                    g = st["game"]
                    st["infer_sec"] += per_item_dt
                    act = pred["predicted"]
                    if act not in opts:
                        raise RuntimeError(f"Illegal action {act} for seed={seed}")
                    after_slide_flat, _ = slide(g.state, act)
                    gained, spawn = g.step(act)
                    cur_max = max(g.state)
                    for t in MILESTONE_TILES:
                        if cur_max >= t and st["first_reach"][str(t)] is None:
                            st["first_reach"][str(t)] = g.turn
                    rec_line: dict[str, Any] = {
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
                    }
                    if canonical_bl:
                        rec_line["d4_transform_id"] = pred["d4_transform_id"]
                    st["fh"].write(json.dumps(rec_line, allow_nan=False, separators=(",", ":")) + "\n")

            print(
                f"[{stage_name}] Finished {len(needed)} new seeds ({len(seeds)} total) in {time.perf_counter() - t_arm0:.1f}s "
                f"(canon={canonical_bl}, merged={merged_applied}, bs={infer_batch_size})",
                flush=True,
            )
        finally:
            for st in active.values():
                if st.get("fh") is not None:
                    st["fh"].close()
            reloaded.close()

    return [existing[(arm_label, s)] for s in seeds]


def run_plan_a(
    *,
    run_root: Path,
    run_id: str,
    p3_root: Path,
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Verify P3_rep_s96730101 (raw & canonical-BL) and S0_canonBL on 30 unseen seeds (3011242010-3011242039)."""
    games_dir = run_root / "games_planA"
    games_dir.mkdir(parents=True, exist_ok=True)
    s0_eps = _verify_and_load_reused_s0_confirm30(p3_root)
    p3_games_dir = p3_root / "games_confirm30"

    arms_cfg = [
        {"label": "Rep_s96730101_raw", "ckpt_dir": REP_P3_CKPT.resolve(), "canonical_bl": False, "arm": "U1"},
        {"label": "Rep_s96730101_canonBL", "ckpt_dir": REP_P3_CKPT.resolve(), "canonical_bl": True, "arm": "U1"},
        {"label": "S0_canonBL", "ckpt_dir": S0_DIR.resolve(), "canonical_bl": True, "arm": "H0"},
    ]

    arm_manifests = {
        "S0_reused": {
            "arm": "H0",
            "reused_from": str(p3_games_dir),
            "canonical_bl": False,
            "head_sha256": S0_HEAD_SHA256,
        }
    }
    for cfg in arms_cfg:
        arm_manifests[cfg["label"]] = {
            "arm": cfg["arm"],
            "ckpt_dir": str(cfg["ckpt_dir"]),
            "canonical_bl": cfg["canonical_bl"],
            "hashes_sha256": _ckpt_hashes(cfg["ckpt_dir"]),
        }

    write(
        games_dir / "resolved-config.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "created_at": now_iso(),
            "dtype": "float32",
            "tf32": False,
            "autocast": False,
            "deterministic_algorithms": True,
            "temperature": 1.0,
            "action_policy": "legal_argmax_without_teacher_search",
            "inference_batch_size": INFER_BATCH_GAMEPLAY,
            "merge_adapter_for_inference": True,
            "cap": GAME_CAP,
            "target_tile": STOP_ON_TARGET,
            "seeds": CONFIRM_SEEDS,
            "arms": arm_manifests,
            "final_test_seeds_used": 0,
        },
    )

    eps_by_arm: dict[str, list[dict[str, Any]]] = {"S0": s0_eps}
    stats_by_arm: dict[str, dict[str, Any]] = {"S0": _arm_stats_from_episodes(s0_eps, p3_games_dir)}
    for cfg in arms_cfg:
        eps = _play_arm_over_seeds_ab(
            arm_label=cfg["label"],
            ckpt_dir=cfg["ckpt_dir"],
            seeds=CONFIRM_SEEDS,
            games_dir=games_dir,
            run_id=run_id,
            stage_name=f"planA_{cfg['label']}",
            canonical_bl=cfg["canonical_bl"],
            cap=GAME_CAP,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            watch=watch,
        )
        eps_by_arm[cfg["label"]] = eps
        stats_by_arm[cfg["label"]] = _arm_stats_from_episodes(eps, games_dir)

    paired = {
        "Rep_s96730101_raw_vs_S0": _summarize_cohort(eps_by_arm["Rep_s96730101_raw"], s0_eps, "Rep_raw_vs_S0"),
        "Rep_s96730101_canonBL_vs_S0": _summarize_cohort(eps_by_arm["Rep_s96730101_canonBL"], s0_eps, "Rep_canonBL_vs_S0"),
        "S0_canonBL_vs_S0": _summarize_cohort(eps_by_arm["S0_canonBL"], s0_eps, "S0_canonBL_vs_S0"),
        "Rep_canonBL_vs_Rep_raw": _summarize_cohort(eps_by_arm["Rep_s96730101_canonBL"], eps_by_arm["Rep_s96730101_raw"], "Rep_canonBL_vs_Rep_raw"),
        "Rep_canonBL_vs_S0_canonBL": _summarize_cohort(eps_by_arm["Rep_s96730101_canonBL"], eps_by_arm["S0_canonBL"], "Rep_canonBL_vs_S0_canonBL"),
    }

    s0_canon_diff = stats_by_arm["S0_canonBL"]["mean_score"] - stats_by_arm["S0"]["mean_score"]
    sanity_passed = s0_canon_diff >= -500.0
    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "n_seeds": len(CONFIRM_SEEDS),
        "seeds": CONFIRM_SEEDS,
        "s0_canon_bl_sanity_diff": s0_canon_diff,
        "s0_canon_bl_sanity_passed": sanity_passed,
        "arms": arm_manifests,
        "arm_stats": stats_by_arm,
        "paired_comparisons": paired,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "planA-summary.json", summary)
    if not sanity_passed:
        raise RuntimeError(f"Plan A S0_canonBL sanity gate failed: diff={s0_canon_diff:.1f} < -500")
    return summary


def prepare_canonical_datasets(
    *,
    parent_root: Path,
    run_root: Path,
    seed_isolation: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Deterministically canonicalize all parent splits to Bottom-Left frame and write verified JSONL + manifest."""
    data_dir = run_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    split_specs = (
        ("train", "train-20000.jsonl", "canon-train-20000.jsonl"),
        ("dev_full", "dev-full-512.jsonl", "canon-dev-full-512.jsonl"),
        ("dev_fast", "dev-fast-128.jsonl", "canon-dev-fast-128.jsonl"),
        ("dev_hist", "dev-historical-256.jsonl", "canon-dev-historical-256.jsonl"),
        ("train_probe", "train-probe-128.jsonl", "canon-train-probe-128.jsonl"),
    )

    if manifest_path.is_file():
        m = _strict_parse_json(manifest_path)
        hashes = m.get("files_sha256", {})
        if all((data_dir / out_name).is_file() and digest(data_dir / out_name) == hashes.get(out_name) for _, _, out_name in split_specs):
            rows_map = {key: read(data_dir / out_name) for key, _, out_name in split_specs}
            return rows_map, m

    rows_map: dict[str, list[dict[str, Any]]] = {}
    files_sha: dict[str, str] = {}
    before_stats: dict[str, Any] = {}
    after_stats: dict[str, Any] = {}
    parent_manifest = _strict_parse_json(parent_root / "data" / "manifest.json")

    for key, src_name, out_name in split_specs:
        src_rows = read(parent_root / "data" / src_name)
        canon_rows = [canonicalize_row_bl(r) for r in src_rows]
        _write_jsonl_atomic(data_dir / out_name, canon_rows)
        rows_map[key] = canon_rows
        files_sha[out_name] = digest(data_dir / out_name)
        before_stats[key] = board_corner_stats(src_rows)
        after_stats[key] = board_corner_stats(canon_rows)

    fast_idx = list(parent_manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"])
    if [rows_map["dev_full"][i]["row_id"] for i in fast_idx] != [r["row_id"] for r in rows_map["dev_fast"]]:
        raise RuntimeError("Canonical dev_fast_128 membership mismatch against dev_full_512")
    for pr in rows_map["train_probe"]:
        oi = int(pr["orig_train_index"])
        if pr["board"] != rows_map["train"][oi]["board"] or pr["row_id"] != rows_map["train"][oi]["row_id"]:
            raise RuntimeError(f"Canonical train_probe mismatch at orig_train_index={oi}")

    manifest = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "created_at": now_iso(),
        "parent_root": str(parent_root),
        "canonical_frame": "bottom_left_b30_snake",
        "files_sha256": files_sha,
        "nested_membership_verified": {
            "dev_fast_128_indices_in_512": fast_idx,
            "train_probe_128_aligned_to_canon_train": True,
        },
        "before_stats": before_stats,
        "after_stats": after_stats,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(manifest_path, manifest)
    return rows_map, manifest


def build_and_verify_canonical_caches(
    *,
    canon_rows: dict[str, list[dict[str, Any]]],
    data_manifest: dict[str, Any],
    run_root: Path,
    cache_root: Path,
    encode_batch: int = ENCODE_BATCH_FAST_FP32,
    watch: HeadCapacityWatch | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Build or hit canonical FP32 caches (h_final + h_pre23) and compute canonical S0 reference predictions."""
    summary_path = run_root / "canon-cache-summary.json"
    s0_ref_paths = {
        "dev_full": run_root / "s0-canon-dev-full-512-preds.jsonl",
        "dev_fast": run_root / "s0-canon-dev-fast-128-preds.jsonl",
        "dev_hist": run_root / "s0-canon-dev-historical-256-preds.jsonl",
        "train_probe": run_root / "s0-canon-train-probe-128-preds.jsonl",
    }
    if summary_path.is_file() and all(p.is_file() for p in s0_ref_paths.values()):
        saved = _strict_parse_json(summary_path)
        s0_refs = {k: read(p) for k, p in s0_ref_paths.items()}
        return saved, s0_refs

    if not cache_root.exists():
        _check_disk_free(MIN_FREE_BYTES_CANON_CACHE, f"building {cache_root}")

    tok, model, meta = load_unmerged_s0(BASE_DIR, S0_DIR, device="cuda")

    def _cb(split: str, done: int, total: int, dt: float) -> None:
        print(f"[canon-cache:{split}] {done}/{total} ({dt:.1f}s)", flush=True)
        if watch is not None:
            watch.emit_cache(split=split, done=done, total=total)

    caches: dict[str, FullSequenceCache] = {}
    cache_infos: dict[str, dict[str, Any]] = {}
    try:
        split_inputs = (
            ("train", "canon_train", canon_rows["train"], data_manifest["files_sha256"]["canon-train-20000.jsonl"]),
            ("dev_full", "canon_dev_full", canon_rows["dev_full"], data_manifest["files_sha256"]["canon-dev-full-512.jsonl"]),
            ("dev_hist", "canon_dev_hist", canon_rows["dev_hist"], data_manifest["files_sha256"]["canon-dev-historical-256.jsonl"]),
        )
        for key, split_name, rows, r_sha in split_inputs:
            c, info = build_or_load_cache(
                cache_root,
                split_name,
                rows,
                r_sha,
                base_dir=BASE_DIR,
                adapter_dir=S0_DIR,
                tok=tok,
                model=model,
                meta=meta,
                encode_batch=encode_batch,
                include_pre23=True,
                progress_cb=_cb,
            )
            caches[key] = c
            cache_infos[key] = info

        def _eval_s0_exact(rows: list[dict], cache: FullSequenceCache, cache_indices: list[int], split_label: str) -> list[dict]:
            preds = []
            with torch.no_grad():
                for start in range(0, len(rows), 32):
                    sub_rows = rows[start : start + 32]
                    sub_idx = cache_indices[start : start + 32]
                    feats = cache.load_h0_batch(sub_idx, "cuda")
                    for row, (q, k) in zip(sub_rows, feats, strict=True):
                        z = model.head(q, k).float().cpu()
                        probs = z.softmax(-1).tolist()
                        moves = row["valid_moves"]
                        pred_act = moves[max(range(len(probs)), key=probs.__getitem__)]
                        preds.append(
                            {
                                "schema_version": 1,
                                "arm": "S0",
                                "split": split_label,
                                "row_id": row["row_id"],
                                "valid_moves": moves,
                                "probabilities": probs,
                                "predicted_action": pred_act,
                                "logits": [float(v) for v in z.tolist()],
                            }
                        )
            return preds

        fast_idx = data_manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"]
        probe_idx = [int(r["orig_train_index"]) for r in canon_rows["train_probe"]]
        s0_refs = {
            "dev_full": _eval_s0_exact(canon_rows["dev_full"], caches["dev_full"], list(range(len(canon_rows["dev_full"]))), "canon_dev_full_512"),
            "dev_fast": _eval_s0_exact(canon_rows["dev_fast"], caches["dev_full"], fast_idx, "canon_dev_fast_128"),
            "dev_hist": _eval_s0_exact(canon_rows["dev_hist"], caches["dev_hist"], list(range(len(canon_rows["dev_hist"]))), "canon_dev_historical_256"),
            "train_probe": _eval_s0_exact(canon_rows["train_probe"], caches["train"], probe_idx, "canon_train_probe_128"),
        }
        for key, ref_list in s0_refs.items():
            _write_jsonl_atomic(s0_ref_paths[key], ref_list)

        # Verify live unmerged S0 parity against cached canonical predictions (first 64 dev_full rows)
        parity_rows = canon_rows["dev_full"][: min(64, len(canon_rows["dev_full"]))]
        with torch.no_grad():
            live_encs = [native.record(tok, model, r) for r in parity_rows]
            live_diffs = []
            live_flips = 0
            for start in range(0, len(parity_rows), encode_batch):
                zs = fit.live_logits(model, live_encs[start : start + encode_batch])
                for row, z, cached_p in zip(
                    parity_rows[start : start + encode_batch], zs, s0_refs["dev_full"][start : start + encode_batch], strict=True
                ):
                    lp = z.float().softmax(-1).cpu().tolist()
                    live_diffs.append(max(abs(a - b) for a, b in zip(lp, cached_p["probabilities"], strict=True)))
                    if row["valid_moves"][max(range(len(lp)), key=lp.__getitem__)] != cached_p["predicted_action"]:
                        live_flips += 1
        max_parity_diff = max(live_diffs)
        if max_parity_diff > 1e-5 or live_flips != 0:
            raise RuntimeError(f"Canonical S0 live-vs-cache parity failed: max_diff={max_parity_diff}, flips={live_flips}")

        s0_dev_metrics = evaluate_extended_dev512(
            canon_rows["dev_full"],
            s0_refs["dev_full"],
            checkpoint_id="S0_canonBL",
            reference_checkpoint_id=None,
        )
        cache_summary = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "generated_at": now_iso(),
            "cache_root": str(cache_root.resolve()),
            "encode_batch": encode_batch,
            "caches": cache_infos,
            "live_vs_cache_parity": {
                "n_rows": len(parity_rows),
                "max_abs_prob_diff": max_parity_diff,
                "argmax_flips": live_flips,
                "passed": True,
            },
            "s0_canon_dev_full_512": s0_dev_metrics,
            "final_test_seeds_used": 0,
        }
        write(summary_path, cache_summary)
        return cache_summary, s0_refs
    finally:
        for c in caches.values():
            c.close()
        del tok, model
        gc.collect()
        improve_lora._free_cuda()


def _open_canon_caches(cache_summary: dict[str, Any]) -> dict[str, FullSequenceCache]:
    caches = {}
    for key in ("train", "dev_full", "dev_hist"):
        info = cache_summary["caches"][key]
        caches[key] = FullSequenceCache(Path(info["folder"]), expected_key=info["cache_key"])
    return caches


def verify_canon_independent_reload_full512(
    *,
    base_dir: Path,
    ckpt_dir: Path,
    dev_full_rows: list[dict],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
    eval_batch_size: int = ENCODE_BATCH_FAST_FP32,
) -> dict[str, Any]:
    """Reload checkpoint independently at cache encode_batch and check FP32 probability & non-tie argmax parity."""
    cached_preds = read(cached_preds_path)[: len(dev_full_rows)]
    t0 = time.perf_counter()
    reloaded = load_flex_checkpoint(base_dir, ckpt_dir, device="cuda")
    load_sec = time.perf_counter() - t0
    try:
        t1 = time.perf_counter()
        live_preds = reloaded.predict_rows(dev_full_rows, batch_size=eval_batch_size)
        eval_sec = time.perf_counter() - t1
    finally:
        arm = reloaded.arm
        reloaded.close()

    diffs: list[float] = []
    flips: list[str] = []
    flip_details: list[dict[str, Any]] = []
    for row, lp, cp in zip(dev_full_rows, live_preds, cached_preds, strict=True):
        d = max(abs(a - b) for a, b in zip(lp["probabilities"], cp["probabilities"], strict=True))
        diffs.append(d)
        if lp["predicted"] != cp["predicted_action"]:
            s_probs = sorted(cp["probabilities"], reverse=True)
            gap = float(s_probs[0] - s_probs[1]) if len(s_probs) > 1 else 1.0
            flips.append(row["row_id"])
            flip_details.append(
                {
                    "row_id": row["row_id"],
                    "cached_pred": cp["predicted_action"],
                    "live_pred": lp["predicted"],
                    "cached_top2_gap": gap,
                    "row_max_prob_diff": d,
                }
            )

    max_diff = max(diffs)
    tie_tol = max(2e-5, 2.0 * max_diff)
    non_tie_flips = sum(1 for item in flip_details if item["cached_top2_gap"] > tie_tol)
    passed = (max_diff <= 1e-4) and (non_tie_flips == 0)

    result = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_dir": str(ckpt_dir),
        "arm": arm,
        "n_rows": len(dev_full_rows),
        "eval_batch_size": eval_batch_size,
        "load_seconds": load_sec,
        "eval_seconds": eval_sec,
        "max_abs_prob_diff_vs_cached_training_path": max_diff,
        "mean_abs_prob_diff_vs_cached_training_path": sum(diffs) / len(diffs),
        "argmax_flips": len(flips),
        "non_tie_argmax_flips": non_tie_flips,
        "flip_row_ids": flips,
        "flip_details": flip_details,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"Canonical independent reload parity failed: {result}")

    v = json.loads(validation_json_path.read_text(encoding="utf-8")) if validation_json_path.is_file() else {}
    v["final_independent_reload"] = result
    write(validation_json_path, v)

    if ckpt_manifest_path.is_file():
        cm = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
        for item in cm.get("checkpoints", []):
            if item["checkpoint_id"] == checkpoint_id:
                item["independent_reload_verified"] = True
                item["independent_reload_max_prob_diff"] = max_diff
                item["independent_reload_non_tie_flips"] = non_tie_flips
        write(ckpt_manifest_path, cm)
    return result


def run_plan_b(
    *,
    run_root: Path,
    run_id: str,
    parent_root: Path,
    p3_root: Path,
    code_hashes: dict[str, str],
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run Plan B: canonical data, canonical FP32 cache, 2 trained arms, 30-seed gameplay, & 2nd-seed replication."""
    if watch is not None:
        watch.emit("prepare", "running", stage="canonicalize_splits")
    canon_rows, data_manifest = prepare_canonical_datasets(
        parent_root=parent_root, run_root=run_root, seed_isolation=seed_isolation
    )
    cache_summary, s0_canon_refs = build_and_verify_canonical_caches(
        canon_rows=canon_rows,
        data_manifest=data_manifest,
        run_root=run_root,
        cache_root=CANON_CACHE_ROOT,
        encode_batch=ENCODE_BATCH_FAST_FP32,
        watch=watch,
    )

    fast_idx = data_manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"]
    probe_idx = [int(r["orig_train_index"]) for r in canon_rows["train_probe"]]

    trial_summaries: dict[str, dict[str, Any]] = {}
    reload_results: dict[str, dict[str, Any]] = {}

    caches = _open_canon_caches(cache_summary)
    try:
        s0_head = _build_and_verify_s0_head(caches["dev_full"], canon_rows["dev_full"], s0_canon_refs["dev_full"])
        for spec in PLAN_B_ARM_SPECS:
            summary = run_trial_p2(
                trial_cfg=spec,
                run_root=run_root,
                run_id=run_id,
                code_hashes=code_hashes,
                train_rows=canon_rows["train"],
                train_cache=caches["train"],
                dev_full_rows=canon_rows["dev_full"],
                dev_fast_rows=canon_rows["dev_fast"],
                dev_fast_indices=fast_idx,
                dev_full_cache=caches["dev_full"],
                dev_hist_rows=canon_rows["dev_hist"],
                dev_hist_cache=caches["dev_hist"],
                probe_rows=canon_rows["train_probe"],
                probe_orig_indices=probe_idx,
                s0_refs=s0_canon_refs,
                s0_head=s0_head,
                train_seed=TRAIN_SEED,
                watch=watch,
            )
            trial_summaries[spec["trial_id"]] = summary
    finally:
        for c in caches.values():
            c.close()
        improve_lora._free_cuda()

    for tid, s in trial_summaries.items():
        cid = s["fixed_endpoint_checkpoint"]
        tdir = run_root / "trials" / tid
        if watch is not None:
            watch.emit("evaluate", "running", trial=s["trial_label"], epoch=s["completed_epochs"], stage="independent_reload_512")
        reload_results[tid] = verify_canon_independent_reload_full512(
            base_dir=BASE_DIR,
            ckpt_dir=tdir / "checkpoints" / cid,
            dev_full_rows=canon_rows["dev_full"],
            cached_preds_path=tdir / "predictions" / f"dev-full-512-{cid}.jsonl",
            validation_json_path=tdir / "validation.json",
            ckpt_manifest_path=tdir / "checkpoints" / "manifest.json",
            checkpoint_id=cid,
        )

    # 30-seed paired gameplay on CONFIRM_SEEDS using deterministic BL canonical inference wrapper
    s0_eps = _verify_and_load_reused_s0_confirm30(p3_root)
    p3_games_dir = p3_root / "games_confirm30"
    games_dir = run_root / "games_planB"
    games_dir.mkdir(parents=True, exist_ok=True)
    write(
        games_dir / "resolved-config.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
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
            "final_test_seeds_used": 0,
        },
    )

    eps_by_arm: dict[str, list[dict[str, Any]]] = {"S0": s0_eps}
    stats_by_arm: dict[str, dict[str, Any]] = {"S0": _arm_stats_from_episodes(s0_eps, p3_games_dir)}
    paired_vs_s0: dict[str, dict[str, Any]] = {}

    for tid, s in trial_summaries.items():
        cid = s["fixed_endpoint_checkpoint"]
        ckpt_dir = run_root / "trials" / tid / "checkpoints" / cid
        eps = _play_arm_over_seeds_ab(
            arm_label=tid,
            ckpt_dir=ckpt_dir,
            seeds=CONFIRM_SEEDS,
            games_dir=games_dir,
            run_id=run_id,
            stage_name=f"planB_{tid}",
            canonical_bl=True,
            cap=GAME_CAP,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            watch=watch,
        )
        eps_by_arm[tid] = eps
        stats_by_arm[tid] = _arm_stats_from_episodes(eps, games_dir)
        paired_vs_s0[f"{tid}_vs_S0"] = _summarize_cohort(eps, s0_eps, f"{tid}_vs_S0")

    winner_tid = max(
        trial_summaries.keys(),
        key=lambda t: (
            stats_by_arm[t]["mean_score"],
            paired_vs_s0[f"{t}_vs_S0"]["paired_wins"],
            paired_vs_s0[f"{t}_vs_S0"]["paired_bootstrap_score_diff"]["median_diff"],
        ),
    )

    # Second-seed replication (96730101) of Plan B winner
    winner_spec = dict(next(sp for sp in PLAN_B_ARM_SPECS if sp["trial_id"] == winner_tid))
    rep_tid = "Canon_rep_s96730101"
    winner_spec["trial_id"] = rep_tid
    winner_spec["phase"] = "plan_b_rep"
    winner_spec["description"] = f"2nd-seed ({SECOND_TRAIN_SEED}) canonical BL replication of {winner_tid}"

    caches = _open_canon_caches(cache_summary)
    try:
        s0_head = _build_and_verify_s0_head(caches["dev_full"], canon_rows["dev_full"], s0_canon_refs["dev_full"])
        rep_summary = run_trial_p2(
            trial_cfg=winner_spec,
            run_root=run_root,
            run_id=run_id,
            code_hashes=code_hashes,
            train_rows=canon_rows["train"],
            train_cache=caches["train"],
            dev_full_rows=canon_rows["dev_full"],
            dev_fast_rows=canon_rows["dev_fast"],
            dev_fast_indices=fast_idx,
            dev_full_cache=caches["dev_full"],
            dev_hist_rows=canon_rows["dev_hist"],
            dev_hist_cache=caches["dev_hist"],
            probe_rows=canon_rows["train_probe"],
            probe_orig_indices=probe_idx,
            s0_refs=s0_canon_refs,
            s0_head=s0_head,
            train_seed=SECOND_TRAIN_SEED,
            watch=watch,
        )
    finally:
        for c in caches.values():
            c.close()
        improve_lora._free_cuda()

    rep_cid = rep_summary["fixed_endpoint_checkpoint"]
    rep_tdir = run_root / "trials" / rep_tid
    if watch is not None:
        watch.emit("evaluate", "running", trial=rep_summary["trial_label"], epoch=rep_summary["completed_epochs"], stage="independent_reload_rep")
    rep_reload = verify_canon_independent_reload_full512(
        base_dir=BASE_DIR,
        ckpt_dir=rep_tdir / "checkpoints" / rep_cid,
        dev_full_rows=canon_rows["dev_full"],
        cached_preds_path=rep_tdir / "predictions" / f"dev-full-512-{rep_cid}.jsonl",
        validation_json_path=rep_tdir / "validation.json",
        ckpt_manifest_path=rep_tdir / "checkpoints" / "manifest.json",
        checkpoint_id=rep_cid,
    )
    rep_eps = _play_arm_over_seeds_ab(
        arm_label=rep_tid,
        ckpt_dir=rep_tdir / "checkpoints" / rep_cid,
        seeds=CONFIRM_SEEDS,
        games_dir=games_dir,
        run_id=run_id,
        stage_name=f"planB_{rep_tid}",
        canonical_bl=True,
        cap=GAME_CAP,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        watch=watch,
    )
    eps_by_arm[rep_tid] = rep_eps
    stats_by_arm[rep_tid] = _arm_stats_from_episodes(rep_eps, games_dir)
    paired_vs_s0[f"{rep_tid}_vs_S0"] = _summarize_cohort(rep_eps, s0_eps, f"{rep_tid}_vs_S0")

    plan_a_path = run_root / "planA-summary.json"
    if plan_a_path.is_file():
        pa = _strict_parse_json(plan_a_path)
        pa_dir = run_root / "games_planA"
        pa_eps = _strict_parse_jsonl(pa_dir / "episodes.jsonl")
        s0_bl_map = {int(e["seed"]): e for e in pa_eps if e["arm_label"] == "S0_canonBL"}
        rep_bl_map = {int(e["seed"]): e for e in pa_eps if e["arm_label"] == "Rep_s96730101_canonBL"}
        if all(s in s0_bl_map for s in CONFIRM_SEEDS):
            s0_bl_eps = [s0_bl_map[s] for s in CONFIRM_SEEDS]
            for tid in (*trial_summaries.keys(), rep_tid):
                paired_vs_s0[f"{tid}_vs_S0_canonBL"] = _summarize_cohort(eps_by_arm[tid], s0_bl_eps, f"{tid}_vs_S0_canonBL")
        if all(s in rep_bl_map for s in CONFIRM_SEEDS):
            rep_bl_eps = [rep_bl_map[s] for s in CONFIRM_SEEDS]
            for tid in (*trial_summaries.keys(), rep_tid):
                paired_vs_s0[f"{tid}_vs_Rep_canonBL"] = _summarize_cohort(eps_by_arm[tid], rep_bl_eps, f"{tid}_vs_Rep_canonBL")
        _ = pa

    summary_out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "winner_trial_id": winner_tid,
        "replicated_trial_id": rep_tid,
        "trial_summaries": trial_summaries,
        "replication_summary": rep_summary,
        "independent_reloads": {**reload_results, rep_tid: rep_reload},
        "arm_stats_30seeds": stats_by_arm,
        "paired_comparisons": paired_vs_s0,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "planB-summary.json", summary_out)
    return summary_out


def run_short_trial(
    *,
    run_root: Path,
    run_id: str,
    parent_root: Path,
    code_hashes: dict[str, str],
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run fast end-to-end smoke check covering canonical data, tiny cache, 2 train steps, reload, & 2-seed gameplay."""
    canon_rows_small = {
        "train": [canonicalize_row_bl(r) for r in read(parent_root / "data" / "train-20000.jsonl")[:64]],
        "dev_full": [canonicalize_row_bl(r) for r in read(parent_root / "data" / "dev-full-512.jsonl")[:32]],
        "dev_hist": [canonicalize_row_bl(r) for r in read(parent_root / "data" / "dev-historical-256.jsonl")[:32]],
    }
    data_dir = run_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl_atomic(data_dir / "canon-train-64.jsonl", canon_rows_small["train"])
    _write_jsonl_atomic(data_dir / "canon-dev-32.jsonl", canon_rows_small["dev_full"])
    _write_jsonl_atomic(data_dir / "canon-hist-32.jsonl", canon_rows_small["dev_hist"])
    smoke_manifest = {
        "files_sha256": {
            "canon-train-20000.jsonl": digest(data_dir / "canon-train-64.jsonl"),
            "canon-dev-full-512.jsonl": digest(data_dir / "canon-dev-32.jsonl"),
            "canon-dev-historical-256.jsonl": digest(data_dir / "canon-hist-32.jsonl"),
        },
        "nested_membership_verified": {"dev_fast_128_indices_in_512": list(range(16))},
    }

    # Build tiny smoke cache & verify live S0 parity
    if SMOKE_CACHE_ROOT.exists():
        shutil.rmtree(SMOKE_CACHE_ROOT)
    tok, model, meta = load_unmerged_s0(BASE_DIR, S0_DIR, device="cuda")
    caches: dict[str, FullSequenceCache] = {}
    try:
        for key, sname, fname in (
            ("train", "canon_train_smoke", "canon-train-20000.jsonl"),
            ("dev_full", "canon_dev_smoke", "canon-dev-full-512.jsonl"),
            ("dev_hist", "canon_hist_smoke", "canon-dev-historical-256.jsonl"),
        ):
            c, _ = build_or_load_cache(
                SMOKE_CACHE_ROOT,
                sname,
                canon_rows_small[key],
                smoke_manifest["files_sha256"][fname],
                base_dir=BASE_DIR,
                adapter_dir=S0_DIR,
                tok=tok,
                model=model,
                meta=meta,
                encode_batch=8,
                include_pre23=True,
                progress_cb=lambda sp, d, t, _dt: watch.emit_cache(split=sp, done=d, total=t) if watch else None,
            )
            caches[key] = c

        # Verify 16-row unmerged live vs cached S0 parity + merged bs=16 parity
        parity_rows = canon_rows_small["dev_full"][:16]
        s0_dev_preds = []
        with torch.no_grad():
            for idx, r in enumerate(canon_rows_small["dev_full"]):
                q, k = caches["dev_full"].load_h0_batch([idx], "cuda")[0]
                z = model.head(q, k).float().cpu()
                probs = z.softmax(-1).tolist()
                moves = r["valid_moves"]
                s0_dev_preds.append(
                    {
                        "row_id": r["row_id"],
                        "valid_moves": moves,
                        "probabilities": probs,
                        "predicted_action": moves[max(range(len(probs)), key=probs.__getitem__)],
                    }
                )
            for idx_chunk in range(0, 16, 8):
                encs = [native.record(tok, model, r) for r in parity_rows[idx_chunk : idx_chunk + 8]]
                live_zs = fit.live_logits(model, encs)
                diffs_live = [
                    max(abs(a - b) for a, b in zip(z.float().softmax(-1).cpu().tolist(), p["probabilities"], strict=True))
                    for z, p in zip(live_zs, s0_dev_preds[idx_chunk : idx_chunk + 8], strict=True)
                ]
                if max(diffs_live) > 1e-5:
                    raise RuntimeError(f"Short-trial S0 cache parity failed: {max(diffs_live)}")
    finally:
        for c in caches.values():
            c.close()
        del tok, model
        gc.collect()
        improve_lora._free_cuda()

    # Run 2 training steps on the tiny smoke cache, save checkpoint, and verify independent reload on 32 rows
    caches = {}
    for key, sname, fname in (
        ("train", "canon_train_smoke", "canon-train-20000.jsonl"),
        ("dev_full", "canon_dev_smoke", "canon-dev-full-512.jsonl"),
    ):
        # Re-open from disk
        sub_dirs = [p for p in SMOKE_CACHE_ROOT.iterdir() if p.is_dir() and p.name.startswith(f"{sname}-")]
        caches[key] = FullSequenceCache(sub_dirs[0])

    trial_id = "Canon_short_U1"
    tdir = run_root / "trials" / trial_id
    ckpt_dir = tdir / "checkpoints" / "epoch-001"
    pred_dir = tdir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    trial_label = safe_trial_label("U1", trial_id, TRAIN_SEED)
    runner = FlexArmRunner("U1", TRAIN_SEED, BASE_DIR, S0_DIR, "cuda")
    opt = runner.make_optimizer()
    try:
        s0_head = _build_and_verify_s0_head(caches["dev_full"], canon_rows_small["dev_full"], s0_dev_preds)
        obj_cfg = {
            "ce_weight": 0.0,
            "cost_weight": 1.0,
            "quad_cost_weight": 0.0,
            "soft_kl_weight": 1.0,
            "tau": 0.20,
            "s0_kl_weight": 0.25,
            "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
        }
        loss_sum = 0.0
        w_sum = 0.0
        for step_idx, grp in ((1, list(range(0, 16))), (2, list(range(16, 32)))):
            st = _run_objective_step_p2(
                runner,
                opt,
                caches["train"],
                canon_rows_small["train"],
                grp,
                16,
                step_idx,
                obj_cfg,
                s0_head,
                total_steps=2,
                lr_schedule="cosine_tail",
            )
            loss_sum += st["weighted_loss_sum"]
            w_sum += st["batch_weight_sum"]
            if watch is not None:
                super(HeadCapacityWatch, watch).emit_optimizer(
                    trial=trial_label,
                    epoch=1,
                    optimizer_step=step_idx,
                    steps=2,
                    mean_training_loss=loss_sum / max(w_sum, 1e-12),
                    samples_seen=step_idx * 16,
                    batch_rows=[canon_rows_small["train"][i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )
        dev_preds = runner.predict_cached(
            caches["dev_full"],
            canon_rows_small["dev_full"],
            batch_size=8,
            run_id=run_id,
            dataset_id=DATASET_ID,
            checkpoint_id="epoch-001",
            split_name="canon_dev_32",
        )
        _write_jsonl_atomic(pred_dir / "dev-full-512-epoch-001.jsonl", dev_preds)
        runner.save_checkpoint(ckpt_dir, {"epoch": 1, "optimizer_step": 2, "trial_id": trial_id})
        write(tdir / "checkpoints" / "manifest.json", {"checkpoints": [{"checkpoint_id": "epoch-001"}]})
        dev_eval = evaluate_extended_dev512(
            canon_rows_small["dev_full"], dev_preds, ref_preds=s0_dev_preds, checkpoint_id="epoch-001", reference_checkpoint_id="S0"
        )
        if watch is not None:
            super(HeadCapacityWatch, watch).emit_evaluation(
                trial=trial_label,
                epoch=1,
                dev_loss=dev_eval["all"]["mean_cost"],
                dev_best_rate=dev_eval["all"]["best_rate"],
                stage="canon_dev_32",
            )
    finally:
        for c in caches.values():
            c.close()
        del opt, runner
        improve_lora._free_cuda()
        if SMOKE_CACHE_ROOT.exists():
            shutil.rmtree(SMOKE_CACHE_ROOT)

    rel = verify_flex_independent_reload_full512(
        base_dir=BASE_DIR,
        ckpt_dir=ckpt_dir,
        dev_full_rows=canon_rows_small["dev_full"],
        cached_preds_path=pred_dir / "dev-full-512-epoch-001.jsonl",
        validation_json_path=tdir / "validation.json",
        ckpt_manifest_path=tdir / "checkpoints" / "manifest.json",
        checkpoint_id="epoch-001",
        rows_limit=32,
    )

    # 2-seed 5-step lockstep canonical gameplay smoke
    smoke_games_dir = run_root / "games_smoke"
    eps = _play_arm_over_seeds_ab(
        arm_label="Rep_s96730101_canonBL_smoke",
        ckpt_dir=REP_P3_CKPT.resolve(),
        seeds=CONFIRM_SEEDS[:2],
        games_dir=smoke_games_dir,
        run_id=run_id,
        stage_name="short_trial_canonBL_2x5",
        canonical_bl=True,
        cap=5,
        infer_batch_size=2,
        merge_for_inference=True,
        watch=watch,
    )
    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "is_short_trial": True,
        "reload_32": rel,
        "smoke_gameplay_episodes": len(eps),
        "code_hashes": code_hashes,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "short-trial-summary.json", out)
    return out


def run_strict_audit_ab(*, run_root: Path, out_path: Path) -> dict[str, Any]:
    """Audit all JSON/JSONL, canonical dev-full-512 metric recomputations, all gameplay traces, and final_test=0."""
    canon_dev_full_path = run_root / "data" / "canon-dev-full-512.jsonl"
    canon_dev_rows = _strict_parse_jsonl(canon_dev_full_path) if canon_dev_full_path.is_file() else []

    json_checked = 0
    jsonl_checked = 0
    recomputed_checks = 0
    traces_verified = 0
    max_metric_diff = 0.0
    errors: list[str] = []

    for p in sorted(run_root.rglob("*.json")):
        if p.name in ("artifacts.sha256.json", "audit-ab.json"):
            continue
        obj = _strict_parse_json(p)
        json_checked += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
            errors.append(f"Non-zero final_test_seeds_used in {p}: {obj['final_test_seeds_used']}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    trials_dir = run_root / "trials"
    if trials_dir.is_dir() and canon_dev_rows:
        for sp in sorted(trials_dir.glob("*/summary.json")):
            s = _strict_parse_json(sp)
            if s.get("is_short_trial"):
                continue
            cid = s["fixed_endpoint_checkpoint"]
            pred_path = sp.parent / "predictions" / f"dev-full-512-{cid}.jsonl"
            if not pred_path.is_file():
                errors.append(f"Missing prediction file: {pred_path}")
                continue
            preds = _strict_parse_jsonl(pred_path)
            if len(preds) != len(canon_dev_rows):
                errors.append(f"Row count mismatch in {pred_path}: {len(preds)} vs {len(canon_dev_rows)}")
                continue
            recomp = evaluate_predictions(canon_dev_rows, preds)
            logged = s["fixed_endpoint_dev_full_512"]["all"]
            for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
                diff = abs(float(recomp["all"][k]) - float(logged[k]))
                max_metric_diff = max(max_metric_diff, diff)
                if diff > 1e-8:
                    errors.append(f"Metric mismatch ({k}) in {sp}: diff={diff}")
            if recomp["all"]["severe_count"] != logged["severe_count"]:
                errors.append(f"Severe count mismatch in {sp}")
            if recomp["all"]["best_hits"] != logged["best_hits"]:
                errors.append(f"Best hits mismatch in {sp}")
            recomputed_checks += 1

    for ep_file in sorted(run_root.glob("games*/episodes.jsonl")):
        gdir = ep_file.parent
        for rec in _strict_parse_jsonl(ep_file):
            if rec.get("exception") is not None:
                errors.append(f"Gameplay exception in {ep_file}: {rec.get('exception')}")
                continue
            tpath = gdir / rec["trace_rel"]
            if not tpath.is_file():
                errors.append(f"Missing trace {tpath}")
                continue
            if digest(tpath) != rec["trace_sha256"]:
                errors.append(f"Trace SHA-256 mismatch: {tpath}")
                continue
            traces_verified += 1

    plan = load_plan(Path("runs/preparation-20261123"))
    if len(plan["seeds"]["final_test"]) != 500 or identity(plan["seeds"]["final_test"]) != FINAL_TEST_IDENTITY:
        errors.append("Sealed final_test plan identity mismatch")

    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "run_root": str(run_root),
        "strict_json_files_checked": json_checked,
        "strict_jsonl_files_checked": jsonl_checked,
        "independent_canon_dev512_recomputations": recomputed_checks,
        "max_metric_discrepancy": max_metric_diff,
        "gameplay_traces_verified": traces_verified,
        "final_test_seeds_used": 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    write(out_path, audit)
    if not audit["passed"]:
        raise RuntimeError(f"Strict audit FAILED: {errors[:5]}")
    return audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--p3-root", type=Path, default=DEFAULT_PHASE3_ROOT)
    parser.add_argument("--mode", choices=("short-trial", "plan-a", "plan-b", "audit", "all"), default="all")
    args = parser.parse_args(argv)

    run_root = args.run_root.resolve()
    parent_root = args.parent_root.resolve()
    p3_root = args.p3_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    with HeadCapacityWatch(run_root) as watch:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        if digest(S0_DIR / "head.pt") != S0_HEAD_SHA256:
            raise ValueError("S0 head.pt SHA-256 mismatch!")
        if not (run_root / "environment.json").is_file():
            write(run_root / "environment.json", _collect_environment())
        write(run_root / "acceleration-benchmark.json", MEASURED_ACCELERATION_BENCHMARK)

        hc_dir = Path(__file__).parent
        code_files = [*sorted(hc_dir.glob("*.py")), hc_dir.parent / "artifacts.py", hc_dir.parent / "training_progress.py"]
        code_hashes = snapshot_code(
            run_root,
            code_files,
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.explore_ab", *(argv if argv is not None else sys.argv[1:])]),
        )
        seed_iso = _verify_seed_isolation(
            parent_root,
            CONFIRM_SEEDS + GAMEPLAY_SCREEN_SEEDS,
            FINAL_TEST_IDENTITY,
        )

        if args.mode == "short-trial":
            run_short_trial(
                run_root=run_root,
                run_id=run_id,
                parent_root=parent_root,
                code_hashes=code_hashes,
                seed_isolation=seed_iso,
                watch=watch,
            )
        if args.mode in ("plan-a", "all"):
            run_plan_a(
                run_root=run_root,
                run_id=run_id,
                p3_root=p3_root,
                seed_isolation=seed_iso,
                watch=watch,
            )
        if args.mode in ("plan-b", "all"):
            run_plan_b(
                run_root=run_root,
                run_id=run_id,
                parent_root=parent_root,
                p3_root=p3_root,
                code_hashes=code_hashes,
                seed_isolation=seed_iso,
                watch=watch,
            )
        if args.mode in ("audit", "all"):
            audit_res = run_strict_audit_ab(run_root=run_root, out_path=run_root / "audit-ab.json")
            print(
                f"[audit-ab] PASSED: json={audit_res['strict_json_files_checked']} "
                f"jsonl={audit_res['strict_jsonl_files_checked']} traces={audit_res['gameplay_traces_verified']} "
                f"recomp={audit_res['independent_canon_dev512_recomputations']} max_diff={audit_res['max_metric_discrepancy']:.2e}",
                flush=True,
            )

        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
