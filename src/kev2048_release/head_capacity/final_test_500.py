"""Route B: Sealed 500-seed final test evaluation comparing S0 vs DAgger_BL_R2_Full24_1ep."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import native
from ..artifacts import identity, load_plan, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from .canonical_d4 import predict_canonical_bl_batch
from .continue30 import BASE_DIR, S0_DIR, S0_HEAD_SHA256, _collect_environment
from .explore_8h_p2 import load_flex_checkpoint
from .explore_8h_p3 import FINAL_TEST_IDENTITY
from .explore_ab import _arm_stats_from_episodes, _merge_reloaded_for_fast_fp32_inference
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .h1_scaled_ablation import _canon_bl_behavior
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import _append_jsonl, now_iso
from .watch import HeadCapacityWatch

PROTOCOL_ID = "final-test-500-v1"
INFER_BATCH_FINAL = 32
CHUNK_SIZE = 50
SEED_RUNTIME = 20261126

DEFAULT_PLAN_DIR = Path("runs/preparation-20261123")
DEFAULT_PARITY_DEV512 = Path("runs/explore-ab-20261125/data/canon-dev-full-512.jsonl")
DEFAULT_R2_CKPT = Path("runs/dagger-bl-r2-20261126/trials/DAgger_BL_R2_Full24_1ep/checkpoints/epoch-001")
EXPECTED_R2_HEAD_SHA256 = "47ed784b31acdbbc0eb99ca7995f26c04f720d38731f2b6827a6a18bfd824a8c"
EXPECTED_R2_ADAPTER_SHA256 = "883874488022895b181142d797fe9387397323ddc45348a4f63f50790137a177"
NON_FINAL_SHORT_TRIAL_SEEDS: list[int] = [3111269000, 3111269001]

_RUNTIME_CONFIGURED = False


def _configure_runtime(seed: int) -> None:
    global _RUNTIME_CONFIGURED
    if not _RUNTIME_CONFIGURED:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        _RUNTIME_CONFIGURED = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _snapshot_final_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.final_test_500", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def load_and_verify_final_test_seeds(plan_dir: Path = DEFAULT_PLAN_DIR) -> tuple[list[int], str]:
    """Load the 500 sealed final_test seeds from preparation plan and verify cryptographic identity."""
    plan = load_plan(plan_dir)
    seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(seeds) != 500 or len(set(seeds)) != 500:
        raise RuntimeError(f"Expected 500 unique final_test seeds, got len={len(seeds)} unique={len(set(seeds))}")
    actual_id = identity(seeds)
    if actual_id != FINAL_TEST_IDENTITY:
        raise RuntimeError(f"Final test identity mismatch: {actual_id} != {FINAL_TEST_IDENTITY}")
    return seeds, actual_id


def verify_arm_checkpoints(
    *,
    s0_dir: Path = S0_DIR,
    r2_ckpt: Path = DEFAULT_R2_CKPT,
) -> dict[str, Any]:
    """Verify exact SHA-256 hashes of S0 and DAgger_BL_R2 checkpoints before evaluation."""
    s0_head = s0_dir / "head.pt"
    s0_adapter = s0_dir / "adapter_model.safetensors"
    r2_head = r2_ckpt / "head.pt"
    r2_adapter = r2_ckpt / "adapter_model.safetensors"
    for p in (s0_head, s0_adapter, r2_head, r2_adapter):
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {p}")

    s0_head_sha = digest(s0_head)
    s0_adapter_sha = digest(s0_adapter)
    r2_head_sha = digest(r2_head)
    r2_adapter_sha = digest(r2_adapter)
    if s0_head_sha != S0_HEAD_SHA256:
        raise ValueError(f"S0 head.pt SHA-256 mismatch: {s0_head_sha} != {S0_HEAD_SHA256}")
    if r2_head_sha != EXPECTED_R2_HEAD_SHA256:
        raise ValueError(f"R2 head.pt SHA-256 mismatch: {r2_head_sha} != {EXPECTED_R2_HEAD_SHA256}")
    if r2_adapter_sha != EXPECTED_R2_ADAPTER_SHA256:
        raise ValueError(f"R2 adapter SHA-256 mismatch: {r2_adapter_sha} != {EXPECTED_R2_ADAPTER_SHA256}")

    return {
        "S0": {
            "ckpt_dir": str(s0_dir.resolve()),
            "canonical_bl": False,
            "head_sha256": s0_head_sha,
            "adapter_sha256": s0_adapter_sha,
        },
        "DAgger_BL_R2_Full24_1ep": {
            "ckpt_dir": str(r2_ckpt.resolve()),
            "canonical_bl": True,
            "head_sha256": r2_head_sha,
            "adapter_sha256": r2_adapter_sha,
        },
    }


def _raw_terminal_corner_count(episodes: list[dict[str, Any]], games_dir: Path) -> int:
    count = 0
    for ep in episodes:
        lines = _strict_parse_jsonl(games_dir / ep["trace_rel"])
        if not lines:
            continue
        board = lines[-1]["after_spawn"]
        mx = max(int(v) for row in board for v in row)
        if mx in (board[0][0], board[0][3], board[3][0], board[3][3]):
            count += 1
    return count


def compute_rich_arm_stats(
    episodes: list[dict[str, Any]],
    games_dir: Path,
    *,
    canonical_bl: bool,
) -> dict[str, Any]:
    """Compute comprehensive per-arm statistics for 500-seed final evaluation."""
    stats = _arm_stats_from_episodes(episodes, games_dir)
    n = max(1, len(episodes))
    scores = np.asarray([float(e["score"]) for e in episodes], dtype=np.float64)
    pct_vals = np.percentile(scores, [10, 25, 50, 75, 90, 95], method="linear")
    stats["percentiles"] = {
        label: float(val) for label, val in zip(("p10", "p25", "p50", "p75", "p90", "p95"), pct_vals, strict=True)
    }
    stats["tile_reach_rate"] = {k: float(v / n) for k, v in stats["tile_reach"].items()}
    under_128 = sum(1 for e in episodes if int(e["max_tile"]) < 128)
    stats["under_128_count"] = under_128
    stats["under_128_rate"] = float(under_128 / n)
    stats["stop_counts"] = {
        reason: sum(1 for e in episodes if e.get("stop_reason") == reason)
        for reason in ("natural_terminal", "target_2048", "cap_5000", "exception")
    }
    raw_tc = _raw_terminal_corner_count(episodes, games_dir)
    stats["raw_terminal_corner_count"] = raw_tc
    stats["raw_terminal_corner_rate"] = float(raw_tc / n)
    if canonical_bl and episodes:
        stats["canon_bl_behavior"] = _canon_bl_behavior(
            games_dir, str(episodes[0]["arm_label"]), [int(e["seed"]) for e in episodes]
        )
    return stats


def compute_paired_final_stats(
    cand_eps: list[dict[str, Any]],
    ref_eps: list[dict[str, Any]],
    cohort_name: str,
    *,
    n_resamples: int = 10000,
    bootstrap_seed: int = 20261124,
) -> dict[str, Any]:
    """Compute paired cohort comparison with 95%/99% bootstrap CIs, p-value, Cohen's d, and milestone lift."""
    base = _summarize_cohort(cand_eps, ref_eps, cohort_name)
    by_c = {int(e["seed"]): e for e in cand_eps}
    by_r = {int(e["seed"]): e for e in ref_eps}
    common_seeds = [int(e["seed"]) for e in cand_eps]
    diffs = np.asarray([float(by_c[s]["score"]) - float(by_r[s]["score"]) for s in common_seeds], dtype=np.float64)

    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci99_low, ci99_high = np.percentile(boot_means, [0.5, 99.5])
    p_le0 = float(np.mean(boot_means <= 0.0))
    p_ge0 = float(np.mean(boot_means >= 0.0))
    bootstrap_p_two_sided = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    cohens_d = float(np.mean(diffs) / std_diff) if std_diff > 0.0 else 0.0

    contingency: dict[str, dict[str, Any]] = {}
    n = max(1, len(common_seeds))
    for t in MILESTONE_TILES:
        both = sum(1 for s in common_seeds if by_c[s]["max_tile"] >= t and by_r[s]["max_tile"] >= t)
        cand_only = sum(1 for s in common_seeds if by_c[s]["max_tile"] >= t and by_r[s]["max_tile"] < t)
        ref_only = sum(1 for s in common_seeds if by_c[s]["max_tile"] < t and by_r[s]["max_tile"] >= t)
        neither = sum(1 for s in common_seeds if by_c[s]["max_tile"] < t and by_r[s]["max_tile"] < t)
        contingency[str(t)] = {
            "both": both,
            "cand_only": cand_only,
            "ref_only": ref_only,
            "neither": neither,
            "cand_rate": float((both + cand_only) / n),
            "ref_rate": float((both + ref_only) / n),
            "rate_diff": float((cand_only - ref_only) / n),
        }

    base["paired_bootstrap_score_diff"]["ci99_low"] = float(ci99_low)
    base["paired_bootstrap_score_diff"]["ci99_high"] = float(ci99_high)
    base["paired_bootstrap_score_diff"]["bootstrap_p_two_sided"] = bootstrap_p_two_sided
    base["paired_bootstrap_score_diff"]["std_diff"] = std_diff
    base["paired_bootstrap_score_diff"]["paired_cohens_d"] = cohens_d
    base["win_rate"] = float(base["paired_wins"] / n)
    base["milestone_contingency"] = contingency
    return base


def _play_arm_chunked_500(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    canonical_bl: bool,
    cap: int = GAME_CAP,
    infer_batch_size: int = INFER_BATCH_FINAL,
    chunk_size: int = CHUNK_SIZE,
    watch: HeadCapacityWatch | None = None,
) -> list[dict[str, Any]]:
    """Run resumable chunked lockstep FP32 gameplay across seeds with a single model load per arm."""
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
            watch.emit(
                "gameplay",
                "running",
                stage=arm_label,
                games=len(seeds) - len(needed),
                total_games=len(seeds),
            )
        reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
        merged_applied = _merge_reloaded_for_fast_fp32_inference(reloaded)
        t_arm0 = time.perf_counter()
        done_total = len(seeds) - len(needed)
        try:
            for c_start in range(0, len(needed), chunk_size):
                chunk_seeds = needed[c_start : c_start + chunk_size]
                active: dict[int, dict[str, Any]] = {}
                try:
                    for seed in chunk_seeds:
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
                            "stop_reason": "natural_terminal",
                        }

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
                                ready_items.append((seed, nested(g.state), list(legal(g.state))))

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
                                "exception": None,
                                "trace_rel": st["trace_path"].relative_to(games_dir).as_posix(),
                                "trace_sha256": digest(st["trace_path"]),
                            }
                            _append_jsonl(episodes_log, ep_rec)
                            existing[(arm_label, seed)] = ep_rec
                            done_total += 1
                            if done_total % 10 == 0 or done_total == len(seeds):
                                elapsed = time.perf_counter() - t_arm0
                                print(
                                    f"[{arm_label} {done_total}/{len(seeds)}] seed={seed}: score={g.score}, "
                                    f"tile={max(g.state)}, steps={g.turn}, elapsed={elapsed:.1f}s",
                                    flush=True,
                                )
                            if watch is not None and (done_total % 5 == 0 or done_total == len(seeds)):
                                watch.emit(
                                    "gameplay",
                                    "running",
                                    stage=arm_label,
                                    games=done_total,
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
                        if canonical_bl:
                            preds = predict_canonical_bl_batch(
                                reloaded, boards, opts_list, batch_size=infer_batch_size
                            )
                        else:
                            preds = reloaded.predict_rows(
                                [{"board": b, "valid_moves": o} for b, o in zip(boards, opts_list, strict=True)],
                                batch_size=infer_batch_size,
                            )
                        torch.cuda.synchronize()
                        per_item_dt = (time.perf_counter() - t_i0) / max(len(ready_items), 1)

                        for (seed, before, opts), pred in zip(ready_items, preds, strict=True):
                            st = active[seed]
                            g = st["game"]
                            st["infer_sec"] += per_item_dt
                            act = pred["predicted"]
                            if act not in opts:
                                raise RuntimeError(f"Illegal action {act} for arm={arm_label} seed={seed}")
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
                finally:
                    for st in active.values():
                        if st.get("fh") is not None:
                            st["fh"].close()
            print(
                f"[{arm_label}] Finished {len(needed)} new games ({len(seeds)} total) in {time.perf_counter() - t_arm0:.1f}s "
                f"(canon={canonical_bl}, merged={merged_applied}, bs={infer_batch_size})",
                flush=True,
            )
        finally:
            reloaded.close()
            gc.collect()
            torch.cuda.empty_cache()

    return [existing[(arm_label, s)] for s in seeds]


def _check_merged_vs_unmerged_parity(ckpt_dir: Path, rows: list[dict[str, Any]], *, canonical_bl: bool) -> dict[str, Any]:
    boards = [r["board"] for r in rows]
    valids = [r["valid_moves"] for r in rows]
    unmerged = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
    try:
        if canonical_bl:
            u_preds = predict_canonical_bl_batch(unmerged, boards, valids, batch_size=16)
        else:
            u_preds = unmerged.predict_rows(
                [{"board": b, "valid_moves": o} for b, o in zip(boards, valids, strict=True)], batch_size=16
            )
        torch.cuda.synchronize()
    finally:
        unmerged.close()
        gc.collect()
        torch.cuda.empty_cache()

    merged_r = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
    merged_ok = _merge_reloaded_for_fast_fp32_inference(merged_r)
    try:
        if canonical_bl:
            m_preds = predict_canonical_bl_batch(merged_r, boards, valids, batch_size=16)
        else:
            m_preds = merged_r.predict_rows(
                [{"board": b, "valid_moves": o} for b, o in zip(boards, valids, strict=True)], batch_size=16
            )
        torch.cuda.synchronize()
    finally:
        merged_r.close()
        gc.collect()
        torch.cuda.empty_cache()

    flips = 0
    max_diff = 0.0
    for up, mp in zip(u_preds, m_preds, strict=True):
        if up["predicted"] != mp["predicted"]:
            flips += 1
        for a, b in zip(up["probabilities"], mp["probabilities"], strict=True):
            max_diff = max(max_diff, abs(float(a) - float(b)))
    if not merged_ok or flips != 0 or max_diff > 1e-4:
        raise RuntimeError(
            f"Merged parity check failed for {ckpt_dir}: merged_ok={merged_ok}, flips={flips}, max_diff={max_diff}"
        )
    return {"n_rows": len(rows), "merged_ok": merged_ok, "flips": flips, "max_abs_prob_diff": max_diff}


def run_short_trial_final500(
    *,
    run_root: Path,
    s0_dir: Path = S0_DIR,
    r2_ckpt: Path = DEFAULT_R2_CKPT,
    parity_dev512_path: Path = DEFAULT_PARITY_DEV512,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Mandatory non-final pre-flight: verify seed identity, checkpoint SHA-256, parity, and 2x10 smoke."""
    _configure_runtime(SEED_RUNTIME)
    run_root = run_root.resolve()
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_final_code(run_root, argv)
    write(run_root / "environment.json", _collect_environment())

    with HeadCapacityWatch(run_root) as watch:
        final_seeds, final_id = load_and_verify_final_test_seeds()
        if set(NON_FINAL_SHORT_TRIAL_SEEDS) & set(final_seeds):
            raise RuntimeError("Short trial seeds must never overlap final_test")
        ckpt_manifest = verify_arm_checkpoints(s0_dir=s0_dir, r2_ckpt=r2_ckpt)

        parity_rows = read(parity_dev512_path)[:64]
        watch.emit("evaluation", "running", stage="short_trial_parity")
        s0_parity = _check_merged_vs_unmerged_parity(s0_dir, parity_rows, canonical_bl=False)
        r2_parity = _check_merged_vs_unmerged_parity(r2_ckpt, parity_rows, canonical_bl=True)

        games_dir = run_root / "games_smoke"
        games_dir.mkdir(parents=True, exist_ok=True)
        s0_eps = _play_arm_chunked_500(
            arm_label="S0",
            ckpt_dir=s0_dir,
            seeds=NON_FINAL_SHORT_TRIAL_SEEDS,
            games_dir=games_dir,
            run_id=run_id,
            canonical_bl=False,
            cap=10,
            infer_batch_size=2,
            chunk_size=2,
            watch=watch,
        )
        r2_eps = _play_arm_chunked_500(
            arm_label="DAgger_BL_R2_Full24_1ep",
            ckpt_dir=r2_ckpt,
            seeds=NON_FINAL_SHORT_TRIAL_SEEDS,
            games_dir=games_dir,
            run_id=run_id,
            canonical_bl=True,
            cap=10,
            infer_batch_size=2,
            chunk_size=2,
            watch=watch,
        )
        s0_stats = compute_rich_arm_stats(s0_eps, games_dir, canonical_bl=False)
        r2_stats = compute_rich_arm_stats(r2_eps, games_dir, canonical_bl=True)
        paired = compute_paired_final_stats(r2_eps, s0_eps, "DAgger_BL_R2_Full24_1ep_vs_S0")

        watch.emit_evaluation(
            arm="final_test_short_trial",
            scale_n=len(parity_rows),
            train_seed=SEED_RUNTIME,
            epoch=1,
            dev_loss=float(s0_parity["max_abs_prob_diff"] + r2_parity["max_abs_prob_diff"]),
            dev_best_rate=1.0,
            stage="short_trial_parity",
        )
        out = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "generated_at": now_iso(),
            "final_test_identity": final_id,
            "final_test_seed_count": len(final_seeds),
            "short_trial_seeds": list(NON_FINAL_SHORT_TRIAL_SEEDS),
            "checkpoints": ckpt_manifest,
            "parity": {"S0": s0_parity, "DAgger_BL_R2_Full24_1ep": r2_parity},
            "smoke_arm_stats": {"S0": s0_stats, "DAgger_BL_R2_Full24_1ep": r2_stats},
            "smoke_paired": paired,
            "code_hashes": code_hashes,
            "final_test_seeds_used": 0,
            "passed": True,
        }
        write(run_root / "short-trial-summary.json", out)
    write_artifacts_sha256(run_root)
    print(
        f"[final-500-short-trial] PASSED: s0_diff={s0_parity['max_abs_prob_diff']:.2e} "
        f"r2_diff={r2_parity['max_abs_prob_diff']:.2e} final_test_seeds_used=0",
        flush=True,
    )
    return out


def run_final_test_audit(*, run_root: Path, expected_seeds: list[int] | None = None) -> dict[str, Any]:
    """Verify all JSON/JSONL files, 1,000 gameplay traces, zero exceptions, and exact 500-seed identity."""
    run_root = run_root.resolve()
    seeds, final_id = (
        (expected_seeds, identity(expected_seeds))
        if expected_seeds is not None
        else load_and_verify_final_test_seeds()
    )
    json_checked = 0
    jsonl_checked = 0
    errors: list[str] = []

    for p in sorted(run_root.rglob("*.json")):
        if p.name in ("artifacts.sha256.json", "audit.json"):
            continue
        _strict_parse_json(p)
        json_checked += 1

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    games_dir = run_root / "games_final500"
    eps = _strict_parse_jsonl(games_dir / "episodes.jsonl") if (games_dir / "episodes.jsonl").is_file() else []
    by_arm: dict[str, dict[int, dict[str, Any]]] = {"S0": {}, "DAgger_BL_R2_Full24_1ep": {}}
    traces_verified = 0
    for rec in eps:
        arm = str(rec.get("arm_label"))
        seed = int(rec["seed"])
        tp = games_dir / rec["trace_rel"]
        if rec.get("exception") is not None:
            errors.append(f"Episode exception in {arm} seed={seed}: {rec.get('exception')}")
        if not tp.is_file():
            errors.append(f"Missing trace file {tp}")
        elif digest(tp) != rec["trace_sha256"]:
            errors.append(f"Trace SHA mismatch for {tp}")
        traces_verified += 1
        if arm in by_arm:
            by_arm[arm][seed] = rec

    for arm_name in ("S0", "DAgger_BL_R2_Full24_1ep"):
        got = sorted(by_arm[arm_name].keys())
        if len(got) != 500 or identity(got) != final_id:
            errors.append(f"Arm {arm_name} seed mismatch: count={len(got)}")

    passed = len(errors) == 0
    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "run_root": str(run_root),
        "final_test_identity": final_id,
        "final_test_seeds_used": len(seeds),
        "strict_json_files_checked": json_checked,
        "strict_jsonl_files_checked": jsonl_checked,
        "gameplay_traces_verified": traces_verified,
        "per_arm_verified": {k: len(v) for k, v in by_arm.items()},
        "errors": errors,
        "passed": passed,
    }
    write(run_root / "audit.json", audit)
    write_artifacts_sha256(run_root)
    print(
        f"[final-500-audit] {'PASSED' if passed else 'FAILED'}: json={json_checked} jsonl={jsonl_checked} "
        f"traces={traces_verified} errors={errors}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Final 500-seed audit failed: {errors}")
    return audit


def run_final_test_500(
    *,
    run_root: Path,
    s0_dir: Path = S0_DIR,
    r2_ckpt: Path = DEFAULT_R2_CKPT,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Run formal 500-seed paired final evaluation (S0 vs DAgger_BL_R2_Full24_1ep) + audit."""
    _configure_runtime(SEED_RUNTIME)
    run_root = run_root.resolve()
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_final_code(run_root, argv)
    if not (run_root / "environment.json").is_file():
        write(run_root / "environment.json", _collect_environment())

    seeds, final_id = load_and_verify_final_test_seeds()
    ckpt_manifest = verify_arm_checkpoints(s0_dir=s0_dir, r2_ckpt=r2_ckpt)

    games_dir = run_root / "games_final500"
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
            "action_policy": "legal_argmax_without_teacher_search",
            "inference_batch_size": INFER_BATCH_FINAL,
            "chunk_size": CHUNK_SIZE,
            "merge_adapter_for_inference": True,
            "cap": GAME_CAP,
            "target_tile": STOP_ON_TARGET,
            "final_test_identity": final_id,
            "final_test_seeds_used": len(seeds),
            "seeds": list(seeds),
            "arms": ckpt_manifest,
        },
    )

    with HeadCapacityWatch(run_root) as watch:
        t0 = time.perf_counter()
        s0_eps = _play_arm_chunked_500(
            arm_label="S0",
            ckpt_dir=s0_dir,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            canonical_bl=False,
            watch=watch,
        )
        s0_stats = compute_rich_arm_stats(s0_eps, games_dir, canonical_bl=False)
        print(
            f"[final-500-arm-done] S0 | mean={s0_stats['mean_score']:.2f} med={s0_stats['median_score']:.1f} "
            f"256+={s0_stats['tile_reach']['256']} 512+={s0_stats['tile_reach']['512']} 1024+={s0_stats['tile_reach']['1024']}",
            flush=True,
        )

        r2_eps = _play_arm_chunked_500(
            arm_label="DAgger_BL_R2_Full24_1ep",
            ckpt_dir=r2_ckpt,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            canonical_bl=True,
            watch=watch,
        )
        r2_stats = compute_rich_arm_stats(r2_eps, games_dir, canonical_bl=True)
        paired = compute_paired_final_stats(r2_eps, s0_eps, "DAgger_BL_R2_Full24_1ep_vs_S0")

        out = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "generated_at": now_iso(),
            "final_test_identity": final_id,
            "final_test_seeds_used": len(seeds),
            "n_seeds": len(seeds),
            "seeds": list(seeds),
            "checkpoints": ckpt_manifest,
            "arm_stats": {
                "S0": s0_stats,
                "DAgger_BL_R2_Full24_1ep": r2_stats,
            },
            "paired_comparisons": {
                "DAgger_BL_R2_Full24_1ep_vs_S0": paired,
            },
            "elapsed_seconds": time.perf_counter() - t0,
            "code_hashes": code_hashes,
        }
        write(run_root / "final-test-500-summary.json", out)
        print(
            f"[final-500-done] R2 mean={r2_stats['mean_score']:.2f} (med={r2_stats['median_score']:.1f}) vs "
            f"S0 mean={s0_stats['mean_score']:.2f} | diff={paired['paired_bootstrap_score_diff']['mean_diff']:+.2f} "
            f"CI95=[{paired['paired_bootstrap_score_diff']['ci95_low']:+.2f}, {paired['paired_bootstrap_score_diff']['ci95_high']:+.2f}]",
            flush=True,
        )

    run_final_test_audit(run_root=run_root, expected_seeds=seeds)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Route B: Sealed 500-seed final test evaluation (S0 vs DAgger_BL_R2)")
    p.add_argument("--mode", choices=["short-trial", "run", "audit", "all"], default="all")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--s0-dir", type=Path, default=S0_DIR)
    p.add_argument("--r2-ckpt", type=Path, default=DEFAULT_R2_CKPT)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "short-trial":
        run_short_trial_final500(run_root=args.run_root, s0_dir=args.s0_dir, r2_ckpt=args.r2_ckpt, argv=argv)
        return
    if args.mode == "audit":
        run_final_test_audit(run_root=args.run_root)
        return
    run_final_test_500(run_root=args.run_root, s0_dir=args.s0_dir, r2_ckpt=args.r2_ckpt, argv=argv)


if __name__ == "__main__":
    main()
