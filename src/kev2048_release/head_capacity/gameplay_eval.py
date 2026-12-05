"""Paired gameplay screening (10 seeds) and fresh confirmation (30 seeds) in FP32."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import numpy as np
import torch

from .. import native
from ..data import digest, write
from ..game import Game, legal, nested, slide
from .decisions import decide_game10_screen
from .models import load_arm_checkpoint


GAME_CAP = 5000
STOP_ON_TARGET = 2048
MILESTONE_TILES = (128, 256, 512, 1024, 2048)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _paired_bootstrap_ci(
    cand_scores: list[float],
    ref_scores: list[float],
    n_resamples: int = 10000,
    seed: int = 20261124,
) -> dict[str, Any]:
    diffs = np.asarray([c - r for c, r in zip(cand_scores, ref_scores, strict=True)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    return {
        "n_pairs": n,
        "n_resamples": n_resamples,
        "bootstrap_seed": seed,
        "mean_diff": float(diffs.mean()),
        "median_diff": float(np.median(diffs)),
        "ci95_low": lo,
        "ci95_high": hi,
        "crosses_zero": bool(lo <= 0.0 <= hi),
    }


def _summarize_cohort(cand_eps: list[dict], ref_eps: list[dict], cohort_name: str) -> dict[str, Any]:
    paired = []
    for c, r in zip(cand_eps, ref_eps, strict=True):
        if c["seed"] != r["seed"]:
            raise ValueError(f"Unpaired seeds in {cohort_name}: {c['seed']} vs {r['seed']}")
        paired.append({
            "seed": c["seed"],
            "cand_score": c["score"],
            "ref_score": r["score"],
            "score_diff": c["score"] - r["score"],
            "cand_max_tile": c["max_tile"],
            "ref_max_tile": r["max_tile"],
            "cand_steps": c["steps"],
            "ref_steps": r["steps"],
            "cand_stop": c["stop_reason"],
            "ref_stop": r["stop_reason"],
        })
    c_scores = [e["score"] for e in cand_eps]
    r_scores = [e["score"] for e in ref_eps]
    wins = sum(1 for c, r in zip(c_scores, r_scores, strict=True) if c > r)
    losses = sum(1 for c, r in zip(c_scores, r_scores, strict=True) if c < r)
    ties = len(c_scores) - wins - losses

    def _reach(eps):
        return {str(t): sum(1 for e in eps if e["max_tile"] >= t) for t in MILESTONE_TILES}

    def _stops(eps):
        out = {"natural_terminal": 0, "target_2048": 0, "cap_5000": 0, "exception": 0}
        for e in eps:
            out[e["stop_reason"]] = out.get(e["stop_reason"], 0) + 1
        return out

    return {
        "cohort": cohort_name,
        "planned_games": len(cand_eps),
        "completed_games_cand": sum(1 for e in cand_eps if e["exception"] is None),
        "completed_games_ref": sum(1 for e in ref_eps if e["exception"] is None),
        "cand_mean_score": float(statistics.mean(c_scores)),
        "cand_median_score": float(statistics.median(c_scores)),
        "ref_mean_score": float(statistics.mean(r_scores)),
        "ref_median_score": float(statistics.median(r_scores)),
        "paired_wins": wins,
        "paired_losses": losses,
        "paired_ties": ties,
        "cand_tile_reach": _reach(cand_eps),
        "ref_tile_reach": _reach(ref_eps),
        "cand_stop_counts": _stops(cand_eps),
        "ref_stop_counts": _stops(ref_eps),
        "paired_bootstrap_score_diff": _paired_bootstrap_ci(c_scores, r_scores),
        "per_seed": paired,
    }


def _play_arm_seeds(
    *,
    arm_label: str,
    ckpt_dir: Path,
    base_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    moves_dir = games_dir / "moves"
    moves_dir.mkdir(parents=True, exist_ok=True)
    episodes_log = games_dir / "episodes.jsonl"

    ckpt_head_sha = digest(ckpt_dir / "head.pt")
    reloaded = load_arm_checkpoint(base_dir, ckpt_dir, device="cuda", merge_adapter=False)
    results = []
    try:
        for seed in seeds:
            trace_path = moves_dir / f"{arm_label}_seed_{seed}.jsonl"
            g = Game.seeded(seed)
            start_board = nested(g.state)
            first_reach: dict[str, int | None] = {str(t): None for t in MILESTONE_TILES}
            t_ep0 = time.perf_counter()
            infer_sec = 0.0
            illegal_count = 0
            exc_str = None
            stop_reason = "natural_terminal"

            with trace_path.open("w", encoding="utf-8", newline="\n") as tf:
                try:
                    while g.turn < GAME_CAP and max(g.state) < STOP_ON_TARGET and (opts := legal(g.state)):
                        before = nested(g.state)
                        row = {"board": before, "valid_moves": opts}
                        t_i0 = time.perf_counter()
                        pred = reloaded.predict_rows([row], batch_size=1)[0]
                        torch.cuda.synchronize()
                        infer_sec += time.perf_counter() - t_i0
                        act = pred["predicted"]
                        if act not in opts:
                            illegal_count += 1
                            raise RuntimeError(f"Illegal action {act} not in {opts}")
                        after_slide_flat, _ = slide(g.state, act)
                        gained, spawn = g.step(act)
                        after_spawn = nested(g.state)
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
                                    "after_spawn": after_spawn,
                                    "spawn": spawn,
                                    "gained": gained,
                                    "cumulative_score": g.score,
                                },
                                allow_nan=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                    if max(g.state) >= STOP_ON_TARGET:
                        stop_reason = "target_2048"
                    elif not legal(g.state):
                        stop_reason = "natural_terminal"
                    else:
                        stop_reason = "cap_5000"
                except Exception as exc:
                    exc_str = f"{type(exc).__name__}: {exc}"
                    stop_reason = "exception"

            total_sec = time.perf_counter() - t_ep0
            ep_rec = {
                "schema_version": 1,
                "run_id": run_id,
                "timestamp": _now_iso(),
                "arm_label": arm_label,
                "arm": reloaded.arm,
                "checkpoint_dir": str(ckpt_dir),
                "checkpoint_head_sha256": ckpt_head_sha,
                "seed": seed,
                "start_board": start_board,
                "score": g.score,
                "max_tile": max(g.state),
                "steps": g.turn,
                "first_reach_step": first_reach,
                "stop_reason": stop_reason,
                "total_seconds": total_sec,
                "inference_seconds": infer_sec,
                "illegal_actions": illegal_count,
                "exception": exc_str,
                "trace_rel": trace_path.relative_to(games_dir).as_posix(),
                "trace_sha256": digest(trace_path),
            }
            _append_jsonl(episodes_log, ep_rec)
            results.append(ep_rec)
            print(
                f"[gameplay] {arm_label} seed={seed}: score={g.score}, max_tile={max(g.state)}, "
                f"steps={g.turn}, stop={stop_reason} ({total_sec:.1f}s)",
                flush=True,
            )
    finally:
        reloaded.close()
    return results


def run_paired_gameplay(
    *,
    run_root: Path,
    run_id: str,
    base_dir: Path,
    cand_label: str,
    cand_ckpt: Path,
    h0_label: str,
    h0_ckpt: Path,
    screen_seeds: list[int],
    confirm_seeds: list[int],
) -> dict[str, Any]:
    """Run paired 10-seed screening, and conditionally expand to 30 fresh confirmation seeds."""
    games_dir = run_root / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    comp_path = games_dir / "comparison.json"
    if comp_path.is_file():
        return json.loads(comp_path.read_text(encoding="utf-8"))

    resolved = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": _now_iso(),
        "policy": "legal_argmax_temperature_1_no_teacher_search",
        "dtype": "float32",
        "cap": GAME_CAP,
        "stop_on_target": STOP_ON_TARGET,
        "candidate": {"label": cand_label, "checkpoint": str(cand_ckpt), "head_sha256": digest(cand_ckpt / "head.pt")},
        "reference_h0": {"label": h0_label, "checkpoint": str(h0_ckpt), "head_sha256": digest(h0_ckpt / "head.pt")},
        "screen_10_seeds": screen_seeds,
        "confirm_30_seeds": confirm_seeds,
        "final_test_seeds_used": 0,
    }
    write(games_dir / "resolved-config.json", resolved)

    print(f"[gameplay] Running 10-seed paired screen: {cand_label} vs {h0_label}...", flush=True)
    h0_10 = _play_arm_seeds(
        arm_label=h0_label, ckpt_dir=h0_ckpt, base_dir=base_dir, seeds=screen_seeds, games_dir=games_dir, run_id=run_id
    )
    cand_10 = _play_arm_seeds(
        arm_label=cand_label, ckpt_dir=cand_ckpt, base_dir=base_dir, seeds=screen_seeds, games_dir=games_dir, run_id=run_id
    )
    screen_decision = decide_game10_screen(cand_10, h0_10)
    screen_summary = _summarize_cohort(cand_10, h0_10, "screen_10_exploratory")

    confirm_summary = None
    if screen_decision["checks"]["positive_screen_signal"]:
        print(f"[gameplay] 10-seed screen positive! Running 30 fresh confirmation seeds...", flush=True)
        h0_30 = _play_arm_seeds(
            arm_label=h0_label, ckpt_dir=h0_ckpt, base_dir=base_dir, seeds=confirm_seeds, games_dir=games_dir, run_id=run_id
        )
        cand_30 = _play_arm_seeds(
            arm_label=cand_label, ckpt_dir=cand_ckpt, base_dir=base_dir, seeds=confirm_seeds, games_dir=games_dir, run_id=run_id
        )
        confirm_summary = _summarize_cohort(cand_30, h0_30, "fresh_30_confirmation")

    comparison = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": _now_iso(),
        "candidate_label": cand_label,
        "reference_label": h0_label,
        "screen_10_decision": screen_decision,
        "screen_10_summary": screen_summary,
        "fresh_30_confirmation": confirm_summary,
        "note": "screen_10 and fresh_30 are strictly separated; identical seeds can diverge in spawns once policies diverge.",
        "final_test_seeds_used": 0,
    }
    write(comp_path, comparison)
    return comparison
