"""8-hour exploration driver (Phase 3): 30-seed fresh confirmation vs S0, 2nd-seed replication, and strict audit."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any

import torch

from .. import native
from ..artifacts import stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from .continue30 import (
    BASE_DIR,
    DEFAULT_PARENT_ROOT,
    S0_DIR,
    S0_HEAD_SHA256,
    _collect_environment,
    _open_verified_caches,
    _verify_seed_isolation,
)
from .explore_8h import (
    DEFAULT_CONTINUE30_ROOT,
    GAMEPLAY_SCREEN_SEEDS,
    _build_and_verify_s0_head,
    _compute_trace_behavior,
    _verify_and_load_reused_s0_games,
)
from .explore_8h_p2 import (
    load_flex_checkpoint,
    run_trial_p2,
    verify_flex_independent_reload_full512,
)
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .metrics import evaluate_predictions
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import _append_jsonl, now_iso
from .watch import HeadCapacityWatch


PROTOCOL_ID = "explore-8h-phase3-v1"
FINAL_TEST_IDENTITY = "e42cf2e5a4d946c0b057304b97a8d2405a494cbcce1d8d4ef652001c889b932d"
DEFAULT_PHASE1_ROOT = Path("runs/explore8h-20261125-0215")
DEFAULT_PHASE2_ROOT = Path("runs/explore8h-p2-20261125")
CONFIRM_SEEDS = list(range(3011242010, 3011242039 + 1))
SECOND_TRAIN_SEED = 96730101
REP_TRIAL_ID = "P3_rep_s96730101"

CONFIRM_ARMS: dict[str, dict[str, Any]] = {
    "S0": {
        "ckpt_dir": S0_DIR,
        "arm": "H0",
        "source_trial": "S0",
    },
    "Champ1_U1_P1bal": {
        "ckpt_dir": Path("runs/explore8h-20261125-0215/trials/P1_anchored_balanced/checkpoints/epoch-005"),
        "arm": "U1",
        "source_trial": "P1_anchored_balanced",
    },
    "Champ2_L23_LoRA_U1": {
        "ckpt_dir": Path("runs/explore8h-p2-20261125/trials/P2B_L23_LoRA_U1_6ep/checkpoints/epoch-006"),
        "arm": "L23_LoRA_U1",
        "source_trial": "P2B_L23_LoRA_U1_6ep",
    },
}

REPLICATION_CONFIGS: dict[str, dict[str, Any]] = {
    "Champ1_U1_P1bal": {
        "trial_id": REP_TRIAL_ID,
        "phase": "phase3_rep",
        "arm": "U1",
        "epochs": 5,
        "lr_schedule": "inv_sqrt",
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "quad_cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.25,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
        "lr_overrides": None,
        "description": "2nd-seed (96730101) replication of Champ1_U1_P1bal (U1 anchored balanced, 5 epochs)",
    },
    "Champ2_L23_LoRA_U1": {
        "trial_id": REP_TRIAL_ID,
        "phase": "phase3_rep",
        "arm": "L23_LoRA_U1",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "ce_weight": 0.0,
        "cost_weight": 0.5,
        "quad_cost_weight": 1.5,
        "soft_kl_weight": 1.0,
        "tau": 0.18,
        "s0_kl_weight": 0.40,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.5},
        "lr_overrides": None,
        "description": "2nd-seed (96730101) replication of Champ2_L23_LoRA_U1 (L23_LoRA_U1 quad_anchor04 + cosine_tail, 6 epochs)",
    },
}


def _play_arm_over_seeds(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    stage_name: str,
    cap: int = GAME_CAP,
    watch: HeadCapacityWatch | None = None,
) -> list[dict[str, Any]]:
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
            watch.emit("gameplay", "running", stage=stage_name, games=0, total_games=len(seeds))
        reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
        try:
            for idx_g, seed in enumerate(needed, start=1):
                trace_path = moves_dir / f"{arm_label}_seed_{seed}.jsonl"
                g = Game.seeded(seed)
                start_board = nested(g.state)
                first_reach: dict[str, int | None] = {str(t): None for t in MILESTONE_TILES}
                t_ep0 = time.perf_counter()
                infer_sec = 0.0
                exc_str = None
                reason = "natural_terminal"
                with trace_path.open("w", encoding="utf-8", newline="\n") as tf:
                    try:
                        while (sr := game_stop_reason(g, cap)) is None:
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
                    "arm_label": arm_label,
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
                existing[(arm_label, seed)] = ep_rec
                print(
                    f"[{stage_name} {idx_g}/{len(needed)}] seed={seed}: score={g.score}, tile={max(g.state)}, steps={g.turn}, stop={reason}",
                    flush=True,
                )
                if watch is not None:
                    watch.emit(
                        "gameplay",
                        "running",
                        stage=stage_name,
                        games=len(seeds) - len(needed) + idx_g,
                        total_games=len(seeds),
                        seed=seed,
                        score=g.score,
                        tile=max(g.state),
                        turn=g.turn,
                    )
        finally:
            reloaded.close()

    return [existing[(arm_label, s)] for s in seeds]


def _ckpt_hashes(ckpt_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for fname in ("head.pt", "layer23_base.safetensors", "flex_deltas.safetensors"):
        fp = ckpt_dir / fname
        if fp.is_file():
            out[fname] = digest(fp)
    return out


def run_confirm30(
    *,
    run_root: Path,
    run_id: str,
    seed_isolation: dict[str, Any],
    short_trial: bool = False,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run fresh 30-seed paired gameplay confirmation (or 1-seed 5-step smoke in short-trial)."""
    games_dir = run_root / "games_confirm30"
    games_dir.mkdir(parents=True, exist_ok=True)
    seeds = CONFIRM_SEEDS[:1] if short_trial else list(CONFIRM_SEEDS)
    cap = 5 if short_trial else GAME_CAP
    arm_names = ("S0", "Champ2_L23_LoRA_U1") if short_trial else ("S0", "Champ1_U1_P1bal", "Champ2_L23_LoRA_U1")

    arm_manifests: dict[str, Any] = {}
    for name in arm_names:
        spec = CONFIRM_ARMS[name]
        ckpt_dir = spec["ckpt_dir"].resolve()
        if not (ckpt_dir / "head.pt").is_file():
            raise FileNotFoundError(f"Missing checkpoint head.pt for {name}: {ckpt_dir}")
        arm_manifests[name] = {
            "arm": spec["arm"],
            "source_trial": spec["source_trial"],
            "ckpt_dir": str(ckpt_dir),
            "hashes_sha256": _ckpt_hashes(ckpt_dir),
        }
    if arm_manifests["S0"]["hashes_sha256"].get("head.pt") != S0_HEAD_SHA256:
        raise ValueError("S0 head.pt SHA-256 mismatch!")

    write(
        games_dir / "resolved-config.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "created_at": now_iso(),
            "dtype": "float32",
            "temperature": 1.0,
            "action_policy": "legal_argmax_without_teacher_search",
            "cap": cap,
            "target_tile": STOP_ON_TARGET,
            "seeds": seeds,
            "arms": arm_manifests,
            "final_test_seeds_used": 0,
        },
    )

    eps_by_arm: dict[str, list[dict[str, Any]]] = {}
    behavior_by_arm: dict[str, dict[str, Any]] = {}
    stats_by_arm: dict[str, dict[str, Any]] = {}
    for name in arm_names:
        eps = _play_arm_over_seeds(
            arm_label=name,
            ckpt_dir=CONFIRM_ARMS[name]["ckpt_dir"].resolve(),
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            stage_name=f"confirm30_{name}",
            cap=cap,
            watch=watch,
        )
        eps_by_arm[name] = eps
        behavior_by_arm[name] = _compute_trace_behavior([games_dir / e["trace_rel"] for e in eps])
        scores = [e["score"] for e in eps]
        steps = [e["steps"] for e in eps]
        stats_by_arm[name] = {
            "n_games": len(eps),
            "mean_score": float(statistics.mean(scores)),
            "median_score": float(statistics.median(scores)),
            "std_score": float(statistics.stdev(scores)) if len(scores) > 1 else 0.0,
            "max_score": int(max(scores)),
            "min_score": int(min(scores)),
            "mean_steps": float(statistics.mean(steps)),
            "tile_reach": {str(t): sum(1 for e in eps if e["max_tile"] >= t) for t in MILESTONE_TILES},
            "behavior": behavior_by_arm[name],
        }

    paired: dict[str, Any] = {}
    for cand_name in [a for a in arm_names if a != "S0"]:
        paired[f"{cand_name}_vs_S0"] = _summarize_cohort(eps_by_arm[cand_name], eps_by_arm["S0"], f"{cand_name}_vs_S0")
    if "Champ1_U1_P1bal" in eps_by_arm and "Champ2_L23_LoRA_U1" in eps_by_arm:
        paired["Champ2_vs_Champ1"] = _summarize_cohort(
            eps_by_arm["Champ2_L23_LoRA_U1"], eps_by_arm["Champ1_U1_P1bal"], "Champ2_vs_Champ1"
        )

    cands = [a for a in arm_names if a != "S0"]
    winner_name = max(
        cands,
        key=lambda a: (
            stats_by_arm[a]["mean_score"],
            paired[f"{a}_vs_S0"]["paired_wins"],
            paired[f"{a}_vs_S0"]["paired_bootstrap_score_diff"]["median_diff"],
        ),
    )

    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "is_short_trial": short_trial,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "confirm30_winner": winner_name,
        "arms": arm_manifests,
        "arm_stats": stats_by_arm,
        "paired_comparisons": paired,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "confirm30-summary.json", summary)
    return summary


def run_second_seed_replication(
    *,
    run_root: Path,
    run_id: str,
    parent_root: Path,
    c30_root: Path,
    code_hashes: dict[str, str],
    seed_isolation: dict[str, Any],
    short_trial: bool = False,
    short_trial_steps: int = 2,
    skip_rep_games: bool = False,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Replicate the confirm30 winning recipe independently on train_seed=96730101 from S0."""
    c30_sum_path = run_root / "confirm30-summary.json"
    if c30_sum_path.is_file():
        winner_name = _strict_parse_json(c30_sum_path)["confirm30_winner"]
    else:
        winner_name = "Champ2_L23_LoRA_U1"

    rep_cfg = dict(REPLICATION_CONFIGS[winner_name])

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
        rep_summary = run_trial_p2(
            trial_cfg=rep_cfg,
            run_root=run_root,
            run_id=run_id,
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
            train_seed=SECOND_TRAIN_SEED,
            short_trial_steps=(short_trial_steps if short_trial else None),
            watch=watch,
        )
    finally:
        for c in caches.values():
            c.close()

    tid = rep_summary["trial_id"]
    cid = rep_summary["fixed_endpoint_checkpoint"]
    tdir = run_root / "trials" / tid
    if watch is not None:
        watch.emit("evaluate", "running", trial=rep_summary["trial_label"], epoch=rep_summary["completed_epochs"], stage="independent_reload_rep")
    reload_res = verify_flex_independent_reload_full512(
        base_dir=BASE_DIR,
        ckpt_dir=tdir / "checkpoints" / cid,
        dev_full_rows=dev_full_rows,
        cached_preds_path=tdir / "predictions" / f"dev-full-512-{cid}.jsonl",
        validation_json_path=tdir / "validation.json",
        ckpt_manifest_path=tdir / "checkpoints" / "manifest.json",
        checkpoint_id=cid,
        rows_limit=(32 if short_trial else None),
    )

    gameplay_10 = None
    now_local = datetime.now()
    allow_games = (not short_trial) and (not skip_rep_games) and ((now_local.hour, now_local.minute) < (9, 43))
    if allow_games:
        s0_eps = _verify_and_load_reused_s0_games(c30_root)
        rep_games_dir = run_root / "games_rep_s96730101"
        rep_eps = _play_arm_over_seeds(
            arm_label="Rep_s96730101",
            ckpt_dir=tdir / "checkpoints" / cid,
            seeds=GAMEPLAY_SCREEN_SEEDS,
            games_dir=rep_games_dir,
            run_id=run_id,
            stage_name="rep10_gameplay",
            cap=GAME_CAP,
            watch=watch,
        )
        co = _summarize_cohort(rep_eps, s0_eps, "Rep_s96730101_vs_S0")
        behavior = _compute_trace_behavior([rep_games_dir / e["trace_rel"] for e in rep_eps])
        gameplay_10 = {
            "cohort_summary": co,
            "behavior": behavior,
        }
    else:
        gameplay_10 = {"skipped": True, "reason": f"short_trial={short_trial}, skip_flag={skip_rep_games}, local_time={now_local.strftime('%H:%M:%S')}"}

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "replicated_winner": winner_name,
        "train_seed": SECOND_TRAIN_SEED,
        "trial_id": tid,
        "arm": rep_summary["arm"],
        "fixed_endpoint_checkpoint": cid,
        "fixed_endpoint_dev_full_512": rep_summary["fixed_endpoint_dev_full_512"],
        "fixed_endpoint_dev_historical_256": rep_summary["fixed_endpoint_dev_historical_256"],
        "independent_reload": reload_res,
        "gameplay_10_vs_s0": gameplay_10,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "replication-s96730101-summary.json", out)
    return out


def run_strict_audit(
    *,
    phase_roots: list[Path],
    parent_root: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Strictly validate JSON/JSONL, final_test=0, independent dev-512 metric recomputation, and all trace hashes."""
    dev_full_rows = _strict_parse_jsonl(parent_root / "data" / "dev-full-512.jsonl")
    json_checked = 0
    jsonl_checked = 0
    recomputed_checks = 0
    traces_verified = 0
    max_metric_diff = 0.0
    errors: list[str] = []

    for root in phase_roots:
        if not root.exists():
            errors.append(f"Missing phase root: {root}")
            continue

        for p in sorted(root.rglob("*.json")):
            if p.name in ("artifacts.sha256.json", "audit.json", "audit-all-phases.json"):
                continue
            obj = _strict_parse_json(p)
            json_checked += 1
            if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
                errors.append(f"Non-zero final_test_seeds_used in {p}: {obj['final_test_seeds_used']}")

        for p in sorted(root.rglob("*.jsonl")):
            _strict_parse_jsonl(p)
            jsonl_checked += 1

        trials_dir = root / "trials"
        if trials_dir.is_dir():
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
                if len(preds) != len(dev_full_rows):
                    errors.append(f"Row count mismatch in {pred_path}: {len(preds)} vs {len(dev_full_rows)}")
                    continue
                recomp = evaluate_predictions(dev_full_rows, preds)
                logged = s["fixed_endpoint_dev_full_512"]["all"]
                for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
                    diff = abs(float(recomp["all"][k]) - float(logged[k]))
                    max_metric_diff = max(max_metric_diff, diff)
                    if diff > 1e-8:
                        errors.append(f"Metric mismatch ({k}) in {sp}: diff={diff}")
                if recomp["all"]["severe_count"] != logged["severe_count"]:
                    errors.append(f"Severe count mismatch in {sp}: {recomp['all']['severe_count']} != {logged['severe_count']}")
                if recomp["all"]["best_hits"] != logged["best_hits"]:
                    errors.append(f"Best hits mismatch in {sp}")
                recomputed_checks += 1

        for ep_file in sorted(root.glob("games*/episodes.jsonl")):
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

    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "audited_roots": [str(r) for r in phase_roots],
        "strict_json_files_checked": json_checked,
        "strict_jsonl_files_checked": jsonl_checked,
        "independent_dev512_metric_recomputations": recomputed_checks,
        "max_metric_discrepancy": max_metric_diff,
        "gameplay_traces_verified": traces_verified,
        "final_test_seeds_used": 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    write(out_path, audit)
    if not audit["passed"]:
        raise RuntimeError(f"Strict audit FAILED with {len(errors)} errors: {errors[:5]}")
    return audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--phase1-root", type=Path, default=DEFAULT_PHASE1_ROOT)
    parser.add_argument("--phase2-root", type=Path, default=DEFAULT_PHASE2_ROOT)
    parser.add_argument("--c30-root", type=Path, default=DEFAULT_CONTINUE30_ROOT)
    parser.add_argument("--stage", choices=("confirm30", "replicate", "audit", "all"), default="all")
    parser.add_argument("--short-trial", action="store_true")
    parser.add_argument("--short-trial-steps", type=int, default=2)
    parser.add_argument("--skip-rep-games", action="store_true")
    args = parser.parse_args(argv)

    run_root = args.run_root.resolve()
    parent_root = args.parent_root.resolve()
    phase1_root = args.phase1_root.resolve()
    phase2_root = args.phase2_root.resolve()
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
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.explore_8h_p3", *(argv if argv is not None else sys.argv[1:])]),
        )
        seed_iso = _verify_seed_isolation(
            parent_root,
            CONFIRM_SEEDS + GAMEPLAY_SCREEN_SEEDS,
            FINAL_TEST_IDENTITY,
        )

        if args.stage in ("confirm30", "all"):
            c30_res = run_confirm30(
                run_root=run_root,
                run_id=run_id,
                seed_isolation=seed_iso,
                short_trial=args.short_trial,
                watch=watch,
            )
            print(f"[confirm30] Winner={c30_res['confirm30_winner']}", flush=True)

        if args.stage in ("replicate", "all"):
            rep_res = run_second_seed_replication(
                run_root=run_root,
                run_id=run_id,
                parent_root=parent_root,
                c30_root=c30_root,
                code_hashes=code_hashes,
                seed_isolation=seed_iso,
                short_trial=args.short_trial,
                short_trial_steps=args.short_trial_steps,
                skip_rep_games=args.skip_rep_games,
                watch=watch,
            )
            d = rep_res["fixed_endpoint_dev_full_512"]["all"]
            print(
                f"[replication s96730101] {rep_res['arm']} ({rep_res['fixed_endpoint_checkpoint']}): "
                f"cost={d['mean_cost']:.4f} sev={d['severe_count']}/416 hit={d['best_hits']}/512",
                flush=True,
            )

        if args.stage in ("audit", "all"):
            roots = [run_root] if args.short_trial else [phase1_root, phase2_root, run_root]
            audit_res = run_strict_audit(
                phase_roots=roots,
                parent_root=parent_root,
                out_path=run_root / "audit-all-phases.json",
            )
            print(
                f"[audit] PASSED: json={audit_res['strict_json_files_checked']} jsonl={audit_res['strict_jsonl_files_checked']} "
                f"recomp={audit_res['independent_dev512_metric_recomputations']} traces={audit_res['gameplay_traces_verified']} max_diff={audit_res['max_metric_discrepancy']:.2e}",
                flush=True,
            )

        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
