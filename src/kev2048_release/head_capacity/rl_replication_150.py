"""150-seed non-final-test cross-cohort replication: RL_GRPO iter-004 vs DAgger_BL_R2."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from .. import device as device_mod
from ..artifacts import identity, load_plan_seeds
from ..data import digest, read, write
from ..teacher import Teacher
from ..training_progress import TrainingProgress
from .aux_prethink_r2 import (
    BLIND_DEV50_SEEDS,
    DEFAULT_PLAN_DIR,
    DEFAULT_R2_CKPT,
    EXPECTED_R2_ADAPTER_SHA256,
    EXPECTED_R2_HEAD_SHA256,
)
from .aux_rowcol_ablation import _configure_runtime
from .canonical_d4 import transform_action
from .continue30 import _collect_environment
from .dagger_bl import FRESH_DEV50_SEEDS, TEACHER_DIR, _trace_teacher_stage_metrics
from .explore_8h import _compute_trace_behavior
from .explore_8h_p2 import MIN_FREE_BYTES_STOP
from .explore_8h_p3 import FINAL_TEST_IDENTITY
from .explore_ab import INFER_BATCH_GAMEPLAY, _check_disk_free, _play_arm_over_seeds_ab
from .final_test_500 import compute_paired_final_stats, compute_rich_arm_stats
from .full24_lora import _resolve_init_ckpt
from .gameplay_eval import GAME_CAP, MILESTONE_TILES
from .online_rl_grpo import RL_BLIND_DEV50_SEEDS, RL_TRAIN_SEEDS, _val_corner_rate
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import now_iso

PROTOCOL_ID = "rl-iter4-rep150-v1"
TRIAL_LABEL = "RL_GRPO_iter4_rep150"
RUNTIME_SEED = 96730601

DEFAULT_ITER4_CKPT = Path("runs/rl-grpo-blind-20261127/checkpoints/iter-004")
EXPECTED_ITER4_HEAD_SHA256 = "ab363292405e8d2a8a89a51d2ba39e5a457b88812a72ad55563916d512065829"
EXPECTED_ITER4_ADAPTER_SHA256 = "bb0d206358aec772634d73dca6788dec76af66579484cb2a99b59b1010582fe2"

HIST_FRESH50_GAMES = Path("runs/dagger-bl-r2-20261126/games_fresh50")
HIST_BLIND50_GAMES = Path("runs/aux-prethink-r2-20261127/games_blind50")
HIST_RL_BLIND50_GAMES = Path("runs/rl-grpo-blind-20261127/games_blind50")


def _snapshot_rep_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.rl_replication_150", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def verify_150_seed_isolation(
    cohorts: dict[str, list[int]],
    *,
    plan_dir: Path = DEFAULT_PLAN_DIR,
) -> dict[str, Any]:
    """Ensure replication cohorts are pairwise disjoint and 100% isolated from final_test & RL train seeds."""
    plan = load_plan_seeds(plan_dir)
    final_seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(final_seeds) != 500 or identity(final_seeds) != FINAL_TEST_IDENTITY:
        raise RuntimeError("Sealed final_test split verification failed")

    all_seen: set[int] = set()
    counts: dict[str, int] = {}
    for cname, cseeds in cohorts.items():
        cset = {int(s) for s in cseeds}
        if len(cset) != len(cseeds):
            raise RuntimeError(f"Duplicate seeds in replication cohort {cname}")
        overlap_prev = len(all_seen & cset)
        if overlap_prev != 0:
            raise RuntimeError(f"Cohort {cname} overlaps earlier cohorts: {overlap_prev}")
        all_seen.update(cset)
        counts[cname] = len(cseeds)

    if len(all_seen & set(final_seeds)) != 0:
        raise RuntimeError("Forbidden overlap with sealed final_test seeds")
    if len(all_seen & {int(s) for s in RL_TRAIN_SEEDS}) != 0:
        raise RuntimeError("Forbidden overlap with RL_TRAIN_SEEDS")

    return {
        "final_test_identity": FINAL_TEST_IDENTITY,
        "final_test_count": len(final_seeds),
        "cohort_counts": counts,
        "total_unique_seeds": len(all_seen),
        "overlap_with_final_test": 0,
        "overlap_with_rl_train": 0,
        "final_test_seeds_used": 0,
    }


def load_verified_historical_episodes(
    games_dir: Path,
    arm_label: str,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Strictly parse and SHA-256-verify historical canonBL merged FP32 episode records."""
    games_dir = Path(games_dir).resolve()
    ep_file = games_dir / "episodes.jsonl"
    if not ep_file.is_file():
        raise FileNotFoundError(f"Missing historical episodes log: {ep_file}")

    by_seed: dict[int, dict[str, Any]] = {}
    for rec in _strict_parse_jsonl(ep_file):
        if rec.get("arm_label") != arm_label:
            continue
        by_seed[int(rec["seed"])] = rec

    ordered: list[dict[str, Any]] = []
    for seed in seeds:
        rec = by_seed.get(int(seed))
        if rec is None:
            raise RuntimeError(f"Missing seed {seed} for arm {arm_label!r} in {ep_file}")
        if rec.get("exception") is not None:
            raise RuntimeError(f"Historical episode exception for seed {seed} in {ep_file}: {rec.get('exception')}")
        if not rec.get("canonical_bl") or not rec.get("merged_fp32_inference"):
            raise RuntimeError(f"Protocol mismatch for historical seed {seed} in {ep_file}")
        tp = games_dir / rec["trace_rel"]
        if not tp.is_file() or digest(tp) != rec.get("trace_sha256"):
            raise RuntimeError(f"Trace SHA-256 mismatch for historical seed {seed}: {tp}")
        ordered.append(rec)
    return ordered


def compute_rich_stats_multi_root(ep_dir_pairs: list[tuple[dict[str, Any], Path]]) -> dict[str, Any]:
    """Compute exact pooled cohort statistics across multiple verified trace directories."""
    episodes = [ep for ep, _ in ep_dir_pairs]
    trace_paths = [gdir / ep["trace_rel"] for ep, gdir in ep_dir_pairs]
    n = max(1, len(episodes))
    scores = [int(e["score"]) for e in episodes]
    steps = [int(e["steps"]) for e in episodes]
    arr = np.asarray(scores, dtype=np.float64)
    pct_vals = np.percentile(arr, [10, 25, 50, 75, 90, 95], method="linear")

    behavior = _compute_trace_behavior(trace_paths)
    c_acts: Counter[str] = Counter()
    total_moves = 0
    term_corner = 0
    for tp in trace_paths:
        lines = _strict_parse_jsonl(tp)
        for m in lines:
            tid = int(m.get("d4_transform_id", 0))
            c_acts[transform_action(str(m["chosen_action"]), tid)] += 1
            total_moves += 1
        last = lines[-1]["after_spawn"]
        mx = max(int(v) for row in last for v in row)
        if mx in (last[0][0], last[0][3], last[3][0], last[3][3]):
            term_corner += 1

    tile_reach = {str(t): sum(1 for e in episodes if int(e["max_tile"]) >= t) for t in MILESTONE_TILES}
    under_128 = sum(1 for e in episodes if int(e["max_tile"]) < 128)
    return {
        "n_games": len(episodes),
        "mean_score": float(statistics.mean(scores)),
        "median_score": float(statistics.median(scores)),
        "std_score": float(statistics.stdev(scores)) if len(scores) > 1 else 0.0,
        "max_score": int(max(scores)),
        "min_score": int(min(scores)),
        "mean_steps": float(statistics.mean(steps)),
        "percentiles": {
            label: float(val) for label, val in zip(("p10", "p25", "p50", "p75", "p90", "p95"), pct_vals, strict=True)
        },
        "tile_reach": tile_reach,
        "tile_reach_rate": {k: float(v / n) for k, v in tile_reach.items()},
        "under_128_count": under_128,
        "under_128_rate": float(under_128 / n),
        "raw_terminal_corner_count": term_corner,
        "raw_terminal_corner_rate": float(term_corner / n),
        "behavior": behavior,
        "canon_bl_behavior": {
            "total_moves": total_moves,
            "canon_bl_direction_pct": {d: round(100.0 * c_acts[d] / max(total_moves, 1), 2) for d in ("up", "down", "left", "right")},
            "canon_bl_down_left_pct": round(100.0 * (c_acts["down"] + c_acts["left"]) / max(total_moves, 1), 2),
            "terminal_corner_count": term_corner,
        },
    }


def aggregate_teacher_stage_metrics(stage_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Step-weighted exact aggregation of depth-3 teacher stage metrics across cohorts."""
    out: dict[str, Any] = {}
    for bucket in ("all", "early", "middle", "late"):
        n_steps = sum(int(r[bucket]["n_steps"]) for r in stage_reports)
        misses = sum(int(r[bucket]["misses"]) for r in stage_reports)
        sev = sum(int(r[bucket]["cost_ge_025_count"]) for r in stage_reports)
        weighted_cost = sum(float(r[bucket]["mean_cost"]) * int(r[bucket]["n_steps"]) for r in stage_reports)
        out[bucket] = {
            "n_steps": n_steps,
            "misses": misses,
            "miss_rate": float(misses / max(1, n_steps)),
            "mean_cost": float(weighted_cost / max(1, n_steps)),
            "cost_ge_025_count": sev,
            "cost_ge_025_rate": float(sev / max(1, n_steps)),
        }
    return out


def _write_rep150_report(run_root: Path, summary: dict[str, Any]) -> None:
    pooled = summary["pooled"]
    p_paired = pooled["paired"]
    p_boot = p_paired["paired_bootstrap_score_diff"]
    r2_p = pooled["stats"]["DAgger_BL_R2"]
    rl_p = pooled["stats"]["RL_GRPO_iter4"]
    t_r2_p = pooled["teacher_traces"]["DAgger_BL_R2"]["all"]
    t_rl_p = pooled["teacher_traces"]["RL_GRPO_iter4"]["all"]
    n_tot = pooled["n_total"]

    lines = [
        f"# 150 粒跨开发盲测池复核报告（{PROTOCOL_ID}）",
        "",
        f"- 运行目录：`{run_root}`",
        f"- 模式：`{'short-trial' if summary['short_trial'] else 'formal-150'}`",
        "- 评测形态：纯盲棋单次前向（`canonBL`，0 Afterstate，0 树搜索，CUDA FP32 确定性）",
        f"- `final_test_seeds_used = {summary['final_test_seeds_used']}`",
        "",
        f"## 1. 合并总览（n = {n_tot}，3 个独立非终考开发池汇总）",
        "",
        f"| Arm | Mean | Median | Std | P25 / P75 | <128 | 256+ | 512+ | 1024+ | Corner% | D3 Cost | D3 Sev>=0.25 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| DAgger_BL_R2 | {r2_p['mean_score']:.2f} | {r2_p['median_score']:.1f} | {r2_p['std_score']:.2f} | "
            f"{r2_p['percentiles']['p25']:.0f} / {r2_p['percentiles']['p75']:.0f} | "
            f"{r2_p['under_128_count']}/{n_tot} ({r2_p['under_128_rate']*100:.1f}%) | "
            f"{r2_p['tile_reach']['256']}/{n_tot} ({r2_p['tile_reach_rate']['256']*100:.1f}%) | "
            f"{r2_p['tile_reach']['512']}/{n_tot} ({r2_p['tile_reach_rate']['512']*100:.1f}%) | "
            f"{r2_p['tile_reach']['1024']}/{n_tot} | {_val_corner_rate(r2_p)*100:.2f}% | "
            f"{t_r2_p['mean_cost']:.4f} | {t_r2_p['cost_ge_025_rate']*100:.2f}% |"
        ),
        (
            f"| RL_GRPO_iter4 | {rl_p['mean_score']:.2f} | {rl_p['median_score']:.1f} | {rl_p['std_score']:.2f} | "
            f"{rl_p['percentiles']['p25']:.0f} / {rl_p['percentiles']['p75']:.0f} | "
            f"{rl_p['under_128_count']}/{n_tot} ({rl_p['under_128_rate']*100:.1f}%) | "
            f"{rl_p['tile_reach']['256']}/{n_tot} ({rl_p['tile_reach_rate']['256']*100:.1f}%) | "
            f"{rl_p['tile_reach']['512']}/{n_tot} ({rl_p['tile_reach_rate']['512']*100:.1f}%) | "
            f"{rl_p['tile_reach']['1024']}/{n_tot} | {_val_corner_rate(rl_p)*100:.2f}% | "
            f"{t_rl_p['mean_cost']:.4f} | {t_rl_p['cost_ge_025_rate']*100:.2f}% |"
        ),
        "",
        (
            f"- 合并配对战绩：**{p_paired['paired_wins']}W–{p_paired['paired_losses']}L–{p_paired['paired_ties']}T** "
            f"（胜率 {p_paired['win_rate']*100:.1f}%），均分差 **`{p_boot['mean_diff']:+.2f}`**，"
            f"中位分差 **`{p_boot['median_diff']:+.1f}`**，"
            f"95% CI **`[{p_boot['ci95_low']:+.2f}, {p_boot['ci95_high']:+.2f}]`**，"
            f"99% CI `[{p_boot['ci99_low']:+.2f}, {p_boot['ci99_high']:+.2f}]`，"
            f"双侧 `p = {p_boot['bootstrap_p_two_sided']:.4f}`，Cohen's d = `{p_boot['paired_cohens_d']:.3f}`"
        ),
        "",
        "## 2. 分池明细",
        "",
        "| Cohort | N | R2 Mean | RL_iter4 Mean | Mean Diff | 95% CI | p-value | W-L-T | R2 512+ | RL 512+ |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for cname, cdata in summary["cohorts"].items():
        cp = cdata["paired"]
        cb = cp["paired_bootstrap_score_diff"]
        r2_c = cdata["stats"]["DAgger_BL_R2"]
        rl_c = cdata["stats"]["RL_GRPO_iter4"]
        lines.append(
            f"| {cname} | {cdata['n']} | {r2_c['mean_score']:.2f} | {rl_c['mean_score']:.2f} | "
            f"{cb['mean_diff']:+.2f} | `[{cb['ci95_low']:+.1f}, {cb['ci95_high']:+.1f}]` | "
            f"{cb['bootstrap_p_two_sided']:.4f} | {cp['paired_wins']}-{cp['paired_losses']}-{cp['paired_ties']} | "
            f"{r2_c['tile_reach']['512']}/{cdata['n']} | {rl_c['tile_reach']['512']}/{cdata['n']} |"
        )

    lines.extend(["", "## 3. 合并 depth-3 Expectimax 轨迹分阶段诊断", ""])
    lines.extend(
        [
            "| Stage | R2 Cost | RL_iter4 Cost | R2 Miss% | RL Miss% | R2 Sev>=0.25 | RL Sev>=0.25 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for st in ("early", "middle", "late", "all"):
        sr2 = pooled["teacher_traces"]["DAgger_BL_R2"][st]
        srl = pooled["teacher_traces"]["RL_GRPO_iter4"][st]
        lines.append(
            f"| {st} | {sr2['mean_cost']:.4f} | {srl['mean_cost']:.4f} | "
            f"{sr2['miss_rate']*100:.2f}% | {srl['miss_rate']*100:.2f}% | "
            f"{sr2['cost_ge_025_rate']*100:.2f}% | {srl['cost_ge_025_rate']*100:.2f}% |"
        )
    (run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_rep150_run(run_root: Path, *, expected_new_per_cohort: int) -> dict[str, Any]:
    run_root = Path(run_root).resolve()
    errors: list[str] = []
    json_checked = 0
    jsonl_checked = 0
    traces_verified = 0

    for p in sorted(run_root.rglob("*.json")):
        if p.name in ("audit.json", "artifacts.sha256.json"):
            continue
        obj = _strict_parse_json(p)
        json_checked += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
            errors.append(f"Non-zero final_test_seeds_used in {p}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    for gname in ("games_fresh50", "games_blind50"):
        gdir = run_root / gname
        eps = _strict_parse_jsonl(gdir / "episodes.jsonl") if (gdir / "episodes.jsonl").is_file() else []
        if len(eps) < expected_new_per_cohort:
            errors.append(f"Insufficient new episodes in {gname}: {len(eps)} < {expected_new_per_cohort}")
        for rec in eps:
            tp = gdir / rec["trace_rel"]
            if rec.get("exception") is not None:
                errors.append(f"Exception in {gname} seed={rec['seed']}")
            elif not tp.is_file() or digest(tp) != rec.get("trace_sha256"):
                errors.append(f"Corrupted/missing trace {tp}")
            else:
                traces_verified += 1

    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "strict_json_files_checked": json_checked,
        "strict_jsonl_files_checked": jsonl_checked,
        "new_gameplay_traces_verified": traces_verified,
        "final_test_seeds_used": 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    write(run_root / "audit.json", audit)
    if not audit["passed"]:
        raise RuntimeError(f"Replication audit failed: {errors}")
    return audit


def run_replication_150(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    device = device_mod.require_available(getattr(args, "device", "cuda"))
    teacher_dir = Path(getattr(args, "teacher_dir", str(TEACHER_DIR)))
    _check_disk_free(MIN_FREE_BYTES_STOP, "rl-rep150-start")
    _configure_runtime(RUNTIME_SEED, device=device)
    code_hashes = _snapshot_rep_code(run_root)

    _, r2_hashes = _resolve_init_ckpt(DEFAULT_R2_CKPT)
    if r2_hashes["head.pt"] != EXPECTED_R2_HEAD_SHA256 or r2_hashes["adapter_model.safetensors"] != EXPECTED_R2_ADAPTER_SHA256:
        raise RuntimeError(f"Unexpected R2 hashes: {r2_hashes}")
    iter4_ckpt, iter4_hashes = _resolve_init_ckpt(Path(args.iter4_ckpt))
    if Path(args.iter4_ckpt).resolve() == DEFAULT_ITER4_CKPT.resolve():
        if iter4_hashes["head.pt"] != EXPECTED_ITER4_HEAD_SHA256 or iter4_hashes["adapter_model.safetensors"] != EXPECTED_ITER4_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected iter-004 hashes: {iter4_hashes}")

    if args.short_trial:
        fresh_seeds = list(FRESH_DEV50_SEEDS[:2])
        blind_seeds = list(BLIND_DEV50_SEEDS[:2])
        rl_blind_seeds = list(RL_BLIND_DEV50_SEEDS[:2])
        play_cap = 20
    else:
        fresh_seeds = list(FRESH_DEV50_SEEDS)
        blind_seeds = list(BLIND_DEV50_SEEDS)
        rl_blind_seeds = list(RL_BLIND_DEV50_SEEDS)
        play_cap = GAME_CAP

    cohorts_seeds = {
        "fresh50": fresh_seeds,
        "blind50": blind_seeds,
        "rl_blind50": rl_blind_seeds,
    }
    seed_iso = verify_150_seed_isolation(cohorts_seeds)

    env_info = _collect_environment(device=device)
    amp_bf16 = bool(getattr(args, "amp_bf16", False))
    env_info["numeric_settings"]["autocast"] = amp_bf16
    env_info["numeric_settings"]["autocast_dtype"] = "bfloat16" if amp_bf16 else "float32"
    write(run_root / "environment.json", env_info)
    (run_root / "data").mkdir(parents=True, exist_ok=True)
    write(run_root / "data/manifest.json", {"schema_version": 1, "protocol_id": PROTOCOL_ID, **seed_iso})
    write(
        run_root / "resolved-config.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "device": device,
            "teacher_dir": str(teacher_dir),
            "short_trial": bool(args.short_trial),
            "dtype": "bfloat16_amp" if amp_bf16 else "float32",
            "tf32": False,
            "autocast": amp_bf16,
            "autocast_dtype": "bfloat16" if amp_bf16 else "float32",
            "deterministic_algorithms": True,
            "deterministic_warn_only": bool(env_info["numeric_settings"].get("deterministic_warn_only", False)),
            "canonical_bl": True,
            "r2_ckpt": str(DEFAULT_R2_CKPT.resolve()),
            "r2_hashes": r2_hashes,
            "iter4_ckpt": str(iter4_ckpt),
            "iter4_hashes": iter4_hashes,
            "final_test_seeds_used": 0,
            "code_hashes": code_hashes,
        },
    )

    n_new_total = len(fresh_seeds) + len(blind_seeds)
    teacher = Teacher(str(teacher_dir))

    with TrainingProgress(run_root) as progress:
        progress.emit_data_collection(
            step=0, total=n_new_total, stage="rep150-start", complete_games=0, requested_games=n_new_total
        )

        # 1. Verify & reuse historical baseline episodes
        r2_fresh_eps = load_verified_historical_episodes(HIST_FRESH50_GAMES, "DAgger_BL_R2_Full24_1ep", fresh_seeds)
        r2_blind_eps = load_verified_historical_episodes(HIST_BLIND50_GAMES, "DAgger_BL_R2_Full24_1ep", blind_seeds)
        r2_rlb_eps = load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "DAgger_BL_R2", rl_blind_seeds)
        rl_rlb_eps = load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "iter-004", rl_blind_seeds)

        # 2. Play RL_GRPO iter-004 on fresh50 and blind50 in strict FP32 canonBL
        fresh_dir = run_root / "games_fresh50"
        fresh_dir.mkdir(parents=True, exist_ok=True)
        rl_fresh_eps = _play_arm_over_seeds_ab(
            arm_label="RL_GRPO_iter4",
            ckpt_dir=iter4_ckpt,
            seeds=fresh_seeds,
            games_dir=fresh_dir,
            run_id=run_id,
            stage_name="rep150-fresh50",
            canonical_bl=True,
            cap=play_cap,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            device=device,
            amp_bf16=amp_bf16,
            watch=None,
        )
        progress.emit_data_collection(
            step=len(fresh_seeds),
            total=n_new_total,
            stage="rep150-fresh50-done",
            complete_games=len(fresh_seeds),
            requested_games=n_new_total,
        )

        blind_dir = run_root / "games_blind50"
        blind_dir.mkdir(parents=True, exist_ok=True)
        rl_blind_eps = _play_arm_over_seeds_ab(
            arm_label="RL_GRPO_iter4",
            ckpt_dir=iter4_ckpt,
            seeds=blind_seeds,
            games_dir=blind_dir,
            run_id=run_id,
            stage_name="rep150-blind50",
            canonical_bl=True,
            cap=play_cap,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            device=device,
            amp_bf16=amp_bf16,
            watch=None,
        )
        progress.emit_data_collection(
            step=n_new_total,
            total=n_new_total,
            stage="rep150-blind50-done",
            complete_games=n_new_total,
            requested_games=n_new_total,
        )

        cohort_specs = [
            ("fresh50", fresh_seeds, r2_fresh_eps, HIST_FRESH50_GAMES, rl_fresh_eps, fresh_dir),
            ("blind50", blind_seeds, r2_blind_eps, HIST_BLIND50_GAMES, rl_blind_eps, blind_dir),
            ("rl_blind50", rl_blind_seeds, r2_rlb_eps, HIST_RL_BLIND50_GAMES, rl_rlb_eps, HIST_RL_BLIND50_GAMES),
        ]

        cohort_summaries: dict[str, Any] = {}
        r2_pairs_all: list[tuple[dict[str, Any], Path]] = []
        rl_pairs_all: list[tuple[dict[str, Any], Path]] = []
        r2_teachers: list[dict[str, Any]] = []
        rl_teachers: list[dict[str, Any]] = []

        for cname, cseeds, r2_eps, r2_dir, rl_eps, rl_dir in cohort_specs:
            r2_stats = compute_rich_arm_stats(r2_eps, r2_dir, canonical_bl=True)
            rl_stats = compute_rich_arm_stats(rl_eps, rl_dir, canonical_bl=True)
            paired = compute_paired_final_stats(rl_eps, r2_eps, f"RL_GRPO_iter4_vs_DAgger_BL_R2_{cname}")
            t_r2 = _trace_teacher_stage_metrics(games_dir=r2_dir, episodes=r2_eps, teacher=teacher)
            t_rl = _trace_teacher_stage_metrics(games_dir=rl_dir, episodes=rl_eps, teacher=teacher)
            cohort_summaries[cname] = {
                "n": len(cseeds),
                "seeds": cseeds,
                "stats": {"DAgger_BL_R2": r2_stats, "RL_GRPO_iter4": rl_stats},
                "paired": paired,
                "teacher_traces": {"DAgger_BL_R2": t_r2, "RL_GRPO_iter4": t_rl},
            }
            r2_pairs_all.extend((ep, r2_dir) for ep in r2_eps)
            rl_pairs_all.extend((ep, rl_dir) for ep in rl_eps)
            r2_teachers.append(t_r2)
            rl_teachers.append(t_rl)

        r2_all_eps = [ep for ep, _ in r2_pairs_all]
        rl_all_eps = [ep for ep, _ in rl_pairs_all]
        pooled_r2_stats = compute_rich_stats_multi_root(r2_pairs_all)
        pooled_rl_stats = compute_rich_stats_multi_root(rl_pairs_all)
        pooled_paired = compute_paired_final_stats(rl_all_eps, r2_all_eps, "RL_GRPO_iter4_vs_DAgger_BL_R2_pooled150")
        pooled_t_r2 = aggregate_teacher_stage_metrics(r2_teachers)
        pooled_t_rl = aggregate_teacher_stage_metrics(rl_teachers)

        summary = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "short_trial": bool(args.short_trial),
            "cohorts": cohort_summaries,
            "pooled": {
                "n_total": len(rl_all_eps),
                "stats": {"DAgger_BL_R2": pooled_r2_stats, "RL_GRPO_iter4": pooled_rl_stats},
                "paired": pooled_paired,
                "teacher_traces": {"DAgger_BL_R2": pooled_t_r2, "RL_GRPO_iter4": pooled_t_rl},
            },
            "final_test_seeds_used": 0,
        }
        write(run_root / "replication-150-summary.json", summary)
        _write_rep150_report(run_root, summary)
        audit = audit_rep150_run(run_root, expected_new_per_cohort=len(fresh_seeds))
        summary["audit_passed"] = audit["passed"]

        progress.emit_evaluation(
            trial=TRIAL_LABEL,
            epoch=1,
            dev_loss=float(pooled_t_rl["all"]["mean_cost"]),
            dev_best_rate=float(pooled_rl_stats["tile_reach_rate"]["256"]),
            stage=f"pooled-{len(rl_all_eps)}",
        )

    write_artifacts_sha256(run_root)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="150-seed cross-cohort replication of RL_GRPO iter-004 vs DAgger_BL_R2.")
    p.add_argument("--out", required=True)
    p.add_argument("--iter4-ckpt", default=str(DEFAULT_ITER4_CKPT))
    p.add_argument("--short-trial", action="store_true")
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--teacher-dir", type=str, default=str(TEACHER_DIR))
    p.add_argument("--amp-bf16", action="store_true", help="Enable BF16 autocast (keeps pointer readout FP32)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_replication_150(args)
    pboot = summary["pooled"]["paired"]["paired_bootstrap_score_diff"]
    print(
        f"[rep150] DONE n={summary['pooled']['n_total']} "
        f"diff={pboot['mean_diff']:+.2f} p={pboot['bootstrap_p_two_sided']:.4f} "
        f"final_test_seeds_used={summary['final_test_seeds_used']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
