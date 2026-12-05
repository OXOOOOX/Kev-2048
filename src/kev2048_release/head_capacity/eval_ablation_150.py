"""Unified official FP32 150-seed cross-cohort blind gameplay evaluation for multi-arm comparisons.

Strict native prompt, canonBL frame, merged FP32 inference (amp_bf16=False),
temperature=1.0, zero Afterstate, zero tree search, final_test_seeds_used=0.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .. import device as device_mod
from ..data import digest, write
from ..teacher import Teacher
from ..training_progress import TrainingProgress
from .aux_prethink_r2 import BLIND_DEV50_SEEDS
from .aux_rowcol_ablation import _configure_runtime
from .continue30 import _collect_environment
from .dagger_bl import FRESH_DEV50_SEEDS, TEACHER_DIR, _trace_teacher_stage_metrics
from .explore_8h_p2 import MIN_FREE_BYTES_STOP
from .explore_ab import INFER_BATCH_GAMEPLAY, _check_disk_free, _play_arm_over_seeds_ab
from .final_test_500 import compute_paired_final_stats, compute_rich_arm_stats
from .full24_lora import _resolve_init_ckpt
from .gameplay_eval import GAME_CAP
from .online_rl_grpo import RL_BLIND_DEV50_SEEDS, _val_corner_rate
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .rl_replication_150 import compute_rich_stats_multi_root, verify_150_seed_isolation
from .trainer import now_iso

PROTOCOL_ID = "eval-ablation-150-fp32-v1"
TRIAL_LABEL = "EvalAblation150_FP32"
RUNTIME_SEED = 96731101


def parse_arm_spec(spec: str) -> tuple[str, Path]:
    """Parse an `--arm LABEL=CKPT_DIR` argument."""
    label, sep, ckpt = spec.partition("=")
    label = label.strip()
    ckpt = ckpt.strip()
    if not sep or not label or not ckpt:
        raise ValueError(f"Invalid --arm spec {spec!r}; expected LABEL=CKPT_DIR")
    return label, Path(ckpt)


def _snapshot_eval_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        hc_dir / "eval_ablation_150.py",
        hc_dir / "rl_replication_150.py",
        hc_dir / "explore_ab.py",
        hc_dir / "canonical_d4.py",
        hc_dir / "models.py",
        hc_dir / "final_test_500.py",
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "device.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.eval_ablation_150", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def audit_eval_150_run(
    run_root: Path,
    *,
    arm_labels: list[str],
    cohort_names: list[str],
    expected_per_cohort: int,
) -> dict[str, Any]:
    """Verify strict JSON/JSONL, trace SHA-256 digests, arm completeness, and final_test_seeds_used == 0."""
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

    for cname in cohort_names:
        gdir = run_root / f"games_{cname}"
        ep_file = gdir / "episodes.jsonl"
        eps = _strict_parse_jsonl(ep_file) if ep_file.is_file() else []
        by_arm: dict[str, int] = {label: 0 for label in arm_labels}
        for rec in eps:
            lbl = str(rec.get("arm_label", ""))
            if lbl in by_arm:
                by_arm[lbl] += 1
            tp = gdir / rec["trace_rel"]
            if rec.get("exception") is not None:
                errors.append(f"Exception in games_{cname} {lbl} seed={rec.get('seed')}")
            elif not rec.get("canonical_bl") or not rec.get("merged_fp32_inference"):
                errors.append(f"Non-FP32-canonBL record in games_{cname} {lbl} seed={rec.get('seed')}")
            elif not tp.is_file() or digest(tp) != rec.get("trace_sha256"):
                errors.append(f"Missing/corrupted trace {tp}")
            else:
                traces_verified += 1
        for lbl, cnt in by_arm.items():
            if cnt != expected_per_cohort:
                errors.append(f"Unexpected episode count for {lbl} in {cname}: {cnt} != {expected_per_cohort}")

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
        raise RuntimeError(f"Eval150 audit failed: {errors}")
    return audit


def _write_eval_report(run_root: Path, summary: dict[str, Any], arm_labels: list[str]) -> None:
    n_tot = int(summary["n_total"])
    lines = [
        f"# 统一官方 FP32 盲测对照报告（{PROTOCOL_ID}）",
        "",
        f"- 运行目录：`{run_root}`",
        f"- 模式：`{'short-trial' if summary['short_trial'] else 'formal-150'}`（每臂总计 `{n_tot}` 局）",
        f"- 设备：`{summary['device']}`，推理口径：strict `float32` merged + `canonBL`（`amp_bf16=False`, `temperature=1.0`, 0 搜索, 0 Afterstate）",
        "- `final_test_seeds_used = 0`",
        "",
        "## 1. 汇总主表",
        "",
        "| Arm | Mean | Median | Std | <128 | 256+ | 512+ | 1024+ | 2048+ | Corner% | D3 Cost (all / late) | D3 Sev>=0.25 (all / late) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl in arm_labels:
        s = summary["stats"][lbl]
        tt = summary["teacher_traces"][lbl]
        tr = s["tile_reach"]
        dc = f"{tt['all']['mean_cost']:.4f} / {tt['late']['mean_cost']:.4f}"
        ds = f"{tt['all']['cost_ge_025_rate']*100:.2f}% / {tt['late']['cost_ge_025_rate']*100:.2f}%"
        lines.append(
            f"| {lbl} | {s['mean_score']:.2f} | {s['median_score']:.1f} | {s['std_score']:.2f} | "
            f"{s['under_128_count']}/{n_tot} ({s['under_128_rate']*100:.1f}%) | "
            f"{tr['256']}/{n_tot} ({tr['256']*100/n_tot:.1f}%) | "
            f"{tr['512']}/{n_tot} ({tr['512']*100/n_tot:.1f}%) | "
            f"{tr['1024']}/{n_tot} | {tr['2048']}/{n_tot} | {_val_corner_rate(s)*100:.2f}% | {dc} | {ds} |"
        )

    lines.extend(["", "## 2. 同种子配对检验（Pooled）", ""])
    lines.extend([
        "| Pair (A vs B) | W-L-T | Mean Diff (A-B) | 95% Bootstrap CI | p-value |",
        "|---|---|---:|---|---:|",
    ])
    for key, pdata in summary["pairwise"].items():
        b = pdata["paired_bootstrap_score_diff"]
        lines.append(
            f"| `{key}` | {pdata['paired_wins']}W-{pdata['paired_losses']}L-{pdata['paired_ties']}T | "
            f"{b['mean_diff']:+.2f} | `[{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}]` | "
            f"{b['bootstrap_p_two_sided']:.4f} |"
        )

    lines.extend(["", "## 3. 分池明细（`fresh50` / `blind50` / `rl_blind50`）", ""])
    for cname, cdata in summary["cohorts"].items():
        cn = cdata["n"]
        lines.append(f"### {cname}（n = {cn}）")
        lines.append("")
        lines.append("| Arm | Mean | Median | <128 | 256+ | 512+ | 1024+ | Corner% | D3 Cost (all / late) | D3 Sev>=0.25 (all / late) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl in arm_labels:
            s = cdata["stats"][lbl]
            tt = cdata["teacher_traces"][lbl]
            tr = s["tile_reach"]
            dc = f"{tt['all']['mean_cost']:.4f} / {tt['late']['mean_cost']:.4f}"
            ds = f"{tt['all']['cost_ge_025_rate']*100:.2f}% / {tt['late']['cost_ge_025_rate']*100:.2f}%"
            lines.append(
                f"| {lbl} | {s['mean_score']:.2f} | {s['median_score']:.1f} | "
                f"{s['under_128_count']}/{cn} | {tr['256']}/{cn} | {tr['512']}/{cn} | "
                f"{tr['1024']}/{cn} | {_val_corner_rate(s)*100:.2f}% | {dc} | {ds} |"
            )
        lines.append("")

    (run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_eval_ablation_150(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    parsed_arms = [parse_arm_spec(spec) for spec in args.arm]
    arm_labels = [lbl for lbl, _ in parsed_arms]
    if len(parsed_arms) < 2 or len(set(arm_labels)) != len(arm_labels):
        raise ValueError("Provide at least two unique --arm LABEL=CKPT_DIR specs")

    if getattr(args, "simulate_error", False):
        with TrainingProgress(run_root) as progress:
            progress.emit_data_collection(
                step=1, total=max(1, len(arm_labels)), stage="eval150-simulate-error", complete_games=1, requested_games=2
            )
            raise RuntimeError("Deliberate error injection for Eval150 workbench error-state verification")

    device = device_mod.require_available(getattr(args, "device", "cuda"))
    teacher_dir = Path(getattr(args, "teacher_dir", str(TEACHER_DIR)))
    _check_disk_free(MIN_FREE_BYTES_STOP, "eval-ablation-150-start")
    _configure_runtime(RUNTIME_SEED, device=device)
    code_hashes = _snapshot_eval_code(run_root)

    arms_resolved: list[dict[str, Any]] = []
    for lbl, ckpt_path in parsed_arms:
        resolved_ckpt, hashes = _resolve_init_ckpt(ckpt_path)
        arms_resolved.append({"label": lbl, "ckpt_dir": str(resolved_ckpt), "hashes": hashes})

    if args.short_trial:
        cohorts = {
            "fresh50": list(FRESH_DEV50_SEEDS[:2]),
            "blind50": list(BLIND_DEV50_SEEDS[:2]),
            "rl_blind50": list(RL_BLIND_DEV50_SEEDS[:2]),
        }
        play_cap = 20
    else:
        cohorts = {
            "fresh50": list(FRESH_DEV50_SEEDS),
            "blind50": list(BLIND_DEV50_SEEDS),
            "rl_blind50": list(RL_BLIND_DEV50_SEEDS),
        }
        play_cap = GAME_CAP

    seed_iso = verify_150_seed_isolation(cohorts)
    env_info = _collect_environment(device=device)
    env_info["numeric_settings"]["autocast"] = False
    env_info["numeric_settings"]["autocast_dtype"] = "float32"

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
            "dtype": "float32",
            "tf32": False,
            "autocast": False,
            "autocast_dtype": "float32",
            "canonical_bl": True,
            "merged_fp32_inference": True,
            "temperature": 1.0,
            "arms": arms_resolved,
            "final_test_seeds_used": 0,
            "code_hashes": code_hashes,
        },
    )

    n_per_arm = sum(len(s) for s in cohorts.values())
    total_games = n_per_arm * len(arms_resolved)
    completed_games = 0
    teacher3 = Teacher(str(teacher_dir), depth=3)

    with TrainingProgress(run_root) as progress:
        progress.emit_data_collection(
            step=0, total=total_games, stage="eval150-start", complete_games=0, requested_games=total_games
        )

        # Play every arm on each cohort in strict FP32 (amp_bf16=False)
        arm_cohort_pairs: dict[str, dict[str, list[tuple[dict[str, Any], Path]]]] = {lbl: {} for lbl in arm_labels}
        for arm in arms_resolved:
            lbl = arm["label"]
            ckpt_dir = Path(arm["ckpt_dir"])
            for cname, cseeds in cohorts.items():
                gdir = run_root / f"games_{cname}"
                gdir.mkdir(parents=True, exist_ok=True)
                eps = _play_arm_over_seeds_ab(
                    arm_label=lbl,
                    ckpt_dir=ckpt_dir,
                    seeds=cseeds,
                    games_dir=gdir,
                    run_id=run_id,
                    stage_name=f"eval150-{lbl}-{cname}",
                    canonical_bl=True,
                    cap=play_cap,
                    infer_batch_size=INFER_BATCH_GAMEPLAY,
                    merge_for_inference=True,
                    device=device,
                    amp_bf16=False,
                    watch=None,
                )
                arm_cohort_pairs[lbl][cname] = [(ep, gdir) for ep in eps]
                completed_games += len(eps)
                progress.emit_data_collection(
                    step=completed_games,
                    total=total_games,
                    stage=f"eval150-{lbl}-{cname}",
                    complete_games=completed_games,
                    requested_games=total_games,
                )

        # Compute pooled & per-cohort stats + depth-3 teacher stage diagnostics
        pooled_stats: dict[str, Any] = {}
        pooled_teachers: dict[str, Any] = {}
        cohort_teachers: dict[str, dict[str, Any]] = {cname: {} for cname in cohorts}
        pooled_eps_by_arm: dict[str, list[dict[str, Any]]] = {}

        total_teacher_evals = len(arm_labels) * len(cohorts)
        teacher_done = 0
        for lbl in arm_labels:
            all_pairs = [p for cname in cohorts for p in arm_cohort_pairs[lbl][cname]]
            pooled_eps_by_arm[lbl] = [ep for ep, _ in all_pairs]
            pooled_stats[lbl] = compute_rich_stats_multi_root(all_pairs)

            t_all_eps: list[dict[str, Any]] = []
            # Score each cohort cleanly against local trace files
            c_reports: list[dict[str, Any]] = []
            for cname in cohorts:
                gdir = run_root / f"games_{cname}"
                c_eps = [ep for ep, _ in arm_cohort_pairs[lbl][cname]]
                t_c = _trace_teacher_stage_metrics(games_dir=gdir, episodes=c_eps, teacher=teacher3)
                cohort_teachers[cname][lbl] = t_c
                c_reports.append(t_c)
                teacher_done += 1
                progress.emit_teacher_labeling(
                    step=teacher_done,
                    total=total_teacher_evals,
                    stage=f"eval150-d3-{lbl}-{cname}",
                )

            from .rl_replication_150 import aggregate_teacher_stage_metrics

            pooled_teachers[lbl] = aggregate_teacher_stage_metrics(c_reports)

        pairwise_pooled: dict[str, Any] = {}
        for lbl_a, lbl_b in combinations(arm_labels, 2):
            pairwise_pooled[f"{lbl_a}_vs_{lbl_b}"] = compute_paired_final_stats(
                pooled_eps_by_arm[lbl_a], pooled_eps_by_arm[lbl_b], f"{lbl_a}_vs_{lbl_b}"
            )
            pairwise_pooled[f"{lbl_b}_vs_{lbl_a}"] = compute_paired_final_stats(
                pooled_eps_by_arm[lbl_b], pooled_eps_by_arm[lbl_a], f"{lbl_b}_vs_{lbl_a}"
            )

        cohort_summaries: dict[str, Any] = {}
        for cname, cseeds in cohorts.items():
            gdir = run_root / f"games_{cname}"
            c_stats = {
                lbl: compute_rich_arm_stats([ep for ep, _ in arm_cohort_pairs[lbl][cname]], gdir, canonical_bl=True)
                for lbl in arm_labels
            }
            c_paired: dict[str, Any] = {}
            for lbl_a, lbl_b in combinations(arm_labels, 2):
                eps_a = [ep for ep, _ in arm_cohort_pairs[lbl_a][cname]]
                eps_b = [ep for ep, _ in arm_cohort_pairs[lbl_b][cname]]
                c_paired[f"{lbl_a}_vs_{lbl_b}"] = compute_paired_final_stats(eps_a, eps_b, f"{cname}_{lbl_a}_vs_{lbl_b}")
                c_paired[f"{lbl_b}_vs_{lbl_a}"] = compute_paired_final_stats(eps_b, eps_a, f"{cname}_{lbl_b}_vs_{lbl_a}")
            cohort_summaries[cname] = {
                "n": len(cseeds),
                "seeds": cseeds,
                "stats": c_stats,
                "teacher_traces": cohort_teachers[cname],
                "paired": c_paired,
            }

        summary = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "device": device,
            "dtype": "float32",
            "amp_bf16": False,
            "short_trial": bool(args.short_trial),
            "n_total": n_per_arm,
            "arms": arms_resolved,
            "stats": pooled_stats,
            "teacher_traces": pooled_teachers,
            "pairwise": pairwise_pooled,
            "cohorts": cohort_summaries,
            "final_test_seeds_used": 0,
        }
        write(run_root / "eval150-summary.json", summary)
        _write_eval_report(run_root, summary, arm_labels)

        last_lbl = arm_labels[-1]
        progress.emit_evaluation(
            trial=TRIAL_LABEL,
            epoch=1,
            dev_loss=float(pooled_teachers[last_lbl]["all"]["mean_cost"]),
            dev_best_rate=float(pooled_stats[last_lbl]["tile_reach_rate"]["512"]),
            stage=f"eval150-done-{n_per_arm}",
        )

        audit = audit_eval_150_run(
            run_root,
            arm_labels=arm_labels,
            cohort_names=list(cohorts.keys()),
            expected_per_cohort=len(next(iter(cohorts.values()))),
        )
        write_artifacts_sha256(run_root)

    return {
        "run_root": str(run_root),
        "n_total": n_per_arm,
        "arms": {lbl: pooled_stats[lbl]["mean_score"] for lbl in arm_labels},
        "audit_passed": audit["passed"],
        "final_test_seeds_used": 0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified FP32 150-seed blind evaluation across multiple checkpoints.")
    p.add_argument("--out", required=True, help="Fresh output evaluation directory")
    p.add_argument("--arm", action="append", required=True, metavar="LABEL=CKPT_DIR", help="Arm checkpoint to evaluate (repeatable)")
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--teacher-dir", type=str, default=str(TEACHER_DIR))
    p.add_argument("--short-trial", action="store_true")
    p.add_argument("--simulate-error", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_eval_ablation_150(args)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
