"""End-to-end orchestrator CLI for the head-capacity & partial fine-tuning experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from .. import improve_lora, native
from ..data import digest, read, write
from ..preparation import identity
from .cache import build_or_load_cache
from .data_builder import (
    FINAL_TEST_IDENTITY,
    HIST_256_SHA256,
    ORIG_4K_SHA256,
    SEED_RANGES,
    TEACHER_DIR,
    build_all_datasets,
)
from .decisions import (
    RULE_VERSION,
    check_scale_growth,
    decide_full_dev_game_screen,
    select_best_candidate,
)
from .gameplay_eval import run_paired_gameplay
from .metrics import evaluate_predictions
from .models import EXPECTED_PARAMS, H1_ARCH_CONFIG, load_unmerged_s0
from .reporting import audit_run, generate_report, snapshot_code, write_artifacts_sha256
from .trainer import ArmRunner, run_arm_experiment, verify_independent_reload_full512
from .watch import HeadCapacityWatch


BASE_DIR = Path("assets/qwen-base")
OFFICIAL_ADAPTER_DIR = Path("assets/official-kev")
S0_DIR = Path("runs/round21-lora-fp32-4k-20261124/initial")
S0_HEAD_SHA256 = "5bbd7adb62d7e31a74234a4da3ec108ada0e536e96dbfebd83aff72bdb34c3e4"
R21_DIR = Path("runs/round21-lora-fp32-4k-20261124")
CACHE_ROOT = Path(".cache/head-capacity-features")
SEEDS = [96730100, 96730101]


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _collect_environment() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    pkgs = {}
    for name in ("torch", "transformers", "peft", "kev", "safetensors", "numpy", "pydantic"):
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None
    props = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=3,
        ).stdout.strip()
    except Exception:
        driver = None
    try:
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        git_head = None

    return {
        "schema_version": 1,
        "captured_at": _now_iso(),
        "os": platform.platform(),
        "python": sys.version,
        "packages": pkgs,
        "git_head": git_head,
        "git_dirty_workspace": True,
        "gpu_name": props.name,
        "gpu_total_vram_bytes": int(props.total_memory),
        "gpu_compute_capability": [props.major, props.minor],
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "nvidia_driver": driver,
        "cpu_count": os.cpu_count(),
        "numeric_settings": {
            "weights_dtype": "float32",
            "forward_dtype": "float32",
            "grad_dtype": "float32",
            "optimizer_dtype": "float32",
            "cache_dtype": "float32",
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "autocast": False,
            "dropout": 0.0,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    }


def _protocol(run_id: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "plan_path": "experiments/plans/head-capacity-2026-11-24.md",
        "logging_contract_path": "experiments/plans/head-capacity-logging.md",
        "decision_rule_version": RULE_VERSION,
        "base": {
            "path": str(BASE_DIR),
            "repo": "Qwen/Qwen3.5-0.8B-Base",
            "revision": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
        },
        "official_adapter": {
            "path": str(OFFICIAL_ADAPTER_DIR),
            "revision": "9a45d25eb2ab761841196625383fa1dff0e56c1e",
            "trainable": False,
        },
        "initial_checkpoint": {
            "path": str(S0_DIR),
            "head_file_sha256": S0_HEAD_SHA256,
        },
        "arms": {
            "H0": {"expected_trainable_parameters": EXPECTED_PARAMS["H0"], "head_lr": 2e-5},
            "H1": {"expected_trainable_parameters": EXPECTED_PARAMS["H1"], "head_lr": 2e-5, "new_branch_lr": 1e-4, "arch": H1_ARCH_CONFIG},
            "U1": {"expected_trainable_parameters": EXPECTED_PARAMS["U1"], "head_lr": 2e-5, "base_layer_lr": 2e-6, "unfrozen_layers": [23], "train_lora": False},
        },
        "minimum_scale_ladder": [4000, 8000, 20000],
        "conditional_next_scale": 50000,
        "training_seeds": SEEDS,
        "seed_namespaces": SEED_RANGES,
        "final_test_seed_identity": FINAL_TEST_IDENTITY,
        "final_test_seeds_used": 0,
    }


def _ensure_caches_and_s0(run_root: Path, run_id: str, manifest: dict[str, Any], watch: HeadCapacityWatch | None = None):
    """Build or load full-sequence FP32 caches for train-20000, dev-full-512, dev-historical-256 and evaluate S0."""
    data_dir = run_root / "data"
    train_20k = read(data_dir / "train-20000.jsonl")
    dev_full = read(data_dir / "dev-full-512.jsonl")
    dev_fast = read(data_dir / "dev-fast-128.jsonl")
    dev_hist = read(data_dir / "dev-historical-256.jsonl")
    probe_128 = read(data_dir / "train-probe-128.jsonl")
    dev_fast_indices = manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"]
    probe_orig_indices = [int(r["orig_train_index"]) for r in probe_128]

    def _prog(split, done, total, sec):
        print(f"[cache] {split}: {done}/{total} ({sec:.1f}s, {done/max(sec,1e-6):.1f} boards/s)", flush=True)
        if watch is not None:
            watch.emit_cache(split=split, done=done, total=total)

    # Load frozen S0 backbone once to build any missing caches, then unload!
    tok, model, meta = load_unmerged_s0(BASE_DIR, S0_DIR, "cuda")
    try:
        cache_summary = {}
        dev_full_cache, info_df = build_or_load_cache(
            CACHE_ROOT, "dev-full-512", dev_full, manifest["files_sha256"]["dev-full-512.jsonl"],
            base_dir=BASE_DIR, adapter_dir=S0_DIR, tok=tok, model=model, meta=meta, encode_batch=8, progress_cb=_prog,
        )
        cache_summary["dev-full-512"] = info_df

        dev_hist_cache, info_dh = build_or_load_cache(
            CACHE_ROOT, "dev-historical-256", dev_hist, manifest["files_sha256"]["dev-historical-256.jsonl"],
            base_dir=BASE_DIR, adapter_dir=S0_DIR, tok=tok, model=model, meta=meta, encode_batch=8, progress_cb=_prog,
        )
        cache_summary["dev-historical-256"] = info_dh

        train_20k_cache, info_tr = build_or_load_cache(
            CACHE_ROOT, "train-20000", train_20k, manifest["files_sha256"]["train-20000.jsonl"],
            base_dir=BASE_DIR, adapter_dir=S0_DIR, tok=tok, model=model, meta=meta, encode_batch=8, progress_cb=_prog,
        )
        cache_summary["train-20000"] = info_tr
        write(run_root / "cache-build-summary.json", cache_summary)
    finally:
        del model, tok
        improve_lora._free_cuda()

    # Evaluate S0 baseline once across all eval splits for canonical paired reference
    s0_eval_path = run_root / "s0-baseline-eval.json"
    if not s0_eval_path.is_file():
        h0_runner = ArmRunner("H0", SEEDS[0], BASE_DIR, S0_DIR, "cuda")
        s0_full_preds = h0_runner.predict_cached(
            dev_full_cache, dev_full, None, batch_size=16,
            run_id=run_id, dataset_id="S0", checkpoint_id="S0", split_name="dev-full-512",
        )
        s0_fast_preds = [s0_full_preds[i] for i in dev_fast_indices]
        s0_hist_preds = h0_runner.predict_cached(
            dev_hist_cache, dev_hist, None, batch_size=16,
            run_id=run_id, dataset_id="S0", checkpoint_id="S0", split_name="dev-historical-256",
        )
        s0_probe_preds = h0_runner.predict_cached(
            train_20k_cache, probe_128, probe_orig_indices, batch_size=16,
            run_id=run_id, dataset_id="S0", checkpoint_id="S0", split_name="train-probe-128",
        )
        del h0_runner
        improve_lora._free_cuda()

        def _write_jl(p, items):
            with p.open("w", encoding="utf-8", newline="\n") as f:
                for it in items:
                    f.write(json.dumps(it, allow_nan=False, separators=(",", ":")) + "\n")

        _write_jl(run_root / "s0-dev-full-512-preds.jsonl", s0_full_preds)
        _write_jl(run_root / "s0-dev-fast-128-preds.jsonl", s0_fast_preds)
        _write_jl(run_root / "s0-dev-historical-256-preds.jsonl", s0_hist_preds)
        _write_jl(run_root / "s0-train-probe-128-preds.jsonl", s0_probe_preds)

        s0_eval = {
            "schema_version": 1,
            "run_id": run_id,
            "checkpoint_id": "S0",
            "s0_head_sha256": S0_HEAD_SHA256,
            "dev_full_512": evaluate_predictions(dev_full, s0_full_preds, checkpoint_id="S0"),
            "dev_fast_128": evaluate_predictions(dev_fast, s0_fast_preds, checkpoint_id="S0"),
            "dev_historical_256": evaluate_predictions(dev_hist, s0_hist_preds, checkpoint_id="S0"),
            "train_probe_128": evaluate_predictions(probe_128, s0_probe_preds, checkpoint_id="S0"),
        }
        write(s0_eval_path, s0_eval)
    else:
        s0_full_preds = read(run_root / "s0-dev-full-512-preds.jsonl")
        s0_fast_preds = read(run_root / "s0-dev-fast-128-preds.jsonl")
        s0_hist_preds = read(run_root / "s0-dev-historical-256-preds.jsonl")
        s0_probe_preds = read(run_root / "s0-train-probe-128-preds.jsonl")

    s0_refs = {
        "dev_full": s0_full_preds,
        "dev_fast": s0_fast_preds,
        "dev_hist": s0_hist_preds,
        "train_probe": s0_probe_preds,
    }
    return (
        train_20k, dev_full, dev_fast, dev_fast_indices, dev_hist, probe_128, probe_orig_indices,
        train_20k_cache, dev_full_cache, dev_hist_cache, s0_refs,
    )


def _run_scale(
    *,
    scale_n: int,
    train_seed: int,
    run_root: Path,
    run_id: str,
    protocol_info: dict[str, Any],
    env_info: dict[str, Any],
    code_hashes: dict[str, str],
    train_20k: list[dict],
    dev_full: list[dict],
    dev_fast: list[dict],
    dev_fast_indices: list[int],
    dev_hist: list[dict],
    probe_128: list[dict],
    probe_orig_indices: list[int],
    train_20k_cache,
    dev_full_cache,
    dev_hist_cache,
    s0_refs: dict[str, list[dict]],
    arms_to_run: tuple[str, ...] = ("H1", "U1", "H0"),
    run_pilot_for_scale: bool = True,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, dict[str, Any]]:
    train_slice = train_20k[:scale_n]
    results: dict[str, dict[str, Any]] = {}

    # Run candidate arms first (H1, U1) so H0 paired control can match max optimizer updates!
    non_h0 = [a for a in arms_to_run if a != "H0"]
    for arm in non_h0:
        results[arm] = run_arm_experiment(
            arm=arm,
            scale_n=scale_n,
            train_seed=train_seed,
            run_root=run_root,
            run_id=run_id,
            base_dir=BASE_DIR,
            s0_dir=S0_DIR,
            train_rows=train_slice,
            train_cache=train_20k_cache,
            dev_full_rows=dev_full,
            dev_fast_rows=dev_fast,
            dev_fast_indices=dev_fast_indices,
            dev_full_cache=dev_full_cache,
            dev_hist_rows=dev_hist,
            dev_hist_cache=dev_hist_cache,
            probe_rows=probe_128,
            probe_orig_indices=probe_orig_indices,
            protocol_info=protocol_info,
            environment_info=env_info,
            code_hashes=code_hashes,
            forced_min_updates=None,
            reference_s0_preds=s0_refs,
            run_pilot=run_pilot_for_scale,
            watch=watch,
        )

    if "H0" in arms_to_run:
        max_updates = max((r["total_optimizer_updates"] for r in results.values()), default=None)
        results["H0"] = run_arm_experiment(
            arm="H0",
            scale_n=scale_n,
            train_seed=train_seed,
            run_root=run_root,
            run_id=run_id,
            base_dir=BASE_DIR,
            s0_dir=S0_DIR,
            train_rows=train_slice,
            train_cache=train_20k_cache,
            dev_full_rows=dev_full,
            dev_fast_rows=dev_fast,
            dev_fast_indices=dev_fast_indices,
            dev_full_cache=dev_full_cache,
            dev_hist_rows=dev_hist,
            dev_hist_cache=dev_hist_cache,
            probe_rows=probe_128,
            probe_orig_indices=probe_orig_indices,
            protocol_info=protocol_info,
            environment_info=env_info,
            code_hashes=code_hashes,
            forced_min_updates=max_updates,
            reference_s0_preds=s0_refs,
            run_pilot=run_pilot_for_scale,
            watch=watch,
        )

    # Independent reload verification on full-512 for the best candidate at this scale (and each non-H0 arm's best at 4k)
    best_arm = min(
        results.keys(),
        key=lambda a: results[a]["endpoint_evaluations"][results[a]["best_full_dev_tag"]]["dev_full_512"]["all"]["mean_cost"],
    )
    reload_arms = sorted({best_arm, *non_h0}) if scale_n == 4000 else [best_arm]
    for arm in reload_arms:
        s = results[arm]
        cid = s["best_full_dev_checkpoint"]
        arm_dir = run_root / arm / f"n-{scale_n}" / f"seed-{train_seed}"
        ck_dir = arm_dir / "checkpoints" / cid
        preds_p = arm_dir / "predictions" / f"dev-full-512-{cid}.jsonl"
        val_p = arm_dir / "validation.json"
        cm_p = arm_dir / "checkpoints" / "manifest.json"
        already_verified = False
        if cm_p.is_file():
            cm_obj = json.loads(cm_p.read_text(encoding="utf-8"))
            already_verified = any(
                it.get("checkpoint_id") == cid and it.get("independent_reload_verified")
                for it in cm_obj.get("checkpoints", [])
            )
        if already_verified:
            print(f"[reload] {arm}/n-{scale_n}/{cid} already verified; skipping redundant reload.", flush=True)
            continue
        rel_res = verify_independent_reload_full512(
            base_dir=BASE_DIR,
            ckpt_dir=ck_dir,
            dev_full_rows=dev_full,
            cached_preds_path=preds_p,
            validation_json_path=val_p,
            ckpt_manifest_path=cm_p,
            checkpoint_id=cid,
        )
        print(
            f"[reload] {arm}/n-{scale_n}/{cid} independent full-512 reload PASSED: "
            f"max_prob_diff={rel_res['max_abs_prob_diff_vs_cached_training_path']:.2e}, flips={rel_res['argmax_flips']}",
            flush=True,
        )

    # After each scale, regenerate REPORT.md, run strict JSON audit, and update SHA-256 manifest
    generate_report(run_root)
    audit = audit_run(run_root)
    write_artifacts_sha256(run_root)
    print(f"[scale n-{scale_n}] Report & strict audit PASSED ({audit['independent_metric_recomputations']} checks).", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("data", "cache", "scale-4k", "scale-8k", "scale-20k", "post-20k", "report", "all"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    with HeadCapacityWatch(run_root) as watch:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        if digest(S0_DIR / "head.pt") != S0_HEAD_SHA256:
            raise ValueError("S0 head.pt SHA-256 mismatch!")

        protocol_info = _protocol(run_id)
        if not (run_root / "protocol.json").is_file():
            write(run_root / "protocol.json", protocol_info)
        env_info = _collect_environment()
        if not (run_root / "environment.json").is_file():
            write(run_root / "environment.json", env_info)

        hc_dir = Path(__file__).parent
        code_files = [*sorted(hc_dir.glob("*.py")), hc_dir.parent / "training_progress.py"]
        code_hashes = snapshot_code(run_root, code_files, " ".join(sys.argv))

        # Stage: data
        manifest = build_all_datasets(
            run_root, run_id, base_dir=BASE_DIR, s0_dir=S0_DIR, teacher_dir=TEACHER_DIR, workers=args.workers, watch=watch
        )
        if args.stage == "data":
            write_artifacts_sha256(run_root)
            return

        # Stage: cache + S0 baseline
        (
            train_20k, dev_full, dev_fast, dev_fast_indices, dev_hist, probe_128, probe_orig_indices,
            train_20k_cache, dev_full_cache, dev_hist_cache, s0_refs,
        ) = _ensure_caches_and_s0(run_root, run_id, manifest, watch=watch)
        if args.stage == "cache":
            write_artifacts_sha256(run_root)
            return

        try:
            if args.stage in ("scale-4k", "all"):
                _run_scale(
                    scale_n=4000, train_seed=SEEDS[0], run_root=run_root, run_id=run_id,
                    protocol_info=protocol_info, env_info=env_info, code_hashes=code_hashes,
                    train_20k=train_20k, dev_full=dev_full, dev_fast=dev_fast, dev_fast_indices=dev_fast_indices,
                    dev_hist=dev_hist, probe_128=probe_128, probe_orig_indices=probe_orig_indices,
                    train_20k_cache=train_20k_cache, dev_full_cache=dev_full_cache, dev_hist_cache=dev_hist_cache,
                    s0_refs=s0_refs, run_pilot_for_scale=True, watch=watch,
                )

            if args.stage in ("scale-8k", "all"):
                _run_scale(
                    scale_n=8000, train_seed=SEEDS[0], run_root=run_root, run_id=run_id,
                    protocol_info=protocol_info, env_info=env_info, code_hashes=code_hashes,
                    train_20k=train_20k, dev_full=dev_full, dev_fast=dev_fast, dev_fast_indices=dev_fast_indices,
                    dev_hist=dev_hist, probe_128=probe_128, probe_orig_indices=probe_orig_indices,
                    train_20k_cache=train_20k_cache, dev_full_cache=dev_full_cache, dev_hist_cache=dev_hist_cache,
                    s0_refs=s0_refs, run_pilot_for_scale=False, watch=watch,
                )

            if args.stage in ("scale-20k", "all"):
                _run_scale(
                    scale_n=20000, train_seed=SEEDS[0], run_root=run_root, run_id=run_id,
                    protocol_info=protocol_info, env_info=env_info, code_hashes=code_hashes,
                    train_20k=train_20k, dev_full=dev_full, dev_fast=dev_fast, dev_fast_indices=dev_fast_indices,
                    dev_hist=dev_hist, probe_128=probe_128, probe_orig_indices=probe_orig_indices,
                    train_20k_cache=train_20k_cache, dev_full_cache=dev_full_cache, dev_hist_cache=dev_hist_cache,
                    s0_refs=s0_refs, run_pilot_for_scale=False, watch=watch,
                )

            if args.stage in ("post-20k", "all"):
                # Evaluate scale transitions (4k->8k, 8k->20k), full-512 gameplay gate, second-seed confirmation, and gameplay
                s0_eval = json.loads((run_root / "s0-baseline-eval.json").read_text(encoding="utf-8"))
                post_decisions: dict[str, Any] = {"scale_transitions": {}, "gameplay_gates": {}}

                def _load_best_512(arm: str, n: int, seed: int):
                    sp = run_root / arm / f"n-{n}" / f"seed-{seed}" / "summary.json"
                    if not sp.is_file():
                        return None, None, None
                    s = json.loads(sp.read_text(encoding="utf-8"))
                    ev = s["endpoint_evaluations"][s["best_full_dev_tag"]]
                    return s, ev["dev_full_512"], f"{arm}/n-{n}/s{seed}/{ev['checkpoint_id']}"

                # Scale growth check per arm
                for arm in ("H0", "H1", "U1"):
                    _, m4, id4 = _load_best_512(arm, 4000, SEEDS[0])
                    _, m8, id8 = _load_best_512(arm, 8000, SEEDS[0])
                    _, m20, id20 = _load_best_512(arm, 20000, SEEDS[0])
                    if m4 and m8 and m20:
                        g_4_8 = check_scale_growth(m8, m4, id8, id4)
                        g_8_20 = check_scale_growth(m20, m8, id20, id8)
                        post_decisions["scale_transitions"][arm] = {
                            "4k_to_8k": g_4_8,
                            "8k_to_20k": g_8_20,
                            "any_scale_growth": bool(g_4_8["checks"]["scale_growth"] or g_8_20["checks"]["scale_growth"]),
                        }

                # Full-512 gameplay gate at 20k vs best H0 (including S0) at 20k
                s_h0, m_h0, id_h0 = _load_best_512("H0", 20000, SEEDS[0])
                best_h0_512 = m_h0
                best_h0_id = id_h0
                best_h0_ckpt = (
                    run_root / "H0" / "n-20000" / f"seed-{SEEDS[0]}" / "checkpoints" / s_h0["best_full_dev_checkpoint"]
                    if s_h0 else S0_DIR
                )
                if best_h0_512 is None or s0_eval["dev_full_512"]["all"]["mean_cost"] < best_h0_512["all"]["mean_cost"]:
                    best_h0_512 = s0_eval["dev_full_512"]
                    best_h0_id = "S0"
                    best_h0_ckpt = S0_DIR

                qualifying = []
                for arm in ("H1", "U1"):
                    s_c, m_c, id_c = _load_best_512(arm, 20000, SEEDS[0])
                    if m_c:
                        gate = decide_full_dev_game_screen(m_c, best_h0_512, id_c, best_h0_id)
                        post_decisions["gameplay_gates"][arm] = gate
                        if gate["checks"]["qualifies_for_gameplay_screen"]:
                            qualifying.append((m_c["all"]["mean_cost"], arm, s_c, id_c))

                # Pick top candidate at 20k for second-seed confirmation (SEEDS[1]) + paired H0
                cand_20k = []
                for arm in ("H1", "U1"):
                    s_c, m_c, id_c = _load_best_512(arm, 20000, SEEDS[0])
                    if m_c:
                        cand_20k.append((m_c["all"]["mean_cost"], arm, s_c, id_c))
                cand_20k.sort(key=lambda x: x[0])

                if cand_20k:
                    top_cost, top_arm, top_s, top_id = cand_20k[0]
                    top_grew = post_decisions["scale_transitions"].get(top_arm, {}).get("any_scale_growth", False)
                    if top_grew or qualifying or top_cost < best_h0_512["all"]["mean_cost"] - 0.005:
                        print(f"[post-20k] Running second-seed ({SEEDS[1]}) confirmation for {top_arm} + paired H0 at 20k...", flush=True)
                        _run_scale(
                            scale_n=20000, train_seed=SEEDS[1], run_root=run_root, run_id=run_id,
                            protocol_info=protocol_info, env_info=env_info, code_hashes=code_hashes,
                            train_20k=train_20k, dev_full=dev_full, dev_fast=dev_fast, dev_fast_indices=dev_fast_indices,
                            dev_hist=dev_hist, probe_128=probe_128, probe_orig_indices=probe_orig_indices,
                            train_20k_cache=train_20k_cache, dev_full_cache=dev_full_cache, dev_hist_cache=dev_hist_cache,
                            s0_refs=s0_refs, arms_to_run=(top_arm, "H0"), run_pilot_for_scale=False, watch=watch,
                        )
                        post_decisions["second_seed_confirmation"] = {"arm": top_arm, "seed": SEEDS[1], "executed": True}
                    else:
                        post_decisions["second_seed_confirmation"] = {
                            "arm": top_arm, "seed": SEEDS[1], "executed": False,
                            "reason": "no_scale_growth_and_no_meaningful_gain_over_H0",
                        }

                # If any candidate qualified for gameplay screening, run 10-seed screen -> conditional 30-seed fresh confirm!
                if qualifying:
                    qualifying.sort(key=lambda x: x[0])
                    _, q_arm, q_s, q_id = qualifying[0]
                    q_ckpt = run_root / q_arm / "n-20000" / f"seed-{SEEDS[0]}" / "checkpoints" / q_s["best_full_dev_checkpoint"]
                    screen_seeds = list(range(SEED_RANGES["gameplay_screen_10"][0], SEED_RANGES["gameplay_screen_10"][1] + 1))
                    confirm_seeds = list(range(SEED_RANGES["gameplay_confirm_30"][0], SEED_RANGES["gameplay_confirm_30"][1] + 1))
                    watch.emit("gameplay_start", "running", stage=f"{q_arm}_n20000")
                    game_comp = run_paired_gameplay(
                        run_root=run_root,
                        run_id=run_id,
                        base_dir=BASE_DIR,
                        cand_label=f"{q_arm}_n20000_{q_s['best_full_dev_checkpoint']}",
                        cand_ckpt=q_ckpt,
                        h0_label=f"H0_ref_{best_h0_id.replace('/', '_')}",
                        h0_ckpt=best_h0_ckpt,
                        screen_seeds=screen_seeds,
                        confirm_seeds=confirm_seeds,
                    )
                    post_decisions["gameplay_comparison"] = {
                        "executed": True,
                        "candidate": q_id,
                        "reference": best_h0_id,
                        "screen_passed": game_comp["screen_10_decision"]["checks"]["positive_screen_signal"],
                    }
                else:
                    post_decisions["gameplay_comparison"] = {
                        "executed": False,
                        "reason": "no_candidate_passed_full_512_dev_gate_vs_best_H0",
                    }

                write(run_root / "post-20k-decisions.json", post_decisions)
                generate_report(run_root)
                audit_run(run_root)
                write_artifacts_sha256(run_root)

            if args.stage == "report":
                generate_report(run_root)
                audit_run(run_root)
                write_artifacts_sha256(run_root)
        finally:
            train_20k_cache.close()
            dev_full_cache.close()
            dev_hist_cache.close()


if __name__ == "__main__":
    main()
