"""Fixed-endpoint continuation (global epochs 16-30) and 4-arm diagnostic gameplay for U1 & H0 at 20k."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import device as device_mod, improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from .cache import FullSequenceCache
from .decisions import lr_multiplier, select_best_candidate
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _paired_bootstrap_ci, _summarize_cohort
from .metrics import evaluate_predictions, extract_error_cases
from .models import EXPECTED_PARAMS, LOADER_VERSION, load_arm_checkpoint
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
    _rss_bytes,
    _write_jsonl_atomic,
    now_iso,
    run_step,
    verify_independent_reload_full512,
)
from .watch import HeadCapacityWatch, make_trial_label


BASE_DIR = Path("assets/qwen-base")
OFFICIAL_ADAPTER_DIR = Path("assets/official-kev")
S0_DIR = Path("runs/round21-lora-fp32-4k-20261124/initial")
S0_HEAD_SHA256 = "5bbd7adb62d7e31a74234a4da3ec108ada0e536e96dbfebd83aff72bdb34c3e4"
DEFAULT_PARENT_ROOT = Path("runs/head-capacity-20261124-1812")
DEFAULT_TEMPLATE = Path("experiments/plans/u1-20k-continue30-config.template.json")
FINAL_TEST_PLAN = Path("runs/preparation-20261123/plan.json")

PROTOCOL_ID = "u1-20k-continue30-v1"
START_GLOBAL_EPOCH = 16
TARGET_GLOBAL_EPOCH = 30
PARENT_COMPLETED_EPOCHS = 15
PARENT_GLOBAL_STEP = 18750
PARENT_EXPOSURES = 300000
TARGET_GLOBAL_STEP = 37500
TARGET_EXPOSURES = 600000
NEW_UPDATES_PER_ARM = 18750
NEW_EXPOSURES_PER_ARM = 300000
MILESTONE_EPOCHS = (20, 25, 30)
PRIMARY_CHECKPOINT = "epoch-030"
SCALE_N = 20000
DATASET_ID = "train-20000"
TRAIN_SEED = 96730100


def _collect_environment(device: str = "cuda") -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    device = device_mod.normalize_device(device)
    pkgs = {}
    for name in ("torch", "transformers", "peft", "kev", "safetensors", "numpy", "pydantic"):
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None
    try:
        git_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        git_head = None

    runtime = device_mod.runtime_identity(device)
    numeric = {
        "weights_dtype": "float32",
        "forward_dtype": "float32",
        "grad_dtype": "float32",
        "optimizer_dtype": "float32",
        "cache_dtype": "float32",
        "autocast": False,
        "dropout": 0.0,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": bool(runtime.get("deterministic_warn_only", False)),
    }
    base = {
        "schema_version": 1,
        "captured_at": now_iso(),
        "device": device,
        "os": platform.platform(),
        "python": sys.version,
        "packages": pkgs,
        "git_head": git_head,
        "git_dirty_workspace": True,
        "cpu_count": os.cpu_count(),
    }

    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        try:
            driver = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3,
            ).stdout.strip()
        except Exception:
            driver = None
        numeric["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
        numeric["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
        base.update(
            {
                "gpu_name": props.name,
                "gpu_total_vram_bytes": int(props.total_memory),
                "gpu_compute_capability": [props.major, props.minor],
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "nvidia_driver": driver,
                "numeric_settings": numeric,
            }
        )
        return base

    numeric["tf32_matmul"] = False
    numeric["tf32_cudnn"] = False
    base.update(
        {
            "gpu_name": runtime.get("chip") if device == "mps" else platform.processor() or "cpu",
            "gpu_total_vram_bytes": runtime.get("mps_recommended_max_bytes") if device == "mps" else None,
            "gpu_compute_capability": None,
            "cuda_version": None,
            "cudnn_version": None,
            "nvidia_driver": None,
            "runtime": runtime,
            "numeric_settings": numeric,
        }
    )
    return base


def _rng_state_summary(
    py_rng: Any,
    np_rng: Any,
    cpu_rng: torch.Tensor,
    cuda_rng: list[torch.Tensor] | None,
) -> dict[str, Any]:
    """Compute stable SHA-256 fingerprints of all four RNG states without dumping huge blobs."""
    py_sha = hashlib.sha256(repr(py_rng).encode("utf-8")).hexdigest()
    np_sha = hashlib.sha256(
        (str(np_rng[0]) + "|" + str(np_rng[2:])).encode("utf-8") + np.asarray(np_rng[1]).tobytes()
    ).hexdigest()
    cpu_sha = hashlib.sha256(cpu_rng.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    cuda_shas = (
        [hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in cuda_rng]
        if cuda_rng is not None
        else None
    )
    return {
        "python_rng_sha256": py_sha,
        "numpy_rng_sha256": np_sha,
        "torch_cpu_rng_sha256": cpu_sha,
        "torch_cuda_rng_sha256": cuda_shas,
    }


def _current_rng_summary() -> dict[str, Any]:
    return _rng_state_summary(
        random.getstate(),
        np.random.get_state(),
        torch.random.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def _restore_rngs(payload: dict[str, Any]) -> None:
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.random.set_rng_state(payload["torch_cpu_rng"])
    if payload.get("torch_cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng"])


def _verify_seed_isolation(
    parent_root: Path,
    gameplay_seeds: list[int],
    expected_final_test_id: str,
) -> dict[str, Any]:
    plan_prep = json.loads(FINAL_TEST_PLAN.read_text(encoding="utf-8"))
    final_test_list = [int(s) for s in plan_prep["seeds"]["final_test"]]
    actual_final_id = identity(final_test_list)
    if actual_final_id != expected_final_test_id:
        raise ValueError(f"Final test seed identity mismatch: {actual_final_id} != {expected_final_test_id}")
    final_set = set(final_test_list)
    gp_set = {int(s) for s in gameplay_seeds}

    train_rows = read(parent_root / "data" / "train-20000.jsonl")
    dev_full_rows = read(parent_root / "data" / "dev-full-512.jsonl")
    dev_hist_rows = read(parent_root / "data" / "dev-historical-256.jsonl")

    train_seeds = {int(r["episode_seed"]) for r in train_rows if r.get("episode_seed") is not None}
    dev_seeds = {int(r["episode_seed"]) for r in dev_full_rows if r.get("episode_seed") is not None}
    hist_seeds = {int(r["episode_seed"]) for r in dev_hist_rows if r.get("episode_seed") is not None}

    overlaps = {
        "gameplay_vs_final_test": len(gp_set & final_set),
        "gameplay_vs_train_20k": len(gp_set & train_seeds),
        "gameplay_vs_dev_full_512": len(gp_set & dev_seeds),
        "gameplay_vs_dev_historical_256": len(gp_set & hist_seeds),
        "train_20k_vs_final_test": len(train_seeds & final_set),
        "dev_full_512_vs_final_test": len(dev_seeds & final_set),
        "dev_historical_256_vs_final_test": len(hist_seeds & final_set),
    }
    if any(v != 0 for v in overlaps.values()):
        raise RuntimeError(f"Seed isolation violated: {overlaps}")

    return {
        "verified_at": now_iso(),
        "final_test_reserved_count": len(final_set),
        "final_test_identity": actual_final_id,
        "final_test_seeds_used": 0,
        "gameplay_seeds": sorted(gp_set),
        "overlaps": overlaps,
        "passed": True,
    }


def _open_verified_caches(
    tpl: dict[str, Any],
    parent_root: Path,
    watch: HeadCapacityWatch | None = None,
) -> tuple[dict[str, FullSequenceCache], dict[str, Any]]:
    cache_root = Path(tpl["data"]["cache_root"]).resolve()
    specs = [
        ("train", "train-20000", tpl["data"]["train_sha256"], 20000),
        ("dev_full", "dev-full-512", tpl["data"]["full_dev_sha256"], 512),
        ("dev_hist", "dev-historical-256", tpl["data"]["historical_dev_sha256"], 256),
    ]
    caches: dict[str, FullSequenceCache] = {}
    summary: dict[str, Any] = {}
    for key_name, split_name, rows_sha, expected_n in specs:
        ckey = tpl["data"]["cache_keys"][key_name]
        folder = cache_root / f"{split_name}-{ckey[:16]}"
        if not (folder / "meta.json").is_file():
            raise FileNotFoundError(f"Expected verified cache folder missing: {folder}")
        cache = FullSequenceCache(folder, expected_key=ckey)
        if cache.meta.get("rows_sha256") != rows_sha:
            raise ValueError(f"Cache {split_name} rows_sha256 mismatch")
        if cache.row_count != expected_n:
            raise ValueError(f"Cache {split_name} row_count {cache.row_count} != {expected_n}")
        if not cache.has_pre23 or cache.meta.get("dtype") != "float32":
            raise ValueError(f"Cache {split_name} missing FP32 pre23 features")
        caches[key_name] = cache
        summary[split_name] = {
            "status": "hit",
            "reused_from_parent_cache": True,
            "split": split_name,
            "cache_key": ckey,
            "folder": str(folder),
            "row_count": cache.row_count,
            "total_tokens": cache.total_tokens,
            "total_bytes": int(cache.meta["total_bytes"]),
            "bytes_h_final": int(cache.meta["bytes_h_final"]),
            "bytes_h_pre23": int(cache.meta["bytes_h_pre23"]),
            "encode_seconds_this_run": 0.0,
            "historical_cold_encode_seconds": float(cache.meta.get("encode_seconds", 0.0)),
        }
        if watch is not None:
            watch.emit_cache(split=split_name, done=expected_n, total=expected_n)
    return caches, summary


def _verify_parent_and_arm_resume(
    *,
    arm: str,
    tpl: dict[str, Any],
    parent_root: Path,
    run_root: Path,
    dev_full_rows: list[dict],
    dev_full_cache: FullSequenceCache,
    train_rows: list[dict],
    train_cache: FullSequenceCache,
    run_continuity_check: bool = True,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Verify parent payload SHA-256, epoch15 weight parity, optimizer/RNG state, 32-board start parity, and resume continuity."""
    if watch is not None:
        watch.emit("resume_verification", "running", stage=f"resume_verify_{arm}")

    arm_tpl = tpl["arms"][arm]
    payload_path = Path(arm_tpl["resume_payload"]).resolve()
    actual_sha = digest(payload_path)
    if actual_sha != arm_tpl["resume_payload_sha256"]:
        raise RuntimeError(f"{arm} recovery payload SHA-256 mismatch: {actual_sha}")

    parent_arm_dir = parent_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}"
    parent_cfg_path = parent_arm_dir / "resolved-config.json"
    parent_summary_path = parent_arm_dir / "summary.json"
    parent_cfg = json.loads(parent_cfg_path.read_text(encoding="utf-8"))
    parent_summary = json.loads(parent_summary_path.read_text(encoding="utf-8"))

    # Snapshot parent original metadata files read-only into run_root/parent-snapshots/
    snap_dir = run_root / "parent-snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parent_cfg_path, snap_dir / f"{arm}-parent-resolved-config.json")
    shutil.copyfile(parent_summary_path, snap_dir / f"{arm}-parent-summary.json")

    payload = torch.load(payload_path, map_location="cpu", weights_only=False)
    for k, exp in (
        ("run_id", tpl["parent_run_id"]),
        ("arm", arm),
        ("dataset_id", DATASET_ID),
        ("train_seed", TRAIN_SEED),
        ("epoch", START_GLOBAL_EPOCH),
        ("offset", 0),
        ("optimizer_step", PARENT_GLOBAL_STEP),
        ("examples_seen_total", PARENT_EXPOSURES),
    ):
        if payload.get(k) != exp:
            raise RuntimeError(f"{arm} recovery payload {k}={payload.get(k)} != expected {exp}")

    # Verify epoch-015 export matches recovery payload tensor-by-tensor
    from kev.checkpoint import read_meta
    from safetensors.torch import load_file

    e15_dir = Path(arm_tpl["epoch15_export"]).resolve()
    e15_head_sha = digest(e15_dir / "head.pt")
    if e15_head_sha != arm_tpl["epoch15_head_sha256"]:
        raise RuntimeError(f"{arm} epoch-015 head.pt SHA-256 mismatch")
    e15_meta = read_meta(str(e15_dir))
    max_head_export_diff = max(
        float((payload["trainable_state"]["head"][k].float() - e15_meta.head[k].float()).abs().max().item())
        for k in e15_meta.head
    )
    max_l23_export_diff = None
    e15_l23_sha = None
    if arm == "U1":
        e15_l23_sha = digest(e15_dir / "layer23_base.safetensors")
        if e15_l23_sha != arm_tpl["epoch15_layer23_sha256"]:
            raise RuntimeError("U1 epoch-015 layer23_base.safetensors SHA-256 mismatch")
        e15_l23 = load_file(str(e15_dir / "layer23_base.safetensors"))
        max_l23_export_diff = max(
            float((payload["trainable_state"]["layer23_base"][k].float() - e15_l23[k].float()).abs().max().item())
            for k in e15_l23
        )
    if max_head_export_diff != 0.0 or (max_l23_export_diff is not None and max_l23_export_diff != 0.0):
        raise RuntimeError(
            f"{arm} recovery payload weights differ from epoch-015 export: head={max_head_export_diff}, l23={max_l23_export_diff}"
        )

    # Verify AdamW optimizer state
    opt_state = payload["optimizer_state"]
    opt_steps = sorted(
        {int(v["step"].item()) if hasattr(v["step"], "item") else int(v["step"]) for v in opt_state["state"].values()}
    )
    opt_dtypes = sorted(
        {str(t.dtype) for v in opt_state["state"].values() for t in v.values() if torch.is_tensor(t)}
    )
    if opt_steps != [PARENT_GLOBAL_STEP]:
        raise RuntimeError(f"{arm} AdamW state steps {opt_steps} != [{PARENT_GLOBAL_STEP}]")
    if opt_dtypes != ["torch.float32"]:
        raise RuntimeError(f"{arm} AdamW state dtypes {opt_dtypes} != ['torch.float32']")
    for pg in opt_state["param_groups"]:
        if tuple(pg["betas"]) != BETAS or pg["eps"] != EPS or pg["weight_decay"] != WEIGHT_DECAY:
            raise RuntimeError(f"{arm} AdamW hyperparams mismatch: {pg}")
    expected_state_tensors = 15 if arm == "U1" else 4
    if len(opt_state["state"]) != expected_state_tensors:
        raise RuntimeError(f"{arm} AdamW state tensor count {len(opt_state['state'])} != {expected_state_tensors}")

    # Verify RNG states exist and capture fingerprints
    for rk in ("python_rng", "numpy_rng", "torch_cpu_rng", "torch_cuda_rng"):
        if payload.get(rk) is None:
            raise RuntimeError(f"{arm} recovery payload missing {rk}")
    payload_rng_fp = _rng_state_summary(
        payload["python_rng"], payload["numpy_rng"], payload["torch_cpu_rng"], payload["torch_cuda_rng"]
    )

    # Verify epoch 15 vs epoch 16 order identity
    seq15 = fit.order(SCALE_N, TRAIN_SEED, 15)
    seq16 = fit.order(SCALE_N, TRAIN_SEED, 16)
    seq15_id = identity(seq15)
    seq16_id = identity(seq16)
    if payload["order_sha256"] != seq15_id:
        raise RuntimeError(f"{arm} payload order_sha256 does not match completed epoch 15 order")
    if seq16_id != tpl["resume"]["epoch16_order_identity"]:
        raise RuntimeError(f"Epoch 16 order identity mismatch: {seq16_id}")
    if seq16[:16] != tpl["resume"]["epoch16_first_batch_zero_based_indices"]:
        raise RuntimeError("Epoch 16 first batch indices mismatch")

    # Verify known parent config_sha256 discrepancy (preserved, never rewritten!)
    parent_cfg_no_sha = {k: v for k, v in parent_cfg.items() if k != "config_sha256"}
    recomputed_parent_cfg_sha = identity(parent_cfg_no_sha)
    parent_discrepancy = {
        "historical_config_sha256_in_payload": payload["config_sha256"],
        "historical_config_sha256_in_parent_summary": parent_summary["config_sha256"],
        "payload_matches_parent_summary": payload["config_sha256"] == parent_summary["config_sha256"],
        "observed_parent_resolved_config_sha256": parent_cfg["config_sha256"],
        "recomputed_parent_resolved_config_sha256": recomputed_parent_cfg_sha,
        "matches_template_historical": payload["config_sha256"] == arm_tpl["historical_config_identity_in_payload_and_summary"],
        "matches_template_observed": parent_cfg["config_sha256"] == arm_tpl["observed_current_parent_config_identity"],
        "root_cause_verified": (
            "In parent runs/head-capacity-20261124-1812, both U1 and H0 resumed as attempt=2 mid-run "
            "(U1 at ep8 step 9300, H0 at ep8 step 8750). trainer.py recomputed in-memory resolved_cfg "
            "with a new created_at timestamp (and updated code_files_and_sha256), kept the original "
            "resolved-config.json on disk via `if not cfg_path.is_file()`, and wrote the new in-memory "
            "config_sha256 into subsequent recovery slots and summary.json. Actual optimizer hyperparams, "
            "trainable parameter scope, data SHA-256, cache keys, LR schedule, and FP32 numeric path "
            "were verified identical with zero numerical discrepancy."
        ),
        "parent_files_modified": False,
        "saved_parent_snapshots": [
            f"parent-snapshots/{arm}-parent-resolved-config.json",
            f"parent-snapshots/{arm}-parent-summary.json",
        ],
    }

    # Load into ArmRunner + AdamW and run 32-board start parity against parent epoch-015 dev-full-512 predictions
    runner = ArmRunner(arm, TRAIN_SEED, BASE_DIR, S0_DIR, "cuda")
    try:
        opt = runner.make_optimizer()
        runner.load_trainable_state_dict(payload["trainable_state"])
        opt.load_state_dict(payload["optimizer_state"])
        _restore_rngs(payload)
        restored_rng_fp = _current_rng_summary()
        runner.verify_frozen_unchanged()

        # 32-board start parity check vs parent epoch-015 dev-full-512 predictions
        parity_n = int(tpl["evaluation"]["start_parity_rows"])
        parent_e15_preds = read(parent_arm_dir / "predictions" / "dev-full-512-epoch-015.jsonl")[:parity_n]
        loaded_32_preds = runner.predict_cached(
            dev_full_cache,
            dev_full_rows[:parity_n],
            list(range(parity_n)),
            batch_size=16,
            run_id=run_root.name,
            dataset_id=DATASET_ID,
            checkpoint_id="epoch-015-resumed",
            split_name="dev-full-512-parity-32",
        )
        diffs = []
        flips = []
        for row, a, b in zip(dev_full_rows[:parity_n], loaded_32_preds, parent_e15_preds, strict=True):
            if a["row_id"] != b["row_id"]:
                raise RuntimeError(f"Parity row_id mismatch: {a['row_id']} vs {b['row_id']}")
            d = max(abs(x - y) for x, y in zip(a["probabilities"], b["probabilities"], strict=True))
            diffs.append(d)
            if a["predicted_action"] != b["predicted_action"]:
                flips.append(row["row_id"])
        max_prob_diff = max(diffs)
        mean_prob_diff = sum(diffs) / len(diffs)
        if max_prob_diff > float(tpl["evaluation"]["maximum_probability_error"]) or len(flips) > int(
            tpl["evaluation"]["allowed_start_action_flips"]
        ):
            raise RuntimeError(
                f"{arm} start parity failed on 32 boards: max_prob_diff={max_prob_diff}, flips={flips}"
            )
        start_parity = {
            "n_rows": parity_n,
            "reference_file": str(parent_arm_dir / "predictions" / "dev-full-512-epoch-015.jsonl"),
            "max_abs_prob_diff": max_prob_diff,
            "mean_abs_prob_diff": mean_prob_diff,
            "argmax_flips": len(flips),
            "flip_row_ids": flips,
            "passed": True,
        }

        # Verify first new global step 18751 LR formula (continuous, not restarted)
        mult_18751 = lr_multiplier(PARENT_GLOBAL_STEP + 1)
        mult_37500 = lr_multiplier(TARGET_GLOBAL_STEP)
        lr_check = {
            "parent_last_step": PARENT_GLOBAL_STEP,
            "parent_last_lrs": {pg["group_name"]: pg["lr"] for pg in opt_state["param_groups"]},
            "first_new_global_step": PARENT_GLOBAL_STEP + 1,
            "first_new_lr_multiplier": mult_18751,
            "first_new_lrs": {g: ARM_LRS[arm][g] * mult_18751 for g in runner.group_names},
            "final_step_37500_lr_multiplier": mult_37500,
            "final_step_37500_lrs": {g: ARM_LRS[arm][g] * mult_37500 for g in runner.group_names},
            "lr_restarted": False,
        }

        # Small interrupt-resume continuity check (disposable; weights discarded afterwards!)
        continuity_check = None
        if run_continuity_check:
            tmp_slot = run_root / f".tmp-continuity-{arm}.pt"
            try:
                # Branch A: continuous steps 18751 -> 18752 -> save -> 18753
                torch.manual_seed(TRAIN_SEED + START_GLOBAL_EPOCH)
                s1 = run_step(runner, opt, train_cache, train_rows, seq16[0:16], 16, 18751)
                s2 = run_step(runner, opt, train_cache, train_rows, seq16[16:32], 16, 18752)
                snap_payload = {
                    "epoch": START_GLOBAL_EPOCH,
                    "offset": 32,
                    "optimizer_step": 18752,
                    "examples_seen_total": PARENT_EXPOSURES + 32,
                    "trainable_state": runner.trainable_state_dict(),
                    "optimizer_state": deepcopy(opt.state_dict()),
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                    "torch_cpu_rng": torch.random.get_rng_state(),
                    "torch_cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                }
                _atomic_torch(tmp_slot, snap_payload)
                s3_cont = run_step(runner, opt, train_cache, train_rows, seq16[32:48], 16, 18753)
                cont_weights = runner.trainable_state_dict()
                cont_opt_state = deepcopy(opt.state_dict())
                cont_rng_fp = _current_rng_summary()
                runner.verify_frozen_unchanged()

                # Branch B: fresh reload from tmp_slot -> run step 18753 -> compare
                reloaded_snap = torch.load(tmp_slot, map_location="cpu", weights_only=False)
                runner.reset_to_init()
                runner.load_trainable_state_dict(reloaded_snap["trainable_state"])
                opt2 = runner.make_optimizer()
                opt2.load_state_dict(reloaded_snap["optimizer_state"])
                _restore_rngs(reloaded_snap)
                s3_resumed = run_step(runner, opt2, train_cache, train_rows, seq16[32:48], 16, 18753)
                res_weights = runner.trainable_state_dict()
                res_opt_state = deepcopy(opt2.state_dict())
                res_rng_fp = _current_rng_summary()
                runner.verify_frozen_unchanged()

                max_w_diff = 0.0
                for grp_k in cont_weights:
                    for tk in cont_weights[grp_k]:
                        max_w_diff = max(
                            max_w_diff,
                            float((cont_weights[grp_k][tk] - res_weights[grp_k][tk]).abs().max().item()),
                        )
                max_opt_diff = 0.0
                for pid in cont_opt_state["state"]:
                    for sk in ("exp_avg", "exp_avg_sq"):
                        max_opt_diff = max(
                            max_opt_diff,
                            float(
                                (cont_opt_state["state"][pid][sk].cpu() - res_opt_state["state"][pid][sk].cpu())
                                .abs()
                                .max()
                                .item()
                            ),
                        )
                loss_diff = abs(s3_cont["loss_sum"] - s3_resumed["loss_sum"])
                rng_match = cont_rng_fp == res_rng_fp
                passed_cont = max_w_diff <= 1e-6 and max_opt_diff <= 1e-6 and loss_diff <= 1e-6 and rng_match
                if not passed_cont:
                    raise RuntimeError(
                        f"{arm} interrupt-resume continuity check failed: w={max_w_diff}, opt={max_opt_diff}, loss={loss_diff}, rng={rng_match}"
                    )
                continuity_check = {
                    "steps_before_interrupt": [18751, 18752],
                    "saved_position": {"epoch": START_GLOBAL_EPOCH, "offset": 32, "global_optimizer_step": 18752},
                    "resumed_step": 18753,
                    "resumed_batch_indices": seq16[32:48],
                    "step_18751_lrs": s1["current_lrs"],
                    "step_18751_grad_norms": s1["grad_norms_by_group"],
                    "max_abs_weight_diff_after_step_18753": max_w_diff,
                    "max_abs_adam_moment_diff_after_step_18753": max_opt_diff,
                    "abs_loss_diff_step_18753": loss_diff,
                    "rng_fingerprints_identical": rng_match,
                    "frozen_scope_unchanged": True,
                    "validation_updates_discarded": True,
                    "passed": True,
                }
                del opt2
            finally:
                if tmp_slot.exists():
                    tmp_slot.unlink()
        del opt
    finally:
        del runner
        improve_lora._free_cuda()

    return {
        "arm": arm,
        "verified_at": now_iso(),
        "parent_run_id": tpl["parent_run_id"],
        "resume_payload_path": str(payload_path),
        "resume_payload_sha256": actual_sha,
        "epoch15_export_head_sha256": e15_head_sha,
        "epoch15_export_layer23_sha256": e15_l23_sha,
        "payload_vs_epoch15_export_max_head_diff": max_head_export_diff,
        "payload_vs_epoch15_export_max_layer23_diff": max_l23_export_diff,
        "payload_position": {
            "completed_parent_epochs": PARENT_COMPLETED_EPOCHS,
            "next_epoch": START_GLOBAL_EPOCH,
            "offset": 0,
            "global_optimizer_step": PARENT_GLOBAL_STEP,
            "examples_seen_total": PARENT_EXPOSURES,
            "order_sha256_completed_epoch15": payload["order_sha256"],
        },
        "epoch16_order": {
            "order_function": "round21_lora_fit.order(20000,96730100,16)",
            "order_identity": seq16_id,
            "first_batch_indices": seq16[:16],
        },
        "optimizer_verification": {
            "optimizer": "AdamW",
            "state_steps": opt_steps,
            "state_tensor_count": len(opt_state["state"]),
            "state_dtypes": opt_dtypes,
            "param_groups": [{k: v for k, v in pg.items() if k != "params"} for pg in opt_state["param_groups"]],
        },
        "rng_verification": {
            "payload_rng_fingerprints": payload_rng_fp,
            "restored_rng_fingerprints": restored_rng_fp,
            "restored_matches_payload": payload_rng_fp == restored_rng_fp,
        },
        "lr_continuity_check": lr_check,
        "parent_config_identity_discrepancy": parent_discrepancy,
        "start_parity_32": start_parity,
        "interrupt_resume_continuity_check": continuity_check,
        "passed": True,
    }


def _run_arm_continue30(
    *,
    arm: str,
    tpl: dict[str, Any],
    parent_root: Path,
    run_root: Path,
    run_id: str,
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
    resume_verif: dict[str, Any],
    short_trial_steps: int | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Continue training one arm (U1 or H0) from parent epoch-15 recovery payload to fixed global epoch 30."""
    arm_dir = run_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = arm_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    ckpt_dir = arm_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    summary_path = arm_dir / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "completed":
            print(f"[{arm}] Continue30 already completed in {arm_dir}; reusing summary.", flush=True)
            return saved

    train_log = arm_dir / "train.jsonl"
    epochs_log = arm_dir / "epochs.jsonl"
    decisions_log = arm_dir / "decisions.jsonl"
    stdout_log = arm_dir / "stdout.log"

    def _log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    parent_arm_dir = parent_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}"
    parent_summary = json.loads((parent_arm_dir / "summary.json").read_text(encoding="utf-8"))
    parent_e15_full_preds = read(parent_arm_dir / "predictions" / "dev-full-512-epoch-015.jsonl")
    parent_e15_fast_preds = read(parent_arm_dir / "predictions" / "dev-fast-128-epoch-015.jsonl")
    parent_e15_hist_preds = read(parent_arm_dir / "predictions" / "dev-historical-256-epoch-015.jsonl")
    parent_train_sec = float(parent_summary["timing"]["cumulative_train_seconds"])
    parent_eval_sec = float(parent_summary["timing"]["cumulative_eval_seconds"])

    # Fresh ArmRunner loaded strictly from parent recovery payload (or this run's own recovery slot if resuming mid-run)
    runner = ArmRunner(arm, TRAIN_SEED, BASE_DIR, S0_DIR, "cuda")
    opt = runner.make_optimizer()

    parent_payload_path = Path(tpl["arms"][arm]["resume_payload"]).resolve()
    parent_payload = torch.load(parent_payload_path, map_location="cpu", weights_only=False)
    runner.load_trainable_state_dict(parent_payload["trainable_state"])
    # Snapshot epoch-15 trainable weights so we can measure delta norms from BOTH S0 and epoch-15!
    epoch15_params_by_group = {
        g: [p.detach().cpu().clone() for _, p in items] for g, items in runner.groups.items()
    }

    is_short = short_trial_steps is not None
    target_epoch = START_GLOBAL_EPOCH if is_short else TARGET_GLOBAL_EPOCH
    milestone_epochs = (START_GLOBAL_EPOCH,) if is_short else MILESTONE_EPOCHS
    primary_ckpt_id = f"epoch-{target_epoch:03d}"
    micro = EFFECTIVE_BATCH
    updates_per_epoch = short_trial_steps if is_short else (SCALE_N // EFFECTIVE_BATCH)

    # Lock resolved-config.json BEFORE first official update and NEVER overwrite on resume!
    cfg_path = arm_dir / "resolved-config.json"
    if cfg_path.is_file():
        resolved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        resolved_cfg = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "is_short_trial": is_short,
            "short_trial_steps": short_trial_steps,
            "parent_run_id": tpl["parent_run_id"],
            "parent_run_root": str(parent_root),
            "parent_checkpoint_path": str(parent_payload_path),
            "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
            "parent_historical_config_sha256": tpl["arms"][arm]["historical_config_identity_in_payload_and_summary"],
            "parent_observed_resolved_config_sha256": tpl["arms"][arm]["observed_current_parent_config_identity"],
            "arm": arm,
            "dataset_id": DATASET_ID,
            "scale_n": SCALE_N,
            "train_seed": TRAIN_SEED,
            "created_at": now_iso(),
            "fixed_endpoint": True,
            "quality_early_stopping": False,
            "start_global_epoch": START_GLOBAL_EPOCH,
            "target_global_epoch": target_epoch,
            "resume_global_optimizer_step": PARENT_GLOBAL_STEP,
            "resume_examples_seen_total": PARENT_EXPOSURES,
            "target_global_step": PARENT_GLOBAL_STEP + (short_trial_steps if is_short else NEW_UPDATES_PER_ARM),
            "target_global_exposures": PARENT_EXPOSURES + (short_trial_steps * EFFECTIVE_BATCH if is_short else NEW_EXPOSURES_PER_ARM),
            "primary_checkpoint": primary_ckpt_id,
            "milestone_epochs": list(milestone_epochs),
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
            "parameter_manifest": runner.param_manifest,
            "u1_scope": {
                "unfrozen_base_layer_indices": [23],
                "train_lora": False,
                "outer_norm_frozen": True,
                "runtime_path": "prefix_layer23_fp32_mmap_cache",
                "export_format": "head.pt + layer23_base.safetensors + official adapter",
            }
            if arm == "U1"
            else None,
            "optimization": {
                "optimizer": "AdamW",
                "betas": list(BETAS),
                "eps": EPS,
                "weight_decay": WEIGHT_DECAY,
                "base_lrs": ARM_LRS[arm],
                "lr_multiplier_formula": "max(0.1, min(1.0, sqrt(1250/t))) with continuous global update t",
                "lr_schedule_restart": False,
                "effective_batch_size": EFFECTIVE_BATCH,
                "preferred_microbatch": EFFECTIVE_BATCH,
                "gradient_clip_norm": GRAD_CLIP,
                "loss": "negative_log_probability_mass_on_teacher_best_action_set",
                "kl_weight": 0,
                "action_cost_weight": 0,
                "stage_weighting": False,
                "hard_replay": False,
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
            "cache_keys": tpl["data"]["cache_keys"],
            "code_files_and_sha256": code_hashes,
            "final_test_seeds_used": 0,
        }
        resolved_cfg["config_sha256"] = identity(resolved_cfg)
        write(cfg_path, resolved_cfg)

    config_sha = resolved_cfg["config_sha256"]

    # Check if resuming within THIS continue30 run vs starting fresh from parent epoch-15 payload
    rec_ptr_path = ckpt_dir / "recovery-pointer.json"
    attempt_id = 1
    epoch = START_GLOBAL_EPOCH
    resume_offset = 0
    global_opt_step = PARENT_GLOBAL_STEP
    examples_seen_total = PARENT_EXPOSURES
    new_opt_steps = 0
    new_examples_seen = 0
    new_train_seconds = 0.0
    new_eval_seconds = 0.0
    recovery_gen = 0
    last_recovery_file: str | None = None
    event_id = 0
    epoch_records: list[dict[str, Any]] = []
    milestone_evals: dict[str, Any] = {}
    block_summaries: list[dict[str, Any]] = []
    ckpt_manifest: list[dict[str, Any]] = []
    prev_fast_preds: list[dict] = parent_e15_fast_preds
    resumed_epoch_loss_sum = 0.0
    resumed_epoch_samples_seen = 0
    oom_events: list[dict[str, Any]] = []

    if rec_ptr_path.is_file():
        ptr = json.loads(rec_ptr_path.read_text(encoding="utf-8"))
        slot_path = ckpt_dir / ptr["file"]
        if digest(slot_path) != ptr["sha256"]:
            raise RuntimeError(f"Local continue30 recovery SHA-256 mismatch: {slot_path}")
        payload = torch.load(slot_path, map_location="cpu", weights_only=False)
        if payload["config_sha256"] != config_sha or payload["arm"] != arm or payload["run_id"] != run_id:
            raise RuntimeError(f"Local continue30 recovery identity mismatch in {slot_path}")
        runner.load_trainable_state_dict(payload["trainable_state"])
        opt.load_state_dict(payload["optimizer_state"])
        _restore_rngs(payload)

        epoch = int(payload["epoch"])
        resume_offset = int(payload["offset"])
        global_opt_step = int(payload["global_optimizer_step"])
        examples_seen_total = int(payload["examples_seen_total"])
        new_opt_steps = int(payload["new_optimizer_steps"])
        new_examples_seen = int(payload["new_examples_seen"])
        new_train_seconds = float(payload.get("new_cumulative_train_seconds", 0.0))
        new_eval_seconds = float(payload.get("new_cumulative_eval_seconds", 0.0))
        resumed_epoch_loss_sum = float(payload.get("epoch_loss_sum", 0.0))
        resumed_epoch_samples_seen = int(payload.get("epoch_samples_seen", 0))
        recovery_gen = int(payload["generation"])
        last_recovery_file = slot_path.name

        if epochs_log.is_file():
            existing_eps = [r for r in read(epochs_log) if int(r["global_optimizer_step"]) <= global_opt_step]
            _write_jsonl_atomic(epochs_log, existing_eps)
            epoch_records.extend(existing_eps)
            if existing_eps:
                last_cid = existing_eps[-1]["checkpoint_id"]
                pf_path = pred_dir / f"dev-fast-128-{last_cid}.jsonl"
                if pf_path.is_file():
                    prev_fast_preds = read(pf_path)
        if train_log.is_file():
            existing_tr = [r for r in read(train_log) if int(r["global_optimizer_step"]) <= global_opt_step]
            _write_jsonl_atomic(train_log, existing_tr)
            attempt_id = max((int(r.get("attempt_id", 1)) for r in existing_tr), default=1) + 1
        existing_decs = read(decisions_log) if decisions_log.is_file() else []
        event_id = max(
            [0]
            + [int(r.get("event_id", 0)) for r in epoch_records]
            + [int(r.get("event_id", 0)) for r in existing_decs]
            + ([int(r.get("event_id", 0)) for r in read(train_log)] if train_log.is_file() else [0])
        )
        # Restore milestone_evals and block_summaries if already written on disk
        ms_path = arm_dir / "milestones.json"
        if ms_path.is_file():
            saved_ms = json.loads(ms_path.read_text(encoding="utf-8"))
            for mk, mv in saved_ms.items():
                if int(mv["global_optimizer_step"]) <= global_opt_step:
                    milestone_evals[mk] = mv
        bs_path = arm_dir / "block-summaries.json"
        if bs_path.is_file():
            block_summaries = [
                b for b in json.loads(bs_path.read_text(encoding="utf-8")) if int(b["end_epoch"]) < epoch
            ]
        # Rebuild ckpt_manifest for already-saved milestone checkpoints
        for ep_m in milestone_epochs:
            cid = f"epoch-{ep_m:03d}"
            cf = ckpt_dir / cid
            if cf.is_dir() and ep_m < epoch:
                fhashes = {p.name: digest(p) for p in sorted(cf.iterdir()) if p.is_file()}
                tbytes = sum(p.stat().st_size for p in cf.iterdir() if p.is_file())
                ep_match = next((r for r in epoch_records if r["checkpoint_id"] == cid), None)
                ckpt_manifest.append(
                    {
                        "checkpoint_id": cid,
                        "path": str(cf),
                        "arm": arm,
                        "loader_version": LOADER_VERSION,
                        "head_type": "pointer_head_v1",
                        "global_epoch": ep_m,
                        "global_optimizer_step": ep_match["global_optimizer_step"] if ep_match else ep_m * 1250,
                        "examples_seen_total": ep_match["examples_seen_total"] if ep_match else ep_m * 20000,
                        "is_milestone": True,
                        "is_primary_endpoint": (cid == primary_ckpt_id),
                        "total_bytes": tbytes,
                        "files_sha256": fhashes,
                        "independent_reload_verified": False,
                    }
                )
        _log(
            f"[{arm}] RESUMED within {run_id} attempt={attempt_id} from {slot_path.name}: "
            f"epoch={epoch}, offset={resume_offset}, global_step={global_opt_step}, new_steps={new_opt_steps}"
        )
    else:
        # Fresh initialization from verified parent recovery-slot-0.pt
        opt.load_state_dict(parent_payload["optimizer_state"])
        _restore_rngs(parent_payload)
        runner.verify_frozen_unchanged()
        _log(
            f"[{arm}] INITIALIZED from parent {tpl['parent_run_id']} recovery-slot-0.pt "
            f"(sha={tpl['arms'][arm]['resume_payload_sha256'][:12]}...): "
            f"next_epoch={epoch}, offset=0, global_step={global_opt_step}, exposures={examples_seen_total}, "
            f"target_epoch={target_epoch}, quality_early_stopping=False"
        )
        # Record pre-training start decision
        event_id += 1
        _append_jsonl(
            decisions_log,
            {
                "schema_version": 1,
                "event_id": event_id,
                "run_id": run_id,
                "arm": arm,
                "dataset_id": DATASET_ID,
                "train_seed": TRAIN_SEED,
                "timestamp": now_iso(),
                "decision_type": "fixed_endpoint_continuation_start",
                "protocol_id": PROTOCOL_ID,
                "parent_run_id": tpl["parent_run_id"],
                "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
                "action": f"train_fixed_epochs_{START_GLOBAL_EPOCH}_to_{target_epoch}",
                "quality_early_stopping": False,
                "primary_checkpoint": primary_ckpt_id,
                "reason": "preregistered_fixed_endpoint_continue30_protocol",
            },
        )

    def _save_recovery(
        cur_epoch: int,
        cur_offset: int,
        g_step: int,
        ex_total: int,
        n_steps: int,
        n_ex: int,
        order_sha: str,
        ep_loss_sum: float,
        ep_seen: int,
    ) -> str:
        nonlocal recovery_gen
        recovery_gen += 1
        slot = ckpt_dir / f"recovery-slot-{recovery_gen % 2}.pt"
        pl = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "parent_run_id": tpl["parent_run_id"],
            "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
            "config_sha256": config_sha,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": TRAIN_SEED,
            "epoch": cur_epoch,
            "offset": cur_offset,
            "optimizer_step": g_step,
            "global_optimizer_step": g_step,
            "examples_seen_total": ex_total,
            "new_optimizer_steps": n_steps,
            "new_examples_seen": n_ex,
            "order_sha256": order_sha,
            "epoch_loss_sum": ep_loss_sum,
            "epoch_samples_seen": ep_seen,
            "new_cumulative_train_seconds": new_train_seconds,
            "new_cumulative_eval_seconds": new_eval_seconds,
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
                "epoch": cur_epoch,
                "offset": cur_offset,
                "global_optimizer_step": g_step,
                "new_optimizer_steps": n_steps,
                "examples_seen_total": ex_total,
                "generation": recovery_gen,
            },
        )
        return slot.name

    def _predict_full_train_with_heartbeat(cid: str, ep_num: int) -> list[dict[str, Any]]:
        """Evaluate full train-20000 in chunks while emitting periodic console heartbeats."""
        runner.module.eval()
        all_preds: list[dict[str, Any]] = []
        chunk_rows_n = 2000
        trial_lbl = make_trial_label(arm, SCALE_N, TRAIN_SEED)
        for start in range(0, len(train_rows), chunk_rows_n):
            end = min(start + chunk_rows_n, len(train_rows))
            sub_preds = runner.predict_cached(
                train_cache,
                train_rows[start:end],
                list(range(start, end)),
                batch_size=16,
                run_id=run_id,
                dataset_id=DATASET_ID,
                checkpoint_id=cid,
                split_name=DATASET_ID,
            )
            all_preds.extend(sub_preds)
            if watch is not None:
                watch.emit(
                    "evaluate",
                    "running",
                    trial=trial_lbl,
                    epoch=ep_num,
                    step=end,
                    total=len(train_rows),
                    stage="full-train-20000",
                )
        return all_preds

    while epoch <= target_epoch:
        seq = fit.order(SCALE_N, TRAIN_SEED, epoch)
        order_sha = identity(seq)
        epoch_end_offset = min(SCALE_N, short_trial_steps * EFFECTIVE_BATCH) if is_short else SCALE_N

        if resume_offset == 0:
            torch.manual_seed(TRAIN_SEED + epoch)
            epoch_loss_sum = 0.0
            epoch_samples_seen = 0
        else:
            epoch_loss_sum = resumed_epoch_loss_sum
            epoch_samples_seen = resumed_epoch_samples_seen
            resumed_epoch_loss_sum = 0.0
            resumed_epoch_samples_seen = 0

        win_examples = 0
        win_loss_sum = 0.0
        win_microsteps = 0
        win_t0 = time.perf_counter()
        epoch_step = resume_offset // EFFECTIVE_BATCH
        torch.cuda.reset_peak_memory_stats()

        offset = resume_offset
        resume_offset = 0

        while offset < epoch_end_offset:
            grp = seq[offset : offset + EFFECTIVE_BATCH]
            global_opt_step += 1
            new_opt_steps += 1
            epoch_step += 1

            t_st0 = time.perf_counter()
            step_stats = None
            while True:
                try:
                    step_stats = run_step(runner, opt, train_cache, train_rows, grp, micro, global_opt_step)
                    break
                except torch.OutOfMemoryError:
                    idx_m = MICROBATCH_LADDER.index(micro)
                    if idx_m + 1 >= len(MICROBATCH_LADDER):
                        raise
                    old_m = micro
                    micro = MICROBATCH_LADDER[idx_m + 1]
                    oom_rec = {
                        "timestamp": now_iso(),
                        "epoch": epoch,
                        "global_optimizer_step": global_opt_step,
                        "old_microbatch": old_m,
                        "new_microbatch": micro,
                    }
                    oom_events.append(oom_rec)
                    _log(f"[{arm}] CUDA OOM at global step {global_opt_step}; reducing microbatch {old_m} -> {micro}")
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
            torch.cuda.synchronize()
            st_sec = time.perf_counter() - t_st0
            new_train_seconds += st_sec

            offset += len(grp)
            examples_seen_total += len(grp)
            new_examples_seen += len(grp)
            epoch_samples_seen += len(grp)
            epoch_loss_sum += step_stats["loss_sum"]
            win_examples += len(grp)
            win_loss_sum += step_stats["loss_sum"]
            win_microsteps += step_stats["microsteps"]

            if watch is not None:
                watch.emit_optimizer(
                    arm=arm,
                    scale_n=SCALE_N,
                    train_seed=TRAIN_SEED,
                    epoch=epoch,
                    epoch_step=epoch_step,
                    steps_in_epoch=updates_per_epoch,
                    epoch_mean_loss=epoch_loss_sum / epoch_samples_seen,
                    samples_seen_in_epoch=offset,
                    batch_rows=[train_rows[i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=step_stats["pre_update_logits"],
                )

            if global_opt_step % 100 == 0:
                last_recovery_file = _save_recovery(
                    epoch,
                    offset,
                    global_opt_step,
                    examples_seen_total,
                    new_opt_steps,
                    new_examples_seen,
                    order_sha,
                    epoch_loss_sum,
                    epoch_samples_seen,
                )

            is_epoch_end = offset >= epoch_end_offset
            should_log = (new_opt_steps in (1, 2, 3)) or (global_opt_step % 25 == 0) or is_epoch_end
            if should_log:
                win_sec = time.perf_counter() - win_t0
                deltas_s0 = None
                deltas_ep15 = None
                if new_opt_steps in (1, 2, 3) or is_epoch_end:
                    deltas_s0 = {
                        g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
                        for g in runner.group_names
                    }
                    deltas_ep15 = {
                        g: _group_delta_norm([p for _, p in runner.groups[g]], epoch15_params_by_group[g])
                        for g in runner.group_names
                    }
                event_id += 1
                tr_rec = {
                    "schema_version": 1,
                    "event_id": event_id,
                    "run_id": run_id,
                    "parent_run_id": tpl["parent_run_id"],
                    "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
                    "attempt_id": attempt_id,
                    "arm": arm,
                    "dataset_id": DATASET_ID,
                    "train_seed": TRAIN_SEED,
                    "timestamp": now_iso(),
                    "epoch": epoch,
                    "epoch_step": epoch_step,
                    "optimizer_step": global_opt_step,
                    "global_optimizer_step": global_opt_step,
                    "new_optimizer_steps": new_opt_steps,
                    "microsteps": win_microsteps,
                    "examples_seen_total": examples_seen_total,
                    "new_examples_seen": new_examples_seen,
                    "window_examples": win_examples,
                    "window_loss_sum": win_loss_sum,
                    "window_teacher_ce_mean": win_loss_sum / win_examples,
                    "current_lrs": step_stats["current_lrs"],
                    "lr_multiplier": step_stats["lr_multiplier"],
                    "grad_norm_total_before_clip": step_stats["grad_norm_total_before_clip"],
                    "grad_norms_by_group": step_stats["grad_norms_by_group"],
                    "clipped": step_stats["clipped"],
                    "nonfinite_count": step_stats["nonfinite_count"],
                    "zero_grad_notes": step_stats["zero_grad_notes"],
                    "param_delta_norms_from_s0": deltas_s0,
                    "param_delta_norms_from_epoch15": deltas_ep15,
                    "window_train_seconds": win_sec,
                    "new_cumulative_train_seconds": new_train_seconds,
                    "parent_cumulative_train_seconds": parent_train_sec,
                    "total_cumulative_train_seconds": parent_train_sec + new_train_seconds,
                    "new_cumulative_eval_seconds": new_eval_seconds,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                    "actual_microbatch": micro,
                    "latest_recovery_checkpoint": last_recovery_file,
                    "order_sha256": order_sha,
                }
                _append_jsonl(train_log, tr_rec)
                win_examples = 0
                win_loss_sum = 0.0
                win_microsteps = 0
                win_t0 = time.perf_counter()

        # End of epoch: verify frozen weights unchanged, save atomic recovery slot
        runner.verify_frozen_unchanged()
        last_recovery_file = _save_recovery(
            epoch + 1,
            0,
            global_opt_step,
            examples_seen_total,
            new_opt_steps,
            new_examples_seen,
            order_sha,
            0.0,
            0,
        )

        cid = f"epoch-{epoch:03d}"
        is_milestone = epoch in milestone_epochs
        is_primary = epoch == target_epoch

        # Every epoch: evaluate dev-fast-128 & train-probe-128
        t_ev0 = time.perf_counter()
        fast_preds = runner.predict_cached(
            dev_full_cache,
            dev_fast_rows,
            dev_fast_indices,
            batch_size=16,
            run_id=run_id,
            dataset_id=DATASET_ID,
            checkpoint_id=cid,
            split_name="dev-fast-128",
        )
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
        torch.cuda.synchronize()
        ev_sec = time.perf_counter() - t_ev0
        new_eval_seconds += ev_sec

        fast_m_vs_s0 = evaluate_predictions(
            dev_fast_rows,
            fast_preds,
            ref_predictions=s0_refs["dev_fast"],
            prev_predictions=prev_fast_preds,
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        fast_m_vs_e15 = evaluate_predictions(
            dev_fast_rows,
            fast_preds,
            ref_predictions=parent_e15_fast_preds,
            checkpoint_id=cid,
            reference_checkpoint_id=f"parent-{arm}-epoch-015",
        )
        probe_m = evaluate_predictions(
            probe_rows,
            probe_preds,
            ref_predictions=s0_refs["train_probe"],
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        prev_fast_preds = fast_preds
        _write_jsonl_atomic(pred_dir / f"dev-fast-128-{cid}.jsonl", fast_preds)
        _write_jsonl_atomic(pred_dir / f"train-probe-128-{cid}.jsonl", probe_preds)

        if watch is not None:
            watch.emit_evaluation(
                arm=arm,
                scale_n=SCALE_N,
                train_seed=TRAIN_SEED,
                epoch=epoch,
                dev_loss=fast_m_vs_s0["all"]["teacher_ce_mean"],
                dev_best_rate=fast_m_vs_s0["all"]["best_rate"],
                stage="dev-fast-128",
            )

        # Save fixed milestone weights (epochs 20, 25, 30; or epoch 16 in short trial)
        if is_milestone:
            ckpt_info = runner.save_checkpoint(
                ckpt_dir / cid,
                extra_meta={
                    "protocol_id": PROTOCOL_ID,
                    "run_id": run_id,
                    "parent_run_id": tpl["parent_run_id"],
                    "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
                    "dataset_id": DATASET_ID,
                    "train_seed": TRAIN_SEED,
                    "checkpoint_id": cid,
                    "global_epoch": epoch,
                    "global_optimizer_step": global_opt_step,
                    "new_optimizer_steps": new_opt_steps,
                    "examples_seen_total": examples_seen_total,
                    "new_examples_seen": new_examples_seen,
                    "config_sha256": config_sha,
                    "is_primary_endpoint": is_primary,
                },
            )
            ckpt_manifest.append(
                {
                    "checkpoint_id": cid,
                    "path": ckpt_info["path"],
                    "arm": arm,
                    "loader_version": LOADER_VERSION,
                    "head_type": ckpt_info["head_type"],
                    "global_epoch": epoch,
                    "global_optimizer_step": global_opt_step,
                    "new_optimizer_steps": new_opt_steps,
                    "examples_seen_total": examples_seen_total,
                    "new_examples_seen": new_examples_seen,
                    "is_milestone": True,
                    "is_primary_endpoint": is_primary,
                    "total_bytes": ckpt_info["total_bytes"],
                    "files_sha256": ckpt_info["files"],
                    "independent_reload_verified": False,
                }
            )

        deltas_s0 = {
            g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
            for g in runner.group_names
        }
        deltas_ep15 = {
            g: _group_delta_norm([p for _, p in runner.groups[g]], epoch15_params_by_group[g])
            for g in runner.group_names
        }

        event_id += 1
        ep_rec = {
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "parent_run_id": tpl["parent_run_id"],
            "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
            "attempt_id": attempt_id,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": TRAIN_SEED,
            "timestamp": now_iso(),
            "checkpoint_id": cid,
            "epoch": epoch,
            "optimizer_step": global_opt_step,
            "global_optimizer_step": global_opt_step,
            "new_optimizer_steps": new_opt_steps,
            "examples_seen_total": examples_seen_total,
            "new_examples_seen": new_examples_seen,
            "is_milestone": is_milestone,
            "is_primary_endpoint": is_primary,
            "order_sha256": order_sha,
            "param_delta_norms_from_s0": deltas_s0,
            "param_delta_norms_from_epoch15": deltas_ep15,
            "fast_dev": fast_m_vs_s0,
            "fast_dev_vs_epoch15": {
                "corrected": fast_m_vs_e15["all"]["corrected"],
                "regressed": fast_m_vs_e15["all"]["regressed"],
                "both_wrong": fast_m_vs_e15["all"]["both_wrong"],
            },
            "train_probe": probe_m,
            "eval_seconds": ev_sec,
            "new_cumulative_train_seconds": new_train_seconds,
            "parent_cumulative_train_seconds": parent_train_sec,
            "new_cumulative_eval_seconds": new_eval_seconds,
        }
        _append_jsonl(epochs_log, ep_rec)
        epoch_records.append(ep_rec)

        _log(
            f"[{arm}] {cid} (ep={epoch}, gstep={global_opt_step}, new_steps={new_opt_steps}): "
            f"fast128 cost={fast_m_vs_s0['all']['mean_cost']:.4f} sev={fast_m_vs_s0['all']['severe_count']} "
            f"hit={fast_m_vs_s0['all']['best_rate']:.3f} ce={fast_m_vs_s0['all']['teacher_ce_mean']:.4f} | "
            f"probe ce={probe_m['all']['teacher_ce_mean']:.4f} cost={probe_m['all']['mean_cost']:.4f}"
        )

        # Fixed milestone evaluations (epochs 20, 25, 30; or epoch 16 in short trial)
        if is_milestone:
            t_me0 = time.perf_counter()
            full_dev_preds = runner.predict_cached(
                dev_full_cache,
                dev_full_rows,
                None,
                batch_size=16,
                run_id=run_id,
                dataset_id=DATASET_ID,
                checkpoint_id=cid,
                split_name="dev-full-512",
            )
            _write_jsonl_atomic(pred_dir / f"dev-full-512-{cid}.jsonl", full_dev_preds)
            full_dev_vs_s0 = evaluate_predictions(
                dev_full_rows,
                full_dev_preds,
                ref_predictions=s0_refs["dev_full"],
                checkpoint_id=cid,
                reference_checkpoint_id="S0",
            )
            full_dev_vs_e15 = evaluate_predictions(
                dev_full_rows,
                full_dev_preds,
                ref_predictions=parent_e15_full_preds,
                checkpoint_id=cid,
                reference_checkpoint_id=f"parent-{arm}-epoch-015",
            )
            if watch is not None:
                watch.emit_evaluation(
                    arm=arm,
                    scale_n=SCALE_N,
                    train_seed=TRAIN_SEED,
                    epoch=epoch,
                    dev_loss=full_dev_vs_s0["all"]["teacher_ce_mean"],
                    dev_best_rate=full_dev_vs_s0["all"]["best_rate"],
                    stage=f"dev-full-512-ep{epoch}",
                )

            hist_dev_vs_s0 = None
            hist_dev_vs_e15 = None
            full_train_m = None
            if is_primary:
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
                _write_jsonl_atomic(pred_dir / f"dev-historical-256-{cid}.jsonl", hist_preds)
                hist_dev_vs_s0 = evaluate_predictions(
                    dev_hist_rows,
                    hist_preds,
                    ref_predictions=s0_refs["dev_hist"],
                    checkpoint_id=cid,
                    reference_checkpoint_id="S0",
                )
                hist_dev_vs_e15 = evaluate_predictions(
                    dev_hist_rows,
                    hist_preds,
                    ref_predictions=parent_e15_hist_preds,
                    checkpoint_id=cid,
                    reference_checkpoint_id=f"parent-{arm}-epoch-015",
                )
                if watch is not None:
                    watch.emit_evaluation(
                        arm=arm,
                        scale_n=SCALE_N,
                        train_seed=TRAIN_SEED,
                        epoch=epoch,
                        dev_loss=hist_dev_vs_s0["all"]["teacher_ce_mean"],
                        dev_best_rate=hist_dev_vs_s0["all"]["best_rate"],
                        stage=f"dev-historical-256-ep{epoch}",
                    )
                if not is_short:
                    full_tr_preds = _predict_full_train_with_heartbeat(cid, epoch)
                    _write_jsonl_atomic(pred_dir / f"full-train-{cid}.jsonl", full_tr_preds)
                    full_train_m = evaluate_predictions(
                        train_rows, full_tr_preds, checkpoint_id=cid, reference_checkpoint_id=None
                    )
                    if watch is not None:
                        watch.emit_evaluation(
                            arm=arm,
                            scale_n=SCALE_N,
                            train_seed=TRAIN_SEED,
                            epoch=epoch,
                            dev_loss=full_train_m["all"]["teacher_ce_mean"],
                            dev_best_rate=full_train_m["all"]["best_rate"],
                            stage="full-train-20000",
                        )

            torch.cuda.synchronize()
            me_sec = time.perf_counter() - t_me0
            new_eval_seconds += me_sec

            milestone_evals[cid] = {
                "checkpoint_id": cid,
                "global_epoch": epoch,
                "global_optimizer_step": global_opt_step,
                "new_optimizer_steps": new_opt_steps,
                "examples_seen_total": examples_seen_total,
                "new_examples_seen": new_examples_seen,
                "is_primary_endpoint": is_primary,
                "dev_full_512": full_dev_vs_s0,
                "dev_full_512_vs_epoch15_pairing": {
                    "reference_checkpoint_id": f"parent-{arm}-epoch-015",
                    "all": {
                        k: full_dev_vs_e15["all"][k] for k in ("corrected", "regressed", "both_wrong")
                    },
                    "by_stage": {
                        st: {k: full_dev_vs_e15["by_stage"][st][k] for k in ("corrected", "regressed", "both_wrong")}
                        for st in ("early", "middle", "late")
                    },
                },
                "dev_historical_256": hist_dev_vs_s0,
                "dev_historical_256_vs_epoch15_pairing": (
                    {
                        "reference_checkpoint_id": f"parent-{arm}-epoch-015",
                        "all": {k: hist_dev_vs_e15["all"][k] for k in ("corrected", "regressed", "both_wrong")},
                    }
                    if hist_dev_vs_e15 is not None
                    else None
                ),
                "full_train": full_train_m,
                "eval_seconds": me_sec,
            }
            write(arm_dir / "milestones.json", milestone_evals)

            # Write 5-epoch block summary
            block_start = max(START_GLOBAL_EPOCH, epoch - 4)
            block_eps = [r for r in epoch_records if block_start <= int(r["epoch"]) <= epoch]
            block_summaries.append(
                {
                    "block": f"epochs-{block_start:02d}-to-{epoch:02d}",
                    "start_epoch": block_start,
                    "end_epoch": epoch,
                    "end_global_optimizer_step": global_opt_step,
                    "end_examples_seen_total": examples_seen_total,
                    "new_cumulative_train_seconds": new_train_seconds,
                    "new_cumulative_eval_seconds": new_eval_seconds,
                    "milestone_dev_full_512_all": full_dev_vs_s0["all"],
                    "block_fast_dev_cost_min": min(r["fast_dev"]["all"]["mean_cost"] for r in block_eps),
                    "block_fast_dev_cost_end": block_eps[-1]["fast_dev"]["all"]["mean_cost"],
                    "block_fast_dev_ce_end": block_eps[-1]["fast_dev"]["all"]["teacher_ce_mean"],
                    "block_probe_ce_end": block_eps[-1]["train_probe"]["all"]["teacher_ce_mean"],
                }
            )
            write(arm_dir / "block-summaries.json", block_summaries)

            _log(
                f"[{arm}] MILESTONE {cid} (gstep={global_opt_step}): "
                f"dev512 hit={full_dev_vs_s0['all']['best_hits']}/512 ({full_dev_vs_s0['all']['best_rate']:.3f}) "
                f"ce={full_dev_vs_s0['all']['teacher_ce_mean']:.4f} cost={full_dev_vs_s0['all']['mean_cost']:.4f} "
                f"sev={full_dev_vs_s0['all']['severe_count']}/{full_dev_vs_s0['all']['severe_eligible_count']} "
                f"(vs ep15 +{full_dev_vs_e15['all']['corrected']}/-{full_dev_vs_e15['all']['regressed']})"
                + (
                    f" | hist256 cost={hist_dev_vs_s0['all']['mean_cost']:.4f} sev={hist_dev_vs_s0['all']['severe_count']}"
                    if hist_dev_vs_s0
                    else ""
                )
                + (
                    f" | full_train hit={full_train_m['all']['best_rate']:.3f} ce={full_train_m['all']['teacher_ce_mean']:.4f}"
                    if full_train_m
                    else ""
                )
            )

        epoch += 1

    # Write checkpoint manifest & per-arm validation.json before freeing GPU for independent reload
    ckpt_manifest_path = ckpt_dir / "manifest.json"
    write(
        ckpt_manifest_path,
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "parent_run_id": tpl["parent_run_id"],
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": TRAIN_SEED,
            "primary_checkpoint": primary_ckpt_id,
            "checkpoints": ckpt_manifest,
        },
    )
    val_path = arm_dir / "validation.json"
    write(
        val_path,
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": TRAIN_SEED,
            "resume_verification": resume_verif,
            "frozen_scope_verified_at_end": True,
            "oom_events": oom_events,
        },
    )

    del opt, runner
    improve_lora._free_cuda()

    # Independent reload verification of primary endpoint (epoch-030) on full 512 dev (skipped only in short trial)
    reload_res = None
    if not is_short:
        if watch is not None:
            watch.emit(
                "evaluate",
                "running",
                trial=make_trial_label(arm, SCALE_N, TRAIN_SEED),
                epoch=target_epoch,
                stage="independent-reload-512",
            )
        reload_res = verify_independent_reload_full512(
            base_dir=BASE_DIR,
            ckpt_dir=ckpt_dir / primary_ckpt_id,
            dev_full_rows=dev_full_rows,
            cached_preds_path=pred_dir / f"dev-full-512-{primary_ckpt_id}.jsonl",
            validation_json_path=val_path,
            ckpt_manifest_path=ckpt_manifest_path,
            checkpoint_id=primary_ckpt_id,
        )
        _log(
            f"[{arm}] INDEPENDENT RELOAD {primary_ckpt_id} PASSED on dev-full-512: "
            f"max_prob_diff={reload_res['max_abs_prob_diff_vs_cached_training_path']:.2e}, "
            f"flips={reload_res['argmax_flips']}, load={reload_res['load_seconds']:.1f}s, eval={reload_res['eval_seconds']:.1f}s"
        )

    best_fast_rec = select_best_candidate(epoch_records)

    # Record fixed-endpoint completion decision
    event_id += 1
    _append_jsonl(
        decisions_log,
        {
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": TRAIN_SEED,
            "timestamp": now_iso(),
            "decision_type": "fixed_endpoint_completion",
            "protocol_id": PROTOCOL_ID,
            "primary_checkpoint": primary_ckpt_id,
            "global_epoch": target_epoch,
            "global_optimizer_step": global_opt_step,
            "new_optimizer_steps": new_opt_steps,
            "examples_seen_total": examples_seen_total,
            "new_examples_seen": new_examples_seen,
            "action": f"complete_fixed_endpoint_{primary_ckpt_id}",
            "reason": "completed_preregistered_fixed_endpoint_without_quality_early_stopping",
        },
    )

    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "completed",
        "is_short_trial": is_short,
        "run_id": run_id,
        "parent_run_id": tpl["parent_run_id"],
        "parent_checkpoint_sha256": tpl["arms"][arm]["resume_payload_sha256"],
        "parent_historical_config_sha256": tpl["arms"][arm]["historical_config_identity_in_payload_and_summary"],
        "parent_observed_resolved_config_sha256": tpl["arms"][arm]["observed_current_parent_config_identity"],
        "config_sha256": config_sha,
        "arm": arm,
        "dataset_id": DATASET_ID,
        "scale_n": SCALE_N,
        "train_seed": TRAIN_SEED,
        "completed_at": now_iso(),
        "fixed_endpoint": True,
        "quality_early_stopping": False,
        "select_primary_on_full_dev": False,
        "primary_checkpoint": primary_ckpt_id,
        "completed_global_epochs": target_epoch,
        "new_completed_epochs": target_epoch - PARENT_COMPLETED_EPOCHS,
        "global_optimizer_step": global_opt_step,
        "new_optimizer_steps": new_opt_steps,
        "examples_seen_total": examples_seen_total,
        "new_examples_seen": new_examples_seen,
        "actual_microbatch": micro,
        "oom_events": oom_events,
        "stop_reason": "completed_fixed_endpoint_epoch_30" if not is_short else "completed_short_trial",
        "stop_category": "fixed_endpoint_complete",
        "supplementary_best_fast_dev_checkpoint_in_16_30": best_fast_rec["checkpoint_id"],
        "milestone_evaluations": milestone_evals,
        "independent_reload_full512": reload_res,
        "timing": {
            "parent_cumulative_train_seconds": parent_train_sec,
            "parent_cumulative_eval_seconds": parent_eval_sec,
            "new_train_seconds": new_train_seconds,
            "new_eval_seconds": new_eval_seconds,
            "total_cumulative_train_seconds": parent_train_sec + new_train_seconds,
            "total_cumulative_eval_seconds": parent_eval_sec + new_eval_seconds,
            "independent_reload_load_seconds": reload_res["load_seconds"] if reload_res else 0.0,
            "independent_reload_eval_seconds": reload_res["eval_seconds"] if reload_res else 0.0,
        },
        "final_test_seeds_used": 0,
    }
    write(summary_path, summary)
    return summary


def run_diagnostic_gameplay_4arms(
    *,
    run_root: Path,
    run_id: str,
    parent_root: Path,
    tpl: dict[str, Any],
    seed_isolation: dict[str, Any],
    seeds: list[int] | None = None,
    cap: int = GAME_CAP,
    arm_specs: list[tuple[str, Path]] | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run 4-arm paired diagnostic gameplay (S0, parent-U1-ep15, new-U1-ep30, new-H0-ep30) on 10 locked dev seeds."""
    games_dir = run_root / "games"
    moves_dir = games_dir / "moves"
    moves_dir.mkdir(parents=True, exist_ok=True)
    episodes_log = games_dir / "episodes.jsonl"

    seeds = list(tpl["gameplay_diagnostic"]["seeds"] if seeds is None else seeds)
    if arm_specs is None:
        arm_specs = [
            ("S0", S0_DIR.resolve()),
            ("parent-U1-epoch-015", (parent_root / "U1" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "checkpoints" / "epoch-015").resolve()),
            ("new-U1-epoch-030", (run_root / "U1" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "checkpoints" / PRIMARY_CHECKPOINT).resolve()),
            ("new-H0-epoch-030", (run_root / "H0" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "checkpoints" / PRIMARY_CHECKPOINT).resolve()),
        ]

    # Lock weight hashes & game protocol BEFORE starting gameplay
    locked_arms = {}
    for label, ckpt_dir in arm_specs:
        head_p = ckpt_dir / "head.pt"
        if not head_p.is_file():
            raise FileNotFoundError(f"Gameplay checkpoint missing head.pt: {ckpt_dir}")
        entry = {"checkpoint_dir": str(ckpt_dir), "head_sha256": digest(head_p)}
        l23_p = ckpt_dir / "layer23_base.safetensors"
        if l23_p.is_file():
            entry["layer23_base_sha256"] = digest(l23_p)
        locked_arms[label] = entry

    resolved_gp = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "created_at": now_iso(),
        "purpose": "exploratory_diagnosis_not_release_or_final_test",
        "dtype": "float32",
        "temperature": 1.0,
        "action_policy": "legal_argmax_without_teacher_search",
        "cap": cap,
        "target_tile": STOP_ON_TARGET,
        "stop_on_target": True,
        "seeds": seeds,
        "expected_games": len(seeds) * len(arm_specs),
        "arms": locked_arms,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(games_dir / "resolved-config.json", resolved_gp)

    # Load any already-completed episodes on resume so completed games are never lost
    existing_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if episodes_log.is_file():
        for rec in read(episodes_log):
            tpath = games_dir / rec["trace_rel"]
            if (
                rec.get("exception") is None
                and tpath.is_file()
                and digest(tpath) == rec.get("trace_sha256")
                and rec["arm_label"] in locked_arms
                and rec.get("checkpoint_head_sha256") == locked_arms[rec["arm_label"]]["head_sha256"]
            ):
                existing_by_key[(rec["arm_label"], int(rec["seed"]))] = rec

    total_games = len(arm_specs) * len(seeds)
    completed_count = len(existing_by_key)
    episodes_by_arm: dict[str, list[dict[str, Any]]] = {label: [] for label, _ in arm_specs}
    arm_timings: dict[str, dict[str, float]] = {}

    stop_map = {
        "target": "target_2048",
        "terminal": "natural_terminal",
        "capped": "cap_5000",
    }

    for arm_label, ckpt_dir in arm_specs:
        needed_seeds = [s for s in seeds if (arm_label, s) not in existing_by_key]
        t_arm0 = time.perf_counter()
        load_sec = 0.0
        if needed_seeds:
            if watch is not None:
                watch.emit(
                    "gameplay",
                    "running",
                    stage=f"gameplay_{arm_label}",
                    games=completed_count,
                    total_games=total_games,
                )
            t_l0 = time.perf_counter()
            reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
            torch.cuda.synchronize()
            load_sec = time.perf_counter() - t_l0
            try:
                for seed in needed_seeds:
                    trace_path = moves_dir / f"{arm_label}_seed_{seed}.jsonl"
                    g = Game.seeded(seed)
                    start_board = nested(g.state)
                    first_reach: dict[str, int | None] = {str(t): None for t in MILESTONE_TILES}
                    t_ep0 = time.perf_counter()
                    infer_sec = 0.0
                    illegal_count = 0
                    exc_str = None
                    reason = "natural_terminal"

                    with trace_path.open("w", encoding="utf-8", newline="\n") as tf:
                        try:
                            while (sr := game_stop_reason(g, cap)) is None:
                                opts = legal(g.state)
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
                            reason = stop_map[sr]
                        except Exception as exc:
                            exc_str = f"{type(exc).__name__}: {exc}"
                            reason = "exception"

                    total_sec = time.perf_counter() - t_ep0
                    ep_rec = {
                        "schema_version": 1,
                        "protocol_id": PROTOCOL_ID,
                        "run_id": run_id,
                        "timestamp": now_iso(),
                        "arm_label": arm_label,
                        "arm": reloaded.arm,
                        "checkpoint_dir": str(ckpt_dir),
                        "checkpoint_head_sha256": locked_arms[arm_label]["head_sha256"],
                        "checkpoint_layer23_sha256": locked_arms[arm_label].get("layer23_base_sha256"),
                        "seed": seed,
                        "start_board": start_board,
                        "score": g.score,
                        "max_tile": max(g.state),
                        "steps": g.turn,
                        "first_reach_step": first_reach,
                        "stop_reason": reason,
                        "total_seconds": total_sec,
                        "inference_seconds": infer_sec,
                        "illegal_actions": illegal_count,
                        "exception": exc_str,
                        "trace_rel": trace_path.relative_to(games_dir).as_posix(),
                        "trace_sha256": digest(trace_path),
                    }
                    _append_jsonl(episodes_log, ep_rec)
                    existing_by_key[(arm_label, seed)] = ep_rec
                    completed_count += 1
                    print(
                        f"[gameplay {completed_count}/{total_games}] {arm_label} seed={seed}: "
                        f"score={g.score}, max_tile={max(g.state)}, steps={g.turn}, stop={reason} ({total_sec:.1f}s)",
                        flush=True,
                    )
                    if watch is not None:
                        watch.emit(
                            "gameplay",
                            "running",
                            stage=f"gameplay_{arm_label}",
                            games=completed_count,
                            total_games=total_games,
                            seed=seed,
                            score=g.score,
                            tile=max(g.state),
                            turn=g.turn,
                        )
            finally:
                reloaded.close()

        for seed in seeds:
            episodes_by_arm[arm_label].append(existing_by_key[(arm_label, seed)])
        arm_timings[arm_label] = {
            "load_seconds": load_sec,
            "wall_seconds": time.perf_counter() - t_arm0,
            "sum_episode_seconds": sum(e["total_seconds"] for e in episodes_by_arm[arm_label]),
            "sum_inference_seconds": sum(e["inference_seconds"] for e in episodes_by_arm[arm_label]),
        }

    # Summarize individual arms
    arm_summaries = {}
    for label, eps in episodes_by_arm.items():
        scores = [e["score"] for e in eps]
        steps_list = [e["steps"] for e in eps]
        stops = {"natural_terminal": 0, "target_2048": 0, "cap_5000": 0, "exception": 0}
        for e in eps:
            stops[e["stop_reason"]] = stops.get(e["stop_reason"], 0) + 1
        arm_summaries[label] = {
            "planned_games": len(eps),
            "completed_games": sum(1 for e in eps if e["exception"] is None),
            "mean_score": float(statistics.mean(scores)),
            "median_score": float(statistics.median(scores)),
            "min_score": min(scores),
            "max_score": max(scores),
            "mean_steps": float(statistics.mean(steps_list)),
            "median_steps": float(statistics.median(steps_list)),
            "tile_reach": {str(t): sum(1 for e in eps if e["max_tile"] >= t) for t in MILESTONE_TILES},
            "stop_counts": stops,
            "timing": arm_timings[label],
        }

    # Paired comparisons
    pairs: dict[str, Any] = {}
    pair_defs = [
        ("new_U1_ep30_vs_parent_U1_ep15", "new-U1-epoch-030", "parent-U1-epoch-015"),
        ("new_U1_ep30_vs_new_H0_ep30", "new-U1-epoch-030", "new-H0-epoch-030"),
        ("new_U1_ep30_vs_S0", "new-U1-epoch-030", "S0"),
        ("parent_U1_ep15_vs_S0", "parent-U1-epoch-015", "S0"),
        ("new_H0_ep30_vs_S0", "new-H0-epoch-030", "S0"),
    ]
    for pname, c_lbl, r_lbl in pair_defs:
        if c_lbl in episodes_by_arm and r_lbl in episodes_by_arm:
            co = _summarize_cohort(episodes_by_arm[c_lbl], episodes_by_arm[r_lbl], pname)
            rel_gain = (
                (co["cand_mean_score"] - co["ref_mean_score"]) / co["ref_mean_score"]
                if co["ref_mean_score"] > 0
                else 0.0
            )
            co["relative_mean_score_gain"] = rel_gain
            pairs[pname] = co

    # Evaluate preregistered exploratory gameplay signal (U1-ep30 vs U1-ep15)
    followup_game_signal = None
    if "new_U1_ep30_vs_parent_U1_ep15" in pairs:
        p_main = pairs["new_U1_ep30_vs_parent_U1_ep15"]
        ok_gain = p_main["relative_mean_score_gain"] >= 0.05
        ok_wl = p_main["paired_wins"] > p_main["paired_losses"]
        ok_256 = p_main["cand_tile_reach"]["256"] >= p_main["ref_tile_reach"]["256"]
        ok_512 = p_main["cand_tile_reach"]["512"] >= p_main["ref_tile_reach"]["512"]
        followup_game_signal = {
            "reference": "parent-U1-epoch-015",
            "candidate": "new-U1-epoch-030",
            "relative_mean_score_gain": p_main["relative_mean_score_gain"],
            "paired_wins": p_main["paired_wins"],
            "paired_losses": p_main["paired_losses"],
            "paired_ties": p_main["paired_ties"],
            "cand_reach_256": p_main["cand_tile_reach"]["256"],
            "ref_reach_256": p_main["ref_tile_reach"]["256"],
            "cand_reach_512": p_main["cand_tile_reach"]["512"],
            "ref_reach_512": p_main["ref_tile_reach"]["512"],
            "checks": {
                "mean_score_gain_ge_5pct": ok_gain,
                "wins_gt_losses": ok_wl,
                "reach_256_not_lower": ok_256,
                "reach_512_not_lower": ok_512,
                "exploratory_gameplay_signal": bool(ok_gain and ok_wl and ok_256 and ok_512),
            },
            "caveat": "10 games provide exploratory signal only, not statistically conclusive strength improvement.",
        }

    # Unified per-seed table across all arms
    per_seed_4arm = []
    for idx, seed in enumerate(seeds):
        row = {"seed": seed}
        for label, _ in arm_specs:
            ep = episodes_by_arm[label][idx]
            row[label] = {
                "score": ep["score"],
                "max_tile": ep["max_tile"],
                "steps": ep["steps"],
                "stop_reason": ep["stop_reason"],
            }
        per_seed_4arm.append(row)

    comparison = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "created_at": now_iso(),
        "purpose": "exploratory_diagnosis_not_release_or_final_test",
        "seeds": seeds,
        "expected_games": total_games,
        "completed_games": sum(s["completed_games"] for s in arm_summaries.values()),
        "arm_summaries": arm_summaries,
        "paired_comparisons": pairs,
        "followup_gameplay_signal": followup_game_signal,
        "per_seed_table": per_seed_4arm,
        "final_test_seeds_used": 0,
    }
    write(games_dir / "comparison.json", comparison)
    return comparison


def audit_continue30_run(run_root: Path, parent_root: Path) -> dict[str, Any]:
    """Strict JSON/JSONL audit and independent recomputation of all metrics from raw predictions and traces."""
    run_root = Path(run_root).resolve()
    parent_root = Path(parent_root).resolve()
    json_files = sorted(run_root.rglob("*.json"))
    jsonl_files = sorted(run_root.rglob("*.jsonl"))

    checked_json = 0
    checked_jsonl = 0
    final_test_zero_ok = True
    errors: list[str] = []

    for p in json_files:
        if p.name in ("artifacts.sha256.json", "audit.json"):
            continue
        obj = _strict_parse_json(p)
        checked_json += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj:
            if obj["final_test_seeds_used"] != 0:
                final_test_zero_ok = False
                errors.append(f"Non-zero final_test_seeds_used in {p}")

    for p in jsonl_files:
        _ = _strict_parse_jsonl(p)
        checked_jsonl += 1

    splits = {
        "dev-fast-128": _strict_parse_jsonl(parent_root / "data" / "dev-fast-128.jsonl"),
        "dev-full-512": _strict_parse_jsonl(parent_root / "data" / "dev-full-512.jsonl"),
        "dev-historical-256": _strict_parse_jsonl(parent_root / "data" / "dev-historical-256.jsonl"),
        "train-probe-128": _strict_parse_jsonl(parent_root / "data" / "train-probe-128.jsonl"),
        "train-20000": _strict_parse_jsonl(parent_root / "data" / "train-20000.jsonl"),
    }

    recomputed_checks = 0
    max_metric_discrepancy = 0.0

    def _verify_pred_file(pp: Path, rows: list[dict], logged_all: dict[str, Any], label: str) -> None:
        nonlocal recomputed_checks, max_metric_discrepancy
        preds = _strict_parse_jsonl(pp)
        if len(preds) != len(rows):
            errors.append(f"Row count mismatch in {label}: {len(preds)} vs {len(rows)}")
            return
        for r, pr in zip(rows, preds, strict=True):
            if pr["row_id"] != r["row_id"]:
                errors.append(f"row_id mismatch in {label}: {pr['row_id']} vs {r['row_id']}")
                return
            if not math.isclose(sum(pr["probabilities"]), 1.0, abs_tol=1e-4):
                errors.append(f"Prob sum != 1 in {label} row {pr['row_id']}")
                return
            if pr["predicted_action"] not in r["valid_moves"]:
                errors.append(f"Illegal action in {label} row {pr['row_id']}")
                return
        recomp = evaluate_predictions(rows, preds)
        for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
            diff = abs(recomp["all"][k] - logged_all[k])
            max_metric_discrepancy = max(max_metric_discrepancy, diff)
            if diff > 1e-8:
                errors.append(f"Recomputed {k} differs in {label}: {diff}")
        for k in ("best_hits", "severe_count", "severe_eligible_count"):
            if recomp["all"][k] != logged_all[k]:
                errors.append(f"Recomputed {k} differs in {label}: {recomp['all'][k]} vs {logged_all[k]}")
        recomputed_checks += 1

    for arm_dir in sorted(run_root.glob("*/*/seed-*")):
        sp = arm_dir / "summary.json"
        if not sp.is_file():
            continue
        summary = _strict_parse_json(sp)
        pred_dir = arm_dir / "predictions"
        # Recompute all epochs.jsonl fast_dev & train_probe
        if (arm_dir / "epochs.jsonl").is_file():
            for ep_rec in _strict_parse_jsonl(arm_dir / "epochs.jsonl"):
                cid = ep_rec["checkpoint_id"]
                fp = pred_dir / f"dev-fast-128-{cid}.jsonl"
                if fp.is_file():
                    _verify_pred_file(fp, splits["dev-fast-128"], ep_rec["fast_dev"]["all"], f"{arm_dir.name}/fast/{cid}")
                tp = pred_dir / f"train-probe-128-{cid}.jsonl"
                if tp.is_file():
                    _verify_pred_file(tp, splits["train-probe-128"], ep_rec["train_probe"]["all"], f"{arm_dir.name}/probe/{cid}")
        # Recompute all milestone evaluations
        for cid, mv in summary.get("milestone_evaluations", {}).items():
            p512 = pred_dir / f"dev-full-512-{cid}.jsonl"
            if p512.is_file():
                _verify_pred_file(p512, splits["dev-full-512"], mv["dev_full_512"]["all"], f"{arm_dir.name}/512/{cid}")
            if mv.get("dev_historical_256"):
                p256 = pred_dir / f"dev-historical-256-{cid}.jsonl"
                if p256.is_file():
                    _verify_pred_file(
                        p256, splits["dev-historical-256"], mv["dev_historical_256"]["all"], f"{arm_dir.name}/256/{cid}"
                    )
            if mv.get("full_train"):
                ptr = pred_dir / f"full-train-{cid}.jsonl"
                if ptr.is_file():
                    _verify_pred_file(ptr, splits["train-20000"], mv["full_train"]["all"], f"{arm_dir.name}/train20k/{cid}")

    # Verify gameplay traces if games/ exists
    games_checked = 0
    games_dir = run_root / "games"
    if (games_dir / "episodes.jsonl").is_file():
        eps = _strict_parse_jsonl(games_dir / "episodes.jsonl")
        for ep in eps:
            tpath = games_dir / ep["trace_rel"]
            if not tpath.is_file():
                errors.append(f"Missing gameplay trace: {tpath}")
                continue
            if digest(tpath) != ep["trace_sha256"]:
                errors.append(f"Gameplay trace SHA-256 mismatch: {tpath}")
            games_checked += 1

    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "strict_json_files_checked": checked_json,
        "strict_jsonl_files_checked": checked_jsonl,
        "independent_metric_recomputations": recomputed_checks,
        "max_metric_discrepancy": max_metric_discrepancy,
        "gameplay_traces_verified": games_checked,
        "final_test_seeds_used": 0,
        "final_test_zero_verified": final_test_zero_ok,
        "errors": errors,
        "passed": len(errors) == 0 and final_test_zero_ok,
    }
    write(run_root / "audit.json", audit)
    if not audit["passed"]:
        raise RuntimeError(f"Continue30 audit failed with {len(errors)} errors: {errors[:5]}")
    return audit


def generate_continue30_report(run_root: Path, parent_root: Path) -> Path:
    """Generate comprehensive REPORT.md answering the 4 continue30 questions with fixed epoch-30 primary results."""
    run_root = Path(run_root).resolve()
    parent_root = Path(parent_root).resolve()

    env = _strict_parse_json(run_root / "environment.json")
    s0_eval = _strict_parse_json(parent_root / "s0-baseline-eval.json")
    dev_full_rows = _strict_parse_jsonl(parent_root / "data" / "dev-full-512.jsonl")
    s0_full_preds = _strict_parse_jsonl(parent_root / "s0-dev-full-512-preds.jsonl")

    res_verif = (
        _strict_parse_json(run_root / "resume-verification.json")
        if (run_root / "resume-verification.json").is_file()
        else {}
    )
    cache_sum = (
        _strict_parse_json(run_root / "cache-reuse-summary.json")
        if (run_root / "cache-reuse-summary.json").is_file()
        else {}
    )
    console_acc = (
        _strict_parse_json(run_root / "console-acceptance.json")
        if (run_root / "console-acceptance.json").is_file()
        else None
    )
    games_comp = (
        _strict_parse_json(run_root / "games" / "comparison.json")
        if (run_root / "games" / "comparison.json").is_file()
        else None
    )
    audit = _strict_parse_json(run_root / "audit.json") if (run_root / "audit.json").is_file() else None

    parent_sum = {}
    new_sum = {}
    for arm in ("U1", "H0"):
        p_sp = parent_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "summary.json"
        if p_sp.is_file():
            parent_sum[arm] = _strict_parse_json(p_sp)
        n_sp = run_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "summary.json"
        if n_sp.is_file():
            new_sum[arm] = _strict_parse_json(n_sp)

    # Extract top-20 error cases on dev-full-512 (U1 ep30 vs parent U1 ep15, and U1 ep30 vs H0 ep30)
    u1_dir = run_root / "U1" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}"
    h0_dir = run_root / "H0" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}"
    u1_primary_cid = new_sum["U1"]["primary_checkpoint"] if "U1" in new_sum else PRIMARY_CHECKPOINT
    h0_primary_cid = new_sum["H0"]["primary_checkpoint"] if "H0" in new_sum else PRIMARY_CHECKPOINT

    u1_ep30_preds_p = u1_dir / "predictions" / f"dev-full-512-{u1_primary_cid}.jsonl"
    h0_ep30_preds_p = h0_dir / "predictions" / f"dev-full-512-{h0_primary_cid}.jsonl"
    u1_ep15_preds_p = parent_root / "U1" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "predictions" / "dev-full-512-epoch-015.jsonl"

    cases_vs_e15 = None
    cases_vs_h0 = None
    if u1_ep30_preds_p.is_file() and u1_ep15_preds_p.is_file():
        u1_30_preds = _strict_parse_jsonl(u1_ep30_preds_p)
        u1_15_preds = _strict_parse_jsonl(u1_ep15_preds_p)
        cases_vs_e15 = extract_error_cases(dev_full_rows, u1_30_preds, u1_15_preds, s0_preds=s0_full_preds, top_k=20)
        write(
            run_root / "error-cases-u1-ep30-vs-ep15.json",
            {"candidate": f"U1/{u1_primary_cid}", "reference": "parent-U1/epoch-015", **cases_vs_e15},
        )
        if h0_ep30_preds_p.is_file():
            h0_30_preds = _strict_parse_jsonl(h0_ep30_preds_p)
            cases_vs_h0 = extract_error_cases(dev_full_rows, u1_30_preds, h0_30_preds, s0_preds=s0_full_preds, top_k=20)
            write(
                run_root / "error-cases-u1-ep30-vs-h0-ep30.json",
                {"candidate": f"U1/{u1_primary_cid}", "reference": f"H0/{h0_primary_cid}", **cases_vs_h0},
            )

    # Evaluate pre-registered board growth signal: U1 ep30 vs parent U1 ep15 on full 512 dev
    board_signal = None
    if "U1" in new_sum and "U1" in parent_sum:
        u1_15_512 = parent_sum["U1"]["endpoint_evaluations"]["terminal"]["dev_full_512"]["all"]
        u1_30_512 = new_sum["U1"]["milestone_evaluations"][u1_primary_cid]["dev_full_512"]["all"]
        cost_delta_15 = u1_30_512["mean_cost"] - u1_15_512["mean_cost"]
        sev_delta_15 = u1_30_512["severe_count"] - u1_15_512["severe_count"]
        alt1 = (cost_delta_15 <= -0.005) and (sev_delta_15 <= 0)
        alt2 = (sev_delta_15 <= -4) and (cost_delta_15 <= 0.0)
        board_signal = {
            "reference": "parent-U1-epoch-015",
            "candidate": f"new-U1-{u1_primary_cid}",
            "cost_delta_vs_ep15": cost_delta_15,
            "severe_delta_vs_ep15": sev_delta_15,
            "ce_delta_vs_ep15": u1_30_512["teacher_ce_mean"] - u1_15_512["teacher_ce_mean"],
            "hit_delta_vs_ep15": u1_30_512["best_hits"] - u1_15_512["best_hits"],
            "alt1_cost_drop_0.005_sev_le_0": alt1,
            "alt2_sev_drop_4_cost_le_0": alt2,
            "board_growth_signal": bool(alt1 or alt2),
        }

    s0_512 = s0_eval["dev_full_512"]
    s0_256 = s0_eval["dev_historical_256"]["all"]
    s0_128 = s0_eval["dev_fast_128"]["all"]

    lines: list[str] = []
    lines.append(f"# Kev 20k 续训至第 30 轮对照实验报告 (`{run_root.name}`)")
    lines.append("")
    lines.append(
        f"生成时间：{now_iso()} | 协议：`{PROTOCOL_ID}` | 父实验：`{parent_root.name}`（只读） | "
        f"硬件：`{env.get('gpu_name')}` | 精度：`CUDA FP32 (TF32=False, autocast=False, dropout=0)` | "
        f"最终测试种子使用数：`0`"
    )
    lines.append("")

    # Direct answers to the 4 required questions
    lines.append("## 核心结论（直接回答四个问题）")
    lines.append("")
    if board_signal is not None:
        u1_15_all = parent_sum["U1"]["endpoint_evaluations"]["terminal"]["dev_full_512"]["all"]
        u1_30_all = new_sum["U1"]["milestone_evaluations"][u1_primary_cid]["dev_full_512"]["all"]
        u1_15_ft = parent_sum["U1"]["endpoint_evaluations"]["terminal"]["full_train"]["all"]
        u1_30_ft = new_sum["U1"]["milestone_evaluations"][u1_primary_cid].get("full_train")
        h0_30_all = (
            new_sum["H0"]["milestone_evaluations"][h0_primary_cid]["dev_full_512"]["all"]
            if "H0" in new_sum
            else None
        )
        gp_sig = games_comp.get("followup_gameplay_signal") if games_comp else None
        p_u1_vs_15 = games_comp["paired_comparisons"].get("new_U1_ep30_vs_parent_U1_ep15") if games_comp else None
        p_u1_vs_h0 = games_comp["paired_comparisons"].get("new_U1_ep30_vs_new_H0_ep30") if games_comp else None
        p_u1_vs_s0 = games_comp["paired_comparisons"].get("new_U1_ep30_vs_S0") if games_comp else None

        q1_ce_hit = (
            f"命中 `{u1_15_all['best_hits']}→{u1_30_all['best_hits']}/512`（`{board_signal['hit_delta_vs_ep15']:+d}`），"
            f"开发 CE `{u1_15_all['teacher_ce_mean']:.6f}→{u1_30_all['teacher_ce_mean']:.6f}`（`{board_signal['ce_delta_vs_ep15']:+.6f}`），"
            f"平均错步代价 `{u1_15_all['mean_cost']:.6f}→{u1_30_all['mean_cost']:.6f}`（`{board_signal['cost_delta_vs_ep15']:+.6f}`），"
            f"严重错步 `{u1_15_all['severe_count']}→{u1_30_all['severe_count']}/416`（`{board_signal['severe_delta_vs_ep15']:+d}`）。"
        )
        if u1_30_ft:
            q1_ce_hit += (
                f"全训练 20k CE `{u1_15_ft['teacher_ce_mean']:.6f}→{u1_30_ft['all']['teacher_ce_mean']:.6f}`，"
                f"命中率 `{u1_15_ft['best_rate']:.4f}→{u1_30_ft['all']['best_rate']:.4f}`。"
            )
        lines.append(
            f"1. **U1 从第 15 轮到第 30 轮是否继续增长？** "
            f"主要锁定终点为第 30 轮（`{u1_primary_cid}`，全局步数 `{new_sum['U1']['global_optimizer_step']}`）。"
            f"在完整 512 开发盘上：{q1_ce_hit}"
            f"按事前盘面增长阈值（代价降 ≥0.005 且严重不增，或严重少 ≥4 且代价不增）："
            f"**{'满足盘面增长信号' if board_signal['board_growth_signal'] else '未满足盘面增长信号'}**。"
        )

        gp_text = "整局未运行。"
        if p_u1_vs_15 and gp_sig:
            gp_text = (
                f"10 局探索性整局（种子 `3011242000–3011242009`）中，U1 第 30 轮均分 `{p_u1_vs_15['cand_mean_score']:.1f}` "
                f"（中位数 `{p_u1_vs_15['cand_median_score']:.1f}`）vs 第 15 轮 `{p_u1_vs_15['ref_mean_score']:.1f}` "
                f"（相对变化 `{p_u1_vs_15['relative_mean_score_gain']*100:+.1f}%`，配对胜/负/平 "
                f"`{p_u1_vs_15['paired_wins']}/{p_u1_vs_15['paired_losses']}/{p_u1_vs_15['paired_ties']}`，"
                f"256 到达 `{p_u1_vs_15['cand_tile_reach']['256']} vs {p_u1_vs_15['ref_tile_reach']['256']}`，"
                f"512 到达 `{p_u1_vs_15['cand_tile_reach']['512']} vs {p_u1_vs_15['ref_tile_reach']['512']}`，"
                f"bootstrap 95% CI `[{p_u1_vs_15['paired_bootstrap_score_diff']['ci95_low']:+.1f}, {p_u1_vs_15['paired_bootstrap_score_diff']['ci95_high']:+.1f}]`）；"
                f"事前实战探索信号：**{'通过' if gp_sig['checks']['exploratory_gameplay_signal'] else '未通过'}**（10 局仅属探索性证据）。"
            )
        lines.append(
            f"2. **增长是否体现在错步代价和整局成绩，而不只是命中率或训练损失？** "
            f"盘面错步代价变化 `{board_signal['cost_delta_vs_ep15']:+.6f}`、严重错步 `{board_signal['severe_delta_vs_ep15']:+d}`。"
            f"{gp_text}"
        )

        vs_h0_str = ""
        if h0_30_all:
            vs_h0_str = (
                f"完整 512 上相对同更新数 H0 第 30 轮：命中 `{u1_30_all['best_hits']} vs {h0_30_all['best_hits']}` "
                f"（`{u1_30_all['best_hits'] - h0_30_all['best_hits']:+d}`），"
                f"CE `{u1_30_all['teacher_ce_mean']:.4f} vs {h0_30_all['teacher_ce_mean']:.4f}` "
                f"（`{u1_30_all['teacher_ce_mean'] - h0_30_all['teacher_ce_mean']:+.4f}`），"
                f"代价 `{u1_30_all['mean_cost']:.4f} vs {h0_30_all['mean_cost']:.4f}` "
                f"（`{u1_30_all['mean_cost'] - h0_30_all['mean_cost']:+.4f}`），"
                f"严重错步 `{u1_30_all['severe_count']} vs {h0_30_all['severe_count']}`。"
            )
        vs_s0_str = (
            f"相对共同起点 S0：命中 `{u1_30_all['best_hits']} vs {s0_512['all']['best_hits']}` "
            f"（`{u1_30_all['best_hits'] - s0_512['all']['best_hits']:+d}`），"
            f"CE `{u1_30_all['teacher_ce_mean']:.4f} vs {s0_512['all']['teacher_ce_mean']:.4f}` "
            f"（`{u1_30_all['teacher_ce_mean'] - s0_512['all']['teacher_ce_mean']:+.4f}`），"
            f"代价 `{u1_30_all['mean_cost']:.4f} vs {s0_512['all']['mean_cost']:.4f}` "
            f"（`{u1_30_all['mean_cost'] - s0_512['all']['mean_cost']:+.4f}`），"
            f"严重错步 `{u1_30_all['severe_count']} vs {s0_512['all']['severe_count']}`。"
        )
        if p_u1_vs_h0 and p_u1_vs_s0:
            vs_s0_str += (
                f" 10 局整局均分：U1-ep30 `{p_u1_vs_h0['cand_mean_score']:.1f}` vs H0-ep30 `{p_u1_vs_h0['ref_mean_score']:.1f}` "
                f"（胜/负/平 `{p_u1_vs_h0['paired_wins']}/{p_u1_vs_h0['paired_losses']}/{p_u1_vs_h0['paired_ties']}`），"
                f"vs S0 `{p_u1_vs_s0['ref_mean_score']:.1f}` "
                f"（胜/负/平 `{p_u1_vs_s0['paired_wins']}/{p_u1_vs_s0['paired_losses']}/{p_u1_vs_s0['paired_ties']}`）。"
            )
        lines.append(f"3. **相同训练量下，U1 相对 H0 和 S0 的收益是什么？** {vs_h0_str}{vs_s0_str}")

        # Q4 recommendation following plan rules strictly
        has_board = board_signal["board_growth_signal"]
        has_game = bool(gp_sig and gp_sig["checks"]["exploratory_gameplay_signal"])
        if has_board and has_game:
            rec_q4 = (
                "盘面错步代价/严重错步与 10 局探索整局均出现正向信号；按事前规则，下一步值得以**第二独立训练种子**从共同 S0 复验，"
                "并在固定模型后用另外 30 个独立开发种子做整局确认（不混入本轮 10 局）。"
            )
        elif has_board and not has_game:
            rec_q4 = (
                "盘面错步代价/严重错步达到改善信号，但 10 局探索整局未同步达标（盘面与整局方向不一致）；按事前规则，"
                "先核查早/中/后期误差结构与游戏协议，可安排小范围复验或第二训练种子，不直接判定有效或扩到 50k。"
            )
        elif (not has_board) and has_game:
            rec_q4 = (
                "10 局探索整局呈现正向信号，但完整 512 盘面错步代价/严重错步未达到改善门槛（盘面与整局方向不一致）；"
                "按事前规则，分开报告该差异，先核查具体局迹与早/中/后期盘面误差，再决定是否用另外 30 个独立开发种子确认，不自动扩到 50k。"
            )
        else:
            rec_q4 = (
                "完整 512 盘面错步代价/严重错步与 10 局探索整局均未达到事前推进信号（即使命中率/CE 可能继续微降）；"
                "按事前规则，本配方停在第 30 轮，不急于在纯普通 CE 目标下继续延长至 40 轮或盲目第二种子扩跑；"
                "**下一轮应单独对照调整训练目标**（例如在固定 U1 + 20k 下比较普通 CE 与轻度动作代价约束 / 软价值分布，或核查后期样本稀释问题）。"
            )
        lines.append(f"4. **是否值得第二种子复验，还是下一轮应单独调整训练目标？** {rec_q4}")
        lines.append("")
        lines.append(
            "> 边界确认：本轮未自动启动第 40 轮、第二训练种子、50k 扩量或额外 30 局确认；未替换游戏默认权重；最终 500 个测试种子使用数为 `0`。"
        )
        lines.append("")

    # Table 1: S0 vs H0 & U1 across Epochs 15 / 20 / 25 / 30
    lines.append("## 表 1：S0 与 H0 / U1 第 15 / 20 / 25 / 30 轮固定检查点对照（完整 512 开发盘、历史 256 与全训练 20k）")
    lines.append("")
    lines.append(
        "注：主要结果事前锁定为 **第 30 轮**，第 20/25 轮为固定观察点，未按完整 512 重排选模。"
        "严重错步统计仅适用于具有既定阈值的 early/middle 共 `416` 张盘（early cutoff=`9186.25`，middle cutoff=`31651.5`）；"
        "late 阶段（`96` 张）无既定严重阈值（`severe_eligible_count=0`，`severe=null`），下表单独列出 late 代价与命中，不解释为“零严重错误”。"
    )
    lines.append("")
    lines.append(
        "| 模型 / 检查点 | 全局步数 / 曝光 | 完整512命中 | 完整512 CE | 完整512平均代价 | 严重错步 (/416) | 512早/中/后代价 | 512后期命中 | vs S0 (+纠/-退) | 历史256代价/严重 | 全训练20k命中/CE |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- | --- |")

    def _row_512(
        label: str,
        step_exp: str,
        d512: dict[str, Any],
        d256: dict[str, Any] | None,
        ft: dict[str, Any] | None,
    ) -> str:
        a = d512["all"]
        bs = d512["by_stage"]
        cr = f"+{a['corrected']}/-{a['regressed']}" if a.get("corrected") is not None else "-"
        h_str = f"{d256['all']['mean_cost']:.4f} / {d256['all']['severe_count']}" if d256 else "未运行(按计划仅ep15/30)"
        ft_str = f"{ft['all']['best_rate']:.4f} / {ft['all']['teacher_ce_mean']:.4f}" if ft else "未运行(按计划仅ep15/30)"
        return (
            f"| {label} | {step_exp} | {a['best_hits']}/512 ({a['best_rate']:.3f}) | {a['teacher_ce_mean']:.6f} | "
            f"{a['mean_cost']:.6f} | {a['severe_count']}/{a['severe_eligible_count']} | "
            f"{bs['early']['mean_cost']:.4f} / {bs['middle']['mean_cost']:.4f} / {bs['late']['mean_cost']:.4f} | "
            f"{bs['late']['best_hits']}/96 ({bs['late']['best_rate']:.3f}) | {cr} | {h_str} | {ft_str} |"
        )

    lines.append(_row_512("S0（共同起点）", "0 / 0", s0_512, s0_eval["dev_historical_256"], None))
    for arm in ("H0", "U1"):
        if arm in parent_sum:
            p15 = parent_sum[arm]["endpoint_evaluations"]["terminal"]
            lines.append(
                _row_512(
                    f"{arm} 第 15 轮（父复用）",
                    "18,750 / 300,000",
                    p15["dev_full_512"],
                    p15.get("dev_historical_256"),
                    p15.get("full_train"),
                )
            )
        if arm in new_sum:
            for cid, mv in new_sum[arm]["milestone_evaluations"].items():
                tag = "**（主终点）**" if mv["is_primary_endpoint"] else "（观察点）"
                lines.append(
                    _row_512(
                        f"{arm} 第 {mv['global_epoch']} 轮 {tag}",
                        f"{mv['global_optimizer_step']:,} / {mv['examples_seen_total']:,}",
                        mv["dev_full_512"],
                        mv.get("dev_historical_256"),
                        mv.get("full_train"),
                    )
                )
    lines.append("")

    # Table 2: Epoch-by-epoch learning curve (15 -> 30) on dev-fast-128 & train-probe-128
    lines.append("## 表 2：逐轮学习曲线（全局第 15–30 轮，快速开发 128 盘与训练监控 128 盘）")
    lines.append("")
    lines.append("| 分支 | 全局轮次 | 全局步数 | 新增步数 | 快速128命中 | 快速128 CE | 快速128代价 | 快速128严重 (/104) | 训练监控128 CE | 训练监控128代价 | ΔL2(vs ep15) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for arm in ("H0", "U1"):
        p_eps_path = parent_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "epochs.jsonl"
        if p_eps_path.is_file():
            p_eps = _strict_parse_jsonl(p_eps_path)
            ep15_r = next((r for r in p_eps if r["checkpoint_id"] == "epoch-015"), None)
            if ep15_r:
                fd = ep15_r["fast_dev"]["all"]
                tp = ep15_r["train_probe"]["all"]
                lines.append(
                    f"| {arm} | 15 (父) | 18,750 | 0 | {fd['best_hits']}/128 ({fd['best_rate']:.3f}) | "
                    f"{fd['teacher_ce_mean']:.4f} | {fd['mean_cost']:.4f} | {fd['severe_count']}/{fd['severe_eligible_count']} | "
                    f"{tp['teacher_ce_mean']:.4f} | {tp['mean_cost']:.4f} | 0.000 |"
                )
        n_eps_path = run_root / arm / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "epochs.jsonl"
        if n_eps_path.is_file():
            for r in _strict_parse_jsonl(n_eps_path):
                fd = r["fast_dev"]["all"]
                tp = r["train_probe"]["all"]
                d15 = ", ".join(f"{k}:{v:.3f}" for k, v in r["param_delta_norms_from_epoch15"].items())
                lines.append(
                    f"| {arm} | {r['epoch']} | {r['global_optimizer_step']:,} | {r['new_optimizer_steps']:,} | "
                    f"{fd['best_hits']}/128 ({fd['best_rate']:.3f}) | {fd['teacher_ce_mean']:.4f} | "
                    f"{fd['mean_cost']:.4f} | {fd['severe_count']}/{fd['severe_eligible_count']} | "
                    f"{tp['teacher_ce_mean']:.4f} | {tp['mean_cost']:.4f} | {d15} |"
                )
    lines.append("")

    # Table 3: 4-Arm 10-Seed Diagnostic Gameplay
    lines.append("## 表 3：十种子四组整局诊断对照（探索性证据，最终 500 测试种子使用数 = 0）")
    lines.append("")
    if games_comp:
        lines.append(
            "协议：FP32、温度 1、合法动作 argmax、无老师搜索、`cap=5000`、达到 `2048` 结束；"
            "固定开发种子 `3011242000–3011242009`（已验证与训练/开发盘及最终 500 测试种子零交集）。"
            "**10 局结果仅作探索性诊断，不能视为稳定棋力提升或发布依据。**"
        )
        lines.append("")
        lines.append("### 3.1 四组汇总")
        lines.append("")
        lines.append("| 组别 | 完成/计划 | 均分 | 中位数 | 最高/最低分 | 平均步数 | 到达 128/256/512/1024/2048 | 终止(自然/2048/上限/异常) | 总耗时(s) |")
        lines.append("| --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |")
        for lbl, sm in games_comp["arm_summaries"].items():
            tr = sm["tile_reach"]
            st = sm["stop_counts"]
            lines.append(
                f"| {lbl} | {sm['completed_games']}/{sm['planned_games']} | {sm['mean_score']:.1f} | "
                f"{sm['median_score']:.1f} | {sm['max_score']} / {sm['min_score']} | {sm['mean_steps']:.1f} | "
                f"{tr['128']}/{tr['256']}/{tr['512']}/{tr['1024']}/{tr['2048']} | "
                f"{st['natural_terminal']}/{st['target_2048']}/{st['cap_5000']}/{st['exception']} | "
                f"{sm['timing']['wall_seconds']:.1f} |"
            )
        lines.append("")
        lines.append("### 3.2 配对对照（含 10,000 次按种子 bootstrap 95% 区间）")
        lines.append("")
        lines.append("| 配对 | 候选均分 vs 参考均分 | 均分差 (相对%) | 中位数差 | 胜/负/平 | 95% Bootstrap CI | 区间跨零 |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- | --- |")
        for pname, p in games_comp["paired_comparisons"].items():
            ci = p["paired_bootstrap_score_diff"]
            lines.append(
                f"| `{pname}` | {p['cand_mean_score']:.1f} vs {p['ref_mean_score']:.1f} | "
                f"{ci['mean_diff']:+.1f} ({p['relative_mean_score_gain']*100:+.1f}%) | {ci['median_diff']:+.1f} | "
                f"{p['paired_wins']}/{p['paired_losses']}/{p['paired_ties']} | "
                f"[{ci['ci95_low']:+.1f}, {ci['ci95_high']:+.1f}] | {'是' if ci['crosses_zero'] else '否'} |"
            )
        lines.append("")
        lines.append("### 3.3 逐种子成绩表（分数 / 最大块 / 步数 / 终止原因）")
        lines.append("")
        arm_labels = list(games_comp["arm_summaries"].keys())
        lines.append("| 种子 | " + " | ".join(arm_labels) + " |")
        lines.append("| ---: | " + " | ".join("---" for _ in arm_labels) + " |")
        for row in games_comp["per_seed_table"]:
            cells = []
            for lbl in arm_labels:
                c = row[lbl]
                cells.append(f"{c['score']} ({c['max_tile']}, {c['steps']}步, {c['stop_reason']})")
            lines.append(f"| {row['seed']} | " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines.append("未运行（处于训练阶段或短试模式）。")
        lines.append("")

    # Table 4: Resource & Timing Breakdown (Historical vs New)
    lines.append("## 表 4：资源与耗时统计（区分历史父实验耗时、缓存零冷编码复用与本轮新增耗时）")
    lines.append("")
    if cache_sum:
        for sp, info in cache_sum.items():
            lines.append(
                f"- **缓存复用 `{sp}`**：`status={info['status']}`，本轮冷编码耗时 `0.0s`"
                f"（历史冷编码 `{info['historical_cold_encode_seconds']:.1f}s`），"
                f"占用 `{info['total_bytes']/(1024**3):.2f} GiB`（key `{info['cache_key'][:16]}...`）。"
            )
        lines.append("")
    lines.append("| 分支 | 实际微批 | OOM次数 | 父实验训练耗时(s) | 本轮新增训练耗时(s) | 本轮评测耗时(s) | 独立重载耗时(加载+评测 s) | 累计总训练耗时(s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ("H0", "U1"):
        if arm not in new_sum:
            continue
        t = new_sum[arm]["timing"]
        lines.append(
            f"| {arm} | {new_sum[arm]['actual_microbatch']} | {len(new_sum[arm]['oom_events'])} | "
            f"{t['parent_cumulative_train_seconds']:.1f} | {t['new_train_seconds']:.1f} | "
            f"{t['new_eval_seconds']:.1f} | {t['independent_reload_load_seconds']:.1f} + {t['independent_reload_eval_seconds']:.1f} | "
            f"{t['total_cumulative_train_seconds']:.1f} |"
        )
    lines.append("")

    # Top-20 Error Case Summary
    if cases_vs_e15 is not None:
        lines.append(f"## 逐盘错步分析：`U1/{u1_primary_cid}` vs `parent-U1/epoch-015`（完整 512 开发盘）")
        lines.append("")
        lines.append(
            "完整 Top-20 修正与退步详情（含 4×4 盘面、全部动作老师值与各方概率）见 `error-cases-u1-ep30-vs-ep15.json` "
            "及 `error-cases-u1-ep30-vs-h0-ep30.json`。以下列出前 10 条摘要："
        )
        lines.append("")
        for title, bucket in (
            ("### 修正的高代价盘（Top 10 / 共保存 20）", cases_vs_e15["corrected_high_cost"][:10]),
            ("### 新产生的高代价错步（Top 10 / 共保存 20）", cases_vs_e15["regressed_high_cost"][:10]),
        ):
            lines.append(title)
            lines.append("")
            if not bucket:
                lines.append("无。")
            else:
                lines.append("| row_id | stage (max/empty) | best_actions | ep15 act (cost) | ep30 act (cost) | cost_delta |")
                lines.append("| --- | --- | --- | --- | --- | ---: |")
                for c in bucket:
                    lines.append(
                        f"| {c['row_id']} | {c['stage']} ({c['max_tile']}/{c['empty_count']}) | "
                        f"{','.join(c['best_actions'])} | {c['ref_action']} ({c['ref_cost']:.3f}) | "
                        f"{c['cand_action']} ({c['cand_cost']:.3f}) | {c['cost_delta']:+.3f} |"
                    )
            lines.append("")

    # Verification, Discrepancy & Console Acceptance Record
    lines.append("## 恢复校验、历史配置差异、控制台验收与审计")
    lines.append("")
    if res_verif:
        for arm in ("U1", "H0"):
            rv = res_verif.get("arms", {}).get(arm)
            if not rv:
                continue
            sp32 = rv["start_parity_32"]
            cc = rv.get("interrupt_resume_continuity_check")
            disc = rv["parent_config_identity_discrepancy"]
            lines.append(
                f"- **`{arm}` 恢复校验**：源恢复包 SHA-256 `{rv['resume_payload_sha256'][:16]}...` 与 `epoch-015` 导出逐张量一致"
                f"（max diff=`{rv['payload_vs_epoch15_export_max_head_diff']}`）；AdamW 步数 `{rv['optimizer_verification']['state_steps']}`；"
                f"Python/NumPy/CPU/CUDA RNG 全部恢复；固定 32 盘启动核对 `max_prob_diff={sp32['max_abs_prob_diff']:.2e}`、"
                f"`flips={sp32['argmax_flips']}`；首步 `t=18751` 学习率连续（未重启）；"
                + (
                    f"中断恢复连续性检查（18751→18752→save→reload→18753）`max_weight_diff={cc['max_abs_weight_diff_after_step_18753']:.2e}`、"
                    f"`max_adam_diff={cc['max_abs_adam_moment_diff_after_step_18753']:.2e}`、`rng_identical={cc['rng_fingerprints_identical']}`。"
                    if cc
                    else ""
                )
            )
            lines.append(
                f"  - 保留历史配置差异：父恢复包与父 summary 中 `config_sha256={disc['historical_config_sha256_in_payload'][:16]}...`，"
                f"当前父盘 `resolved-config.json` 为 `{disc['observed_parent_resolved_config_sha256'][:16]}...`；"
                f"已核实为父实验 `attempt=2` 恢复时重算内存配置时间/代码快照但未覆写磁盘 `resolved-config.json` 所致，数值配方完全一致。"
                f"原父文件只读未改，副本已保存于 `parent-snapshots/`。"
            )
    for arm in ("H0", "U1"):
        if arm in new_sum and new_sum[arm].get("independent_reload_full512"):
            rl = new_sum[arm]["independent_reload_full512"]
            lines.append(
                f"- **`{arm}` 第 30 轮独立重载核对（完整 512 盘）**：`passed={rl['passed']}`，"
                f"`max_abs_prob_diff={rl['max_abs_prob_diff_vs_cached_training_path']:.2e}`，`argmax_flips={rl['argmax_flips']}`。"
            )
    if console_acc:
        lines.append(f"- **控制台短试与最终验收**：详情见 `console-acceptance.json`。")
        for k, v in console_acc.items():
            if isinstance(v, (str, bool, int, float)):
                lines.append(f"  - `{k}`: `{v}`")
    if audit:
        lines.append(
            f"- **严格 JSON 与独立指标复算审计（`audit.json`）**：`passed={audit['passed']}`，"
            f"检查 `{audit['strict_json_files_checked']}` 个 JSON、`{audit['strict_jsonl_files_checked']}` 个 JSONL，"
            f"独立复算 `{audit['independent_metric_recomputations']}` 份逐盘预测（最大指标差 `{audit['max_metric_discrepancy']:.2e}`），"
            f"核验 `{audit['gameplay_traces_verified']}` 份整局轨迹，`final_test_seeds_used={audit['final_test_seeds_used']}`。"
        )
    lines.append("")

    report_path = run_root / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return report_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--arms", type=str, default="H0,U1", help="Comma-separated arms to run (H0, U1)")
    parser.add_argument(
        "--stage",
        choices=("verify", "train", "gameplay", "report", "all"),
        default="all",
    )
    parser.add_argument("--short-trial", action="store_true", help="Run fast end-to-end console acceptance short trial")
    parser.add_argument("--short-trial-steps", type=int, default=4)
    parser.add_argument("--short-trial-gameplay-cap", type=int, default=5)
    parser.add_argument("--short-trial-fail-test", action="store_true", help="Emit synthetic error to verify error terminal status")
    parser.add_argument("--skip-continuity-check", action="store_true", help="Skip disposable 3-step interrupt-resume check")
    args = parser.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ("H0", "U1"):
            parser.error(f"Unsupported arm: {a}")

    run_root = args.run_root.resolve()
    parent_root = args.parent_root.resolve()
    tpl_path = args.template.resolve()
    if run_root == parent_root:
        raise ValueError("New continue30 run_root must be independent of parent_root!")

    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))

    with HeadCapacityWatch(run_root) as watch:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        if digest(S0_DIR / "head.pt") != S0_HEAD_SHA256:
            raise ValueError("S0 head.pt SHA-256 mismatch!")

        # Verify parent data SHA-256s (strictly read-only)
        data_sha_verified = {}
        for k, fname in (
            ("train", "train-20000.jsonl"),
            ("fast_dev", "dev-fast-128.jsonl"),
            ("full_dev", "dev-full-512.jsonl"),
            ("historical_dev", "dev-historical-256.jsonl"),
            ("train_probe", "train-probe-128.jsonl"),
        ):
            p = parent_root / "data" / fname
            actual = digest(p)
            exp = tpl["data"][f"{k}_sha256"]
            if actual != exp:
                raise RuntimeError(f"Parent data SHA-256 mismatch for {fname}: {actual} != {exp}")
            data_sha_verified[fname] = actual

        env_info = _collect_environment()
        if not (run_root / "environment.json").is_file():
            write(run_root / "environment.json", env_info)

        hc_dir = Path(__file__).parent
        code_files = [
            *sorted(hc_dir.glob("*.py")),
            hc_dir.parent / "artifacts.py",
            hc_dir.parent / "training_progress.py",
        ]
        code_hashes = snapshot_code(run_root, code_files, " ".join([sys.executable, "-m", "kev2048_release.head_capacity.continue30", *(argv if argv is not None else sys.argv[1:])]))

        seed_iso = _verify_seed_isolation(
            parent_root, tpl["gameplay_diagnostic"]["seeds"], tpl["final_test"]["identity"]
        )

        # Write data/manifest.json referencing read-only parent datasets & isolation proof
        parent_manifest = json.loads((parent_root / "data" / "manifest.json").read_text(encoding="utf-8"))
        (run_root / "data").mkdir(parents=True, exist_ok=True)
        if not (run_root / "data" / "manifest.json").is_file():
            write(
                run_root / "data" / "manifest.json",
                {
                    "schema_version": 1,
                    "protocol_id": PROTOCOL_ID,
                    "run_id": run_id,
                    "parent_run_id": tpl["parent_run_id"],
                    "parent_data_root": str(parent_root / "data"),
                    "parent_access": "read_only",
                    "recollect_or_relabel": False,
                    "files_sha256": data_sha_verified,
                    "teacher_identity": parent_manifest["teacher_identity"],
                    "splits": {
                        k: parent_manifest["splits"][k]
                        for k in ("train-20000", "dev-full-512", "dev-fast-128", "dev-historical-256", "train-probe-128")
                    },
                    "seed_isolation": seed_iso,
                    "final_test_seeds_used": 0,
                },
            )

        # Write frozen run-level resolved-config.json & protocol.json before first update (never overwrite!)
        run_cfg_path = run_root / "resolved-config.json"
        if not run_cfg_path.is_file():
            run_resolved = deepcopy(tpl)
            run_resolved["is_template"] = False
            run_resolved["status"] = "short_trial" if args.short_trial else "active"
            run_resolved["run_id"] = run_id
            run_resolved["output_directory"] = str(run_root)
            run_resolved["gameplay_diagnostic"]["seed_isolation_verified_at_execution"] = seed_iso
            run_resolved["execution"] = {
                "entrypoint": "python -m kev2048_release.head_capacity.continue30",
                "command": " ".join([sys.executable, "-m", "kev2048_release.head_capacity.continue30", *(argv if argv is not None else sys.argv[1:])]),
                "arms": arms,
                "stage": args.stage,
                "is_short_trial": args.short_trial,
                "short_trial_steps": args.short_trial_steps if args.short_trial else None,
                "actual_environment": "environment.json",
                "implementation_snapshot": "code-snapshot/snapshot-manifest.json",
                "code_files_and_sha256": code_hashes,
            }
            run_resolved["final_test_seeds_used"] = 0
            run_resolved["execution"]["resolved_config_sha256"] = identity(run_resolved)
            write(run_cfg_path, run_resolved)
        if not (run_root / "protocol.json").is_file():
            write(
                run_root / "protocol.json",
                {
                    "schema_version": 1,
                    "protocol_id": PROTOCOL_ID,
                    "run_id": run_id,
                    "parent_run_id": tpl["parent_run_id"],
                    "plan_path": tpl["plan_path"],
                    "inherited_logging_contract": tpl["inherited_logging_contract"],
                    "primary_checkpoint": PRIMARY_CHECKPOINT,
                    "milestone_epochs": list(MILESTONE_EPOCHS),
                    "quality_early_stopping": False,
                    "select_primary_on_full_dev": False,
                    "final_test_seeds_used": 0,
                },
            )

        if args.short_trial_fail_test:
            watch.emit("resume_verification", "running", stage="synthetic_error_test")
            raise RuntimeError("synthetic_console_error_check: verifying error terminal status in workbench")

        # Load parent datasets & S0 references (read-only)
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

        caches, cache_summary = _open_verified_caches(tpl, parent_root, watch=watch)
        write(run_root / "cache-reuse-summary.json", cache_summary)

        try:
            # Stage 1: Resume verification (both requested arms)
            verif_path = run_root / "resume-verification.json"
            if verif_path.is_file():
                verif_all = json.loads(verif_path.read_text(encoding="utf-8"))
            else:
                verif_all = {
                    "schema_version": 1,
                    "protocol_id": PROTOCOL_ID,
                    "run_id": run_id,
                    "parent_run_id": tpl["parent_run_id"],
                    "seed_isolation": seed_iso,
                    "cache_reuse": cache_summary,
                    "arms": {},
                    "final_test_seeds_used": 0,
                }
            for arm in arms:
                if arm not in verif_all["arms"]:
                    verif_all["arms"][arm] = _verify_parent_and_arm_resume(
                        arm=arm,
                        tpl=tpl,
                        parent_root=parent_root,
                        run_root=run_root,
                        dev_full_rows=dev_full_rows,
                        dev_full_cache=caches["dev_full"],
                        train_rows=train_rows,
                        train_cache=caches["train"],
                        run_continuity_check=(not args.skip_continuity_check),
                        watch=watch,
                    )
                    write(verif_path, verif_all)

            if args.stage == "verify":
                write_artifacts_sha256(run_root)
                return

            # Stage 2: Fixed-endpoint continuation training (epochs 16-30)
            if args.stage in ("train", "all"):
                for arm in arms:
                    _run_arm_continue30(
                        arm=arm,
                        tpl=tpl,
                        parent_root=parent_root,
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
                        resume_verif=verif_all["arms"][arm],
                        short_trial_steps=(args.short_trial_steps if args.short_trial else None),
                        watch=watch,
                    )
        finally:
            for c in caches.values():
                c.close()

        # Stage 3: 4-arm 10-seed diagnostic gameplay
        if args.stage in ("gameplay", "all"):
            if args.short_trial:
                st_specs = [
                    ("S0", S0_DIR.resolve()),
                    ("new-H0-epoch-016", (run_root / "H0" / f"n-{SCALE_N}" / f"seed-{TRAIN_SEED}" / "checkpoints" / "epoch-016").resolve()),
                ]
                st_specs = [(lbl, p) for lbl, p in st_specs if (p / "head.pt").is_file()]
                run_diagnostic_gameplay_4arms(
                    run_root=run_root,
                    run_id=run_id,
                    parent_root=parent_root,
                    tpl=tpl,
                    seed_isolation=seed_iso,
                    seeds=[tpl["gameplay_diagnostic"]["seeds"][0]],
                    cap=args.short_trial_gameplay_cap,
                    arm_specs=st_specs,
                    watch=watch,
                )
            else:
                run_diagnostic_gameplay_4arms(
                    run_root=run_root,
                    run_id=run_id,
                    parent_root=parent_root,
                    tpl=tpl,
                    seed_isolation=seed_iso,
                    watch=watch,
                )

        # Stage 4: Strict JSON audit, REPORT.md, and SHA-256 artifact manifest
        if args.stage in ("report", "all", "train", "gameplay"):
            audit_continue30_run(run_root, parent_root)
            generate_continue30_report(run_root, parent_root)
            write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
