"""Scaled H1 Ablation on canonBL cache: unblocking H1 residual amplitude with frozen Qwen backbone."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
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
from ..artifacts import identity, load_plan
from ..data import digest, read, write
from .cache import FullSequenceCache
from .canonical_d4 import transform_action
from .continue30 import (
    BASE_DIR,
    S0_DIR,
    S0_HEAD_SHA256,
    SCALE_N,
    TRAIN_SEED,
    _collect_environment,
    _restore_rngs,
    _verify_seed_isolation,
)
from .explore_8h import (
    DATASET_ID,
    GAMEPLAY_SCREEN_SEEDS,
    _build_and_verify_s0_head,
    evaluate_extended_dev512,
    safe_trial_label,
)
from .explore_8h_p2 import MIN_FREE_BYTES_STOP, compute_row_objective_p2, lr_multiplier_p2
from .explore_8h_p3 import CONFIRM_SEEDS, FINAL_TEST_IDENTITY
from .explore_ab import (
    ENCODE_BATCH_FAST_FP32,
    INFER_BATCH_GAMEPLAY,
    _arm_stats_from_episodes,
    _check_disk_free,
    _play_arm_over_seeds_ab,
    _verify_and_load_reused_s0_confirm30,
)
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .metrics import evaluate_predictions
from .models import (
    EXPECTED_PARAMS,
    EnhancedPointerHead,
    frozen_parameter_digest,
    load_arm_checkpoint,
    save_arm_checkpoint,
)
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


PROTOCOL_ID = "h1-scaled-ablation-v1"
DEFAULT_AB_ROOT = Path("runs/explore-ab-20261125")
DEFAULT_P3_ROOT = Path("runs/explore8h-p3-20261125")
DEFAULT_PARENT_ROOT = Path("runs/head-capacity-20261124-1812")
OBJECTIVE_CFG: dict[str, Any] = {
    "ce_weight": 0.0,
    "cost_weight": 1.0,
    "quad_cost_weight": 0.0,
    "soft_kl_weight": 1.0,
    "tau": 0.20,
    "s0_kl_weight": 0.25,
    "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
}

SCALED_H1_ARMS: list[dict[str, Any]] = [
    {
        "trial_id": "H1_scaled_a10_6ep",
        "arm": "H1",
        "residual_scale": 10.0,
        "head_lr": 2e-5,
        "new_branch_lr": 3e-4,
        "freeze_head_epochs": 0,
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "description": "Scaled H1 (scale=10.0, branch_lr=3e-4, sep-clip, wd=0 on out_proj), 6 epochs joint",
    },
    {
        "trial_id": "H1_scaled_a20_warmuphead_6ep",
        "arm": "H1",
        "residual_scale": 20.0,
        "head_lr": 2e-5,
        "new_branch_lr": 3e-4,
        "freeze_head_epochs": 1,
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "description": "Scaled H1 (scale=20.0, ep1 head frozen, ep2-6 joint, branch_lr=3e-4, sep-clip, wd=0 on out_proj)",
    },
]


def build_scaled_h1_optimizer_groups(h1_head: EnhancedPointerHead, head_lr: float, new_branch_lr: float) -> dict[str, Any]:
    """Split H1 parameters into head (wd=0.02), new_branch_decay (wd=0.02), and out_proj (wd=0.0)."""
    head_params = list(h1_head.base_parameters())
    branch_decay: list[torch.nn.Parameter] = []
    branch_out: list[torch.nn.Parameter] = []
    branch_frontend: list[torch.nn.Parameter] = []
    for name, param in h1_head.named_parameters():
        if name.startswith("base_head."):
            continue
        if name.startswith("out_proj."):
            branch_out.append(param)
        else:
            branch_decay.append(param)
            branch_frontend.append(param)

    all_branch = branch_decay + branch_out
    total = sum(p.numel() for p in head_params + all_branch)
    if total != EXPECTED_PARAMS["H1"]:
        raise ValueError(f"Unexpected H1 param count {total} != {EXPECTED_PARAMS['H1']}")

    param_groups = [
        {"name": "head", "params": head_params, "lr": float(head_lr), "weight_decay": WEIGHT_DECAY},
        {"name": "new_branch_decay", "params": branch_decay, "lr": float(new_branch_lr), "weight_decay": WEIGHT_DECAY},
        {"name": "new_branch_out_nodecay", "params": branch_out, "lr": float(new_branch_lr), "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups, betas=BETAS, eps=EPS)
    return {
        "optimizer": opt,
        "head_params": head_params,
        "branch_params": all_branch,
        "branch_frontend_params": branch_frontend,
        "branch_out_params": branch_out,
    }


def compute_rms_stats(base_logits: list[torch.Tensor], res_logits: list[torch.Tensor]) -> dict[str, float]:
    """Compute RMS of base logits and effective scaled residual logits over all legal options in a batch."""
    b_flat = torch.cat([t.detach().float().reshape(-1) for t in base_logits])
    r_flat = torch.cat([t.detach().float().reshape(-1) for t in res_logits])
    b_rms = float(torch.sqrt(torch.mean(b_flat * b_flat)).item())
    r_rms = float(torch.sqrt(torch.mean(r_flat * r_flat)).item())
    return {
        "h1_base_logit_rms": b_rms,
        "h1_residual_logit_rms": r_rms,
        "h1_residual_to_base_rms_ratio": float(r_rms / max(b_rms, 1e-12)),
    }


def _apply_freeze_state(
    groups_info: dict[str, Any],
    *,
    freeze_head: bool,
    head_lr: float,
    new_branch_lr: float,
    mult: float,
) -> dict[str, float]:
    opt = groups_info["optimizer"]
    for p in groups_info["head_params"]:
        p.requires_grad_(not freeze_head)
        if freeze_head:
            p.grad = None
    # Group 0 is head; zero LR + weight_decay=0.0 guarantees bit-identical frozen head under AdamW.
    opt.param_groups[0]["lr"] = 0.0 if freeze_head else float(head_lr) * float(mult)
    opt.param_groups[0]["weight_decay"] = 0.0 if freeze_head else WEIGHT_DECAY
    opt.param_groups[1]["lr"] = float(new_branch_lr) * float(mult)
    opt.param_groups[2]["lr"] = float(new_branch_lr) * float(mult)
    return {
        "head": opt.param_groups[0]["lr"],
        "new_branch": opt.param_groups[1]["lr"],
    }


def run_scaled_h1_step(
    *,
    h1_head: EnhancedPointerHead,
    groups_info: dict[str, Any],
    cache: FullSequenceCache,
    rows: list[dict[str, Any]],
    group_indices: list[int],
    optimizer_step: int,
    total_steps: int,
    head_lr: float,
    new_branch_lr: float,
    freeze_head: bool,
    lr_schedule: str,
    s0_head: torch.nn.Module,
    init_snapshots: dict[str, list[torch.Tensor]],
) -> dict[str, Any]:
    """Run one FP32 Scaled-H1 optimizer update with separate head/new_branch gradient clipping."""
    h1_head.train()
    opt = groups_info["optimizer"]
    mult = lr_multiplier_p2(optimizer_step, total_steps, lr_schedule)
    current_lrs = _apply_freeze_state(
        groups_info,
        freeze_head=freeze_head,
        head_lr=head_lr,
        new_branch_lr=new_branch_lr,
        mult=mult,
    )
    opt.zero_grad(set_to_none=True)

    stage_w = OBJECTIVE_CFG["stage_weights"]
    weights = [float(stage_w.get(rows[idx]["stage"], 1.0)) for idx in group_indices]
    total_weight = sum(weights)

    with torch.no_grad():
        s0_feats = cache.load_h0_batch(group_indices, "cuda")
        s0_probs_list = [s0_head(q, k).float().softmax(-1) for q, k in s0_feats]

    h_pad, lengths, dec_idx, opt_idx = cache.load_h1_batch(group_indices, "cuda")
    final_logits, base_logits, res_logits = h1_head.forward_components(h_pad, lengths, dec_idx, opt_idx)

    losses = []
    unweighted_ce_sum = 0.0
    pre_update_logits: list[list[float]] = []
    for idx, z, w, s0_p in zip(group_indices, final_logits, weights, s0_probs_list, strict=True):
        row = rows[idx]
        pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
        l_row = compute_row_objective_p2(z, row, objective_cfg=OBJECTIVE_CFG, s0_probs=s0_p)
        if not bool(torch.isfinite(l_row)):
            raise RuntimeError(f"Nonfinite Scaled H1 objective at step {optimizer_step}, row {row['row_id']}")
        losses.append(w * l_row)
        with torch.no_grad():
            unweighted_ce_sum += float(fit.teacher_loss(z.detach().float(), row).item())

    weighted_sum_t = torch.stack(losses).sum()
    (weighted_sum_t / float(total_weight)).backward()
    weighted_loss_sum = float(weighted_sum_t.detach().item())

    rms_stats = compute_rms_stats(base_logits, res_logits)
    grad_head = _group_grad_norm(groups_info["head_params"]) if not freeze_head else 0.0
    grad_branch = _group_grad_norm(groups_info["branch_params"])
    grad_frontend = _group_grad_norm(groups_info["branch_frontend_params"])
    grad_out = _group_grad_norm(groups_info["branch_out_params"])

    head_clipped = False
    if not freeze_head:
        hn = float(torch.nn.utils.clip_grad_norm_(groups_info["head_params"], GRAD_CLIP, error_if_nonfinite=True).item())
        head_clipped = hn > GRAD_CLIP
    bn = float(torch.nn.utils.clip_grad_norm_(groups_info["branch_params"], GRAD_CLIP, error_if_nonfinite=True).item())
    branch_clipped = bn > GRAD_CLIP

    opt.step()

    delta_norms = {
        "head": _group_delta_norm(groups_info["head_params"], init_snapshots["head"]),
        "new_branch": _group_delta_norm(groups_info["branch_params"], init_snapshots["new_branch"]),
        "new_branch_frontend": _group_delta_norm(groups_info["branch_frontend_params"], init_snapshots["new_branch_frontend"]),
        "new_branch_out_proj": _group_delta_norm(groups_info["branch_out_params"], init_snapshots["new_branch_out_proj"]),
    }
    if freeze_head and delta_norms["head"] != 0.0:
        raise RuntimeError(f"Frozen head moved during warmup step {optimizer_step}: delta={delta_norms['head']}")

    return {
        "optimizer_step": optimizer_step,
        "batch_rows": len(group_indices),
        "batch_weight_sum": total_weight,
        "weighted_loss_sum": weighted_loss_sum,
        "unweighted_ce_sum": unweighted_ce_sum,
        "lr_multiplier": mult,
        "current_lrs": current_lrs,
        "head_frozen": freeze_head,
        "grad_norms_by_group": {
            "head": grad_head,
            "new_branch": grad_branch,
            "new_branch_frontend": grad_frontend,
            "new_branch_out_proj": grad_out,
        },
        "clipped_by_group": {"head": head_clipped, "new_branch": branch_clipped},
        "param_delta_norms_from_init": delta_norms,
        **rms_stats,
        "pre_update_logits": pre_update_logits,
    }


@torch.no_grad()
def predict_h1_cached_with_rms(
    *,
    h1_head: EnhancedPointerHead,
    cache: FullSequenceCache,
    rows: list[dict[str, Any]],
    row_indices: list[int] | None,
    batch_size: int,
    run_id: str,
    checkpoint_id: str,
    split_name: str,
    train_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Predict all rows on a cached FP32 split and compute exact base & effective scaled residual logit RMS."""
    h1_head.eval()
    indices = list(range(len(rows))) if row_indices is None else list(row_indices)
    preds: list[dict[str, Any]] = []
    all_base: list[torch.Tensor] = []
    all_res: list[torch.Tensor] = []
    for start in range(0, len(indices), batch_size):
        sub_idx = indices[start : start + batch_size]
        sub_rows = [rows[start + j] for j in range(len(sub_idx))]
        h_pad, lengths, dec_idx, opt_idx = cache.load_h1_batch(sub_idx, "cuda")
        final_z, base_z, res_z = h1_head.forward_components(h_pad, lengths, dec_idx, opt_idx)
        all_base.extend(base_z)
        all_res.extend(res_z)
        for row, z in zip(sub_rows, final_z, strict=True):
            z_f = z.float().cpu()
            probs = z_f.softmax(-1).tolist()
            moves = row["valid_moves"]
            pred_act = moves[max(range(len(probs)), key=probs.__getitem__)]
            preds.append(
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "arm": "H1",
                    "dataset_id": DATASET_ID,
                    "train_seed": train_seed,
                    "checkpoint_id": checkpoint_id,
                    "split": split_name,
                    "row_id": row["row_id"],
                    "valid_moves": moves,
                    "probabilities": probs,
                    "predicted_action": pred_act,
                    "logits": [float(v) for v in z_f.tolist()],
                }
            )
    return preds, compute_rms_stats(all_base, all_res)


def _s0_backbone_digest() -> str:
    """Compute frozen LM digest of official unmerged S0 so reloaded Scaled-H1 models prove zero backbone drift."""
    reloaded = load_arm_checkpoint(BASE_DIR, S0_DIR, device="cuda", merge_adapter=False)
    try:
        return frozen_parameter_digest(reloaded.model.lm, exclude_names=set())
    finally:
        reloaded.close()


def verify_scaled_h1_independent_reload(
    *,
    ckpt_dir: Path,
    eval_rows: list[dict[str, Any]],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
    expected_residual_scale: float,
    expected_lm_digest: str,
    require_nonzero_residual: bool = True,
    eval_batch_size: int = ENCODE_BATCH_FAST_FP32,
) -> dict[str, Any]:
    """Independently reload H1 checkpoint, verify metadata/scale, frozen backbone digest, & parity."""
    cached_preds = read(cached_preds_path)[: len(eval_rows)]
    t0 = time.perf_counter()
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
    load_sec = time.perf_counter() - t0
    try:
        if reloaded.h1_head is None:
            raise RuntimeError(f"Expected H1 head in {ckpt_dir}")
        loaded_scale = float(reloaded.h1_head.residual_scale)
        if not math.isclose(loaded_scale, expected_residual_scale, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(f"Reloaded residual_scale={loaded_scale} != expected {expected_residual_scale}")
        lm_digest = frozen_parameter_digest(reloaded.model.lm, exclude_names=set())
        if lm_digest != expected_lm_digest:
            raise RuntimeError(f"Frozen backbone digest mismatch: {lm_digest} != {expected_lm_digest}")

        t1 = time.perf_counter()
        live_preds = reloaded.predict_rows(eval_rows, batch_size=eval_batch_size, return_components=True)
        eval_sec = time.perf_counter() - t1
    finally:
        reloaded.close()

    diffs: list[float] = []
    flips: list[str] = []
    flip_details: list[dict[str, Any]] = []
    base_sq = 0.0
    res_sq = 0.0
    cnt = 0
    for row, lp, cp in zip(eval_rows, live_preds, cached_preds, strict=True):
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
        for bv in lp["base_logits"]:
            base_sq += bv * bv
        for rv in lp["residual_logits"]:
            res_sq += rv * rv
        cnt += len(lp["base_logits"])

    max_diff = max(diffs)
    tie_tol = max(2e-5, 2.0 * max_diff)
    non_tie_flips = sum(1 for item in flip_details if item["cached_top2_gap"] > tie_tol)
    base_rms = math.sqrt(base_sq / max(cnt, 1))
    res_rms = math.sqrt(res_sq / max(cnt, 1))
    ratio = res_rms / max(base_rms, 1e-12)

    if require_nonzero_residual and res_rms <= 0.0:
        raise RuntimeError(f"Reloaded H1 residual RMS is zero in {ckpt_dir}")
    passed = (max_diff <= 1e-4) and (non_tie_flips == 0)
    if not passed:
        raise RuntimeError(f"Scaled H1 reload parity failed: max_diff={max_diff}, non_tie_flips={non_tie_flips}")

    res = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_dir": str(ckpt_dir),
        "arm": "H1",
        "residual_scale": loaded_scale,
        "frozen_backbone_sha256": lm_digest,
        "frozen_backbone_matches_s0": True,
        "n_rows": len(eval_rows),
        "eval_batch_size": eval_batch_size,
        "load_seconds": load_sec,
        "eval_seconds": eval_sec,
        "max_abs_prob_diff_vs_cached_training_path": max_diff,
        "mean_abs_prob_diff_vs_cached_training_path": sum(diffs) / len(diffs),
        "argmax_flips": len(flips),
        "non_tie_argmax_flips": non_tie_flips,
        "flip_details": flip_details,
        "h1_reloaded_base_logit_rms": base_rms,
        "h1_reloaded_residual_logit_rms": res_rms,
        "h1_reloaded_residual_to_base_rms_ratio": ratio,
        "passed": passed,
    }
    val_obj = json.loads(validation_json_path.read_text(encoding="utf-8")) if validation_json_path.is_file() else {}
    val_obj[checkpoint_id] = res
    if checkpoint_id.endswith("006") or "final_independent_reload" not in val_obj:
        val_obj["final_independent_reload"] = res
    write(validation_json_path, val_obj)

    if ckpt_manifest_path.is_file():
        cm = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
        for item in cm.get("checkpoints", []):
            if item["checkpoint_id"] == checkpoint_id:
                item["independent_reload_verified"] = True
                item["independent_reload_max_prob_diff"] = max_diff
                item["independent_reload_non_tie_flips"] = non_tie_flips
        write(ckpt_manifest_path, cm)
    return res


def _load_ab_canonical_context(ab_root: Path) -> dict[str, Any]:
    """Load & verify canonicalized datasets, S0 canonical references, and FP32 cache paths from explore-ab."""
    manifest = _strict_parse_json(ab_root / "data" / "manifest.json")
    cache_sum = _strict_parse_json(ab_root / "canon-cache-summary.json")
    data_dir = ab_root / "data"
    hashes = manifest["files_sha256"]
    for fname, exp_sha in hashes.items():
        if digest(data_dir / fname) != exp_sha:
            raise ValueError(f"Canonical dataset hash mismatch for {fname}")

    return {
        "data_manifest": manifest,
        "cache_summary": cache_sum,
        "train_rows": read(data_dir / "canon-train-20000.jsonl"),
        "dev_full_rows": read(data_dir / "canon-dev-full-512.jsonl"),
        "dev_fast_rows": read(data_dir / "canon-dev-fast-128.jsonl"),
        "dev_hist_rows": read(data_dir / "canon-dev-historical-256.jsonl"),
        "probe_rows": read(data_dir / "canon-train-probe-128.jsonl"),
        "dev_fast_indices": list(manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"]),
        "s0_refs": {
            "dev_full": read(ab_root / "s0-canon-dev-full-512-preds.jsonl"),
            "dev_fast": read(ab_root / "s0-canon-dev-fast-128-preds.jsonl"),
            "dev_hist": read(ab_root / "s0-canon-dev-historical-256-preds.jsonl"),
            "train_probe": read(ab_root / "s0-canon-train-probe-128-preds.jsonl"),
        },
    }


def _open_ab_caches(cache_summary: dict[str, Any]) -> dict[str, FullSequenceCache]:
    return {
        key: FullSequenceCache(Path(info["folder"]), expected_key=info["cache_key"])
        for key, info in cache_summary["caches"].items()
    }


def run_scaled_h1_trial(
    *,
    arm_cfg: dict[str, Any],
    ab_ctx: dict[str, Any],
    run_root: Path,
    run_id: str,
    code_hashes: dict[str, str],
    s0_lm_digest: str,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Train one Scaled H1 configuration on cached canonBL h_final with atomic recovery & RMS diagnostics."""
    trial_id = arm_cfg["trial_id"]
    scale = float(arm_cfg["residual_scale"])
    head_lr = float(arm_cfg["head_lr"])
    branch_lr = float(arm_cfg["new_branch_lr"])
    freeze_ep = int(arm_cfg["freeze_head_epochs"])
    target_epochs = int(arm_cfg["epochs"])
    lr_schedule = str(arm_cfg["lr_schedule"])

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
            print(f"[{trial_id}] Already completed; reusing summary.", flush=True)
            return saved

    _check_disk_free(MIN_FREE_BYTES_STOP, f"before Scaled H1 trial {trial_id}")

    train_log = trial_dir / "train.jsonl"
    epochs_log = trial_dir / "epochs.jsonl"
    stdout_log = trial_dir / "stdout.log"

    def _log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    from kev.checkpoint import read_meta

    meta = read_meta(str(S0_DIR.resolve()))
    caches = _open_ab_caches(ab_ctx["cache_summary"])
    try:
        s0_head = _build_and_verify_s0_head(caches["dev_full"], ab_ctx["dev_full_rows"], ab_ctx["s0_refs"]["dev_full"])
        init_seed = TRAIN_SEED + 10000
        h1_head = EnhancedPointerHead(
            base_head=s0_head,
            init_seed=init_seed,
            residual_scale=scale,
        ).to(device="cuda", dtype=torch.float32)

        groups_info = build_scaled_h1_optimizer_groups(h1_head, head_lr=head_lr, new_branch_lr=branch_lr)
        opt = groups_info["optimizer"]
        init_snapshots = {
            "head": [p.detach().cpu().clone() for p in groups_info["head_params"]],
            "new_branch": [p.detach().cpu().clone() for p in groups_info["branch_params"]],
            "new_branch_frontend": [p.detach().cpu().clone() for p in groups_info["branch_frontend_params"]],
            "new_branch_out_proj": [p.detach().cpu().clone() for p in groups_info["branch_out_params"]],
        }

        trial_label = safe_trial_label("H1", trial_id, TRAIN_SEED)
        updates_per_epoch = SCALE_N // EFFECTIVE_BATCH
        total_steps = target_epochs * updates_per_epoch

        cfg_path = trial_dir / "resolved-config.json"
        if cfg_path.is_file():
            resolved_cfg = _strict_parse_json(cfg_path)
        else:
            resolved_cfg = {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "run_id": run_id,
                "trial_id": trial_id,
                "trial_label": trial_label,
                "arm": "H1",
                "dataset_id": "canon-train-20000",
                "scale_n": SCALE_N,
                "train_seed": TRAIN_SEED,
                "init_seed": init_seed,
                "residual_scale": scale,
                "freeze_head_epochs": freeze_ep,
                "objective": OBJECTIVE_CFG,
                "optimization": {
                    "optimizer": "AdamW",
                    "betas": list(BETAS),
                    "eps": EPS,
                    "weight_decay_default": WEIGHT_DECAY,
                    "weight_decay_out_proj": 0.0,
                    "separate_grad_clip_norm": GRAD_CLIP,
                    "base_lrs": {"head": head_lr, "new_branch": branch_lr},
                    "lr_schedule": lr_schedule,
                    "effective_batch_size": EFFECTIVE_BATCH,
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
                "frozen_backbone_sha256": s0_lm_digest,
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
        prev_full_preds: list[dict[str, Any]] = ab_ctx["s0_refs"]["dev_full"]
        resumed_ep_loss_sum = 0.0
        resumed_ep_weight_sum = 0.0
        resumed_ep_seen = 0

        if rec_ptr_path.is_file():
            ptr = _strict_parse_json(rec_ptr_path)
            slot_path = ckpt_dir / ptr["file"]
            if digest(slot_path) != ptr["sha256"]:
                raise RuntimeError(f"{trial_id} recovery SHA-256 mismatch")
            pl = torch.load(slot_path, map_location="cpu", weights_only=False)
            if pl["config_sha256"] != config_sha or pl["trial_id"] != trial_id:
                raise RuntimeError(f"{trial_id} recovery config mismatch")
            h1_head.base_head.load_state_dict(pl["head_state"], strict=True)
            h1_head.load_branch_state_dict(pl["branch_state"])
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
            resumed_ep_seen = int(pl.get("epoch_samples_seen", 0))
            recovery_gen = int(pl["generation"])
            last_recovery_file = slot_path.name
            if epochs_log.is_file():
                existing_eps = [r for r in read(epochs_log) if int(r["optimizer_step"]) <= opt_step]
                _write_jsonl_atomic(epochs_log, existing_eps)
                epoch_records.extend(existing_eps)
                if existing_eps:
                    p512 = pred_dir / f"dev-full-512-{existing_eps[-1]['checkpoint_id']}.jsonl"
                    if p512.is_file():
                        prev_full_preds = read(p512)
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
            _log(f"[{trial_id}] STARTED: {arm_cfg['description']}")

        def _save_recovery(cur_ep: int, cur_off: int, step_n: int, ex_n: int, order_sha: str, ep_ls: float, ep_ws: float, ep_sn: int) -> str:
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
                "head_state": {k: v.detach().cpu().clone() for k, v in h1_head.base_head.state_dict().items()},
                "branch_state": h1_head.branch_state_dict(),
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

        probe_orig_indices = [int(r["orig_train_index"]) for r in ab_ctx["probe_rows"]]
        while epoch <= target_epochs:
            seq = fit.order(SCALE_N, TRAIN_SEED, epoch)
            order_sha = identity(seq)
            freeze_head = epoch <= freeze_ep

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
            win_t0 = time.perf_counter()
            epoch_step = resume_offset // EFFECTIVE_BATCH
            torch.cuda.reset_peak_memory_stats()

            offset = resume_offset
            resume_offset = 0
            while offset < SCALE_N:
                grp = seq[offset : offset + EFFECTIVE_BATCH]
                opt_step += 1
                epoch_step += 1
                t_st0 = time.perf_counter()
                st = run_scaled_h1_step(
                    h1_head=h1_head,
                    groups_info=groups_info,
                    cache=caches["train"],
                    rows=ab_ctx["train_rows"],
                    group_indices=grp,
                    optimizer_step=opt_step,
                    total_steps=total_steps,
                    head_lr=head_lr,
                    new_branch_lr=branch_lr,
                    freeze_head=freeze_head,
                    lr_schedule=lr_schedule,
                    s0_head=s0_head,
                    init_snapshots=init_snapshots,
                )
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

                if watch is not None and (epoch_step <= 3 or epoch_step % 25 == 0 or offset >= SCALE_N):
                    super(HeadCapacityWatch, watch).emit_optimizer(
                        trial=trial_label,
                        epoch=epoch,
                        optimizer_step=epoch_step,
                        steps=updates_per_epoch,
                        mean_training_loss=epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                        samples_seen=offset,
                        batch_rows=[ab_ctx["train_rows"][i] for i in grp],
                        batch_indices=grp,
                        pre_update_logits=st["pre_update_logits"],
                    )

                if opt_step % 250 == 0:
                    last_recovery_file = _save_recovery(
                        epoch, offset, opt_step, examples_seen, order_sha, epoch_loss_sum, epoch_weight_sum, epoch_samples_seen
                    )

                is_epoch_end = offset >= SCALE_N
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
                            "head_frozen": freeze_head,
                            "window_examples": win_examples,
                            "window_objective_mean": win_loss_sum / max(win_wsum, 1e-12),
                            "window_teacher_ce_mean": win_ce_sum / win_examples,
                            "current_lrs": st["current_lrs"],
                            "lr_multiplier": st["lr_multiplier"],
                            "grad_norms_by_group": st["grad_norms_by_group"],
                            "clipped_by_group": st["clipped_by_group"],
                            "h1_base_logit_rms": st["h1_base_logit_rms"],
                            "h1_residual_logit_rms": st["h1_residual_logit_rms"],
                            "h1_residual_to_base_rms_ratio": st["h1_residual_to_base_rms_ratio"],
                            "param_delta_norms_from_init": st["param_delta_norms_from_init"],
                            "window_train_seconds": win_sec,
                            "cumulative_train_seconds": cum_train_sec,
                            "cumulative_eval_seconds": cum_eval_sec,
                            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                            "actual_microbatch": EFFECTIVE_BATCH,
                            "latest_recovery_checkpoint": last_recovery_file,
                            "order_sha256": order_sha,
                        },
                    )
                    win_examples = 0
                    win_wsum = 0.0
                    win_loss_sum = 0.0
                    win_ce_sum = 0.0
                    win_t0 = time.perf_counter()

            last_recovery_file = _save_recovery(epoch + 1, 0, opt_step, examples_seen, order_sha, 0.0, 0.0, 0)

            cid = f"epoch-{epoch:03d}"
            t_ev0 = time.perf_counter()
            full_preds, dev_rms = predict_h1_cached_with_rms(
                h1_head=h1_head,
                cache=caches["dev_full"],
                rows=ab_ctx["dev_full_rows"],
                row_indices=None,
                batch_size=ENCODE_BATCH_FAST_FP32,
                run_id=run_id,
                checkpoint_id=cid,
                split_name="canon_dev_full_512",
                train_seed=TRAIN_SEED,
            )
            fast_preds = [full_preds[i] for i in ab_ctx["dev_fast_indices"]]
            probe_preds, _ = predict_h1_cached_with_rms(
                h1_head=h1_head,
                cache=caches["train"],
                rows=ab_ctx["probe_rows"],
                row_indices=probe_orig_indices,
                batch_size=ENCODE_BATCH_FAST_FP32,
                run_id=run_id,
                checkpoint_id=cid,
                split_name="canon_train_probe_128",
                train_seed=TRAIN_SEED,
            )
            hist_preds = None
            if epoch == target_epochs:
                hist_preds, _ = predict_h1_cached_with_rms(
                    h1_head=h1_head,
                    cache=caches["dev_hist"],
                    rows=ab_ctx["dev_hist_rows"],
                    row_indices=None,
                    batch_size=ENCODE_BATCH_FAST_FP32,
                    run_id=run_id,
                    checkpoint_id=cid,
                    split_name="canon_dev_historical_256",
                    train_seed=TRAIN_SEED,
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
            fast_m = evaluate_predictions(
                ab_ctx["dev_fast_rows"],
                fast_preds,
                ref_predictions=ab_ctx["s0_refs"]["dev_fast"],
                checkpoint_id=cid,
                reference_checkpoint_id="S0_canonBL",
            )
            probe_m = evaluate_predictions(
                ab_ctx["probe_rows"],
                probe_preds,
                ref_predictions=ab_ctx["s0_refs"]["train_probe"],
                checkpoint_id=cid,
                reference_checkpoint_id="S0_canonBL",
            )
            hist_m = (
                evaluate_predictions(
                    ab_ctx["dev_hist_rows"],
                    hist_preds,
                    ref_predictions=ab_ctx["s0_refs"]["dev_hist"],
                    checkpoint_id=cid,
                    reference_checkpoint_id="S0_canonBL",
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

            head_st = {k: v.detach().cpu().clone() for k, v in h1_head.base_head.state_dict().items()}
            ckpt_info = save_arm_checkpoint(
                ckpt_dir / cid,
                "H1",
                meta,
                S0_DIR.resolve(),
                head_state=head_st,
                h1_branch_state=h1_head.branch_state_dict(),
                residual_scale=scale,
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
                    "arm": "H1",
                    "trial_id": trial_id,
                    "residual_scale": scale,
                    "files": ckpt_info["files"],
                }
            )
            if watch is not None:
                super(HeadCapacityWatch, watch).emit_evaluation(
                    trial=trial_label,
                    epoch=epoch,
                    dev_loss=full_m["all"]["mean_cost"],
                    dev_best_rate=full_m["all"]["best_rate"],
                    stage="canon_dev_full_512",
                )

            delta_ep = {
                "head": _group_delta_norm(groups_info["head_params"], init_snapshots["head"]),
                "new_branch": _group_delta_norm(groups_info["branch_params"], init_snapshots["new_branch"]),
                "new_branch_frontend": _group_delta_norm(groups_info["branch_frontend_params"], init_snapshots["new_branch_frontend"]),
                "new_branch_out_proj": _group_delta_norm(groups_info["branch_out_params"], init_snapshots["new_branch_out_proj"]),
            }
            if freeze_head and delta_ep["head"] != 0.0:
                raise RuntimeError(f"Epoch {epoch} head should be frozen but delta={delta_ep['head']}")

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
                "head_frozen": freeze_head,
                "residual_scale": scale,
                "epoch_train_objective_mean": epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                **dev_rms,
                "param_delta_norms_from_init": delta_ep,
                "dev_fast_128": fast_m,
                "dev_full_512": full_m,
                "train_probe_128": probe_m,
                "dev_historical_256": hist_m,
                "cumulative_train_seconds": cum_train_sec,
                "cumulative_eval_seconds": cum_eval_sec,
            }
            _append_jsonl(epochs_log, ep_rec)
            epoch_records.append(ep_rec)

            d5 = full_m["all"]
            _log(
                f"[{trial_id}] ep={epoch}/{target_epochs} (step={opt_step}, head_frozen={freeze_head}): "
                f"cost={d5['mean_cost']:.4f} sev={d5['severe_count']}/416 hit={d5['best_hits']}/512 ({d5['best_rate']:.3f}) "
                f"ce={d5['teacher_ce_mean']:.4f} | base_rms={dev_rms['h1_base_logit_rms']:.2f} "
                f"res_rms={dev_rms['h1_residual_logit_rms']:.3f} ({100.0 * dev_rms['h1_residual_to_base_rms_ratio']:.1f}%)"
            )
            epoch += 1

        write(ckpt_dir / "manifest.json", {"schema_version": 1, "protocol_id": PROTOCOL_ID, "run_id": run_id, "trial_id": trial_id, "checkpoints": ckpt_manifest})

        best_ep = min(
            epoch_records,
            key=lambda r: (r["dev_full_512"]["all"]["mean_cost"], r["dev_full_512"]["all"]["severe_count"], r["optimizer_step"]),
        )
        end_rec = epoch_records[-1]
        summary = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "status": "completed",
            "run_id": run_id,
            "trial_id": trial_id,
            "trial_label": trial_label,
            "arm": "H1",
            "dataset_id": "canon-train-20000",
            "train_seed": TRAIN_SEED,
            "residual_scale": scale,
            "freeze_head_epochs": freeze_ep,
            "completed_epochs": int(end_rec["epoch"]),
            "total_optimizer_updates": opt_step,
            "total_examples_seen": examples_seen,
            "fixed_endpoint_checkpoint": end_rec["checkpoint_id"],
            "fixed_endpoint_dev_full_512": end_rec["dev_full_512"],
            "fixed_endpoint_dev_historical_256": end_rec["dev_historical_256"],
            "fixed_endpoint_rms": {
                "h1_base_logit_rms": end_rec["h1_base_logit_rms"],
                "h1_residual_logit_rms": end_rec["h1_residual_logit_rms"],
                "h1_residual_to_base_rms_ratio": end_rec["h1_residual_to_base_rms_ratio"],
            },
            "supplementary_best_cost_checkpoint": best_ep["checkpoint_id"],
            "supplementary_best_cost_dev_full_512": best_ep["dev_full_512"],
            "supplementary_best_cost_rms": {
                "h1_base_logit_rms": best_ep["h1_base_logit_rms"],
                "h1_residual_logit_rms": best_ep["h1_residual_logit_rms"],
                "h1_residual_to_base_rms_ratio": best_ep["h1_residual_to_base_rms_ratio"],
            },
            "timing": {"cumulative_train_seconds": cum_train_sec, "cumulative_eval_seconds": cum_eval_sec},
            "final_test_seeds_used": 0,
        }
        write(summary_path, summary)
        return summary
    finally:
        for c in caches.values():
            c.close()
        improve_lora._free_cuda()


def run_short_trial_scaled_h1(
    *,
    run_root: Path,
    ab_root: Path,
    run_id: str,
    code_hashes: dict[str, str],
    seed_isolation: dict[str, Any],
    s0_lm_digest: str,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run short verification: step-0 S0 parity, 3 train steps w/ non-zero frontend grads, reload parity, & 2x5 gameplay."""
    ab_ctx = _load_ab_canonical_context(ab_root)
    caches = _open_ab_caches(ab_ctx["cache_summary"])
    from kev.checkpoint import read_meta

    meta = read_meta(str(S0_DIR.resolve()))
    trial_id = "H1_scaled_short"
    tdir = run_root / "trials" / trial_id
    pred_dir = tdir / "predictions"
    ckpt_dir = tdir / "checkpoints" / "step-003"
    pred_dir.mkdir(parents=True, exist_ok=True)
    trial_label = safe_trial_label("H1", trial_id, TRAIN_SEED)

    try:
        s0_head = _build_and_verify_s0_head(caches["dev_full"], ab_ctx["dev_full_rows"], ab_ctx["s0_refs"]["dev_full"])
        h1_head = EnhancedPointerHead(s0_head, init_seed=TRAIN_SEED + 10000, residual_scale=10.0).to(device="cuda", dtype=torch.float32)

        # 1. Step-0 exact parity vs S0_canonBL on first 64 canon_dev_full rows
        step0_preds, step0_rms = predict_h1_cached_with_rms(
            h1_head=h1_head,
            cache=caches["dev_full"],
            rows=ab_ctx["dev_full_rows"][:64],
            row_indices=list(range(64)),
            batch_size=ENCODE_BATCH_FAST_FP32,
            run_id=run_id,
            checkpoint_id="step-000",
            split_name="canon_dev_64",
            train_seed=TRAIN_SEED,
        )
        step0_diff = max(
            max(abs(a - b) for a, b in zip(p["probabilities"], r["probabilities"], strict=True))
            for p, r in zip(step0_preds, ab_ctx["s0_refs"]["dev_full"][:64], strict=True)
        )
        step0_flips = sum(
            1 for p, r in zip(step0_preds, ab_ctx["s0_refs"]["dev_full"][:64], strict=True)
            if p["predicted_action"] != r["predicted_action"]
        )
        if step0_diff > 1e-7 or step0_flips != 0 or step0_rms["h1_residual_logit_rms"] != 0.0:
            raise RuntimeError(f"Step-0 parity failed: diff={step0_diff}, flips={step0_flips}, rms={step0_rms}")

        # 2. Run 3 training steps and verify non-zero frontend grads on steps 2 & 3
        groups_info = build_scaled_h1_optimizer_groups(h1_head, head_lr=2e-5, new_branch_lr=3e-4)
        init_snaps = {
            "head": [p.detach().cpu().clone() for p in groups_info["head_params"]],
            "new_branch": [p.detach().cpu().clone() for p in groups_info["branch_params"]],
            "new_branch_frontend": [p.detach().cpu().clone() for p in groups_info["branch_frontend_params"]],
            "new_branch_out_proj": [p.detach().cpu().clone() for p in groups_info["branch_out_params"]],
        }
        seq = fit.order(SCALE_N, TRAIN_SEED, 1)
        step_logs = []
        l_sum = 0.0
        w_sum = 0.0
        for st_idx in (1, 2, 3):
            grp = seq[(st_idx - 1) * EFFECTIVE_BATCH : st_idx * EFFECTIVE_BATCH]
            st = run_scaled_h1_step(
                h1_head=h1_head,
                groups_info=groups_info,
                cache=caches["train"],
                rows=ab_ctx["train_rows"],
                group_indices=grp,
                optimizer_step=st_idx,
                total_steps=3,
                head_lr=2e-5,
                new_branch_lr=3e-4,
                freeze_head=False,
                lr_schedule="cosine_tail",
                s0_head=s0_head,
                init_snapshots=init_snaps,
            )
            l_sum += st["weighted_loss_sum"]
            w_sum += st["batch_weight_sum"]
            if st_idx >= 2 and (st["grad_norms_by_group"]["new_branch_frontend"] <= 0.0 or st["h1_residual_logit_rms"] <= 0.0):
                raise RuntimeError(f"Short-trial step {st_idx} failed activation check: {st}")
            if watch is not None:
                super(HeadCapacityWatch, watch).emit_optimizer(
                    trial=trial_label,
                    epoch=1,
                    optimizer_step=st_idx,
                    steps=3,
                    mean_training_loss=l_sum / max(w_sum, 1e-12),
                    samples_seen=st_idx * EFFECTIVE_BATCH,
                    batch_rows=[ab_ctx["train_rows"][i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )
            step_logs.append(
                {
                    "step": st_idx,
                    "grad_frontend": st["grad_norms_by_group"]["new_branch_frontend"],
                    "grad_out_proj": st["grad_norms_by_group"]["new_branch_out_proj"],
                    "grad_head": st["grad_norms_by_group"]["head"],
                    "h1_base_logit_rms": st["h1_base_logit_rms"],
                    "h1_residual_logit_rms": st["h1_residual_logit_rms"],
                    "h1_residual_to_base_rms_ratio": st["h1_residual_to_base_rms_ratio"],
                    "delta_frontend": st["param_delta_norms_from_init"]["new_branch_frontend"],
                }
            )

        dev32_preds, dev32_rms = predict_h1_cached_with_rms(
            h1_head=h1_head,
            cache=caches["dev_full"],
            rows=ab_ctx["dev_full_rows"][:32],
            row_indices=list(range(32)),
            batch_size=ENCODE_BATCH_FAST_FP32,
            run_id=run_id,
            checkpoint_id="step-003",
            split_name="canon_dev_32",
            train_seed=TRAIN_SEED,
        )
        _write_jsonl_atomic(pred_dir / "dev-full-512-step-003.jsonl", dev32_preds)
        head_st = {k: v.detach().cpu().clone() for k, v in h1_head.base_head.state_dict().items()}
        save_arm_checkpoint(
            ckpt_dir,
            "H1",
            meta,
            S0_DIR.resolve(),
            head_state=head_st,
            h1_branch_state=h1_head.branch_state_dict(),
            residual_scale=10.0,
            extra_meta={"protocol_id": PROTOCOL_ID, "run_id": run_id, "trial_id": trial_id, "checkpoint_id": "step-003"},
        )
        write(tdir / "checkpoints" / "manifest.json", {"checkpoints": [{"checkpoint_id": "step-003"}]})
        ev32 = evaluate_predictions(ab_ctx["dev_full_rows"][:32], dev32_preds, ref_predictions=ab_ctx["s0_refs"]["dev_full"][:32])
        if watch is not None:
            super(HeadCapacityWatch, watch).emit_evaluation(
                trial=trial_label, epoch=1, dev_loss=ev32["all"]["mean_cost"], dev_best_rate=ev32["all"]["best_rate"], stage="canon_dev_32"
            )
    finally:
        for c in caches.values():
            c.close()
        improve_lora._free_cuda()

    rel32 = verify_scaled_h1_independent_reload(
        ckpt_dir=ckpt_dir,
        eval_rows=ab_ctx["dev_full_rows"][:32],
        cached_preds_path=pred_dir / "dev-full-512-step-003.jsonl",
        validation_json_path=tdir / "validation.json",
        ckpt_manifest_path=tdir / "checkpoints" / "manifest.json",
        checkpoint_id="step-003",
        expected_residual_scale=10.0,
        expected_lm_digest=s0_lm_digest,
        require_nonzero_residual=True,
    )
    smoke_eps = _play_arm_over_seeds_ab(
        arm_label="H1_scaled_short_smoke",
        ckpt_dir=ckpt_dir,
        seeds=CONFIRM_SEEDS[:2],
        games_dir=run_root / "games_smoke",
        run_id=run_id,
        stage_name="h1_scaled_smoke_2x5",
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
        "step0_parity_vs_s0_canonBL": {"n_rows": 64, "max_abs_prob_diff": step0_diff, "flips": step0_flips, **step0_rms},
        "train_steps_3": step_logs,
        "dev32_rms": dev32_rms,
        "reload_32": rel32,
        "smoke_gameplay_episodes": len(smoke_eps),
        "code_hashes": code_hashes,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "short-trial-summary.json", out)
    return out


def _canon_bl_behavior(games_dir: Path, arm_label: str, seeds: list[int]) -> dict[str, Any]:
    ep_map = {
        int(e["seed"]): e
        for e in _strict_parse_jsonl(games_dir / "episodes.jsonl")
        if e["arm_label"] == arm_label
    }
    c_acts: Counter[str] = Counter()
    total = 0
    term_corner = 0
    for s in seeds:
        tp = games_dir / ep_map[s]["trace_rel"]
        lines = read(tp)
        for m in lines:
            tid = int(m.get("d4_transform_id", 0))
            c_acts[transform_action(m["chosen_action"], tid)] += 1
            total += 1
        last = lines[-1]["after_spawn"]
        mx = max(v for r in last for v in r)
        if mx in (last[0][0], last[0][3], last[3][0], last[3][3]):
            term_corner += 1
    return {
        "total_moves": total,
        "canon_bl_direction_pct": {d: round(100.0 * c_acts[d] / max(total, 1), 2) for d in ("up", "down", "left", "right")},
        "canon_bl_down_left_pct": round(100.0 * (c_acts["down"] + c_acts["left"]) / max(total, 1), 2),
        "terminal_corner_count": term_corner,
    }


def _load_verified_ab_arm_episodes(games_dir: Path, arm_label: str, seeds: list[int]) -> list[dict[str, Any]]:
    rcfg = _strict_parse_json(games_dir / "resolved-config.json")
    if rcfg.get("dtype") != "float32" or rcfg.get("final_test_seeds_used") != 0 or rcfg.get("cap") != GAME_CAP:
        raise RuntimeError(f"Invalid reused gameplay config in {games_dir}")
    by_seed = {
        int(e["seed"]): e
        for e in _strict_parse_jsonl(games_dir / "episodes.jsonl")
        if e["arm_label"] == arm_label
    }
    out = []
    for s in seeds:
        e = by_seed.get(s)
        if e is None or e.get("exception") is not None:
            raise RuntimeError(f"Missing reused episode for {arm_label} seed={s}")
        if digest(games_dir / e["trace_rel"]) != e["trace_sha256"]:
            raise RuntimeError(f"Trace SHA mismatch for {arm_label} seed={s}")
        out.append(e)
    return out


def run_scaled_h1_train_and_reloads(
    *,
    run_root: Path,
    run_id: str,
    ab_root: Path,
    code_hashes: dict[str, str],
    s0_lm_digest: str,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run both Scaled H1 arms serially on .cache/head-capacity-canon-bl and reload-verify endpoint + best epoch."""
    ab_ctx = _load_ab_canonical_context(ab_root)
    trial_summaries: dict[str, dict[str, Any]] = {}
    reloads: dict[str, dict[str, Any]] = {}

    for arm_cfg in SCALED_H1_ARMS:
        s = run_scaled_h1_trial(
            arm_cfg=arm_cfg,
            ab_ctx=ab_ctx,
            run_root=run_root,
            run_id=run_id,
            code_hashes=code_hashes,
            s0_lm_digest=s0_lm_digest,
            watch=watch,
        )
        tid = s["trial_id"]
        trial_summaries[tid] = s

        tdir = run_root / "trials" / tid
        cids = [s["fixed_endpoint_checkpoint"]]
        if s["supplementary_best_cost_checkpoint"] != cids[0]:
            cids.append(s["supplementary_best_cost_checkpoint"])
        arm_reloads: dict[str, Any] = {}
        for cid in cids:
            if watch is not None:
                watch.emit("evaluate", "running", trial=s["trial_label"], epoch=s["completed_epochs"], stage=f"reload_{cid}")
            arm_reloads[cid] = verify_scaled_h1_independent_reload(
                ckpt_dir=tdir / "checkpoints" / cid,
                eval_rows=ab_ctx["dev_full_rows"],
                cached_preds_path=tdir / "predictions" / f"dev-full-512-{cid}.jsonl",
                validation_json_path=tdir / "validation.json",
                ckpt_manifest_path=tdir / "checkpoints" / "manifest.json",
                checkpoint_id=cid,
                expected_residual_scale=float(arm_cfg["residual_scale"]),
                expected_lm_digest=s0_lm_digest,
                require_nonzero_residual=True,
            )
        reloads[tid] = arm_reloads

    ordered_arms = sorted(
        trial_summaries.keys(),
        key=lambda t: (
            trial_summaries[t]["fixed_endpoint_dev_full_512"]["all"]["mean_cost"],
            trial_summaries[t]["fixed_endpoint_dev_full_512"]["all"]["severe_count"],
            -trial_summaries[t]["fixed_endpoint_dev_full_512"]["all"]["best_hits"],
        ),
    )
    winner_tid = ordered_arms[0]
    w_sum = trial_summaries[winner_tid]
    ratio = w_sum["fixed_endpoint_rms"]["h1_residual_to_base_rms_ratio"]
    cost = w_sum["fixed_endpoint_dev_full_512"]["all"]["mean_cost"]
    activated_and_healthy = (ratio >= 0.02) and (cost < 0.25)

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "winner_trial_id": winner_tid,
        "activated_and_healthy": activated_and_healthy,
        "trial_summaries": trial_summaries,
        "independent_reloads_512": reloads,
        "final_test_seeds_used": 0,
    }
    write(run_root / "train-summary.json", out)
    if not activated_and_healthy:
        raise RuntimeError(f"Winner {winner_tid} did not meet health gate: ratio={ratio}, cost={cost}")
    return out


def run_scaled_h1_gameplay(
    *,
    run_root: Path,
    run_id: str,
    ab_root: Path,
    p3_root: Path,
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run 30-seed canonBL gameplay for the stronger Scaled H1 arm vs S0, S0_canonBL, and Canon_U1_bal_6ep."""
    tsum = _strict_parse_json(run_root / "train-summary.json")
    winner_tid = tsum["winner_trial_id"]
    if not tsum["activated_and_healthy"]:
        raise RuntimeError(f"Cannot run gameplay on unhealthy Scaled H1 arm {winner_tid}")

    win_sum = tsum["trial_summaries"][winner_tid]
    cid = win_sum["fixed_endpoint_checkpoint"]
    ckpt_dir = run_root / "trials" / winner_tid / "checkpoints" / cid

    games_dir = run_root / "games_30seeds"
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
            "winner_trial_id": winner_tid,
            "checkpoint_id": cid,
            "residual_scale": win_sum["residual_scale"],
            "final_test_seeds_used": 0,
        },
    )

    h1_eps = _play_arm_over_seeds_ab(
        arm_label=winner_tid,
        ckpt_dir=ckpt_dir,
        seeds=CONFIRM_SEEDS,
        games_dir=games_dir,
        run_id=run_id,
        stage_name=f"scaledH1_{winner_tid}",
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

    stats = {
        winner_tid: {
            **_arm_stats_from_episodes(h1_eps, games_dir),
            "canon_bl_behavior": _canon_bl_behavior(games_dir, winner_tid, CONFIRM_SEEDS),
        },
        "S0_reused": _arm_stats_from_episodes(s0_eps, p3_root / "games_confirm30"),
        "S0_canonBL_reused": {
            **_arm_stats_from_episodes(s0_bl_eps, ab_root / "games_planA"),
            "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planA", "S0_canonBL", CONFIRM_SEEDS),
        },
        "Canon_U1_bal_6ep_reused": {
            **_arm_stats_from_episodes(u1_eps, ab_root / "games_planB"),
            "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planB", "Canon_U1_bal_6ep", CONFIRM_SEEDS),
        },
        "Rep_s96730101_canonBL_reused": {
            **_arm_stats_from_episodes(rep_bl_eps, ab_root / "games_planA"),
            "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planA", "Rep_s96730101_canonBL", CONFIRM_SEEDS),
        },
    }

    paired = {
        f"{winner_tid}_vs_S0": _summarize_cohort(h1_eps, s0_eps, f"{winner_tid}_vs_S0"),
        f"{winner_tid}_vs_S0_canonBL": _summarize_cohort(h1_eps, s0_bl_eps, f"{winner_tid}_vs_S0_canonBL"),
        f"{winner_tid}_vs_Canon_U1_bal_6ep": _summarize_cohort(h1_eps, u1_eps, f"{winner_tid}_vs_Canon_U1_bal_6ep"),
        f"{winner_tid}_vs_Rep_canonBL": _summarize_cohort(h1_eps, rep_bl_eps, f"{winner_tid}_vs_Rep_canonBL"),
    }

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "winner_trial_id": winner_tid,
        "checkpoint_id": cid,
        "residual_scale": win_sum["residual_scale"],
        "n_seeds": len(CONFIRM_SEEDS),
        "seeds": CONFIRM_SEEDS,
        "arm_stats": stats,
        "paired_comparisons": paired,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "gameplay-summary.json", out)
    return out


def run_scaled_h1_audit(*, run_root: Path, ab_root: Path, out_path: Path) -> dict[str, Any]:
    """Audit all JSON/JSONL, recompute canon-dev-full-512 metrics, verify all traces, and confirm final_test=0."""
    dev_rows = _strict_parse_jsonl(ab_root / "data" / "canon-dev-full-512.jsonl")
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
            errors.append(f"Non-zero final_test_seeds_used in {p}: {obj['final_test_seeds_used']}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    trials_dir = run_root / "trials"
    if trials_dir.is_dir():
        for sp in sorted(trials_dir.glob("*/summary.json")):
            s = _strict_parse_json(sp)
            cid = s["fixed_endpoint_checkpoint"]
            pred_path = sp.parent / "predictions" / f"dev-full-512-{cid}.jsonl"
            if not pred_path.is_file():
                errors.append(f"Missing prediction file {pred_path}")
                continue
            preds = _strict_parse_jsonl(pred_path)
            recomp = evaluate_predictions(dev_rows, preds)
            logged = s["fixed_endpoint_dev_full_512"]["all"]
            for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
                d = abs(float(recomp["all"][k]) - float(logged[k]))
                max_diff = max(max_diff, d)
                if d > 1e-8:
                    errors.append(f"Metric mismatch ({k}) in {sp}: diff={d}")
            if recomp["all"]["severe_count"] != logged["severe_count"] or recomp["all"]["best_hits"] != logged["best_hits"]:
                errors.append(f"Count mismatch in {sp}")
            recomp_cnt += 1

    for ep_file in sorted(run_root.glob("games*/episodes.jsonl")):
        gdir = ep_file.parent
        for rec in _strict_parse_jsonl(ep_file):
            if rec.get("exception") is not None:
                errors.append(f"Gameplay exception in {ep_file}: {rec['exception']}")
                continue
            tpath = gdir / rec["trace_rel"]
            if not tpath.is_file() or digest(tpath) != rec["trace_sha256"]:
                errors.append(f"Trace missing or SHA mismatch: {tpath}")
                continue
            traces_cnt += 1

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
        "independent_canon_dev512_recomputations": recomp_cnt,
        "max_metric_discrepancy": max_diff,
        "gameplay_traces_verified": traces_cnt,
        "final_test_seeds_used": 0,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    write(out_path, audit)
    if not audit["passed"]:
        raise RuntimeError(f"Audit FAILED: {errors[:5]}")
    return audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ab-root", type=Path, default=DEFAULT_AB_ROOT)
    parser.add_argument("--p3-root", type=Path, default=DEFAULT_P3_ROOT)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--mode", choices=("short-trial", "train", "gameplay", "audit", "all"), default="all")
    args = parser.parse_args(argv)

    run_root = args.run_root.resolve()
    ab_root = args.ab_root.resolve()
    p3_root = args.p3_root.resolve()
    parent_root = args.parent_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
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
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.h1_scaled_ablation", *(argv if argv is not None else sys.argv[1:])]),
        )
        seed_iso = _verify_seed_isolation(
            parent_root,
            CONFIRM_SEEDS + GAMEPLAY_SCREEN_SEEDS,
            FINAL_TEST_IDENTITY,
        )
        s0_lm_digest = _s0_backbone_digest() if args.mode in ("short-trial", "train", "all") else ""

        if args.mode == "short-trial":
            run_short_trial_scaled_h1(
                run_root=run_root,
                ab_root=ab_root,
                run_id=run_id,
                code_hashes=code_hashes,
                seed_isolation=seed_iso,
                s0_lm_digest=s0_lm_digest,
                watch=watch,
            )
        if args.mode in ("train", "all"):
            run_scaled_h1_train_and_reloads(
                run_root=run_root,
                run_id=run_id,
                ab_root=ab_root,
                code_hashes=code_hashes,
                s0_lm_digest=s0_lm_digest,
                watch=watch,
            )
        if args.mode in ("gameplay", "all"):
            run_scaled_h1_gameplay(
                run_root=run_root,
                run_id=run_id,
                ab_root=ab_root,
                p3_root=p3_root,
                seed_isolation=seed_iso,
                watch=watch,
            )
        if args.mode in ("audit", "all"):
            ares = run_scaled_h1_audit(run_root=run_root, ab_root=ab_root, out_path=run_root / "audit.json")
            print(
                f"[h1-scaled-audit] PASSED: json={ares['strict_json_files_checked']} "
                f"jsonl={ares['strict_jsonl_files_checked']} traces={ares['gameplay_traces_verified']} "
                f"recomp={ares['independent_canon_dev512_recomputations']} max_diff={ares['max_metric_discrepancy']:.2e}",
                flush=True,
            )
        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
