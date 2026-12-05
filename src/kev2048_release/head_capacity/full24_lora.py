"""Route 1: Full 24-layer official LoRA (0-23) + PointerHead blind-play pilot on canonBL."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time
import sys
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan
from ..assets import FILES
from ..data import digest, read, write
from .cache import FullSequenceCache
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
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP, compute_row_objective_p2, lr_multiplier_p2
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
from .gameplay_eval import GAME_CAP, STOP_ON_TARGET, _summarize_cohort
from .h1_scaled_ablation import (
    DEFAULT_AB_ROOT,
    DEFAULT_P3_ROOT,
    DEFAULT_PARENT_ROOT,
    OBJECTIVE_CFG,
    _canon_bl_behavior,
    _load_ab_canonical_context,
    _load_verified_ab_arm_episodes,
    _open_ab_caches,
)
from .metrics import evaluate_predictions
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


PROTOCOL_ID = "full24-lora-canonbl-v1"
TRIAL_ID = "Full24_LoRA_bal_2ep"
ARM_NAME = "Full24_LoRA"
HEAD_LR = 2e-5
ADAPTER_LR = 5e-6
TARGET_EPOCHS = 2
LR_SCHEDULE = "cosine_tail"
VALID_LR_SCHEDULES = ("inv_sqrt", "cosine_tail", "warmup_cosine")
RECOVERY_INTERVAL_STEPS = 100
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def lr_multiplier_full24(optimizer_step: int, total_steps: int, schedule: str = LR_SCHEDULE) -> float:
    """Learning rate multiplier supporting warmup_cosine or delegating to lr_multiplier_p2."""
    if schedule == "warmup_cosine":
        w = min(50, max(1, total_steps // 20))
        if optimizer_step <= w:
            return 0.1 + 0.9 * (optimizer_step / w)
        progress = min(1.0, (optimizer_step - w) / max(1, total_steps - w))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_multiplier_p2(optimizer_step, total_steps, schedule)


def _resolve_init_ckpt(init_ckpt: Path | None) -> tuple[Path, dict[str, str]]:
    """Resolve initialization checkpoint directory and hash head/adapter files."""
    resolved = (S0_DIR if init_ckpt is None else init_ckpt).resolve()
    required = ("head.pt", "adapter_model.safetensors")
    hashes: dict[str, str] = {}
    for fname in required:
        fp = resolved / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing {fname} in init checkpoint: {resolved}")
        hashes[fname] = digest(fp)
    return resolved, hashes


def classify_lora_band(param_name: str) -> str:
    """Classify an adapter parameter name into diagnostic layer band (0-11, 12-19, or 20-23)."""
    m = _LAYER_RE.search(param_name)
    if m is None:
        raise ValueError(f"Could not extract layer index from adapter parameter: {param_name}")
    idx = int(m.group(1))
    if 0 <= idx <= 11:
        return "layers_0_11"
    if 12 <= idx <= 19:
        return "layers_12_19"
    if 20 <= idx <= 23:
        return "layers_20_23"
    raise ValueError(f"Unexpected Qwen layer index {idx} in {param_name}")


def _partition_trainable_parameters(model) -> dict[str, Any]:
    head_named = [("head." + n, p) for n, p in model.head.named_parameters()]
    adapter_named = [
        ("lm." + n, p) for n, p in model.lm.named_parameters() if improve_lora._adapter_parameter(n)
    ]
    bands: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "layers_0_11": [],
        "layers_12_19": [],
        "layers_20_23": [],
    }
    for name, p in adapter_named:
        bands[classify_lora_band(name)].append((name, p))

    return {
        "head_named": head_named,
        "adapter_named": adapter_named,
        "head_params": [p for _, p in head_named],
        "adapter_params": [p for _, p in adapter_named],
        "bands": bands,
        "param_manifest": {
            "head_params": sum(p.numel() for _, p in head_named),
            "adapter_params_total": sum(p.numel() for _, p in adapter_named),
            "total_trainable_params": sum(p.numel() for _, p in head_named + adapter_named),
            "bands": {k: sum(p.numel() for _, p in items) for k, items in bands.items()},
        },
    }


def save_full24_lora_checkpoint(
    folder: Path,
    model,
    meta,
    initial_dir: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a native Kev checkpoint with updated 24-layer LoRA adapter & PointerHead."""
    from kev.checkpoint import write_meta
    from safetensors.torch import load_file, save_file

    folder = Path(folder)
    tmp = folder.parent / (folder.name + ".pending")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        if name != "adapter_model.safetensors":
            shutil.copyfile(initial_dir / name, tmp / name)

    adapter_state = improve_lora._adapter_state(model)
    adapter_path = tmp / "adapter_model.safetensors"
    save_file(adapter_state, adapter_path, metadata={"format": "pt"})
    if not improve_lora._same_state(adapter_state, load_file(adapter_path)):
        raise ValueError("Saved 24-layer LoRA state differs from in-memory adapter")

    hc_meta: dict[str, Any] = {
        "arm": "H0",
        "loader_version": 0,
        "head_type": "pointer_head_v1",
        "full24_lora": True,
        "adapter_sha256": digest(adapter_path),
        **(extra_meta or {}),
    }
    saved = replace(
        meta,
        head=improve_lora._head_state(model),
        temperature=1.0,
        extra={**meta.extra, "head_capacity": hc_meta},
    )
    write_meta(str(tmp), saved)

    if folder.exists():
        shutil.rmtree(folder)
    for delay in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        try:
            tmp.rename(folder)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    else:
        tmp.rename(folder)

    files_sha = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    return {"path": str(folder), "files": files_sha}


@torch.no_grad()
def _evaluate_live_split(
    model,
    tok,
    rows: list[dict[str, Any]],
    *,
    encoded: list[dict] | None = None,
    batch_size: int = ENCODE_BATCH_FAST_FP32,
    run_id: str,
    checkpoint_id: str,
    split_name: str,
) -> list[dict[str, Any]]:
    was_training = model.training
    model.eval()
    try:
        encs = [native.record(tok, model, r) for r in rows] if encoded is None else encoded
        preds: list[dict[str, Any]] = []
        for start in range(0, len(rows), batch_size):
            sub_rows = rows[start : start + batch_size]
            sub_encs = encs[start : start + batch_size]
            zs = fit.live_logits(model, sub_encs)
            for row, z in zip(sub_rows, zs, strict=True):
                zf = z.float().cpu()
                probs = zf.softmax(-1).tolist()
                moves = row["valid_moves"]
                pred_act = moves[max(range(len(probs)), key=probs.__getitem__)]
                preds.append(
                    {
                        "schema_version": 1,
                        "run_id": run_id,
                        "arm": ARM_NAME,
                        "dataset_id": DATASET_ID,
                        "train_seed": TRAIN_SEED,
                        "checkpoint_id": checkpoint_id,
                        "split": split_name,
                        "row_id": row["row_id"],
                        "valid_moves": moves,
                        "probabilities": probs,
                        "predicted_action": pred_act,
                        "logits": [float(v) for v in zf.tolist()],
                    }
                )
        return preds
    finally:
        if was_training:
            fit.no_dropout(model)


def _run_full24_step(
    *,
    model,
    opt: torch.optim.Optimizer,
    parts: dict[str, Any],
    init_snaps: dict[str, list[torch.Tensor]],
    train_cache: FullSequenceCache,
    train_rows: list[dict[str, Any]],
    train_encoded: list[dict],
    s0_head: torch.nn.Module,
    group_indices: list[int],
    microbatch: int,
    optimizer_step: int,
    total_steps: int,
    head_lr: float = HEAD_LR,
    adapter_lr: float = ADAPTER_LR,
    lr_schedule: str = LR_SCHEDULE,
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

        with torch.no_grad():
            s0_feats = train_cache.load_h0_batch(sub, "cuda")
            s0_probs_list = [s0_head(q, k).float().softmax(-1) for q, k in s0_feats]

        sub_enc = [train_encoded[i] for i in sub]
        logits = fit.live_logits(model, sub_enc)
        losses = []
        for idx, z, w, s0_p in zip(sub, logits, sub_w, s0_probs_list, strict=True):
            row = train_rows[idx]
            pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
            l_row = compute_row_objective_p2(z, row, objective_cfg=OBJECTIVE_CFG, s0_probs=s0_p)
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


def verify_full24_independent_reload(
    *,
    ckpt_dir: Path,
    eval_rows: list[dict[str, Any]],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
    expected_base_digest: str,
    eval_batch_size: int = ENCODE_BATCH_FAST_FP32,
    endpoint_checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Verify reloaded unmerged AND merged FP32 parity plus frozen base parameter SHA-256."""
    ref_preds = read(cached_preds_path)[: len(eval_rows)]
    t0 = time.perf_counter()
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
    load_sec = time.perf_counter() - t0
    try:
        actual_base_digest = improve_lora._base_digest(reloaded.model)
        if actual_base_digest != expected_base_digest:
            raise RuntimeError(f"Frozen Qwen base digest changed: {actual_base_digest} != {expected_base_digest}")
        t1 = time.perf_counter()
        live_unmerged = reloaded.predict_rows(eval_rows, batch_size=eval_batch_size)
        eval_sec = time.perf_counter() - t1

        parity_n = min(64, len(eval_rows))
        merged_applied = _merge_reloaded_for_fast_fp32_inference(reloaded)
        live_merged = reloaded.predict_rows(eval_rows[:parity_n], batch_size=eval_batch_size) if merged_applied else []
    finally:
        reloaded.close()

    diffs: list[float] = []
    flips: list[str] = []
    flip_details: list[dict[str, Any]] = []
    for row, lp, cp in zip(eval_rows, live_unmerged, ref_preds, strict=True):
        d = max(abs(a - b) for a, b in zip(lp["probabilities"], cp["probabilities"], strict=True))
        diffs.append(d)
        if lp["predicted"] != cp["predicted_action"]:
            sp = sorted(cp["probabilities"], reverse=True)
            gap = float(sp[0] - sp[1]) if len(sp) > 1 else 1.0
            flips.append(row["row_id"])
            flip_details.append({"row_id": row["row_id"], "cached": cp["predicted_action"], "live": lp["predicted"], "gap": gap, "diff": d})

    max_diff = max(diffs)
    tie_tol = max(2e-5, 2.0 * max_diff)
    non_tie_flips = sum(1 for f in flip_details if f["gap"] > tie_tol)

    merged_diffs = [
        max(abs(a - b) for a, b in zip(mp["probabilities"], up["probabilities"], strict=True))
        for mp, up in zip(live_merged, live_unmerged[:parity_n], strict=True)
    ]
    merged_flips = sum(
        1 for mp, up in zip(live_merged, live_unmerged[:parity_n], strict=True) if mp["predicted"] != up["predicted"]
    )
    merged_max_diff = max(merged_diffs) if merged_diffs else 0.0

    passed = (max_diff <= 1e-4) and (non_tie_flips == 0) and (merged_max_diff <= 1e-4)
    if not passed:
        raise RuntimeError(f"Full24_LoRA reload parity failed: max_diff={max_diff}, non_tie={non_tie_flips}, merged_diff={merged_max_diff}")

    res = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_dir": str(ckpt_dir),
        "n_rows": len(eval_rows),
        "eval_batch_size": eval_batch_size,
        "frozen_base_sha256": actual_base_digest,
        "frozen_base_matches_s0": True,
        "load_seconds": load_sec,
        "eval_seconds": eval_sec,
        "max_abs_prob_diff_unmerged": max_diff,
        "mean_abs_prob_diff_unmerged": sum(diffs) / len(diffs),
        "argmax_flips_unmerged": len(flips),
        "non_tie_argmax_flips_unmerged": non_tie_flips,
        "merged_parity_rows": parity_n,
        "merged_vs_unmerged_max_prob_diff": merged_max_diff,
        "merged_vs_unmerged_argmax_flips": merged_flips,
        "passed": True,
    }
    val_obj = json.loads(validation_json_path.read_text(encoding="utf-8")) if validation_json_path.is_file() else {}
    val_obj[checkpoint_id] = res
    end_cid = endpoint_checkpoint_id or f"epoch-{TARGET_EPOCHS:03d}"
    if checkpoint_id == end_cid or "final_independent_reload" not in val_obj:
        val_obj["final_independent_reload"] = res
    write(validation_json_path, val_obj)

    if ckpt_manifest_path.is_file():
        cm = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
        for item in cm.get("checkpoints", []):
            if item["checkpoint_id"] == checkpoint_id:
                item["independent_reload_verified"] = True
                item["independent_reload_max_prob_diff"] = max_diff
        write(ckpt_manifest_path, cm)
    return res


def run_short_trial_full24(
    *,
    run_root: Path,
    ab_root: Path,
    run_id: str,
    code_hashes: dict[str, str],
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
    init_ckpt: Path | None = None,
    init_ref_preds_path: Path | None = None,
    trial_id: str = TRIAL_ID,
    start_epoch_index: int = 1,
    head_lr: float = HEAD_LR,
    adapter_lr: float = ADAPTER_LR,
    lr_schedule: str = LR_SCHEDULE,
) -> dict[str, Any]:
    """Run short verification: step-0 live parity vs init_ckpt, 2 steps + recovery reload -> step 3, all bands >0, reload, 2x5 gameplay."""
    ab_ctx = _load_ab_canonical_context(ab_root)
    caches = _open_ab_caches(ab_ctx["cache_summary"])
    short_trial_id = f"{trial_id}_short" if trial_id != TRIAL_ID else "Full24_LoRA_short"
    tdir = run_root / "trials" / short_trial_id
    ckpt_dir = tdir / "checkpoints"
    pred_dir = tdir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    trial_label = safe_trial_label(ARM_NAME, short_trial_id, TRAIN_SEED)

    resolved_init_ckpt, init_ckpt_hashes = _resolve_init_ckpt(init_ckpt)
    step0_refs = read(init_ref_preds_path.resolve()) if init_ref_preds_path is not None else ab_ctx["s0_refs"]["dev_full"]

    tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
    try:
        fit.no_dropout(model)
        base_digest0 = improve_lora._base_digest(model)
        s0_head = _build_and_verify_s0_head(caches["dev_full"], ab_ctx["dev_full_rows"], ab_ctx["s0_refs"]["dev_full"])

        # Step-0 parity on first 32 canon_dev_full rows
        dev32 = ab_ctx["dev_full_rows"][:32]
        step0_preds = _evaluate_live_split(
            model, tok, dev32, batch_size=ENCODE_BATCH_FAST_FP32, run_id=run_id, checkpoint_id="step-000", split_name="canon_dev_32"
        )
        step0_diff = max(
            max(abs(a - b) for a, b in zip(p["probabilities"], r["probabilities"], strict=True))
            for p, r in zip(step0_preds, step0_refs[:32], strict=True)
        )
        step0_flips = sum(
            1 for p, r in zip(step0_preds, step0_refs[:32], strict=True)
            if p["predicted_action"] != r["predicted_action"]
        )
        if step0_diff > 1e-5 or step0_flips != 0:
            raise RuntimeError(f"Full24_LoRA step-0 parity failed: diff={step0_diff}, flips={step0_flips}")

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

        seq = fit.order(SCALE_N, TRAIN_SEED, start_epoch_index)
        sub_indices_all = seq[: 3 * EFFECTIVE_BATCH]
        train_enc_subset = {i: native.record(tok, model, ab_ctx["train_rows"][i]) for i in sub_indices_all}

        step_logs = []
        loss_sum = 0.0
        w_sum = 0.0
        torch.manual_seed(TRAIN_SEED + start_epoch_index)
        for st_idx in (1, 2):
            grp = seq[(st_idx - 1) * EFFECTIVE_BATCH : st_idx * EFFECTIVE_BATCH]
            st = _run_full24_step(
                model=model,
                opt=opt,
                parts=parts,
                init_snaps=init_snaps,
                train_cache=caches["train"],
                train_rows=ab_ctx["train_rows"],
                train_encoded=train_enc_subset,  # dict lookup works seamlessly with train_encoded[i]
                s0_head=s0_head,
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
                    epoch=start_epoch_index,
                    optimizer_step=st_idx,
                    steps=3,
                    mean_training_loss=loss_sum / max(w_sum, 1e-12),
                    samples_seen=st_idx * EFFECTIVE_BATCH,
                    batch_rows=[ab_ctx["train_rows"][i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )
            step_logs.append({"step": st_idx, "grad_norms": st["grad_norms_by_group"], "deltas": st["delta_norms_from_init"]})

        # Save recovery at step 2 and reload into fresh optimizer/model state to verify resume consistency
        from peft import set_peft_model_state_dict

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
        st3 = _run_full24_step(
            model=model,
            opt=opt,
            parts=parts,
            init_snaps=init_snaps,
            train_cache=caches["train"],
            train_rows=ab_ctx["train_rows"],
            train_encoded=train_enc_subset,
            s0_head=s0_head,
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
            raise RuntimeError("Frozen base digest changed during short-trial steps!")

        loss_sum += st3["weighted_loss_sum"]
        w_sum += st3["batch_weight_sum"]
        if watch is not None:
            super(HeadCapacityWatch, watch).emit_optimizer(
                trial=trial_label,
                epoch=start_epoch_index,
                optimizer_step=3,
                steps=3,
                mean_training_loss=loss_sum / max(w_sum, 1e-12),
                samples_seen=3 * EFFECTIVE_BATCH,
                batch_rows=[ab_ctx["train_rows"][i] for i in grp3],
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
                trial=trial_label, epoch=start_epoch_index, dev_loss=ev32["all"]["mean_cost"], dev_best_rate=ev32["all"]["best_rate"], stage="canon_dev_32"
            )
        step3_ckpt = ckpt_dir / "step-003"
        save_full24_lora_checkpoint(step3_ckpt, model, meta, resolved_init_ckpt, {"checkpoint_id": "step-003", "optimizer_step": 3})
        write(ckpt_dir / "manifest.json", {"checkpoints": [{"checkpoint_id": "step-003"}]})
        param_manifest = parts["param_manifest"]
    finally:
        for c in caches.values():
            c.close()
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
        arm_label=short_trial_id + "_smoke",
        ckpt_dir=step3_ckpt,
        seeds=CONFIRM_SEEDS[:2],
        games_dir=run_root / "games_smoke",
        run_id=run_id,
        stage_name="full24_smoke_2x5",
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
        "trial_id": short_trial_id,
        "is_short_trial": True,
        "init_ckpt": str(resolved_init_ckpt),
        "init_ckpt_hashes": init_ckpt_hashes,
        "start_epoch_index": start_epoch_index,
        "head_lr": head_lr,
        "adapter_lr": adapter_lr,
        "lr_schedule": lr_schedule,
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


def run_full24_training(
    *,
    run_root: Path,
    ab_root: Path,
    run_id: str,
    code_hashes: dict[str, str],
    watch: HeadCapacityWatch | None = None,
    init_ckpt: Path | None = None,
    init_ref_preds_path: Path | None = None,
    trial_id: str = TRIAL_ID,
    epochs: int = TARGET_EPOCHS,
    start_epoch_index: int = 1,
    head_lr: float = HEAD_LR,
    adapter_lr: float = ADAPTER_LR,
    lr_schedule: str = LR_SCHEDULE,
    mid_eval_step: int = 0,
) -> dict[str, Any]:
    """Run Full24_LoRA epochs on canon-train-20000 with atomic recovery, optional mid-eval & independent reload."""
    tdir = run_root / "trials" / trial_id
    summary_path = tdir / "summary.json"
    if summary_path.is_file():
        saved = _strict_parse_json(summary_path)
        if saved.get("status") == "completed":
            print(f"[{trial_id}] Already completed; reusing verified summary.", flush=True)
            return saved

    _check_disk_free(MIN_FREE_BYTES_STOP, f"before {trial_id}")
    resolved_init_ckpt, init_ckpt_hashes = _resolve_init_ckpt(init_ckpt)
    ab_ctx = _load_ab_canonical_context(ab_root)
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

    caches = _open_ab_caches(ab_ctx["cache_summary"])
    tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
    try:
        fit.no_dropout(model)
        base_digest0 = improve_lora._base_digest(model)
        s0_head = _build_and_verify_s0_head(caches["dev_full"], ab_ctx["dev_full_rows"], ab_ctx["s0_refs"]["dev_full"])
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

        trial_label = safe_trial_label(ARM_NAME, trial_id, TRAIN_SEED)
        updates_per_epoch = SCALE_N // EFFECTIVE_BATCH
        total_steps = epochs * updates_per_epoch
        end_epoch_index = start_epoch_index + epochs - 1

        cfg_path = tdir / "resolved-config.json"
        if cfg_path.is_file():
            resolved_cfg = _strict_parse_json(cfg_path)
        else:
            resolved_cfg = {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "run_id": run_id,
                "trial_id": trial_id,
                "trial_label": trial_label,
                "arm": ARM_NAME,
                "dataset_id": "canon-train-20000",
                "scale_n": SCALE_N,
                "train_seed": TRAIN_SEED,
                "epochs": epochs,
                "start_epoch_index": start_epoch_index,
                "end_epoch_index": end_epoch_index,
                "mid_eval_step": mid_eval_step,
                "init_ckpt": str(resolved_init_ckpt),
                "init_ckpt_hashes": init_ckpt_hashes,
                "init_ref_preds_path": str(init_ref_preds_path.resolve()) if init_ref_preds_path is not None else None,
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
        epoch = start_epoch_index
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
        prev_full_preds = (
            read(init_ref_preds_path.resolve()) if init_ref_preds_path is not None else ab_ctx["s0_refs"]["dev_full"]
        )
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
                if existing_eps:
                    p512 = pred_dir / f"dev-full-512-{existing_eps[-1]['checkpoint_id']}.jsonl"
                    if p512.is_file():
                        prev_full_preds = read(p512)
            if mid_evals_log.is_file():
                existing_mids = [r for r in read(mid_evals_log) if int(r["optimizer_step"]) <= opt_step]
                _write_jsonl_atomic(mid_evals_log, existing_mids)
                mid_eval_records.extend(existing_mids)
                if existing_mids:
                    p512m = pred_dir / f"dev-full-512-{existing_mids[-1]['checkpoint_id']}.jsonl"
                    if p512m.is_file() and not epoch_records:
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
            _log(
                f"[{trial_id}] STARTED: init={resolved_init_ckpt.name}, params={parts['param_manifest']}, "
                f"head_lr={head_lr}, adapter_lr={adapter_lr}, schedule={lr_schedule}"
            )

        if watch is not None:
            watch.emit("prepare", "running", stage="preencode_canon_20k")
        t_enc0 = time.perf_counter()
        train_encoded = [native.record(tok, model, r) for r in ab_ctx["train_rows"]]
        dev_full_encoded = [native.record(tok, model, r) for r in ab_ctx["dev_full_rows"]]
        probe_encoded = [native.record(tok, model, r) for r in ab_ctx["probe_rows"]]
        dev_hist_encoded = [native.record(tok, model, r) for r in ab_ctx["dev_hist_rows"]]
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

        while epoch <= end_epoch_index:
            seq = fit.order(SCALE_N, TRAIN_SEED, epoch)
            order_sha = identity(seq)
            if resume_offset == 0:
                torch.manual_seed(TRAIN_SEED + epoch)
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
            while offset < SCALE_N:
                grp = seq[offset : offset + EFFECTIVE_BATCH]
                opt_step += 1
                epoch_step += 1
                t_st0 = time.perf_counter()
                while True:
                    try:
                        st = _run_full24_step(
                            model=model,
                            opt=opt,
                            parts=parts,
                            init_snaps=init_snaps,
                            train_cache=caches["train"],
                            train_rows=ab_ctx["train_rows"],
                            train_encoded=train_encoded,
                            s0_head=s0_head,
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

                if watch is not None and (epoch_step <= 3 or epoch_step % 10 == 0 or offset >= SCALE_N):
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

                if opt_step % RECOVERY_INTERVAL_STEPS == 0:
                    last_recovery_file = _save_recovery(
                        epoch, offset, opt_step, examples_seen, order_sha, epoch_loss_sum, epoch_weight_sum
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
                            f"[{trial_id}] ep={epoch}/{end_epoch_index} step={epoch_step}/{updates_per_epoch} "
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
                    mid_probe_preds = _evaluate_live_split(
                        model, tok, ab_ctx["probe_rows"], encoded=probe_encoded, run_id=run_id, checkpoint_id=mid_cid, split_name="canon_train_probe_128"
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
                    mid_probe_m = evaluate_predictions(ab_ctx["probe_rows"], mid_probe_preds, ref_predictions=ab_ctx["s0_refs"]["train_probe"], checkpoint_id=mid_cid)
                    prev_full_preds = mid_full_preds

                    _write_jsonl_atomic(pred_dir / f"dev-full-512-{mid_cid}.jsonl", mid_full_preds)
                    _write_jsonl_atomic(pred_dir / f"dev-fast-128-{mid_cid}.jsonl", mid_fast_preds)
                    _write_jsonl_atomic(pred_dir / f"train-probe-128-{mid_cid}.jsonl", mid_probe_preds)

                    mid_ckpt_info = save_full24_lora_checkpoint(
                        ckpt_dir / mid_cid,
                        model,
                        meta,
                        resolved_init_ckpt,
                        {
                            "protocol_id": PROTOCOL_ID,
                            "run_id": run_id,
                            "trial_id": trial_id,
                            "train_seed": TRAIN_SEED,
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
                        "train_probe_128": mid_probe_m,
                        "cumulative_train_seconds": cum_train_sec,
                        "cumulative_eval_seconds": cum_eval_sec,
                    }
                    _append_jsonl(mid_evals_log, mid_rec)
                    mid_eval_records.append(mid_rec)
                    md5 = mid_full_m["all"]
                    mbs = mid_full_m["by_stage"]
                    _log(
                        f"[{trial_id}] MID-EVAL {mid_cid} (ep={epoch}): cost={md5['mean_cost']:.4f} "
                        f"(E={mbs['early']['mean_cost']:.4f}/M={mbs['middle']['mean_cost']:.4f}/L={mbs['late']['mean_cost']:.4f}) "
                        f"sev={md5['severe_count']}/416 hit={md5['best_hits']}/512 ({md5['best_rate']:.3f}) ce={md5['teacher_ce_mean']:.4f} "
                        f"| deltas: head={delta_mid['head']:.3f} L0-11={delta_mid['layers_0_11']:.3f} L12-19={delta_mid['layers_12_19']:.3f} L20-23={delta_mid['layers_20_23']:.3f}"
                    )
                    if md5["mean_cost"] > 0.25:
                        raise RuntimeError(f"Mid-eval {mid_cid} collapsed on canon-dev-full-512: mean_cost={md5['mean_cost']:.4f} > 0.25")

            if improve_lora._base_digest(model) != base_digest0:
                raise RuntimeError(f"Frozen base digest drifted at epoch {epoch}!")
            last_recovery_file = _save_recovery(epoch + 1, 0, opt_step, examples_seen, order_sha, 0.0, 0.0)

            cid = f"epoch-{epoch:03d}"
            t_ev0 = time.perf_counter()
            full_preds = _evaluate_live_split(
                model, tok, ab_ctx["dev_full_rows"], encoded=dev_full_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_dev_full_512"
            )
            fast_preds = [full_preds[i] for i in ab_ctx["dev_fast_indices"]]
            probe_preds = _evaluate_live_split(
                model, tok, ab_ctx["probe_rows"], encoded=probe_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_train_probe_128"
            )
            hist_preds = (
                _evaluate_live_split(
                    model, tok, ab_ctx["dev_hist_rows"], encoded=dev_hist_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_dev_historical_256"
                )
                if epoch == end_epoch_index
                else None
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
            probe_m = evaluate_predictions(ab_ctx["probe_rows"], probe_preds, ref_predictions=ab_ctx["s0_refs"]["train_probe"], checkpoint_id=cid)
            hist_m = (
                evaluate_predictions(ab_ctx["dev_hist_rows"], hist_preds, ref_predictions=ab_ctx["s0_refs"]["dev_hist"], checkpoint_id=cid)
                if hist_preds is not None
                else None
            )
            prev_full_preds = full_preds

            _write_jsonl_atomic(pred_dir / f"dev-full-512-{cid}.jsonl", full_preds)
            _write_jsonl_atomic(pred_dir / f"dev-fast-128-{cid}.jsonl", fast_preds)
            _write_jsonl_atomic(pred_dir / f"train-probe-128-{cid}.jsonl", probe_preds)
            if hist_preds is not None:
                _write_jsonl_atomic(pred_dir / f"dev-historical-256-{cid}.jsonl", hist_preds)

            ckpt_info = save_full24_lora_checkpoint(
                ckpt_dir / cid,
                model,
                meta,
                resolved_init_ckpt,
                {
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
                "train_probe_128": probe_m,
                "dev_historical_256": hist_m,
                "cumulative_train_seconds": cum_train_sec,
                "cumulative_eval_seconds": cum_eval_sec,
            }
            _append_jsonl(epochs_log, ep_rec)
            epoch_records.append(ep_rec)

            d5 = full_m["all"]
            bs = full_m["by_stage"]
            _log(
                f"[{trial_id}] EPOCH {epoch}/{end_epoch_index} DONE: cost={d5['mean_cost']:.4f} "
                f"(E={bs['early']['mean_cost']:.4f}/M={bs['middle']['mean_cost']:.4f}/L={bs['late']['mean_cost']:.4f}) "
                f"sev={d5['severe_count']}/416 hit={d5['best_hits']}/512 ({d5['best_rate']:.3f}) ce={d5['teacher_ce_mean']:.4f} "
                f"| deltas: head={delta_ep['head']:.3f} L0-11={delta_ep['layers_0_11']:.3f} L12-19={delta_ep['layers_12_19']:.3f} L20-23={delta_ep['layers_20_23']:.3f}"
            )
            if d5["mean_cost"] > 0.25:
                raise RuntimeError(f"Epoch {epoch} collapsed on canon-dev-full-512: mean_cost={d5['mean_cost']:.4f} > 0.25")
            epoch += 1

        write(ckpt_dir / "manifest.json", {"schema_version": 1, "protocol_id": PROTOCOL_ID, "run_id": run_id, "trial_id": trial_id, "checkpoints": ckpt_manifest})
        best_ep = min(
            epoch_records,
            key=lambda r: (r["dev_full_512"]["all"]["mean_cost"], r["dev_full_512"]["all"]["severe_count"], r["optimizer_step"]),
        )
        end_rec = epoch_records[-1]
        base_digest_final = base_digest0
    finally:
        for c in caches.values():
            c.close()
        del tok, model, opt
        gc.collect()
        improve_lora._free_cuda()

    cids = [end_rec["checkpoint_id"]]
    if best_ep["checkpoint_id"] != cids[0]:
        cids.append(best_ep["checkpoint_id"])
    if mid_eval_records:
        best_mid = min(
            mid_eval_records,
            key=lambda r: (r["dev_full_512"]["all"]["mean_cost"], r["dev_full_512"]["all"]["severe_count"], r["optimizer_step"]),
        )
        if float(best_mid["dev_full_512"]["all"]["mean_cost"]) < float(end_rec["dev_full_512"]["all"]["mean_cost"]):
            cids.append(best_mid["checkpoint_id"])

    reload_res: dict[str, Any] = {}
    for cid in cids:
        if watch is not None:
            watch.emit("evaluate", "running", trial=trial_label, epoch=end_epoch_index, stage=f"reload_{cid}")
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
        "protocol_id": PROTOCOL_ID,
        "status": "completed",
        "run_id": run_id,
        "trial_id": trial_id,
        "trial_label": trial_label,
        "arm": ARM_NAME,
        "train_seed": TRAIN_SEED,
        "init_ckpt": str(resolved_init_ckpt),
        "init_ckpt_hashes": init_ckpt_hashes,
        "start_epoch_index": start_epoch_index,
        "completed_epochs": int(end_rec["epoch"]),
        "total_optimizer_updates": opt_step,
        "total_examples_seen": examples_seen,
        "fixed_endpoint_checkpoint": end_rec["checkpoint_id"],
        "fixed_endpoint_dev_full_512": end_rec["dev_full_512"],
        "fixed_endpoint_dev_historical_256": end_rec["dev_historical_256"],
        "supplementary_best_cost_checkpoint": best_ep["checkpoint_id"],
        "supplementary_best_cost_dev_full_512": best_ep["dev_full_512"],
        "mid_evals": [
            {
                "checkpoint_id": r["checkpoint_id"],
                "epoch": r["epoch"],
                "epoch_step": r["epoch_step"],
                "optimizer_step": r["optimizer_step"],
                "dev_full_512_all": r["dev_full_512"]["all"],
                "dev_fast_128_all": r["dev_fast_128"]["all"],
                "train_probe_128_all": r["train_probe_128"]["all"],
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


def run_full24_gameplay(
    *,
    run_root: Path,
    ab_root: Path,
    p3_root: Path,
    run_id: str,
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
    trial_id: str = TRIAL_ID,
    compare_prev_run: Path | None = None,
    compare_prev_trial: str = TRIAL_ID,
) -> dict[str, Any]:
    """Run 30-seed canonBL paired gameplay on CONFIRM_SEEDS (3011242010-3011242039) for Full24_LoRA trial."""
    t_sum = _strict_parse_json(run_root / "trials" / trial_id / "summary.json")
    cid = t_sum["fixed_endpoint_checkpoint"]
    ckpt_dir = run_root / "trials" / trial_id / "checkpoints" / cid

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
            "trial_id": trial_id,
            "checkpoint_id": cid,
            "final_test_seeds_used": 0,
        },
    )

    f24_eps = _play_arm_over_seeds_ab(
        arm_label=trial_id,
        ckpt_dir=ckpt_dir,
        seeds=CONFIRM_SEEDS,
        games_dir=games_dir,
        run_id=run_id,
        stage_name=f"full24_{trial_id}",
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

    stats = {
        trial_id: {**_arm_stats_from_episodes(f24_eps, games_dir), "canon_bl_behavior": _canon_bl_behavior(games_dir, trial_id, CONFIRM_SEEDS)},
        "S0_reused": _arm_stats_from_episodes(s0_eps, p3_root / "games_confirm30"),
        "S0_canonBL_reused": {**_arm_stats_from_episodes(s0_bl_eps, ab_root / "games_planA"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planA", "S0_canonBL", CONFIRM_SEEDS)},
        "Canon_U1_bal_6ep_reused": {**_arm_stats_from_episodes(u1_eps, ab_root / "games_planB"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planB", "Canon_U1_bal_6ep", CONFIRM_SEEDS)},
        "Canon_L23_LoRA_U1_6ep_reused": {**_arm_stats_from_episodes(l23_eps, ab_root / "games_planB"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planB", "Canon_L23_LoRA_U1_6ep", CONFIRM_SEEDS)},
        "Rep_s96730101_canonBL_reused": {**_arm_stats_from_episodes(rep_bl_eps, ab_root / "games_planA"), "canon_bl_behavior": _canon_bl_behavior(ab_root / "games_planA", "Rep_s96730101_canonBL", CONFIRM_SEEDS)},
    }
    paired = {
        f"{trial_id}_vs_S0": _summarize_cohort(f24_eps, s0_eps, f"{trial_id}_vs_S0"),
        f"{trial_id}_vs_S0_canonBL": _summarize_cohort(f24_eps, s0_bl_eps, f"{trial_id}_vs_S0_canonBL"),
        f"{trial_id}_vs_Canon_U1_bal_6ep": _summarize_cohort(f24_eps, u1_eps, f"{trial_id}_vs_Canon_U1_bal_6ep"),
        f"{trial_id}_vs_Canon_L23_LoRA_U1_6ep": _summarize_cohort(f24_eps, l23_eps, f"{trial_id}_vs_Canon_L23_LoRA_U1_6ep"),
        f"{trial_id}_vs_Rep_canonBL": _summarize_cohort(f24_eps, rep_bl_eps, f"{trial_id}_vs_Rep_canonBL"),
    }
    if compare_prev_run is not None:
        prev_gdir = compare_prev_run.resolve() / "games_30seeds"
        prev_eps = _load_verified_ab_arm_episodes(prev_gdir, compare_prev_trial, CONFIRM_SEEDS)
        stats[f"{compare_prev_trial}_reused"] = {
            **_arm_stats_from_episodes(prev_eps, prev_gdir),
            "canon_bl_behavior": _canon_bl_behavior(prev_gdir, compare_prev_trial, CONFIRM_SEEDS),
        }
        paired[f"{trial_id}_vs_{compare_prev_trial}"] = _summarize_cohort(f24_eps, prev_eps, f"{trial_id}_vs_{compare_prev_trial}")

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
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


def run_full24_audit(*, run_root: Path, ab_root: Path, out_path: Path, trial_id: str = TRIAL_ID) -> dict[str, Any]:
    """Audit all JSON/JSONL, recompute canon-dev-full-512 metrics, verify 30 gameplay traces, and confirm final_test=0."""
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
            errors.append(f"Non-zero final_test_seeds_used in {p}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    sp = run_root / "trials" / trial_id / "summary.json"
    if sp.is_file():
        s = _strict_parse_json(sp)
        cid = s["fixed_endpoint_checkpoint"]
        preds = _strict_parse_jsonl(sp.parent / "predictions" / f"dev-full-512-{cid}.jsonl")
        recomp = evaluate_predictions(dev_rows, preds)
        logged = s["fixed_endpoint_dev_full_512"]["all"]
        for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
            d = abs(float(recomp["all"][k]) - float(logged[k]))
            max_diff = max(max_diff, d)
            if d > 1e-8:
                errors.append(f"Metric mismatch ({k}): diff={d}")
        if recomp["all"]["severe_count"] != logged["severe_count"] or recomp["all"]["best_hits"] != logged["best_hits"]:
            errors.append("Count mismatch on canon-dev-full-512")
        recomp_cnt += 1

        mid_path = sp.parent / "mid_evals.jsonl"
        if mid_path.is_file():
            for mr in _strict_parse_jsonl(mid_path):
                mcid = mr["checkpoint_id"]
                mpreds = _strict_parse_jsonl(sp.parent / "predictions" / f"dev-full-512-{mcid}.jsonl")
                mrecomp = evaluate_predictions(dev_rows, mpreds)
                mlogged = mr["dev_full_512"]["all"]
                for k in ("mean_cost", "best_rate", "teacher_ce_mean"):
                    d = abs(float(mrecomp["all"][k]) - float(mlogged[k]))
                    max_diff = max(max_diff, d)
                    if d > 1e-8:
                        errors.append(f"Mid-eval {mcid} metric mismatch ({k}): diff={d}")
                if mrecomp["all"]["severe_count"] != mlogged["severe_count"] or mrecomp["all"]["best_hits"] != mlogged["best_hits"]:
                    errors.append(f"Mid-eval {mcid} count mismatch on canon-dev-full-512")
                recomp_cnt += 1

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
        raise RuntimeError(f"Full24_LoRA audit FAILED: {errors[:5]}")
    return audit


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ab-root", type=Path, default=DEFAULT_AB_ROOT)
    parser.add_argument("--p3-root", type=Path, default=DEFAULT_P3_ROOT)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--mode", choices=("short-trial", "train", "gameplay", "audit", "all"), default="all")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--init-ref-preds", type=Path, default=None)
    parser.add_argument("--trial-id", type=str, default=TRIAL_ID)
    parser.add_argument("--epochs", type=int, default=TARGET_EPOCHS)
    parser.add_argument("--start-epoch-index", type=int, default=1)
    parser.add_argument("--head-lr", type=float, default=HEAD_LR)
    parser.add_argument("--adapter-lr", type=float, default=ADAPTER_LR)
    parser.add_argument("--lr-schedule", choices=VALID_LR_SCHEDULES, default=LR_SCHEDULE)
    parser.add_argument("--mid-eval-step", type=int, default=0)
    parser.add_argument("--compare-prev-run", type=Path, default=None)
    parser.add_argument("--compare-prev-trial", type=str, default=TRIAL_ID)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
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
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.full24_lora", *(argv if argv is not None else sys.argv[1:])]),
        )
        seed_iso = _verify_seed_isolation(
            parent_root,
            CONFIRM_SEEDS + GAMEPLAY_SCREEN_SEEDS,
            FINAL_TEST_IDENTITY,
        )

        if args.mode == "short-trial":
            run_short_trial_full24(
                run_root=run_root,
                ab_root=ab_root,
                run_id=run_id,
                code_hashes=code_hashes,
                seed_isolation=seed_iso,
                watch=watch,
                init_ckpt=args.init_ckpt,
                init_ref_preds_path=args.init_ref_preds,
                trial_id=args.trial_id,
                start_epoch_index=args.start_epoch_index,
                head_lr=args.head_lr,
                adapter_lr=args.adapter_lr,
                lr_schedule=args.lr_schedule,
            )
        if args.mode in ("train", "all"):
            run_full24_training(
                run_root=run_root,
                ab_root=ab_root,
                run_id=run_id,
                code_hashes=code_hashes,
                watch=watch,
                init_ckpt=args.init_ckpt,
                init_ref_preds_path=args.init_ref_preds,
                trial_id=args.trial_id,
                epochs=args.epochs,
                start_epoch_index=args.start_epoch_index,
                head_lr=args.head_lr,
                adapter_lr=args.adapter_lr,
                lr_schedule=args.lr_schedule,
                mid_eval_step=args.mid_eval_step,
            )
        if args.mode in ("gameplay", "all"):
            run_full24_gameplay(
                run_root=run_root,
                ab_root=ab_root,
                p3_root=p3_root,
                run_id=run_id,
                seed_isolation=seed_iso,
                watch=watch,
                trial_id=args.trial_id,
                compare_prev_run=args.compare_prev_run,
                compare_prev_trial=args.compare_prev_trial,
            )
        if args.mode in ("audit", "all"):
            ares = run_full24_audit(run_root=run_root, ab_root=ab_root, out_path=run_root / "audit.json", trial_id=args.trial_id)
            print(
                f"[full24-audit] PASSED: json={ares['strict_json_files_checked']} jsonl={ares['strict_jsonl_files_checked']} "
                f"traces={ares['gameplay_traces_verified']} recomp={ares['independent_canon_dev512_recomputations']} max_diff={ares['max_metric_discrepancy']:.2e}",
                flush=True,
            )
        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
