"""Controlled two-arm blind-play ablation: Option 3 (Aux World-Model Head) vs Option 4 (Row+Col Dual-View + Pause Tokens)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
from torch import nn
from torch.nn import functional as F

from .. import device as device_mod, improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, flatten, legal, nested, slide
from ..teacher import Teacher
from .canonical_d4 import (
    DIRECTIONS,
    canonicalize_board_bl,
    inverse_action,
    transform_action,
)
from .continue30 import BASE_DIR, S0_DIR, _collect_environment
from .dagger_bl import (
    DEFAULT_R1_CKPT,
    EXPECTED_BASE_SHA256,
    EXPECTED_R1_ADAPTER_SHA256,
    EXPECTED_R1_HEAD_SHA256,
    FRESH_DEV50_SEEDS,
    TEACHER_DIR,
    _rollout_summary_stats,
    _trace_teacher_stage_metrics,
)
from .explore_8h import evaluate_extended_dev512, safe_trial_label
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP, compute_row_objective_p2
from .explore_8h_p3 import FINAL_TEST_IDENTITY
from .explore_ab import (
    ENCODE_BATCH_FAST_FP32,
    INFER_BATCH_GAMEPLAY,
    _check_disk_free,
    _merge_reloaded_for_fast_fp32_inference,
    _play_arm_over_seeds_ab,
)
from .full24_lora import (
    ARM_NAME,
    _evaluate_live_split,
    _partition_trainable_parameters,
    _resolve_init_ckpt,
    lr_multiplier_full24,
    save_full24_lora_checkpoint,
    verify_full24_independent_reload,
)
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .h1_scaled_ablation import DEFAULT_AB_ROOT, OBJECTIVE_CFG, _load_ab_canonical_context, _load_verified_ab_arm_episodes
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
    _group_delta_norm,
    _group_grad_norm,
    _write_jsonl_atomic,
    now_iso,
)
from .watch import HeadCapacityWatch

PROTOCOL_ID = "aux-rowcol-ablation-v1"
TRAIN_SEED = 96730301
SEED_RUNTIME = TRAIN_SEED
MID_EVAL_STEP = 625
N_PAUSE_DEFAULT = 4
AUX_LOSS_WEIGHT = 0.30
AUX_LR = 3e-4

DEFAULT_R2_RUN = Path("runs/dagger-bl-r2-20261126")
DEFAULT_R2_MIX = DEFAULT_R2_RUN / "data/dagger-r2-mix-20000.jsonl"
DEFAULT_R2_ANCHOR = DEFAULT_R2_RUN / "data/ref-probs-r1-epoch-001-20000.jsonl"
DEFAULT_R2_ONPOLICY_DEV = DEFAULT_R2_RUN / "data/dagger-onpolicy-dev-256.jsonl"
DEFAULT_R2_BASE_PREDS = DEFAULT_R2_RUN / "data/r1-epoch-001-onpolicy-dev-256-preds.jsonl"
DEFAULT_R1_DEV512_PREDS = Path("runs/dagger-bl-r1-20261125/trials/DAgger_BL_R1_Full24_1ep/predictions/dev-full-512-epoch-001.jsonl")
DEFAULT_PLAN_DIR = Path("runs/preparation-20261123")

ARM_SPECS: dict[str, dict[str, Any]] = {
    "aux_wm": {
        "trial_id": "AuxWM_fromR1_1ep",
        "head_lr": 7.5e-6,
        "adapter_lr": 2.0e-6,
        "aux_lr": AUX_LR,
        "aux_weight": AUX_LOSS_WEIGHT,
        "prompt_mode": "native",
        "n_pause": 0,
    },
    "rowcol_pause": {
        "trial_id": "RowColPause_fromR1_1ep",
        "head_lr": 1.5e-5,
        "adapter_lr": 4.0e-6,
        "aux_lr": 0.0,
        "aux_weight": 0.0,
        "prompt_mode": "rowcol_pause4",
        "n_pause": N_PAUSE_DEFAULT,
    },
}

_RUNTIME_CONFIGURED = False
_RUNTIME_DEVICE: str | None = None


def _configure_runtime(seed: int, device: str = "cuda") -> None:
    global _RUNTIME_CONFIGURED, _RUNTIME_DEVICE
    device = device_mod.require_available(device)
    if not _RUNTIME_CONFIGURED or _RUNTIME_DEVICE != device:
        native.configure(SimpleNamespace(device=device, threads=2))
        _RUNTIME_CONFIGURED = True
        _RUNTIME_DEVICE = device
    random.seed(seed)
    np.random.seed(seed)
    device_mod.manual_seed(device, seed)


def _snapshot_ablation_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.aux_rowcol_ablation", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def verify_ablation_seed_isolation(seeds: list[int], *, plan_dir: Path = DEFAULT_PLAN_DIR) -> dict[str, Any]:
    """Ensure zero overlap between evaluation seeds and the 500 sealed final_test seeds."""
    plan = load_plan(plan_dir)
    final_seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(final_seeds) != 500 or identity(final_seeds) != FINAL_TEST_IDENTITY:
        raise RuntimeError("Sealed final_test split verification failed")
    overlap = len(set(int(s) for s in seeds) & set(final_seeds))
    if overlap != 0:
        raise RuntimeError(f"Forbidden overlap with sealed final_test seeds: {overlap}")
    return {
        "final_test_identity": FINAL_TEST_IDENTITY,
        "final_test_count": len(final_seeds),
        "eval_seed_count": len(seeds),
        "overlap_with_final_test": 0,
        "final_test_seeds_used": 0,
    }


def compute_aux_slide_targets(row: dict[str, Any]) -> list[list[float]]:
    """Compute exact 5-target physics vector per legal move: [empty_after/16, delta_empty/8, log1p(gain)/10, cost, corner_kept]."""
    flat = flatten(row["board"])
    empty_before = sum(1 for v in flat if v == 0)
    vals = {str(k): float(v) for k, v in row["action_values"].items()}
    mx = max(vals.values())
    mn = min(vals.values())
    span = mx - mn
    targets: list[list[float]] = []
    for move in row["valid_moves"]:
        after_flat, gained = slide(flat, move)
        empty_after = sum(1 for v in after_flat if v == 0)
        after_max = max(after_flat)
        corner_kept = 1.0 if after_flat[12] == after_max else 0.0  # (3, 0) in 4x4 row-major
        cost = 0.0 if span <= 0.0 else float((mx - vals[move]) / span)
        targets.append(
            [
                float(empty_after / 16.0),
                float((empty_after - empty_before) / 8.0),
                float(math.log1p(gained) / 10.0),
                cost,
                corner_kept,
            ]
        )
    return targets


class AuxWorldModelHead(nn.Module):
    """Training-only lightweight MLP predicting deterministic slide physics & teacher cost from [h_decide, h_opt]."""

    def __init__(self, hidden_dim: int = 1024, mlp_dim: int = 256):
        super().__init__()
        in_dim = 2 * hidden_dim
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, 5),
        )

    def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
        q_exp = h_decide.unsqueeze(0).expand(h_opts.shape[0], -1)
        x = torch.cat([q_exp.float(), h_opts.float()], dim=-1)
        return self.net(self.norm(x))


def compute_aux_loss(preds: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted Smooth-L1 + BCE auxiliary world-model loss and readable accuracy diagnostics."""
    pred_f = preds.float()
    tgt_f = targets.float()
    loss_cont = F.smooth_l1_loss(pred_f[:, :4], tgt_f[:, :4], beta=0.1, reduction="mean")
    loss_corner = F.binary_cross_entropy_with_logits(pred_f[:, 4], tgt_f[:, 4], reduction="mean")
    total = loss_cont + 0.5 * loss_corner

    with torch.no_grad():
        corner_pred = (pred_f[:, 4] >= 0.0).float()
        corner_acc = float((corner_pred == tgt_f[:, 4]).float().mean().item())
        empty_mae = float(((pred_f[:, 0] - tgt_f[:, 0]).abs() * 16.0).mean().item())
        cost_mae = float((pred_f[:, 3] - tgt_f[:, 3]).abs().mean().item())
    return total, {"corner_acc": corner_acc, "empty_mae": empty_mae, "cost_mae": cost_mae}


def live_hidden_and_logits(model, encoded: list[dict[str, Any]]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run one backbone pass over encoded rows and return (logits, h_decide, h_opts) per row."""
    from kev.model import rows_of

    layouts: list[tuple[list[int], list[int]]] = []
    locations: list[tuple[int, list[int]]] = []
    for enc in encoded:
        state, positions, questions = rows_of(enc)
        if len(questions) != 1:
            raise ValueError("Expected single question per board")
        q = questions[0]
        layouts.append((state + q["ids"], positions + q["pos"]))
        locations.append((len(state) + q["decide"], [len(state) + p for p in q["opts"]]))

    hidden = model._rows_hidden(layouts)
    out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for h, (d_idx, opt_idxs) in zip(hidden, locations, strict=True):
        h_decide = h[d_idx]
        h_opts = h[opt_idxs]
        logits = model.head(h_decide, h_opts)
        out.append((logits, h_decide, h_opts))
    return out


def encode_rowcol_pause(tok, model, row: dict[str, Any], *, n_pause: int = N_PAUSE_DEFAULT) -> dict[str, Any]:
    """Encode board + compact column view plus n_pause thinking tokens before the final <decide> slot."""
    from kev import model as kev_model
    from kev.api import SystemOneRequest, to_record

    b = [[int(v) for v in line] for line in row["board"]]
    cols_compact = [" ".join(str(b[r][c]) for r in range(4)) for c in range(4)]
    req = SystemOneRequest.model_validate(
        {
            "state": {"board": b, "cols": cols_compact},
            "questions": {
                "move": {
                    "type": "choice",
                    "instructions": native.PROMPT,
                    "criteria": {d: "Slide " + d for d in row["valid_moves"]},
                }
            },
        }
    )
    validated, _ = to_record(req)
    enc = model.encode(tok, validated)
    if enc.get("state_truncated") or int(enc["state_tokens"]) > kev_model.MAX_STATE:
        raise RuntimeError(f"RowCol state truncated or exceeds MAX_STATE: {enc['state_tokens']} > {kev_model.MAX_STATE}")
    if n_pause > 0:
        d_id = int(tok.convert_tokens_to_ids(kev_model.SPECIAL[4]))
        last_pos = int(enc["pos"][-1])
        enc["ids"] = list(enc["ids"]) + [d_id] * n_pause
        enc["seg"] = list(enc["seg"]) + [1] * n_pause
        enc["pos"] = list(enc["pos"]) + [last_pos + 1 + i for i in range(n_pause)]
        enc["opt"] = list(enc["opt"]) + [kev_model.OPT_DECIDE] * n_pause
        enc["decide_idx"] = [len(enc["ids"]) - 1]
    if len(enc["ids"]) > kev_model.MAX_BRANCH:
        raise RuntimeError(f"RowColPause sequence exceeds MAX_BRANCH: {len(enc['ids'])} > {kev_model.MAX_BRANCH}")
    return enc


@torch.no_grad()
def _evaluate_encoded_split_no_grad(
    model,
    tok,
    rows: list[dict[str, Any]],
    *,
    encoded: list[dict[str, Any]],
    batch_size: int = ENCODE_BATCH_FAST_FP32,
    run_id: str,
    checkpoint_id: str,
    split_name: str,
) -> list[dict[str, Any]]:
    return _evaluate_live_split(
        model,
        tok,
        rows,
        encoded=encoded,
        batch_size=batch_size,
        run_id=run_id,
        checkpoint_id=checkpoint_id,
        split_name=split_name,
    )


@torch.no_grad()
def predict_canonical_bl_rowcol_pause_batch(
    reloaded,
    boards: list[list[list[int]]],
    valid_moves_list: list[list[str]],
    *,
    n_pause: int = N_PAUSE_DEFAULT,
    batch_size: int = INFER_BATCH_GAMEPLAY,
) -> list[dict[str, Any]]:
    """Run single-forward canonBL inference using Row+Col Dual-View + Pause encoding."""
    if len(boards) != len(valid_moves_list):
        raise ValueError("boards and valid_moves_list length mismatch")
    if not boards:
        return []

    canon_encs: list[dict[str, Any]] = []
    meta_list: list[tuple[int, list[str], list[str]]] = []
    for board, orig_valid in zip(boards, valid_moves_list, strict=True):
        canon_board, tid = canonicalize_board_bl(board)
        orig_set = set(orig_valid)
        canon_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
        canon_encs.append(
            encode_rowcol_pause(reloaded.tok, reloaded.model, {"board": canon_board, "valid_moves": canon_valid}, n_pause=n_pause)
        )
        meta_list.append((tid, list(orig_valid), canon_valid))

    feats: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(canon_encs), batch_size):
        feats.extend(fit.encoded_features(reloaded.model, canon_encs[start : start + batch_size]))

    results: list[dict[str, Any]] = []
    for (q_vec, k_vecs), (tid, orig_valid, canon_valid) in zip(feats, meta_list, strict=True):
        canon_probs = reloaded.model.head(q_vec, k_vecs).float().softmax(-1).cpu().tolist()
        prob_by_canon = dict(zip(canon_valid, canon_probs, strict=True))
        orig_probs = [float(prob_by_canon[transform_action(m, tid)]) for m in orig_valid]
        chosen_orig = orig_valid[max(range(len(orig_probs)), key=orig_probs.__getitem__)]
        chosen_canon = transform_action(chosen_orig, tid)
        if not math.isclose(prob_by_canon[chosen_canon], max(canon_probs), rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"RowColPause inverse action mismatch: chosen={chosen_orig}")
        results.append(
            {
                "predicted": chosen_orig,
                "probabilities": orig_probs,
                "d4_transform_id": tid,
                "canon_predicted": chosen_canon,
                "canon_valid_moves": canon_valid,
                "canon_probabilities": canon_probs,
            }
        )
    return results


def verify_rowcol_independent_reload(
    *,
    ckpt_dir: Path,
    eval_rows: list[dict[str, Any]],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
    expected_base_digest: str,
    n_pause: int = N_PAUSE_DEFAULT,
    eval_batch_size: int = ENCODE_BATCH_FAST_FP32,
) -> dict[str, Any]:
    """Verify unmerged 512-row AND merged 64-row FP32 reload parity for RowColPause checkpoints."""
    ref_preds = read(cached_preds_path)[: len(eval_rows)]
    t0 = time.perf_counter()
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
    load_sec = time.perf_counter() - t0
    try:
        actual_base_digest = improve_lora._base_digest(reloaded.model)
        if actual_base_digest != expected_base_digest:
            raise RuntimeError(f"Frozen Qwen base digest changed: {actual_base_digest} != {expected_base_digest}")

        def _predict_rowcol(rows_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
            encs = [encode_rowcol_pause(reloaded.tok, reloaded.model, r, n_pause=n_pause) for r in rows_in]
            preds_out: list[dict[str, Any]] = []
            with torch.no_grad():
                for start in range(0, len(rows_in), eval_batch_size):
                    sub_rows = rows_in[start : start + eval_batch_size]
                    sub_encs = encs[start : start + eval_batch_size]
                    feats = fit.encoded_features(reloaded.model, sub_encs)
                    for row, (q_v, k_v) in zip(sub_rows, feats, strict=True):
                        probs = reloaded.model.head(q_v, k_v).float().softmax(-1).cpu().tolist()
                        moves = row["valid_moves"]
                        preds_out.append({"probabilities": probs, "predicted": moves[max(range(len(probs)), key=probs.__getitem__)]})
            return preds_out

        t1 = time.perf_counter()
        live_unmerged = _predict_rowcol(eval_rows)
        eval_sec = time.perf_counter() - t1

        parity_n = min(64, len(eval_rows))
        merged_ok = _merge_reloaded_for_fast_fp32_inference(reloaded)
        live_merged = _predict_rowcol(eval_rows[:parity_n]) if merged_ok else []
        torch.cuda.synchronize()
    finally:
        reloaded.close()
        gc.collect()
        torch.cuda.empty_cache()

    unmerged_diff = max(
        max(abs(a - b) for a, b in zip(lp["probabilities"], cp["probabilities"], strict=True))
        for lp, cp in zip(live_unmerged, ref_preds, strict=True)
    )
    unmerged_flips = sum(
        1 for lp, cp in zip(live_unmerged, ref_preds, strict=True) if lp["predicted"] != cp["predicted_action"]
    )
    merged_diff = (
        max(
            max(abs(a - b) for a, b in zip(mp["probabilities"], cp["probabilities"], strict=True))
            for mp, cp in zip(live_merged, ref_preds[: len(live_merged)], strict=True)
        )
        if live_merged
        else 0.0
    )
    merged_flips = (
        sum(1 for mp, cp in zip(live_merged, ref_preds[: len(live_merged)], strict=True) if mp["predicted"] != cp["predicted_action"])
        if live_merged
        else 0
    )
    passed = bool(unmerged_flips == 0 and unmerged_diff <= 1e-6 and merged_flips == 0 and merged_diff <= 1e-4)
    val = {
        checkpoint_id: {
            "checkpoint_id": checkpoint_id,
            "checkpoint_dir": str(ckpt_dir.resolve()),
            "prompt_mode": "rowcol_pause4",
            "n_pause": n_pause,
            "n_rows": len(eval_rows),
            "eval_batch_size": eval_batch_size,
            "frozen_base_sha256": actual_base_digest,
            "frozen_base_matches_s0": True,
            "load_seconds": load_sec,
            "eval_seconds": eval_sec,
            "max_abs_prob_diff_unmerged": float(unmerged_diff),
            "argmax_flips_unmerged": int(unmerged_flips),
            "merged_parity_rows": len(live_merged),
            "merged_vs_unmerged_max_prob_diff": float(merged_diff),
            "merged_vs_unmerged_argmax_flips": int(merged_flips),
            "passed": passed,
        }
    }
    write(validation_json_path, val)
    if ckpt_manifest_path.is_file():
        m = _strict_parse_json(ckpt_manifest_path)
        for c in m.get("checkpoints", []):
            if c.get("checkpoint_id") == checkpoint_id:
                c["independent_reload_verified"] = passed
                c["independent_reload_max_prob_diff"] = float(unmerged_diff)
        write(ckpt_manifest_path, m)
    if not passed:
        raise RuntimeError(f"RowCol independent reload parity failed: {val[checkpoint_id]}")
    return val[checkpoint_id]


def _encode_split(tok, model, rows: list[dict[str, Any]], *, prompt_mode: str, n_pause: int) -> list[dict[str, Any]]:
    if prompt_mode == "native":
        return [native.record(tok, model, r) for r in rows]
    if prompt_mode == "rowcol_pause4":
        return [encode_rowcol_pause(tok, model, r, n_pause=n_pause) for r in rows]
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


def _run_ablation_step(
    *,
    model,
    opt: torch.optim.Optimizer,
    parts: dict[str, Any],
    init_snaps: dict[str, list[torch.Tensor]],
    train_rows: list[dict[str, Any]],
    train_encoded: list[dict[str, Any]],
    anchor_probs_list: list[list[float]],
    group_indices: list[int],
    microbatch: int,
    optimizer_step: int,
    total_steps: int,
    head_lr: float,
    adapter_lr: float,
    aux_head: AuxWorldModelHead | None = None,
    aux_targets_list: list[list[list[float]]] | None = None,
    aux_lr: float = 0.0,
    aux_weight: float = 0.0,
) -> dict[str, Any]:
    fit.no_dropout(model)
    if aux_head is not None:
        aux_head.train()
    mult = lr_multiplier_full24(optimizer_step, total_steps, "warmup_cosine")
    lrs = [head_lr * mult, adapter_lr * mult] + ([aux_lr * mult] if aux_head is not None else [])
    for pg, lr_val in zip(opt.param_groups, lrs, strict=True):
        pg["lr"] = lr_val
    opt.zero_grad(set_to_none=True)

    stage_w = OBJECTIVE_CFG["stage_weights"]
    row_weights = [float(stage_w.get(train_rows[idx]["stage"], 1.0)) for idx in group_indices]
    total_weight = sum(row_weights)

    weighted_loss_sum = 0.0
    policy_loss_sum = 0.0
    aux_loss_sum = 0.0
    aux_corner_acc_sum = 0.0
    aux_empty_mae_sum = 0.0
    aux_cost_mae_sum = 0.0
    unweighted_ce_sum = 0.0
    microsteps = 0
    pre_update_logits: list[list[float]] = []

    cursor = 0
    for start in range(0, len(group_indices), microbatch):
        sub = group_indices[start : start + microbatch]
        sub_w = row_weights[cursor : cursor + len(sub)]
        cursor += len(sub)
        microsteps += 1
        sub_enc = [train_encoded[i] for i in sub]

        losses = []
        if aux_head is not None:
            assert aux_targets_list is not None
            triples = live_hidden_and_logits(model, sub_enc)
            for idx, (z, h_d, h_o), w in zip(sub, triples, sub_w, strict=True):
                row = train_rows[idx]
                pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
                anchor_p = torch.tensor(anchor_probs_list[idx], dtype=torch.float32, device=z.device)
                l_pol = compute_row_objective_p2(z, row, objective_cfg=OBJECTIVE_CFG, s0_probs=anchor_p)
                tgt_t = torch.tensor(aux_targets_list[idx], dtype=torch.float32, device=z.device)
                aux_preds = aux_head(h_d, h_o)
                l_aux, aux_m = compute_aux_loss(aux_preds, tgt_t)
                l_row = l_pol + float(aux_weight) * l_aux
                if not bool(torch.isfinite(l_row)):
                    raise RuntimeError(f"Nonfinite AuxWM objective at step {optimizer_step}, row {row['row_id']}")
                losses.append(w * l_row)
                policy_loss_sum += float(l_pol.detach().item())
                aux_loss_sum += float(l_aux.detach().item())
                aux_corner_acc_sum += aux_m["corner_acc"]
                aux_empty_mae_sum += aux_m["empty_mae"]
                aux_cost_mae_sum += aux_m["cost_mae"]
                with torch.no_grad():
                    unweighted_ce_sum += float(fit.teacher_loss(z.detach().float(), row).item())
        else:
            logits = fit.live_logits(model, sub_enc)
            for idx, z, w in zip(sub, logits, sub_w, strict=True):
                row = train_rows[idx]
                pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
                anchor_p = torch.tensor(anchor_probs_list[idx], dtype=torch.float32, device=z.device)
                l_pol = compute_row_objective_p2(z, row, objective_cfg=OBJECTIVE_CFG, s0_probs=anchor_p)
                if not bool(torch.isfinite(l_pol)):
                    raise RuntimeError(f"Nonfinite RowCol objective at step {optimizer_step}, row {row['row_id']}")
                losses.append(w * l_pol)
                policy_loss_sum += float(l_pol.detach().item())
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
    if aux_head is not None:
        aux_params = list(aux_head.parameters())
        aux_gn = _group_grad_norm(aux_params)
        if aux_gn <= 0.0:
            raise RuntimeError(f"Zero gradient in aux_head at step {optimizer_step}")
        grad_norms["aux_head"] = aux_gn
        torch.nn.utils.clip_grad_norm_(aux_params, GRAD_CLIP, error_if_nonfinite=True)

    opt.step()

    delta_norms = {
        "head": _group_delta_norm(parts["head_params"], init_snaps["head"]),
        "adapter_all": _group_delta_norm(parts["adapter_params"], init_snaps["adapter_all"]),
        **{bk: _group_delta_norm([p for _, p in items], init_snaps[bk]) for bk, items in parts["bands"].items()},
    }
    n_rows = max(1, len(group_indices))
    return {
        "optimizer_step": optimizer_step,
        "microsteps": microsteps,
        "batch_weight_sum": total_weight,
        "weighted_loss_sum": weighted_loss_sum,
        "policy_loss_mean": policy_loss_sum / n_rows,
        "aux_loss_mean": (aux_loss_sum / n_rows) if aux_head is not None else None,
        "aux_corner_acc_mean": (aux_corner_acc_sum / n_rows) if aux_head is not None else None,
        "aux_empty_mae_mean": (aux_empty_mae_sum / n_rows) if aux_head is not None else None,
        "aux_cost_mae_mean": (aux_cost_mae_sum / n_rows) if aux_head is not None else None,
        "unweighted_ce_sum": unweighted_ce_sum,
        "lr_multiplier": mult,
        "current_lrs": {"head": lrs[0], "adapter": lrs[1], "aux": (lrs[2] if aux_head is not None else 0.0)},
        "grad_norm_total_before_clip": total_grad_norm,
        "grad_norms_by_group": grad_norms,
        "clipped": total_grad_norm > GRAD_CLIP,
        "delta_norms_from_init": delta_norms,
        "pre_update_logits": pre_update_logits,
    }


def run_ablation_arm(
    *,
    arm_key: str,
    run_root: Path,
    run_id: str,
    ab_ctx: dict[str, Any],
    code_hashes: dict[str, str],
    init_ckpt: Path = DEFAULT_R1_CKPT,
    mix_path: Path = DEFAULT_R2_MIX,
    anchor_path: Path = DEFAULT_R2_ANCHOR,
    onpolicy_dev_path: Path = DEFAULT_R2_ONPOLICY_DEV,
    base_onpolicy_preds_path: Path = DEFAULT_R2_BASE_PREDS,
    prev_dev512_preds_path: Path = DEFAULT_R1_DEV512_PREDS,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Train 1 epoch of AuxWM or RowColPause from R1 epoch-001 on identical DAgger R2 data."""
    spec = ARM_SPECS[arm_key]
    trial_id = str(spec["trial_id"])
    tdir = run_root / "trials" / trial_id
    summary_path = tdir / "summary.json"
    val_path = tdir / "validation.json"
    if summary_path.is_file() and val_path.is_file():
        s_obj = _strict_parse_json(summary_path)
        v_obj = _strict_parse_json(val_path)
        if s_obj.get("status") == "completed" and v_obj.get("epoch-001", {}).get("passed"):
            print(f"[{trial_id}] Already completed & validated; skipping retraining.", flush=True)
            return s_obj

    _check_disk_free(MIN_FREE_BYTES_STOP, f"before {trial_id}")
    resolved_init_ckpt, init_ckpt_hashes = _resolve_init_ckpt(init_ckpt)
    if init_ckpt_hashes["head.pt"] != EXPECTED_R1_HEAD_SHA256 or init_ckpt_hashes["adapter_model.safetensors"] != EXPECTED_R1_ADAPTER_SHA256:
        raise RuntimeError(f"Unexpected R1 init checkpoint hashes: {init_ckpt_hashes}")

    mix_rows = read(mix_path)
    anchor_rows = read(anchor_path)
    onpolicy_dev_rows = read(onpolicy_dev_path)
    base_onpolicy_preds = read(base_onpolicy_preds_path)
    prev_full_preds = read(prev_dev512_preds_path)
    anchor_probs_list = [list(ar["probabilities"]) for ar in anchor_rows]

    aux_targets_list = [compute_aux_slide_targets(r) for r in mix_rows] if arm_key == "aux_wm" else None

    ckpt_dir = tdir / "checkpoints"
    pred_dir = tdir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(exist_ok=True)
    train_log = tdir / "train.jsonl"
    epochs_log = tdir / "epochs.jsonl"
    mid_evals_log = tdir / "mid_evals.jsonl"
    stdout_log = tdir / "stdout.log"
    for p in (train_log, epochs_log, mid_evals_log):
        if p.is_file():
            p.unlink()

    def _log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
    try:
        fit.no_dropout(model)
        base_digest0 = improve_lora._base_digest(model)
        if base_digest0 != EXPECTED_BASE_SHA256:
            raise RuntimeError(f"Frozen base digest mismatch: {base_digest0}")

        parts = _partition_trainable_parameters(model)
        model.requires_grad_(False)
        for p in parts["head_params"] + parts["adapter_params"]:
            p.requires_grad_(True)
        init_snaps = {
            "head": [p.detach().cpu().clone() for p in parts["head_params"]],
            "adapter_all": [p.detach().cpu().clone() for p in parts["adapter_params"]],
            **{bk: [p.detach().cpu().clone() for _, p in items] for bk, items in parts["bands"].items()},
        }

        aux_head: AuxWorldModelHead | None = None
        param_groups: list[dict[str, Any]] = [
            {"params": parts["head_params"], "lr": float(spec["head_lr"])},
            {"params": parts["adapter_params"], "lr": float(spec["adapter_lr"])},
        ]
        if arm_key == "aux_wm":
            hidden_dim = int(model.head.q.in_features)
            aux_head = AuxWorldModelHead(hidden_dim=hidden_dim, mlp_dim=256).to(device=model.head.q.weight.device, dtype=torch.float32)
            param_groups.append({"params": list(aux_head.parameters()), "lr": float(spec["aux_lr"])})

        opt = torch.optim.AdamW(param_groups, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
        trial_label = safe_trial_label(ARM_NAME, trial_id, TRAIN_SEED)

        prompt_mode = str(spec["prompt_mode"])
        n_pause = int(spec["n_pause"])
        t_enc0 = time.perf_counter()
        train_encoded = _encode_split(tok, model, mix_rows, prompt_mode=prompt_mode, n_pause=n_pause)
        dev_full_encoded = _encode_split(tok, model, ab_ctx["dev_full_rows"], prompt_mode=prompt_mode, n_pause=n_pause)
        dev_hist_encoded = _encode_split(tok, model, ab_ctx["dev_hist_rows"], prompt_mode=prompt_mode, n_pause=n_pause)
        onpolicy_dev_encoded = _encode_split(tok, model, onpolicy_dev_rows, prompt_mode=prompt_mode, n_pause=n_pause)
        _log(f"[{trial_id}] Encoded splits ({prompt_mode}) in {time.perf_counter() - t_enc0:.1f}s")

        # Step-0 baseline before training (critical to inspect prompt shift on RowColPause)
        step0_full_preds = _evaluate_encoded_split_no_grad(
            model, tok, ab_ctx["dev_full_rows"], encoded=dev_full_encoded, run_id=run_id, checkpoint_id="step-0000", split_name="canon_dev_full_512"
        )
        step0_onpolicy_preds = _evaluate_encoded_split_no_grad(
            model, tok, onpolicy_dev_rows, encoded=onpolicy_dev_encoded, run_id=run_id, checkpoint_id="step-0000", split_name="dagger_onpolicy_dev_256"
        )
        step0_full_m = evaluate_extended_dev512(
            ab_ctx["dev_full_rows"], step0_full_preds, ref_preds=ab_ctx["s0_refs"]["dev_full"], prev_preds=prev_full_preds, checkpoint_id="step-0000", reference_checkpoint_id="S0_canonBL"
        )
        step0_onp_m = evaluate_predictions(onpolicy_dev_rows, step0_onpolicy_preds, ref_predictions=base_onpolicy_preds, checkpoint_id="step-0000")
        _log(
            f"[{trial_id}] STEP-0000: dev512_cost={step0_full_m['all']['mean_cost']:.4f} hit={step0_full_m['all']['best_hits']}/512 | "
            f"onpolicy256_cost={step0_onp_m['all']['mean_cost']:.4f} hit={step0_onp_m['all']['best_hits']}/256"
        )

        scale_n = len(mix_rows)
        updates_per_epoch = scale_n // EFFECTIVE_BATCH
        order = fit.order(scale_n, TRAIN_SEED, 1)
        order_sha = identity(order)
        micro = EFFECTIVE_BATCH
        cum_train_sec = 0.0
        cum_eval_sec = 0.0
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0
        win_examples = 0
        win_wsum = 0.0
        win_loss_sum = 0.0
        win_ce_sum = 0.0
        win_aux_sum = 0.0
        win_aux_c_acc = 0.0
        win_aux_e_mae = 0.0
        win_aux_cost_mae = 0.0
        win_t0 = time.perf_counter()
        event_id = 0
        mid_eval_records: list[dict[str, Any]] = []
        ckpt_manifest: list[dict[str, Any]] = []

        _log(f"[{trial_id}] STARTED: spec={spec}")
        for epoch_step, start in enumerate(range(0, scale_n, EFFECTIVE_BATCH), start=1):
            grp = order[start : start + EFFECTIVE_BATCH]
            torch.cuda.reset_peak_memory_stats()
            t_st0 = time.perf_counter()
            while True:
                try:
                    st = _run_ablation_step(
                        model=model,
                        opt=opt,
                        parts=parts,
                        init_snaps=init_snaps,
                        train_rows=mix_rows,
                        train_encoded=train_encoded,
                        anchor_probs_list=anchor_probs_list,
                        group_indices=grp,
                        microbatch=micro,
                        optimizer_step=epoch_step,
                        total_steps=updates_per_epoch,
                        head_lr=float(spec["head_lr"]),
                        adapter_lr=float(spec["adapter_lr"]),
                        aux_head=aux_head,
                        aux_targets_list=aux_targets_list,
                        aux_lr=float(spec["aux_lr"]),
                        aux_weight=float(spec["aux_weight"]),
                    )
                    break
                except torch.OutOfMemoryError:
                    idx_m = MICROBATCH_LADDER.index(micro)
                    if idx_m + 1 >= len(MICROBATCH_LADDER):
                        raise
                    micro = MICROBATCH_LADDER[idx_m + 1]
                    _log(f"[{trial_id}] CUDA OOM at step {epoch_step}; reducing microbatch to {micro}")
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
            torch.cuda.synchronize()
            cum_train_sec += time.perf_counter() - t_st0

            epoch_loss_sum += st["weighted_loss_sum"]
            epoch_weight_sum += st["batch_weight_sum"]
            win_examples += len(grp)
            win_wsum += st["batch_weight_sum"]
            win_loss_sum += st["weighted_loss_sum"]
            win_ce_sum += st["unweighted_ce_sum"]
            if st["aux_loss_mean"] is not None:
                win_aux_sum += float(st["aux_loss_mean"]) * len(grp)
                win_aux_c_acc += float(st["aux_corner_acc_mean"]) * len(grp)
                win_aux_e_mae += float(st["aux_empty_mae_mean"]) * len(grp)
                win_aux_cost_mae += float(st["aux_cost_mae_mean"]) * len(grp)

            if watch is not None and (epoch_step <= 3 or epoch_step % 10 == 0 or epoch_step == updates_per_epoch):
                super(HeadCapacityWatch, watch).emit_optimizer(
                    trial=trial_label,
                    epoch=1,
                    optimizer_step=epoch_step,
                    steps=updates_per_epoch,
                    mean_training_loss=epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                    samples_seen=min(scale_n, epoch_step * EFFECTIVE_BATCH),
                    batch_rows=[mix_rows[i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )

            is_end = epoch_step == updates_per_epoch
            if (epoch_step in (1, 2, 3)) or (epoch_step % 50 == 0) or is_end:
                win_sec = time.perf_counter() - win_t0
                event_id += 1
                t_rec: dict[str, Any] = {
                    "schema_version": 1,
                    "event_id": event_id,
                    "run_id": run_id,
                    "trial_id": trial_id,
                    "timestamp": now_iso(),
                    "epoch": 1,
                    "epoch_step": epoch_step,
                    "optimizer_step": epoch_step,
                    "window_examples": win_examples,
                    "window_objective_mean": win_loss_sum / max(win_wsum, 1e-12),
                    "window_teacher_ce_mean": win_ce_sum / win_examples,
                    "current_lrs": st["current_lrs"],
                    "lr_multiplier": st["lr_multiplier"],
                    "grad_norms_by_group": st["grad_norms_by_group"],
                    "delta_norms_from_init": st["delta_norms_from_init"],
                    "clipped": st["clipped"],
                    "window_train_seconds": win_sec,
                    "cumulative_train_seconds": cum_train_sec,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "actual_microbatch": micro,
                }
                if aux_head is not None:
                    t_rec["window_aux_loss_mean"] = win_aux_sum / win_examples
                    t_rec["window_aux_corner_acc"] = win_aux_c_acc / win_examples
                    t_rec["window_aux_empty_mae"] = win_aux_e_mae / win_examples
                    t_rec["window_aux_cost_mae"] = win_aux_cost_mae / win_examples
                _append_jsonl(train_log, t_rec)
                if epoch_step % 100 == 0 or is_end:
                    aux_msg = (
                        f" aux={t_rec['window_aux_loss_mean']:.4f} c_acc={t_rec['window_aux_corner_acc']:.3f}"
                        if aux_head is not None
                        else ""
                    )
                    _log(
                        f"[{trial_id}] ep=1/1 step={epoch_step}/{updates_per_epoch} "
                        f"loss={t_rec['window_objective_mean']:.4f} ce={t_rec['window_teacher_ce_mean']:.4f}"
                        f"{aux_msg} lr_m={st['lr_multiplier']:.3f} ({win_sec:.1f}s)"
                    )
                win_examples = 0
                win_wsum = 0.0
                win_loss_sum = 0.0
                win_ce_sum = 0.0
                win_aux_sum = 0.0
                win_aux_c_acc = 0.0
                win_aux_e_mae = 0.0
                win_aux_cost_mae = 0.0
                win_t0 = time.perf_counter()

            if epoch_step == MID_EVAL_STEP:
                mid_cid = f"step-{epoch_step:04d}"
                t_m0 = time.perf_counter()
                m_full = _evaluate_encoded_split_no_grad(
                    model, tok, ab_ctx["dev_full_rows"], encoded=dev_full_encoded, run_id=run_id, checkpoint_id=mid_cid, split_name="canon_dev_full_512"
                )
                m_onp = _evaluate_encoded_split_no_grad(
                    model, tok, onpolicy_dev_rows, encoded=onpolicy_dev_encoded, run_id=run_id, checkpoint_id=mid_cid, split_name="dagger_onpolicy_dev_256"
                )
                torch.cuda.synchronize()
                cum_eval_sec += time.perf_counter() - t_m0
                m_full_m = evaluate_extended_dev512(
                    ab_ctx["dev_full_rows"], m_full, ref_preds=ab_ctx["s0_refs"]["dev_full"], prev_preds=prev_full_preds, checkpoint_id=mid_cid, reference_checkpoint_id="S0_canonBL"
                )
                m_onp_m = evaluate_predictions(onpolicy_dev_rows, m_onp, ref_predictions=base_onpolicy_preds, checkpoint_id=mid_cid)
                mid_rec = {
                    "schema_version": 1,
                    "run_id": run_id,
                    "trial_id": trial_id,
                    "epoch_step": epoch_step,
                    "checkpoint_id": mid_cid,
                    "delta_norms_from_init": st["delta_norms_from_init"],
                    "dev_full_512": m_full_m,
                    "onpolicy_dev_256": m_onp_m,
                }
                _append_jsonl(mid_evals_log, mid_rec)
                mid_eval_records.append(mid_rec)
                mid_files = save_full24_lora_checkpoint(
                    ckpt_dir / mid_cid, model, meta, resolved_init_ckpt, extra_meta={"arm_key": arm_key, "prompt_mode": prompt_mode, "n_pause": n_pause}
                )
                ckpt_manifest.append({"checkpoint_id": mid_cid, "path": str((ckpt_dir / mid_cid).resolve()), "files": mid_files})
                _log(
                    f"[{trial_id}] MID-EVAL {mid_cid}: dev512_cost={m_full_m['all']['mean_cost']:.4f} hit={m_full_m['all']['best_hits']}/512 | "
                    f"onpolicy256_cost={m_onp_m['all']['mean_cost']:.4f} hit={m_onp_m['all']['best_hits']}/256"
                )

        # Endpoint epoch-001 eval
        cid = "epoch-001"
        t_ev0 = time.perf_counter()
        full_preds = _evaluate_encoded_split_no_grad(
            model, tok, ab_ctx["dev_full_rows"], encoded=dev_full_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_dev_full_512"
        )
        hist_preds = _evaluate_encoded_split_no_grad(
            model, tok, ab_ctx["dev_hist_rows"], encoded=dev_hist_encoded, run_id=run_id, checkpoint_id=cid, split_name="canon_dev_historical_256"
        )
        onpolicy_preds = _evaluate_encoded_split_no_grad(
            model, tok, onpolicy_dev_rows, encoded=onpolicy_dev_encoded, run_id=run_id, checkpoint_id=cid, split_name="dagger_onpolicy_dev_256"
        )
        torch.cuda.synchronize()
        cum_eval_sec += time.perf_counter() - t_ev0

        full_m = evaluate_extended_dev512(
            ab_ctx["dev_full_rows"], full_preds, ref_preds=ab_ctx["s0_refs"]["dev_full"], prev_preds=prev_full_preds, checkpoint_id=cid, reference_checkpoint_id="S0_canonBL"
        )
        hist_m = evaluate_predictions(ab_ctx["dev_hist_rows"], hist_preds, ref_predictions=ab_ctx["s0_refs"]["dev_hist"], checkpoint_id=cid)
        onp_m = evaluate_predictions(onpolicy_dev_rows, onpolicy_preds, ref_predictions=base_onpolicy_preds, checkpoint_id=cid)

        full_pred_path = pred_dir / f"dev-full-512-{cid}.jsonl"
        _write_jsonl_atomic(full_pred_path, full_preds)
        _write_jsonl_atomic(pred_dir / f"dev-historical-256-{cid}.jsonl", hist_preds)
        _write_jsonl_atomic(pred_dir / f"onpolicy-dev-256-{cid}.jsonl", onpolicy_preds)

        ep_rec = {
            "schema_version": 1,
            "run_id": run_id,
            "trial_id": trial_id,
            "epoch": 1,
            "checkpoint_id": cid,
            "step0_dev_full_512_all": step0_full_m["all"],
            "step0_onpolicy_dev_256_all": step0_onp_m["all"],
            "dev_full_512": full_m,
            "dev_historical_256": hist_m,
            "onpolicy_dev_256": onp_m,
            "delta_norms_from_init": st["delta_norms_from_init"],
        }
        _append_jsonl(epochs_log, ep_rec)

        ep_ckpt_dir = ckpt_dir / cid
        ep_files = save_full24_lora_checkpoint(
            ep_ckpt_dir, model, meta, resolved_init_ckpt, extra_meta={"arm_key": arm_key, "prompt_mode": prompt_mode, "n_pause": n_pause}
        )
        ckpt_manifest.append({"checkpoint_id": cid, "path": str(ep_ckpt_dir.resolve()), "files": ep_files})
        manifest_path = ckpt_dir / "manifest.json"
        write(manifest_path, {"schema_version": 1, "protocol_id": PROTOCOL_ID, "run_id": run_id, "trial_id": trial_id, "checkpoints": ckpt_manifest})

        if watch is not None:
            watch.emit_evaluation(
                arm=trial_id,
                scale_n=scale_n,
                train_seed=TRAIN_SEED,
                epoch=1,
                dev_loss=full_m["all"]["mean_cost"],
                dev_best_rate=full_m["all"]["best_rate"],
                stage="canon_dev_full_512",
            )
        _log(
            f"[{trial_id}] EPOCH 1/1 DONE: dev512_cost={full_m['all']['mean_cost']:.4f} sev={full_m['all']['severe_count']}/416 "
            f"hit={full_m['all']['best_hits']}/512 ce={full_m['all']['teacher_ce_mean']:.4f} | "
            f"hist256={hist_m['all']['mean_cost']:.4f} | onpolicy256_cost={onp_m['all']['mean_cost']:.4f} hit={onp_m['all']['best_hits']}/256"
        )
    finally:
        del model
        if aux_head is not None:
            del aux_head
        improve_lora._free_cuda()

    if prompt_mode == "rowcol_pause4":
        reload_res = verify_rowcol_independent_reload(
            ckpt_dir=ep_ckpt_dir,
            eval_rows=ab_ctx["dev_full_rows"],
            cached_preds_path=full_pred_path,
            validation_json_path=val_path,
            ckpt_manifest_path=manifest_path,
            checkpoint_id=cid,
            expected_base_digest=EXPECTED_BASE_SHA256,
            n_pause=n_pause,
        )
    else:
        reload_res = verify_full24_independent_reload(
            ckpt_dir=ep_ckpt_dir,
            eval_rows=ab_ctx["dev_full_rows"],
            cached_preds_path=full_pred_path,
            validation_json_path=val_path,
            ckpt_manifest_path=manifest_path,
            checkpoint_id=cid,
            expected_base_digest=EXPECTED_BASE_SHA256,
            endpoint_checkpoint_id=cid,
        )

    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "completed",
        "run_id": run_id,
        "arm_key": arm_key,
        "trial_id": trial_id,
        "spec": spec,
        "init_ckpt": str(resolved_init_ckpt),
        "init_ckpt_hashes": init_ckpt_hashes,
        "order_sha256": order_sha,
        "step0_dev_full_512": step0_full_m,
        "step0_onpolicy_dev_256": step0_onp_m,
        "fixed_endpoint_checkpoint": cid,
        "fixed_endpoint_dev_full_512": full_m,
        "fixed_endpoint_dev_historical_256": hist_m,
        "fixed_endpoint_onpolicy_dev_256": onp_m,
        "mid_evals": mid_eval_records,
        "independent_reload": reload_res,
        "timing": {"cumulative_train_seconds": cum_train_sec, "cumulative_eval_seconds": cum_eval_sec},
        "final_test_seeds_used": 0,
    }
    write(summary_path, summary)
    return summary


def _play_rowcol_over_seeds(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    n_pause: int = N_PAUSE_DEFAULT,
    cap: int = GAME_CAP,
    infer_batch_size: int = INFER_BATCH_GAMEPLAY,
    device: str = "cuda",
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
            watch.emit("gameplay", "running", stage=arm_label, games=len(seeds) - len(needed), total_games=len(seeds))
        reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device=device, merge_adapter=False)
        merged_applied = _merge_reloaded_for_fast_fp32_inference(reloaded)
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
                    "stop_reason": "natural_terminal",
                }
            done_in_run = 0
            while active:
                ready_items = []
                finished_seeds = []
                for seed, st in active.items():
                    sr = game_stop_reason(st["game"], cap)
                    if sr is not None:
                        st["stop_reason"] = stop_map[sr]
                        finished_seeds.append(seed)
                    else:
                        ready_items.append((seed, nested(st["game"].state), list(legal(st["game"].state))))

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
                        "canonical_bl": True,
                        "prompt_mode": "rowcol_pause4",
                        "n_pause": n_pause,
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
                    done_in_run += 1
                    print(
                        f"[{arm_label} {len(seeds) - len(needed) + done_in_run}/{len(seeds)}] "
                        f"seed={seed}: score={g.score}, tile={max(g.state)}, steps={g.turn}",
                        flush=True,
                    )
                    if watch is not None:
                        watch.emit("gameplay", "running", stage=arm_label, games=len(seeds) - len(needed) + done_in_run, total_games=len(seeds), seed=seed, score=g.score)

                if not ready_items:
                    continue

                boards = [b for _, b, _ in ready_items]
                opts_list = [o for _, _, o in ready_items]
                t_i0 = time.perf_counter()
                preds = predict_canonical_bl_rowcol_pause_batch(
                    reloaded, boards, opts_list, n_pause=n_pause, batch_size=infer_batch_size
                )
                torch.cuda.synchronize()
                per_item_dt = (time.perf_counter() - t_i0) / max(len(ready_items), 1)
                for (seed, before, opts), pred in zip(ready_items, preds, strict=True):
                    st = active[seed]
                    g = st["game"]
                    st["infer_sec"] += per_item_dt
                    act = pred["predicted"]
                    after_slide_flat, _ = slide(g.state, act)
                    gained, spawn = g.step(act)
                    cur_max = max(g.state)
                    for t in MILESTONE_TILES:
                        if cur_max >= t and st["first_reach"][str(t)] is None:
                            st["first_reach"][str(t)] = g.turn
                    rec_line = {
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
                        "d4_transform_id": pred["d4_transform_id"],
                    }
                    st["fh"].write(json.dumps(rec_line, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"[{arm_label}] Finished {len(needed)} games in {time.perf_counter() - t_arm0:.1f}s", flush=True)
        finally:
            for st in active.values():
                if st.get("fh") is not None:
                    st["fh"].close()
            reloaded.close()
            gc.collect()
            torch.cuda.empty_cache()

    return [existing[(arm_label, s)] for s in seeds]


def run_ablation_gameplay_50(
    *,
    run_root: Path,
    run_id: str,
    seed_isolation: dict[str, Any],
    arm_filter: str = "all",
    seeds: list[int] = FRESH_DEV50_SEEDS,
    teacher_dir: Path = TEACHER_DIR,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run 50-seed fresh dev blind-play & Expectimax depth-3 trace audit comparing AuxWM, RowColPause, and R2/R1/ep3."""
    games_dir = run_root / "games_fresh50"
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
            "cap": GAME_CAP,
            "target_tile": STOP_ON_TARGET,
            "seeds": list(seeds),
            "final_test_seeds_used": 0,
        },
    )

    t0 = time.perf_counter()
    teacher = Teacher(teacher_dir, depth=3)
    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_stats: dict[str, Any] = {}
    teacher_trace_errors: dict[str, Any] = {}

    if arm_filter in ("all", "aux_wm"):
        aux_ckpt = run_root / "trials/AuxWM_fromR1_1ep/checkpoints/epoch-001"
        aux_eps = _play_arm_over_seeds_ab(
            arm_label="AuxWM_fromR1_1ep",
            ckpt_dir=aux_ckpt,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            stage_name="ablation50_AuxWM",
            canonical_bl=True,
            cap=GAME_CAP,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            watch=watch,
        )
        arm_episodes["AuxWM_fromR1_1ep"] = aux_eps
        arm_stats["AuxWM_fromR1_1ep"] = _rollout_summary_stats(aux_eps, games_dir)
        teacher_trace_errors["AuxWM_fromR1_1ep"] = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=aux_eps, teacher=teacher)

    if arm_filter in ("all", "rowcol_pause"):
        rc_ckpt = run_root / "trials/RowColPause_fromR1_1ep/checkpoints/epoch-001"
        rc_eps = _play_rowcol_over_seeds(
            arm_label="RowColPause_fromR1_1ep",
            ckpt_dir=rc_ckpt,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            n_pause=N_PAUSE_DEFAULT,
            watch=watch,
        )
        arm_episodes["RowColPause_fromR1_1ep"] = rc_eps
        arm_stats["RowColPause_fromR1_1ep"] = _rollout_summary_stats(rc_eps, games_dir)
        teacher_trace_errors["RowColPause_fromR1_1ep"] = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=rc_eps, teacher=teacher)

    r2_games_dir = DEFAULT_R2_RUN / "games_fresh50"
    r2_sum = _strict_parse_json(DEFAULT_R2_RUN / "confirm50-summary.json")
    r2_eps = _load_verified_ab_arm_episodes(r2_games_dir, "DAgger_BL_R2_Full24_1ep", seeds)
    r1_eps = _load_verified_ab_arm_episodes(r2_games_dir, "DAgger_BL_R1_Full24_1ep", seeds)
    ep3_eps = _load_verified_ab_arm_episodes(r2_games_dir, "Full24_LoRA_bal_ep3", seeds)

    for ref_name in ("DAgger_BL_R2_Full24_1ep", "DAgger_BL_R1_Full24_1ep", "Full24_LoRA_bal_ep3"):
        arm_stats[f"{ref_name}_reused"] = r2_sum["arm_stats"][ref_name]
        teacher_trace_errors[f"{ref_name}_reused"] = r2_sum["teacher_trace_errors"][ref_name]

    paired: dict[str, Any] = {}
    for arm_name, eps in arm_episodes.items():
        paired[f"{arm_name}_vs_DAgger_BL_R2_Full24_1ep"] = _summarize_cohort(eps, r2_eps, f"{arm_name}_vs_DAgger_BL_R2_Full24_1ep")
        paired[f"{arm_name}_vs_DAgger_BL_R1_Full24_1ep"] = _summarize_cohort(eps, r1_eps, f"{arm_name}_vs_DAgger_BL_R1_Full24_1ep")
        paired[f"{arm_name}_vs_Full24_LoRA_bal_ep3"] = _summarize_cohort(eps, ep3_eps, f"{arm_name}_vs_Full24_LoRA_bal_ep3")
    if "AuxWM_fromR1_1ep" in arm_episodes and "RowColPause_fromR1_1ep" in arm_episodes:
        paired["AuxWM_fromR1_1ep_vs_RowColPause_fromR1_1ep"] = _summarize_cohort(
            arm_episodes["AuxWM_fromR1_1ep"], arm_episodes["RowColPause_fromR1_1ep"], "AuxWM_fromR1_1ep_vs_RowColPause_fromR1_1ep"
        )

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "arm_stats": arm_stats,
        "teacher_trace_errors": teacher_trace_errors,
        "paired_comparisons": paired,
        "elapsed_seconds": time.perf_counter() - t0,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "ablation-gameplay50-summary.json", out)
    return out


def run_aux_rowcol_audit(*, run_root: Path) -> dict[str, Any]:
    """Audit all JSON/JSONL artifacts, verify trace hashes, and confirm final_test_seeds_used == 0."""
    run_root = run_root.resolve()
    json_checked = 0
    jsonl_checked = 0
    traces_verified = 0
    errors: list[str] = []

    for p in sorted(run_root.rglob("*.json")):
        if p.name in ("artifacts.sha256.json", "audit.json"):
            continue
        obj = _strict_parse_json(p)
        json_checked += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
            errors.append(f"final_test_seeds_used != 0 in {p}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    games_dir = run_root / "games_fresh50"
    if (games_dir / "episodes.jsonl").is_file():
        eps = _strict_parse_jsonl(games_dir / "episodes.jsonl")
        for rec in eps:
            tp = games_dir / rec["trace_rel"]
            if rec.get("exception") is not None:
                errors.append(f"Episode exception in {rec.get('arm_label')} seed={rec.get('seed')}")
            if not tp.is_file():
                errors.append(f"Missing gameplay trace {tp}")
            elif digest(tp) != rec["trace_sha256"]:
                errors.append(f"Trace SHA mismatch for {tp}")
            traces_verified += 1

    passed = len(errors) == 0
    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "run_root": str(run_root),
        "strict_json_files_checked": json_checked,
        "strict_jsonl_files_checked": jsonl_checked,
        "gameplay_traces_verified": traces_verified,
        "final_test_seeds_used": 0,
        "errors": errors,
        "passed": passed,
    }
    write(run_root / "audit.json", audit)
    write_artifacts_sha256(run_root)
    print(
        f"[aux-rowcol-audit] {'PASSED' if passed else 'FAILED'}: json={json_checked} jsonl={jsonl_checked} "
        f"traces={traces_verified} errors={errors}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Aux/RowCol audit failed: {errors}")
    return audit


def run_short_trial_aux_rowcol(*, run_root: Path, argv: list[str] | None = None) -> dict[str, Any]:
    """Mandatory short trial: seed isolation, hidden/logit parity, 3-step gradient flow, reload parity & 2x5 smoke."""
    _configure_runtime(SEED_RUNTIME)
    run_root = run_root.resolve()
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_ablation_code(run_root, argv)
    write(run_root / "environment.json", _collect_environment())

    with HeadCapacityWatch(run_root) as watch:
        seed_iso = verify_ablation_seed_isolation(FRESH_DEV50_SEEDS)
        resolved_init_ckpt, init_hashes = _resolve_init_ckpt(DEFAULT_R1_CKPT)
        mix_rows = read(DEFAULT_R2_MIX)[:48]
        anchor_rows = read(DEFAULT_R2_ANCHOR)[:48]
        anchor_probs = [list(a["probabilities"]) for a in anchor_rows]
        dev_rows = read(DEFAULT_AB_ROOT / "data/canon-dev-full-512.jsonl")[:32]

        # 1) AuxWM short trial (live_hidden_and_logits parity + 3 steps + checkpoint reload)
        tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
        try:
            fit.no_dropout(model)
            encs_native = [native.record(tok, model, r) for r in mix_rows[:16]]
            with torch.no_grad():
                zs_ref = fit.live_logits(model, encs_native[:8])
                triples_ref = live_hidden_and_logits(model, encs_native[:8])
            parity_diff = max(float((zr.float() - zt.float()).abs().max().item()) for zr, (zt, _, _) in zip(zs_ref, triples_ref, strict=True))
            if parity_diff > 1e-5:
                raise RuntimeError(f"live_hidden_and_logits parity mismatch: {parity_diff}")

            parts = _partition_trainable_parameters(model)
            model.requires_grad_(False)
            for p in parts["head_params"] + parts["adapter_params"]:
                p.requires_grad_(True)
            init_snaps = {
                "head": [p.detach().cpu().clone() for p in parts["head_params"]],
                "adapter_all": [p.detach().cpu().clone() for p in parts["adapter_params"]],
                **{bk: [p.detach().cpu().clone() for _, p in items] for bk, items in parts["bands"].items()},
            }
            aux_head = AuxWorldModelHead(hidden_dim=int(model.head.q.in_features), mlp_dim=256).to(
                device=model.head.q.weight.device, dtype=torch.float32
            )
            aux_targets = [compute_aux_slide_targets(r) for r in mix_rows[:48]]
            opt = torch.optim.AdamW(
                [
                    {"params": parts["head_params"], "lr": 7.5e-6},
                    {"params": parts["adapter_params"], "lr": 2.0e-6},
                    {"params": list(aux_head.parameters()), "lr": AUX_LR},
                ],
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
            )
            aux_steps = []
            for st_i in range(1, 4):
                grp = list(range((st_i - 1) * 16, st_i * 16))
                step_encs = [native.record(tok, model, mix_rows[i]) for i in range(48)]
                st = _run_ablation_step(
                    model=model,
                    opt=opt,
                    parts=parts,
                    init_snaps=init_snaps,
                    train_rows=mix_rows,
                    train_encoded=step_encs,
                    anchor_probs_list=anchor_probs,
                    group_indices=grp,
                    microbatch=8,
                    optimizer_step=st_i,
                    total_steps=1250,
                    head_lr=7.5e-6,
                    adapter_lr=2.0e-6,
                    aux_head=aux_head,
                    aux_targets_list=aux_targets,
                    aux_lr=AUX_LR,
                    aux_weight=AUX_LOSS_WEIGHT,
                )
                aux_steps.append({"step": st_i, "grad_norms": st["grad_norms_by_group"], "aux_loss": st["aux_loss_mean"], "corner_acc": st["aux_corner_acc_mean"]})
                if st_i == 3:
                    super(HeadCapacityWatch, watch).emit_optimizer(
                        trial="AuxWM_short_trial", epoch=1, optimizer_step=3, steps=1250,
                        mean_training_loss=st["weighted_loss_sum"] / st["batch_weight_sum"],
                        samples_seen=48, batch_rows=[mix_rows[i] for i in grp], batch_indices=grp,
                        pre_update_logits=st["pre_update_logits"],
                    )
            ckpt_a = run_root / "ckpt_aux_short"
            save_full24_lora_checkpoint(ckpt_a, model, meta, resolved_init_ckpt, extra_meta={"arm_key": "aux_wm"})
            dev_preds_a = _evaluate_encoded_split_no_grad(
                model, tok, dev_rows, encoded=[native.record(tok, model, r) for r in dev_rows], run_id=run_id, checkpoint_id="aux-short", split_name="dev32"
            )
            preds_a_path = run_root / "aux-short-preds.jsonl"
            _write_jsonl_atomic(preds_a_path, dev_preds_a)
        finally:
            del model
            del aux_head
            improve_lora._free_cuda()

        val_a = verify_full24_independent_reload(
            ckpt_dir=ckpt_a,
            eval_rows=dev_rows,
            cached_preds_path=preds_a_path,
            validation_json_path=run_root / "aux-short-val.json",
            ckpt_manifest_path=run_root / "aux-short-manifest.json",
            checkpoint_id="aux-short",
            expected_base_digest=EXPECTED_BASE_SHA256,
            endpoint_checkpoint_id="aux-short",
        )

        # 2) RowColPause short trial (token limits + 3 steps + reload + 2x5 smoke)
        tok2, model2, meta2 = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
        try:
            fit.no_dropout(model2)
            parts2 = _partition_trainable_parameters(model2)
            model2.requires_grad_(False)
            for p in parts2["head_params"] + parts2["adapter_params"]:
                p.requires_grad_(True)
            init_snaps2 = {
                "head": [p.detach().cpu().clone() for p in parts2["head_params"]],
                "adapter_all": [p.detach().cpu().clone() for p in parts2["adapter_params"]],
                **{bk: [p.detach().cpu().clone() for _, p in items] for bk, items in parts2["bands"].items()},
            }
            rc_encs = [encode_rowcol_pause(tok2, model2, r, n_pause=N_PAUSE_DEFAULT) for r in mix_rows[:48]]
            max_state_tok = max(int(e["state_tokens"]) for e in rc_encs)
            max_total_tok = max(len(e["ids"]) for e in rc_encs)
            opt2 = torch.optim.AdamW(
                [{"params": parts2["head_params"], "lr": 1.5e-5}, {"params": parts2["adapter_params"], "lr": 4.0e-6}],
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
            )
            rc_steps = []
            for st_i in range(1, 4):
                grp = list(range((st_i - 1) * 16, st_i * 16))
                st2 = _run_ablation_step(
                    model=model2,
                    opt=opt2,
                    parts=parts2,
                    init_snaps=init_snaps2,
                    train_rows=mix_rows,
                    train_encoded=rc_encs,
                    anchor_probs_list=anchor_probs,
                    group_indices=grp,
                    microbatch=8,
                    optimizer_step=st_i,
                    total_steps=1250,
                    head_lr=1.5e-5,
                    adapter_lr=4.0e-6,
                )
                rc_steps.append({"step": st_i, "grad_norms": st2["grad_norms_by_group"]})

            ckpt_b = run_root / "ckpt_rc_short"
            save_full24_lora_checkpoint(ckpt_b, model2, meta2, resolved_init_ckpt, extra_meta={"arm_key": "rowcol_pause", "n_pause": N_PAUSE_DEFAULT})
            dev_preds_b = _evaluate_encoded_split_no_grad(
                model2, tok2, dev_rows, encoded=[encode_rowcol_pause(tok2, model2, r, n_pause=N_PAUSE_DEFAULT) for r in dev_rows],
                run_id=run_id, checkpoint_id="rc-short", split_name="dev32",
            )
            preds_b_path = run_root / "rc-short-preds.jsonl"
            _write_jsonl_atomic(preds_b_path, dev_preds_b)
        finally:
            del model2
            improve_lora._free_cuda()

        val_b = verify_rowcol_independent_reload(
            ckpt_dir=ckpt_b,
            eval_rows=dev_rows,
            cached_preds_path=preds_b_path,
            validation_json_path=run_root / "rc-short-val.json",
            ckpt_manifest_path=run_root / "rc-short-manifest.json",
            checkpoint_id="rc-short",
            expected_base_digest=EXPECTED_BASE_SHA256,
            n_pause=N_PAUSE_DEFAULT,
        )

        smoke_eps = _play_rowcol_over_seeds(
            arm_label="rc_smoke", ckpt_dir=ckpt_b, seeds=FRESH_DEV50_SEEDS[:2],
            games_dir=run_root / "games_smoke", run_id=run_id, n_pause=N_PAUSE_DEFAULT, cap=5, infer_batch_size=2, watch=watch,
        )
        watch.emit_evaluation(arm="aux_rowcol_short_trial", scale_n=len(dev_rows), train_seed=SEED_RUNTIME, epoch=1, dev_loss=0.0, dev_best_rate=1.0, stage="short_trial_done")

        out = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "generated_at": now_iso(),
            "seed_isolation": seed_iso,
            "init_ckpt_hashes": init_hashes,
            "live_hidden_and_logits_max_diff": parity_diff,
            "aux_wm_steps": aux_steps,
            "aux_wm_reload": val_a,
            "rowcol_max_state_tokens": max_state_tok,
            "rowcol_max_total_tokens": max_total_tok,
            "rowcol_steps": rc_steps,
            "rowcol_reload": val_b,
            "smoke_scores": [ep["score"] for ep in smoke_eps],
            "code_hashes": code_hashes,
            "final_test_seeds_used": 0,
            "passed": True,
        }
        write(run_root / "short-trial-summary.json", out)
    write_artifacts_sha256(run_root)
    print(f"[aux-rowcol-short-trial] PASSED: hidden_diff={parity_diff:.2e}, max_tok={max_total_tok}", flush=True)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Two-arm blind-play ablation: AuxWM vs RowColPause")
    p.add_argument("--mode", choices=["short-trial", "train", "gameplay", "audit", "all"], default="all")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--arm", choices=["all", "aux_wm", "rowcol_pause"], default="all")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    _configure_runtime(SEED_RUNTIME)

    if args.mode == "short-trial":
        run_short_trial_aux_rowcol(run_root=args.run_root, argv=argv)
        return
    if args.mode == "audit":
        run_aux_rowcol_audit(run_root=args.run_root)
        return

    run_root = args.run_root.resolve()
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_ablation_code(run_root, argv)
    if not (run_root / "environment.json").is_file():
        write(run_root / "environment.json", _collect_environment())
    seed_iso = verify_ablation_seed_isolation(FRESH_DEV50_SEEDS)
    ab_ctx = _load_ab_canonical_context(DEFAULT_AB_ROOT)

    with HeadCapacityWatch(run_root) as watch:
        if args.mode in ("train", "all"):
            arms = ["aux_wm", "rowcol_pause"] if args.arm == "all" else [args.arm]
            for arm_key in arms:
                run_ablation_arm(arm_key=arm_key, run_root=run_root, run_id=run_id, ab_ctx=ab_ctx, code_hashes=code_hashes, watch=watch)
        if args.mode in ("gameplay", "all"):
            run_ablation_gameplay_50(run_root=run_root, run_id=run_id, seed_isolation=seed_iso, arm_filter=args.arm, watch=watch)

    run_aux_rowcol_audit(run_root=run_root)


if __name__ == "__main__":
    main()
