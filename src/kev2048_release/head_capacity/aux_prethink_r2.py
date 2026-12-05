"""Controlled R2-warm-started two-arm blind-play ablation: PureAux vs RowCol+PreThink+Aux."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from ..teacher import Teacher
from .aux_rowcol_ablation import (
    AuxWorldModelHead,
    _configure_runtime,
    _evaluate_encoded_split_no_grad,
    _run_ablation_step,
    compute_aux_loss,
    compute_aux_slide_targets,
    live_hidden_and_logits,
)
from .canonical_d4 import (
    DIRECTIONS,
    canonicalize_board_bl,
    inverse_action,
    transform_action,
)
from .continue30 import BASE_DIR, _collect_environment
from .dagger_bl import (
    DAGGER_DEV_SEEDS,
    DAGGER_R2_DEV_SEEDS,
    DAGGER_R2_TRAIN_SEEDS,
    DAGGER_TRAIN_SEEDS,
    EXPECTED_BASE_SHA256,
    FRESH_DEV50_SEEDS,
    TEACHER_DIR,
    _rollout_summary_stats,
    _trace_teacher_stage_metrics,
)
from .explore_8h import evaluate_extended_dev512, safe_trial_label
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP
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
    _partition_trainable_parameters,
    _resolve_init_ckpt,
    save_full24_lora_checkpoint,
    verify_full24_independent_reload,
)
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .h1_scaled_ablation import DEFAULT_AB_ROOT, OBJECTIVE_CFG, _load_ab_canonical_context
from .metrics import evaluate_predictions
from .models import get_base_lm, load_arm_checkpoint
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import (
    BETAS,
    EFFECTIVE_BATCH,
    EPS,
    WEIGHT_DECAY,
    _append_jsonl,
    _write_jsonl_atomic,
    now_iso,
)
from .watch import HeadCapacityWatch

PROTOCOL_ID = "aux-prethink-r2-v1"
TRAIN_SEED = 96730401
SEED_RUNTIME = TRAIN_SEED
MID_EVAL_STEP = 625

N_THINK_DEFAULT = 4
THINK_TOKEN = "<think>"
EXPECTED_THINK_TOKEN_ID = 248068
AUX_LOSS_WEIGHT = 0.30
AUX_LR = 3e-4

DEFAULT_R2_RUN = Path("runs/dagger-bl-r2-20261126")
DEFAULT_R2_CKPT = DEFAULT_R2_RUN / "trials/DAgger_BL_R2_Full24_1ep/checkpoints/epoch-001"
EXPECTED_R2_HEAD_SHA256 = "47ed784b31acdbbc0eb99ca7995f26c04f720d38731f2b6827a6a18bfd824a8c"
EXPECTED_R2_ADAPTER_SHA256 = "883874488022895b181142d797fe9387397323ddc45348a4f63f50790137a177"
DEFAULT_R2_MIX = DEFAULT_R2_RUN / "data/dagger-r2-mix-20000.jsonl"
DEFAULT_R2_ONPOLICY_DEV = DEFAULT_R2_RUN / "data/dagger-onpolicy-dev-256.jsonl"
DEFAULT_R2_DEV512_PREDS = DEFAULT_R2_RUN / "trials/DAgger_BL_R2_Full24_1ep/predictions/dev-full-512-epoch-001.jsonl"
DEFAULT_R2_ONPOLICY_PREDS = DEFAULT_R2_RUN / "trials/DAgger_BL_R2_Full24_1ep/predictions/dagger-onpolicy-dev-256-epoch-001.jsonl"
DEFAULT_PLAN_DIR = Path("runs/preparation-20261123")

BLIND_DEV50_SEEDS: list[int] = list(range(3111279000, 3111279050))

ARM_SPECS: dict[str, dict[str, Any]] = {
    "pure_aux": {
        "trial_id": "PureAux_fromR2_1ep",
        "head_lr": 1.0e-5,
        "adapter_lr": 2.5e-6,
        "aux_lr": AUX_LR,
        "aux_weight": AUX_LOSS_WEIGHT,
        "prompt_mode": "native",
        "n_think": 0,
    },
    "rowcol_prethink_aux": {
        "trial_id": "RowColPreThinkAux_fromR2_1ep",
        "head_lr": 1.5e-5,
        "adapter_lr": 4.0e-6,
        "aux_lr": AUX_LR,
        "aux_weight": AUX_LOSS_WEIGHT,
        "prompt_mode": "rowcol_prethink4",
        "n_think": N_THINK_DEFAULT,
    },
}


def _snapshot_prethink_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.aux_prethink_r2", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def verify_blind_dev_seed_isolation(seeds: list[int], *, plan_dir: Path = DEFAULT_PLAN_DIR) -> dict[str, Any]:
    """Ensure zero overlap between blind-dev seeds and final_test, all plan.json splits, and prior DAgger/dev cohorts."""
    plan = load_plan(plan_dir)
    final_seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(final_seeds) != 500 or identity(final_seeds) != FINAL_TEST_IDENTITY:
        raise RuntimeError("Sealed final_test split verification failed")

    seed_set = {int(s) for s in seeds}
    if len(seed_set) != len(seeds):
        raise RuntimeError("Duplicate seeds in blind-dev cohort")

    overlap_final = len(seed_set & set(final_seeds))
    if overlap_final != 0:
        raise RuntimeError(f"Forbidden overlap with sealed final_test seeds: {overlap_final}")

    for split_name, split_vals in plan["seeds"].items():
        if split_name == "final_test":
            continue
        ov = len(seed_set & {int(s) for s in split_vals})
        if ov != 0:
            raise RuntimeError(f"Blind-dev seeds overlap plan split {split_name}: {ov}")

    prior_cohorts = {
        "DAGGER_TRAIN_SEEDS": DAGGER_TRAIN_SEEDS,
        "DAGGER_DEV_SEEDS": DAGGER_DEV_SEEDS,
        "DAGGER_R2_TRAIN_SEEDS": DAGGER_R2_TRAIN_SEEDS,
        "DAGGER_R2_DEV_SEEDS": DAGGER_R2_DEV_SEEDS,
        "FRESH_DEV50_SEEDS": FRESH_DEV50_SEEDS,
    }
    for cname, cvals in prior_cohorts.items():
        ov = len(seed_set & {int(s) for s in cvals})
        if ov != 0:
            raise RuntimeError(f"Blind-dev seeds overlap prior cohort {cname}: {ov}")

    return {
        "final_test_identity": FINAL_TEST_IDENTITY,
        "final_test_count": len(final_seeds),
        "eval_seed_count": len(seeds),
        "overlap_with_final_test": 0,
        "overlap_with_plan_and_prior_cohorts": 0,
        "final_test_seeds_used": 0,
    }


def _assert_no_aux_files(ckpt_dir: Path) -> None:
    """Confirm saved checkpoint directory contains zero Aux head weights."""
    aux_files = [p.name for p in ckpt_dir.iterdir() if "aux" in p.name.lower()]
    if aux_files:
        raise RuntimeError(f"Checkpoint must discard AuxWorldModelHead cleanly, found: {aux_files}")


def encode_rowcol_prethink(tok, model, row: dict[str, Any], *, n_think: int = N_THINK_DEFAULT) -> dict[str, Any]:
    """Encode board + cols followed by n_think <think> slots BEFORE <opt> choices and <decide>."""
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
    if enc.get("option_isolation"):
        raise RuntimeError("Pre-think causal splicing requires option_isolation=False contiguous positions")

    if n_think > 0:
        think_id = int(tok.convert_tokens_to_ids(THINK_TOKEN))
        if think_id != EXPECTED_THINK_TOKEN_ID:
            raise RuntimeError(f"Unexpected <think> token id: {think_id} != {EXPECTED_THINK_TOKEN_ID}")
        if hasattr(tok, "convert_ids_to_tokens") and tok.convert_ids_to_tokens(think_id) != THINK_TOKEN:
            raise RuntimeError(f"Tokenizer id {think_id} does not map back to {THINK_TOKEN}")

        o_id = int(tok.convert_tokens_to_ids(kev_model.SPECIAL[2]))
        c_id = int(tok.convert_tokens_to_ids(kev_model.SPECIAL[3]))
        d_id = int(tok.convert_tokens_to_ids(kev_model.SPECIAL[4]))

        ids0 = list(enc["ids"])
        seg0 = list(enc["seg"])
        pos0 = list(enc["pos"])
        opt0 = list(enc["opt"])
        insert_pos = ids0.index(o_id)

        if pos0 != list(range(len(ids0))):
            raise RuntimeError("Unexpected non-contiguous baseline positions before <think> splice")
        if seg0[insert_pos] != 1 or opt0[insert_pos] != 0 or opt0[insert_pos - 1] != kev_model.OPT_NONE:
            raise RuntimeError(f"Invalid <think> insertion boundary at idx={insert_pos}")

        ids = ids0[:insert_pos] + [think_id] * n_think + ids0[insert_pos:]
        seg = seg0[:insert_pos] + [1] * n_think + seg0[insert_pos:]
        opt = opt0[:insert_pos] + [kev_model.OPT_NONE] * n_think + opt0[insert_pos:]
        pos = list(range(len(ids)))
        opt_idx = [[int(idx) + n_think for idx in q_opts] for q_opts in enc["opt_idx"]]
        decide_idx = [int(idx) + n_think for idx in enc["decide_idx"]]
        think_idx = list(range(insert_pos, insert_pos + n_think))

        if max(think_idx) >= min(opt_idx[0]):
            raise RuntimeError(f"Causal order violated: think_idx={think_idx} must precede opt_idx={opt_idx[0]}")
        if ids[insert_pos + n_think] != o_id:
            raise RuntimeError("First token after <think> slots is not <opt>")
        if not all(ids[idx] == c_id for idx in opt_idx[0]):
            raise RuntimeError("opt_idx no longer aligns with </opt> delimiter")
        if ids[decide_idx[0]] != d_id:
            raise RuntimeError("decide_idx no longer aligns with <decide> delimiter")

        enc["ids"] = ids
        enc["seg"] = seg
        enc["pos"] = pos
        enc["opt"] = opt
        enc["opt_idx"] = opt_idx
        enc["decide_idx"] = decide_idx
        enc["think_idx"] = think_idx
    else:
        enc["think_idx"] = []

    if len(enc["ids"]) > kev_model.MAX_BRANCH:
        raise RuntimeError(f"RowColPreThink sequence exceeds MAX_BRANCH: {len(enc['ids'])} > {kev_model.MAX_BRANCH}")
    return enc


def _encode_split(tok, model, rows: list[dict[str, Any]], *, prompt_mode: str, n_think: int) -> list[dict[str, Any]]:
    if prompt_mode == "native":
        return [native.record(tok, model, r) for r in rows]
    if prompt_mode == "rowcol_prethink4":
        return [encode_rowcol_prethink(tok, model, r, n_think=n_think) for r in rows]
    raise ValueError(f"Unknown prompt_mode: {prompt_mode}")


def precompute_r2_anchor_probs(
    *,
    run_root: Path,
    ab_ctx: dict[str, Any],
    mix_path: Path = DEFAULT_R2_MIX,
    init_ckpt: Path = DEFAULT_R2_CKPT,
    r2_ref_preds_path: Path = DEFAULT_R2_DEV512_PREDS,
    watch: HeadCapacityWatch | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Precompute FP32 merged R2 KL anchor probabilities over the 20,000 mixed rows."""
    data_dir = run_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    anchor_path = data_dir / "ref-probs-r2-epoch-001-20000.jsonl"
    sum_path = data_dir / "anchor-r2-summary.json"
    mix_rows = read(mix_path)
    resolved_init, init_hashes = _resolve_init_ckpt(init_ckpt)
    if init_hashes["head.pt"] != EXPECTED_R2_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_R2_ADAPTER_SHA256:
        raise RuntimeError(f"Unexpected R2 init checkpoint hashes: {init_hashes}")

    if sum_path.is_file() and anchor_path.is_file():
        saved = _strict_parse_json(sum_path)
        if (
            saved.get("passed")
            and saved.get("mix_row_count") == len(mix_rows)
            and saved.get("init_ckpt_hashes") == init_hashes
            and digest(anchor_path) == saved.get("anchor_sha256")
        ):
            print("[prethink-r2] Reusing verified precomputed R2 anchor probabilities.", flush=True)
            return anchor_path, saved

    t0 = time.perf_counter()
    r2_dev_refs = read(r2_ref_preds_path.resolve())
    reloaded = load_arm_checkpoint(BASE_DIR, resolved_init, device="cuda", merge_adapter=False)
    try:
        actual_base = improve_lora._base_digest(reloaded.model)
        if actual_base != EXPECTED_BASE_SHA256:
            raise RuntimeError(f"Frozen base SHA mismatch in R2 anchor load: {actual_base}")
        if not _merge_reloaded_for_fast_fp32_inference(reloaded):
            raise RuntimeError("Failed to merge R2 LoRA adapter for FP32 anchor precompute")

        check_rows = ab_ctx["dev_full_rows"][:64]
        check_preds = reloaded.predict_rows(check_rows, batch_size=ENCODE_BATCH_FAST_FP32)
        parity_max = max(
            max(abs(a - b) for a, b in zip(lp["probabilities"], cp["probabilities"], strict=True))
            for lp, cp in zip(check_preds, r2_dev_refs[:64], strict=True)
        )
        parity_flips = sum(
            1 for lp, cp in zip(check_preds, r2_dev_refs[:64], strict=True) if lp["predicted"] != cp["predicted_action"]
        )
        if parity_max > 1e-4 or parity_flips != 0:
            raise RuntimeError(f"R2 merged parity failed before anchor precompute: max_diff={parity_max}, flips={parity_flips}")

        anchor_rows: list[dict[str, Any]] = []
        chunk_sz = 512
        for start in range(0, len(mix_rows), chunk_sz):
            sub = mix_rows[start : start + chunk_sz]
            if watch is not None:
                watch.emit("prepare", "running", stage="precompute_r2_anchor", done=start, total=len(mix_rows))
            preds = reloaded.predict_rows(sub, batch_size=32)
            for row, pred in zip(sub, preds, strict=True):
                anchor_rows.append({"row_id": row["row_id"], "probabilities": [float(v) for v in pred["probabilities"]]})
            if (start // chunk_sz) % 8 == 0 or start + chunk_sz >= len(mix_rows):
                print(f"[prethink-r2] R2 anchor scored {min(start + chunk_sz, len(mix_rows))}/{len(mix_rows)}", flush=True)
        if watch is not None:
            watch.emit("prepare", "running", stage="precompute_r2_anchor", done=len(mix_rows), total=len(mix_rows))
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()

    _write_jsonl_atomic(anchor_path, anchor_rows)
    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "generated_at": now_iso(),
        "init_ckpt": str(resolved_init),
        "init_ckpt_hashes": init_hashes,
        "frozen_base_sha256": EXPECTED_BASE_SHA256,
        "merged_parity_64_max_diff": float(parity_max),
        "merged_parity_64_flips": int(parity_flips),
        "mix_row_count": len(mix_rows),
        "anchor_rel": anchor_path.relative_to(run_root).as_posix(),
        "anchor_sha256": digest(anchor_path),
        "anchor_seconds": time.perf_counter() - t0,
        "passed": True,
        "final_test_seeds_used": 0,
    }
    write(sum_path, out)
    if watch is not None:
        watch.emit_evaluation(
            arm="DAgger_BL_R2_anchor",
            scale_n=len(mix_rows),
            train_seed=TRAIN_SEED,
            epoch=0,
            dev_loss=float(parity_max),
            dev_best_rate=1.0,
            stage="r2_anchor_done",
        )
    return anchor_path, out


@torch.no_grad()
def predict_canonical_bl_rowcol_prethink_batch(
    reloaded,
    boards: list[list[list[int]]],
    valid_moves_list: list[list[str]],
    *,
    n_think: int = N_THINK_DEFAULT,
    batch_size: int = INFER_BATCH_GAMEPLAY,
) -> list[dict[str, Any]]:
    """Run single-forward canonBL inference using Row+Col Dual-View + Pre-Opt Think encoding."""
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
            encode_rowcol_prethink(reloaded.tok, reloaded.model, {"board": canon_board, "valid_moves": canon_valid}, n_think=n_think)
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
            raise RuntimeError(f"RowColPreThink inverse action mismatch: chosen={chosen_orig}")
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


def verify_rowcol_prethink_independent_reload(
    *,
    ckpt_dir: Path,
    eval_rows: list[dict[str, Any]],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
    expected_base_digest: str,
    n_think: int = N_THINK_DEFAULT,
    eval_batch_size: int = ENCODE_BATCH_FAST_FP32,
) -> dict[str, Any]:
    """Verify unmerged 512-row AND merged 64-row FP32 reload parity for RowColPreThink checkpoints."""
    _assert_no_aux_files(ckpt_dir)
    ref_preds = read(cached_preds_path)[: len(eval_rows)]
    t0 = time.perf_counter()
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
    load_sec = time.perf_counter() - t0
    try:
        actual_base_digest = improve_lora._base_digest(reloaded.model)
        if actual_base_digest != expected_base_digest:
            raise RuntimeError(f"Frozen Qwen base digest changed: {actual_base_digest} != {expected_base_digest}")

        def _predict_rc_prethink(rows_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
            encs = [encode_rowcol_prethink(reloaded.tok, reloaded.model, r, n_think=n_think) for r in rows_in]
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
        live_unmerged = _predict_rc_prethink(eval_rows)
        eval_sec = time.perf_counter() - t1

        parity_n = min(64, len(eval_rows))
        merged_ok = _merge_reloaded_for_fast_fp32_inference(reloaded)
        live_merged = _predict_rc_prethink(eval_rows[:parity_n]) if merged_ok else []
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
            "prompt_mode": "rowcol_prethink4",
            "n_think": n_think,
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
        raise RuntimeError(f"RowColPreThink independent reload parity failed: {val[checkpoint_id]}")
    return val[checkpoint_id]


def measure_aux_think_grad_penetration(
    model,
    aux_head: AuxWorldModelHead,
    enc: dict[str, Any],
    row: dict[str, Any],
    *,
    detach_decide_for_aux: bool = False,
) -> list[float]:
    """Measure input-embedding L2 gradient norms on all <think> slots from L_aux alone."""
    think_idx = list(enc.get("think_idx", []))
    if not think_idx:
        raise ValueError("Encoded record has no think_idx slots")

    embed_mod = get_base_lm(model).embed_tokens
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        out.requires_grad_(True)
        out.retain_grad()
        captured.append(out)

    model.zero_grad(set_to_none=True)
    aux_head.zero_grad(set_to_none=True)
    handle = embed_mod.register_forward_hook(_hook)
    try:
        triples = live_hidden_and_logits(model, [enc])
        _z, h_d, h_o = triples[0]
        h_d_in = h_d.detach() if detach_decide_for_aux else h_d
        tgt_t = torch.tensor(compute_aux_slide_targets(row), dtype=torch.float32, device=h_o.device)
        aux_preds = aux_head(h_d_in, h_o)
        l_aux, _ = compute_aux_loss(aux_preds, tgt_t)
        l_aux.backward()
        if not captured or captured[0].grad is None:
            raise RuntimeError("Missing input embedding gradient on embed_tokens hook")
        emb_grad = captured[0].grad[0]
        norms = [float(emb_grad[t].detach().float().norm().item()) for t in think_idx]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        aux_head.zero_grad(set_to_none=True)
    return norms


def run_prethink_arm(
    *,
    arm_key: str,
    run_root: Path,
    run_id: str,
    ab_ctx: dict[str, Any],
    anchor_path: Path,
    init_ckpt: Path = DEFAULT_R2_CKPT,
    mix_path: Path = DEFAULT_R2_MIX,
    onpolicy_dev_path: Path = DEFAULT_R2_ONPOLICY_DEV,
    base_onpolicy_preds_path: Path = DEFAULT_R2_ONPOLICY_PREDS,
    prev_dev512_preds_path: Path = DEFAULT_R2_DEV512_PREDS,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Warm-start 1 epoch from R2 epoch-001 on 20k mixed rows with AuxWorldModelHead."""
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
    if init_ckpt_hashes["head.pt"] != EXPECTED_R2_HEAD_SHA256 or init_ckpt_hashes["adapter_model.safetensors"] != EXPECTED_R2_ADAPTER_SHA256:
        raise RuntimeError(f"Unexpected R2 init checkpoint hashes: {init_ckpt_hashes}")

    mix_rows = read(mix_path)
    anchor_rows = read(anchor_path)
    onpolicy_dev_rows = read(onpolicy_dev_path)
    base_onpolicy_preds = read(base_onpolicy_preds_path)
    prev_full_preds = read(prev_dev512_preds_path)
    anchor_probs_list = [list(ar["probabilities"]) for ar in anchor_rows]
    aux_targets_list = [compute_aux_slide_targets(r) for r in mix_rows]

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

        hidden_dim = int(model.head.q.in_features)
        aux_head = AuxWorldModelHead(hidden_dim=hidden_dim, mlp_dim=256).to(
            device=model.head.q.weight.device, dtype=torch.float32
        )
        opt = torch.optim.AdamW(
            [
                {"params": parts["head_params"], "lr": float(spec["head_lr"])},
                {"params": parts["adapter_params"], "lr": float(spec["adapter_lr"])},
                {"params": list(aux_head.parameters()), "lr": float(spec["aux_lr"])},
            ],
            betas=BETAS,
            eps=EPS,
            weight_decay=WEIGHT_DECAY,
        )
        trial_label = safe_trial_label(ARM_NAME, trial_id, TRAIN_SEED)

        prompt_mode = str(spec["prompt_mode"])
        n_think = int(spec["n_think"])
        t_enc0 = time.perf_counter()
        train_encoded = _encode_split(tok, model, mix_rows, prompt_mode=prompt_mode, n_think=n_think)
        dev_full_encoded = _encode_split(tok, model, ab_ctx["dev_full_rows"], prompt_mode=prompt_mode, n_think=n_think)
        dev_hist_encoded = _encode_split(tok, model, ab_ctx["dev_hist_rows"], prompt_mode=prompt_mode, n_think=n_think)
        onpolicy_dev_encoded = _encode_split(tok, model, onpolicy_dev_rows, prompt_mode=prompt_mode, n_think=n_think)
        _log(f"[{trial_id}] Encoded splits ({prompt_mode}) in {time.perf_counter() - t_enc0:.1f}s")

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
                    "window_aux_loss_mean": win_aux_sum / win_examples,
                    "window_aux_corner_acc": win_aux_c_acc / win_examples,
                    "window_aux_empty_mae": win_aux_e_mae / win_examples,
                    "window_aux_cost_mae": win_aux_cost_mae / win_examples,
                }
                _append_jsonl(train_log, t_rec)
                if epoch_step % 100 == 0 or is_end:
                    _log(
                        f"[{trial_id}] ep=1/1 step={epoch_step}/{updates_per_epoch} "
                        f"loss={t_rec['window_objective_mean']:.4f} ce={t_rec['window_teacher_ce_mean']:.4f} "
                        f"aux={t_rec['window_aux_loss_mean']:.4f} c_acc={t_rec['window_aux_corner_acc']:.3f} "
                        f"lr_m={st['lr_multiplier']:.3f} ({win_sec:.1f}s)"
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
                mid_ckpt_dir = ckpt_dir / mid_cid
                mid_files = save_full24_lora_checkpoint(
                    mid_ckpt_dir, model, meta, resolved_init_ckpt, extra_meta={"arm_key": arm_key, "prompt_mode": prompt_mode, "n_think": n_think}
                )
                _assert_no_aux_files(mid_ckpt_dir)
                ckpt_manifest.append({"checkpoint_id": mid_cid, "path": str(mid_ckpt_dir.resolve()), "files": mid_files})
                _log(
                    f"[{trial_id}] MID-EVAL {mid_cid}: dev512_cost={m_full_m['all']['mean_cost']:.4f} hit={m_full_m['all']['best_hits']}/512 | "
                    f"onpolicy256_cost={m_onp_m['all']['mean_cost']:.4f} hit={m_onp_m['all']['best_hits']}/256"
                )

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
            ep_ckpt_dir, model, meta, resolved_init_ckpt, extra_meta={"arm_key": arm_key, "prompt_mode": prompt_mode, "n_think": n_think}
        )
        _assert_no_aux_files(ep_ckpt_dir)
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
        del aux_head
        improve_lora._free_cuda()

    if prompt_mode == "rowcol_prethink4":
        reload_res = verify_rowcol_prethink_independent_reload(
            ckpt_dir=ep_ckpt_dir,
            eval_rows=ab_ctx["dev_full_rows"],
            cached_preds_path=full_pred_path,
            validation_json_path=val_path,
            ckpt_manifest_path=manifest_path,
            checkpoint_id=cid,
            expected_base_digest=EXPECTED_BASE_SHA256,
            n_think=n_think,
        )
    else:
        _assert_no_aux_files(ep_ckpt_dir)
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
        "anchor_path": str(anchor_path),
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


def _play_rowcol_prethink_over_seeds(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    n_think: int = N_THINK_DEFAULT,
    cap: int = GAME_CAP,
    infer_batch_size: int = INFER_BATCH_GAMEPLAY,
    watch: HeadCapacityWatch | None = None,
) -> list[dict[str, Any]]:
    _assert_no_aux_files(ckpt_dir)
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
        reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device="cuda", merge_adapter=False)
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
                        "prompt_mode": "rowcol_prethink4",
                        "n_think": n_think,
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
                preds = predict_canonical_bl_rowcol_prethink_batch(
                    reloaded, boards, opts_list, n_think=n_think, batch_size=infer_batch_size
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


def run_blind_gameplay_50(
    *,
    run_root: Path,
    run_id: str,
    seed_isolation: dict[str, Any],
    arm_filter: str = "all",
    seeds: list[int] = BLIND_DEV50_SEEDS,
    teacher_dir: Path = TEACHER_DIR,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Evaluate DAgger_BL_R2, PureAux_fromR2_1ep, and RowColPreThinkAux_fromR2_1ep on BLIND_DEV50_SEEDS."""
    games_dir = run_root / "games_blind50"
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

    r2_eps = _play_arm_over_seeds_ab(
        arm_label="DAgger_BL_R2_Full24_1ep",
        ckpt_dir=DEFAULT_R2_CKPT,
        seeds=seeds,
        games_dir=games_dir,
        run_id=run_id,
        stage_name="blind50_R2_ctrl",
        canonical_bl=True,
        cap=GAME_CAP,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        watch=watch,
    )
    arm_episodes["DAgger_BL_R2_Full24_1ep"] = r2_eps
    arm_stats["DAgger_BL_R2_Full24_1ep"] = _rollout_summary_stats(r2_eps, games_dir)
    teacher_trace_errors["DAgger_BL_R2_Full24_1ep"] = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=r2_eps, teacher=teacher)

    if arm_filter in ("all", "pure_aux"):
        aux_ckpt = run_root / "trials/PureAux_fromR2_1ep/checkpoints/epoch-001"
        _assert_no_aux_files(aux_ckpt)
        aux_eps = _play_arm_over_seeds_ab(
            arm_label="PureAux_fromR2_1ep",
            ckpt_dir=aux_ckpt,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            stage_name="blind50_PureAux",
            canonical_bl=True,
            cap=GAME_CAP,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            watch=watch,
        )
        arm_episodes["PureAux_fromR2_1ep"] = aux_eps
        arm_stats["PureAux_fromR2_1ep"] = _rollout_summary_stats(aux_eps, games_dir)
        teacher_trace_errors["PureAux_fromR2_1ep"] = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=aux_eps, teacher=teacher)

    if arm_filter in ("all", "rowcol_prethink_aux"):
        rc_ckpt = run_root / "trials/RowColPreThinkAux_fromR2_1ep/checkpoints/epoch-001"
        rc_eps = _play_rowcol_prethink_over_seeds(
            arm_label="RowColPreThinkAux_fromR2_1ep",
            ckpt_dir=rc_ckpt,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            n_think=N_THINK_DEFAULT,
            watch=watch,
        )
        arm_episodes["RowColPreThinkAux_fromR2_1ep"] = rc_eps
        arm_stats["RowColPreThinkAux_fromR2_1ep"] = _rollout_summary_stats(rc_eps, games_dir)
        teacher_trace_errors["RowColPreThinkAux_fromR2_1ep"] = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=rc_eps, teacher=teacher)

    paired: dict[str, Any] = {}
    if "PureAux_fromR2_1ep" in arm_episodes:
        paired["PureAux_fromR2_1ep_vs_DAgger_BL_R2_Full24_1ep"] = _summarize_cohort(
            arm_episodes["PureAux_fromR2_1ep"], r2_eps, "PureAux_fromR2_1ep_vs_DAgger_BL_R2_Full24_1ep"
        )
    if "RowColPreThinkAux_fromR2_1ep" in arm_episodes:
        paired["RowColPreThinkAux_fromR2_1ep_vs_DAgger_BL_R2_Full24_1ep"] = _summarize_cohort(
            arm_episodes["RowColPreThinkAux_fromR2_1ep"], r2_eps, "RowColPreThinkAux_fromR2_1ep_vs_DAgger_BL_R2_Full24_1ep"
        )
    if "PureAux_fromR2_1ep" in arm_episodes and "RowColPreThinkAux_fromR2_1ep" in arm_episodes:
        paired["RowColPreThinkAux_fromR2_1ep_vs_PureAux_fromR2_1ep"] = _summarize_cohort(
            arm_episodes["RowColPreThinkAux_fromR2_1ep"], arm_episodes["PureAux_fromR2_1ep"], "RowColPreThinkAux_fromR2_1ep_vs_PureAux_fromR2_1ep"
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
    write(run_root / "blind-gameplay50-summary.json", out)
    return out


def run_aux_prethink_audit(*, run_root: Path) -> dict[str, Any]:
    """Audit all JSON/JSONL artifacts, verify trace hashes, confirm zero aux files in saved ckpts & final_test_seeds_used == 0."""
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

    trials_dir = run_root / "trials"
    if trials_dir.is_dir():
        for ckpt_dir in trials_dir.glob("*/checkpoints/*"):
            if ckpt_dir.is_dir():
                for f in ckpt_dir.iterdir():
                    if "aux" in f.name.lower():
                        errors.append(f"Unexpected aux artifact saved in checkpoint: {f}")

    games_dir = run_root / "games_blind50"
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
        f"[aux-prethink-audit] {'PASSED' if passed else 'FAILED'}: json={json_checked} jsonl={jsonl_checked} "
        f"traces={traces_verified} errors={errors}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Aux/PreThink audit failed: {errors}")
    return audit


def run_short_trial_aux_prethink_r2(*, run_root: Path, argv: list[str] | None = None) -> dict[str, Any]:
    """Mandatory short trial: seed isolation, R2 hash check, causal <think> L_aux grad proof, 3-step train, reload & 2x5 smoke."""
    _configure_runtime(SEED_RUNTIME)
    run_root = run_root.resolve()
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_prethink_code(run_root, argv)
    write(run_root / "environment.json", _collect_environment())

    with HeadCapacityWatch(run_root) as watch:
        seed_iso = verify_blind_dev_seed_isolation(BLIND_DEV50_SEEDS)
        resolved_init_ckpt, init_hashes = _resolve_init_ckpt(DEFAULT_R2_CKPT)
        if init_hashes["head.pt"] != EXPECTED_R2_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_R2_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected R2 init hashes: {init_hashes}")

        mix_rows = read(DEFAULT_R2_MIX)[:48]
        dev_rows = read(DEFAULT_AB_ROOT / "data/canon-dev-full-512.jsonl")[:32]
        anchor_probs = [list(r["probabilities"]) for r in read(Path("runs/dagger-bl-r2-20261126/data/ref-probs-r1-epoch-001-20000.jsonl"))[:48]]
        aux_targets = [compute_aux_slide_targets(r) for r in mix_rows[:48]]

        # 1) PureAux short trial
        tok, model, meta = improve_lora._unmerged(BASE_DIR, resolved_init_ckpt)
        try:
            fit.no_dropout(model)
            encs_native = [native.record(tok, model, r) for r in mix_rows[:48]]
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
            opt = torch.optim.AdamW(
                [
                    {"params": parts["head_params"], "lr": 1.0e-5},
                    {"params": parts["adapter_params"], "lr": 2.5e-6},
                    {"params": list(aux_head.parameters()), "lr": AUX_LR},
                ],
                betas=BETAS,
                eps=EPS,
                weight_decay=WEIGHT_DECAY,
            )
            pure_steps = []
            for st_i in range(1, 4):
                grp = list(range((st_i - 1) * 16, st_i * 16))
                st = _run_ablation_step(
                    model=model,
                    opt=opt,
                    parts=parts,
                    init_snaps=init_snaps,
                    train_rows=mix_rows,
                    train_encoded=encs_native,
                    anchor_probs_list=anchor_probs,
                    group_indices=grp,
                    microbatch=8,
                    optimizer_step=st_i,
                    total_steps=1250,
                    head_lr=1.0e-5,
                    adapter_lr=2.5e-6,
                    aux_head=aux_head,
                    aux_targets_list=aux_targets,
                    aux_lr=AUX_LR,
                    aux_weight=AUX_LOSS_WEIGHT,
                )
                pure_steps.append({"step": st_i, "grad_norms": st["grad_norms_by_group"], "aux_loss": st["aux_loss_mean"], "corner_acc": st["aux_corner_acc_mean"]})
                if st_i == 3:
                    super(HeadCapacityWatch, watch).emit_optimizer(
                        trial="PureAux_short_trial", epoch=1, optimizer_step=3, steps=1250,
                        mean_training_loss=st["weighted_loss_sum"] / st["batch_weight_sum"],
                        samples_seen=48, batch_rows=[mix_rows[i] for i in grp], batch_indices=grp,
                        pre_update_logits=st["pre_update_logits"],
                    )
            ckpt_a = run_root / "ckpt_pure_aux_short"
            save_full24_lora_checkpoint(ckpt_a, model, meta, resolved_init_ckpt, extra_meta={"arm_key": "pure_aux"})
            _assert_no_aux_files(ckpt_a)
            dev_preds_a = _evaluate_encoded_split_no_grad(
                model, tok, dev_rows, encoded=[native.record(tok, model, r) for r in dev_rows], run_id=run_id, checkpoint_id="pure-aux-short", split_name="dev32"
            )
            preds_a_path = run_root / "pure-aux-short-preds.jsonl"
            _write_jsonl_atomic(preds_a_path, dev_preds_a)
        finally:
            del model
            del aux_head
            improve_lora._free_cuda()

        val_a = verify_full24_independent_reload(
            ckpt_dir=ckpt_a,
            eval_rows=dev_rows,
            cached_preds_path=preds_a_path,
            validation_json_path=run_root / "pure-aux-short-val.json",
            ckpt_manifest_path=run_root / "pure-aux-short-manifest.json",
            checkpoint_id="pure-aux-short",
            expected_base_digest=EXPECTED_BASE_SHA256,
            endpoint_checkpoint_id="pure-aux-short",
        )

        # 2) RowColPreThinkAux short trial + causal gradient penetration proof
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
            rc_encs = [encode_rowcol_prethink(tok2, model2, r, n_think=N_THINK_DEFAULT) for r in mix_rows[:48]]
            max_state_tok = max(int(e["state_tokens"]) for e in rc_encs)
            max_total_tok = max(len(e["ids"]) for e in rc_encs)
            think_id_verified = int(tok2.convert_tokens_to_ids(THINK_TOKEN))

            aux_head2 = AuxWorldModelHead(hidden_dim=int(model2.head.q.in_features), mlp_dim=256).to(
                device=model2.head.q.weight.device, dtype=torch.float32
            )
            aux_full_norms = measure_aux_think_grad_penetration(model2, aux_head2, rc_encs[0], mix_rows[0], detach_decide_for_aux=False)
            aux_hopts_only_norms = measure_aux_think_grad_penetration(model2, aux_head2, rc_encs[0], mix_rows[0], detach_decide_for_aux=True)
            if not all(g > 0.0 for g in aux_full_norms) or not all(g > 0.0 for g in aux_hopts_only_norms):
                raise RuntimeError(f"Zero <think> grad detected: full={aux_full_norms}, hopts_only={aux_hopts_only_norms}")

            opt2 = torch.optim.AdamW(
                [
                    {"params": parts2["head_params"], "lr": 1.5e-5},
                    {"params": parts2["adapter_params"], "lr": 4.0e-6},
                    {"params": list(aux_head2.parameters()), "lr": AUX_LR},
                ],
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
                    aux_head=aux_head2,
                    aux_targets_list=aux_targets,
                    aux_lr=AUX_LR,
                    aux_weight=AUX_LOSS_WEIGHT,
                )
                rc_steps.append({"step": st_i, "grad_norms": st2["grad_norms_by_group"], "aux_loss": st2["aux_loss_mean"], "corner_acc": st2["aux_corner_acc_mean"]})

            ckpt_b = run_root / "ckpt_rc_prethink_short"
            save_full24_lora_checkpoint(ckpt_b, model2, meta2, resolved_init_ckpt, extra_meta={"arm_key": "rowcol_prethink_aux", "n_think": N_THINK_DEFAULT})
            _assert_no_aux_files(ckpt_b)
            dev_preds_b = _evaluate_encoded_split_no_grad(
                model2, tok2, dev_rows, encoded=[encode_rowcol_prethink(tok2, model2, r, n_think=N_THINK_DEFAULT) for r in dev_rows],
                run_id=run_id, checkpoint_id="rc-prethink-short", split_name="dev32",
            )
            preds_b_path = run_root / "rc-prethink-short-preds.jsonl"
            _write_jsonl_atomic(preds_b_path, dev_preds_b)
        finally:
            del model2
            del aux_head2
            improve_lora._free_cuda()

        val_b = verify_rowcol_prethink_independent_reload(
            ckpt_dir=ckpt_b,
            eval_rows=dev_rows,
            cached_preds_path=preds_b_path,
            validation_json_path=run_root / "rc-prethink-short-val.json",
            ckpt_manifest_path=run_root / "rc-prethink-short-manifest.json",
            checkpoint_id="rc-prethink-short",
            expected_base_digest=EXPECTED_BASE_SHA256,
            n_think=N_THINK_DEFAULT,
        )

        smoke_eps = _play_rowcol_prethink_over_seeds(
            arm_label="rc_prethink_smoke", ckpt_dir=ckpt_b, seeds=BLIND_DEV50_SEEDS[:2],
            games_dir=run_root / "games_smoke", run_id=run_id, n_think=N_THINK_DEFAULT, cap=5, infer_batch_size=2, watch=watch,
        )
        watch.emit_evaluation(arm="aux_prethink_r2_short", scale_n=len(dev_rows), train_seed=SEED_RUNTIME, epoch=1, dev_loss=0.0, dev_best_rate=1.0, stage="short_trial_done")

        out = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "generated_at": now_iso(),
            "seed_isolation": seed_iso,
            "init_ckpt_hashes": init_hashes,
            "think_token": THINK_TOKEN,
            "think_token_id": think_id_verified,
            "aux_only_think_slot_grad_norms": aux_full_norms,
            "aux_hopts_only_think_slot_grad_norms": aux_hopts_only_norms,
            "pure_aux_steps": pure_steps,
            "pure_aux_reload": val_a,
            "rowcol_prethink_max_state_tokens": max_state_tok,
            "rowcol_prethink_max_total_tokens": max_total_tok,
            "rowcol_prethink_steps": rc_steps,
            "rowcol_prethink_reload": val_b,
            "smoke_scores": [ep["score"] for ep in smoke_eps],
            "code_hashes": code_hashes,
            "final_test_seeds_used": 0,
            "passed": True,
        }
        write(run_root / "short-trial-summary.json", out)
    write_artifacts_sha256(run_root)
    print(
        f"[aux-prethink-short-trial] PASSED: aux_only_think_grads={[round(x, 6) for x in aux_full_norms]} "
        f"hopts_only={[round(x, 6) for x in aux_hopts_only_norms]} max_tok={max_total_tok}",
        flush=True,
    )
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="R2-warm-started two-arm blind-play ablation: PureAux vs RowColPreThinkAux")
    p.add_argument("--mode", choices=["short-trial", "anchor", "train", "gameplay", "audit", "all"], default="all")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--arm", choices=["all", "pure_aux", "rowcol_prethink_aux"], default="all")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    _configure_runtime(SEED_RUNTIME)

    if args.mode == "short-trial":
        run_short_trial_aux_prethink_r2(run_root=args.run_root, argv=argv)
        return
    if args.mode == "audit":
        run_aux_prethink_audit(run_root=args.run_root)
        return

    run_root = args.run_root.resolve()
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_prethink_code(run_root, argv)
    _ = code_hashes
    if not (run_root / "environment.json").is_file():
        write(run_root / "environment.json", _collect_environment())
    seed_iso = verify_blind_dev_seed_isolation(BLIND_DEV50_SEEDS)
    ab_ctx = _load_ab_canonical_context(DEFAULT_AB_ROOT)

    with HeadCapacityWatch(run_root) as watch:
        anchor_path, _ = precompute_r2_anchor_probs(run_root=run_root, ab_ctx=ab_ctx, watch=watch)
        if args.mode == "anchor":
            return
        if args.mode in ("train", "all"):
            arms = ["pure_aux", "rowcol_prethink_aux"] if args.arm == "all" else [args.arm]
            for arm_key in arms:
                run_prethink_arm(arm_key=arm_key, run_root=run_root, run_id=run_id, ab_ctx=ab_ctx, anchor_path=anchor_path, watch=watch)
        if args.mode in ("gameplay", "all"):
            run_blind_gameplay_50(run_root=run_root, run_id=run_id, seed_isolation=seed_iso, arm_filter=args.arm, watch=watch)

    run_aux_prethink_audit(run_root=run_root)


if __name__ == "__main__":
    main()
