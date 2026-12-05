"""C1: Zero-training anti-diagonal mirror TTA-2 ablation for pure blind-play canonBL models."""

from __future__ import annotations

import argparse
from collections import OrderedDict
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

from .. import native
from ..artifacts import identity, load_plan, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, flatten, legal, nested, slide
from ..teacher import Teacher
from .canonical_d4 import (
    DIRECTIONS,
    canonicalize_board_bl,
    inverse_action,
    transform_action,
    transform_board,
)
from .continue30 import BASE_DIR
from .dagger_bl import (
    FRESH_DEV50_SEEDS,
    TEACHER_DIR as DEFAULT_TEACHER_DIR,
    _rollout_summary_stats,
    _trace_teacher_stage_metrics,
)
from .explore_8h_p2 import load_flex_checkpoint
from .explore_8h_p3 import FINAL_TEST_IDENTITY
from .explore_ab import _merge_reloaded_for_fast_fp32_inference
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .h1_scaled_ablation import _load_verified_ab_arm_episodes
from .metrics import evaluate_predictions
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import _append_jsonl, now_iso
from .watch import HeadCapacityWatch

PROTOCOL_ID = "tta2-ablation-v1"
MIRROR_TID = 7  # Anti-diagonal reflection: preserves BL (3,0), swaps (3,1)<->(2,0), up<->right, down<->left
INFER_BATCH_STATIC = 16
INFER_BATCH_GAMEPLAY = 30
SEED_RUNTIME = 20261126

DEFAULT_PLAN_DIR = Path("runs/preparation-20261123")
DEFAULT_R2_CKPT = Path("runs/dagger-bl-r2-20261126/trials/DAgger_BL_R2_Full24_1ep/checkpoints/epoch-001")
DEFAULT_R2_CONFIRM50_DIR = Path("runs/dagger-bl-r2-20261126/games_fresh50")
DEFAULT_R2_CONFIRM50_SUMMARY = Path("runs/dagger-bl-r2-20261126/confirm50-summary.json")
DEFAULT_DEV512 = Path("runs/explore-ab-20261125/data/canon-dev-full-512.jsonl")
DEFAULT_ONPOLICY256 = Path("runs/dagger-bl-r2-20261126/data/dagger-onpolicy-dev-256.jsonl")

TTA2_VARIANTS: "OrderedDict[str, dict[str, Any]]" = OrderedDict(
    [
        ("R2_single", {"w_mirror": 0.0, "gate": "never", "desc": "Single-pass canonBL baseline"}),
        ("R2_mirror_only", {"w_mirror": 1.0, "gate": "always", "desc": "Anti-diagonal mirror (tid=7) only"}),
        ("R2_tta2_avg", {"w_mirror": 0.5, "gate": "always", "desc": "Unconditional 0.5*canon + 0.5*mirror"}),
        ("R2_tta2_w75", {"w_mirror": 0.25, "gate": "always", "desc": "Weighted 0.75*canon + 0.25*mirror"}),
        (
            "R2_tta2_boundary",
            {"w_mirror": 0.5, "gate": "boundary", "desc": "0.5/0.5 on boundary boards ((3,1)<=2*(2,0))"},
        ),
        ("R2_tta2_tie", {"w_mirror": 0.5, "gate": "tie", "desc": "0.5/0.5 only when (3,1)==(2,0)"}),
    ]
)


_RUNTIME_CONFIGURED = False


def _configure_runtime(seed: int) -> None:
    global _RUNTIME_CONFIGURED
    if not _RUNTIME_CONFIGURED:
        native.configure(SimpleNamespace(device="cuda", threads=2))
        _RUNTIME_CONFIGURED = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _snapshot_tta2_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.tta2_ablation", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def should_trigger_tta2(canon_board: list[list[int]], gate: str) -> bool:
    """Return True if anti-diagonal mirror forward should run for a BL-canonicalized board."""
    if gate == "never":
        return False
    if gate == "always":
        return True
    row_anchor = int(canon_board[3][1])
    col_anchor = int(canon_board[2][0])
    if gate == "tie":
        return row_anchor == col_anchor
    if gate == "boundary":
        if row_anchor == col_anchor:
            return True
        return row_anchor > 0 and col_anchor > 0 and row_anchor <= 2 * col_anchor
    raise ValueError(f"Unknown TTA-2 gate: {gate!r}")


def blend_canon_and_mirror_probs(
    canon_valid: list[str],
    canon_probs: list[float],
    mirror_valid: list[str],
    mirror_probs: list[float],
    w_mirror: float,
) -> tuple[list[float], str]:
    """Map mirror_tid=7 probabilities back into canon_valid order and return blended probs + argmax."""
    if not (0.0 <= w_mirror <= 1.0):
        raise ValueError(f"w_mirror out of range [0, 1]: {w_mirror}")
    if len(canon_valid) != len(canon_probs) or len(mirror_valid) != len(mirror_probs):
        raise ValueError("Valid move / probability length mismatch")
    if set(canon_valid) != {inverse_action(m, MIRROR_TID) for m in mirror_valid}:
        raise ValueError(f"Legal move mismatch between canon={canon_valid} and mirror={mirror_valid}")

    mirror_by_dir = dict(zip(mirror_valid, mirror_probs, strict=True))
    aligned_mirror = [float(mirror_by_dir[transform_action(m, MIRROR_TID)]) for m in canon_valid]
    w_canon = 1.0 - float(w_mirror)
    blended = [w_canon * float(pc) + float(w_mirror) * float(pm) for pc, pm in zip(canon_probs, aligned_mirror, strict=True)]
    total = math.fsum(blended)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Invalid blended probability sum: {total}")
    if not math.isclose(total, 1.0, abs_tol=1e-7):
        blended = [p / total for p in blended]
    chosen = canon_valid[max(range(len(blended)), key=blended.__getitem__)]
    return blended, chosen


def predict_canonical_bl_tta2_batch(
    reloaded,
    boards: list[list[list[int]]],
    valid_moves_list: list[list[str]],
    *,
    w_mirror: float,
    gate: str,
    batch_size: int = INFER_BATCH_GAMEPLAY,
) -> list[dict[str, Any]]:
    """Run BL-canonicalized blind inference with optional anti-diagonal mirror (tid=7) blending."""
    if len(boards) != len(valid_moves_list):
        raise ValueError("boards and valid_moves_list length mismatch")
    if not boards:
        return []

    canon_rows: list[dict[str, Any]] = []
    meta_list: list[tuple[int, list[str], list[str], list[list[int]]]] = []
    mirror_indices: list[int] = []
    mirror_rows: list[dict[str, Any]] = []
    mirror_valid_list: list[list[str]] = []

    for idx, (board, orig_valid) in enumerate(zip(boards, valid_moves_list, strict=True)):
        canon_board, tid = canonicalize_board_bl(board)
        orig_set = set(orig_valid)
        canon_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
        canon_rows.append({"board": canon_board, "valid_moves": canon_valid})
        meta_list.append((tid, list(orig_valid), canon_valid, canon_board))
        if w_mirror > 0.0 and should_trigger_tta2(canon_board, gate):
            mirror_board = transform_board(canon_board, MIRROR_TID)
            mirror_valid = [d for d in DIRECTIONS if inverse_action(d, MIRROR_TID) in canon_valid]
            mirror_indices.append(idx)
            mirror_rows.append({"board": mirror_board, "valid_moves": mirror_valid})
            mirror_valid_list.append(mirror_valid)

    canon_preds = reloaded.predict_rows(canon_rows, batch_size=batch_size)
    mirror_preds_by_idx: dict[int, tuple[list[str], list[float]]] = {}
    if mirror_rows:
        mirror_preds = reloaded.predict_rows(mirror_rows, batch_size=batch_size)
        for idx, m_valid, m_pred in zip(mirror_indices, mirror_valid_list, mirror_preds, strict=True):
            mirror_preds_by_idx[idx] = (m_valid, [float(p) for p in m_pred["probabilities"]])

    results: list[dict[str, Any]] = []
    for idx, (c_pred, (tid, orig_valid, canon_valid, _)) in enumerate(zip(canon_preds, meta_list, strict=True)):
        c_probs = [float(p) for p in c_pred["probabilities"]]
        if idx in mirror_preds_by_idx:
            m_valid, m_probs = mirror_preds_by_idx[idx]
            final_canon_probs, chosen_canon = blend_canon_and_mirror_probs(
                canon_valid, c_probs, m_valid, m_probs, w_mirror
            )
            triggered = True
        else:
            final_canon_probs = c_probs
            chosen_canon = str(c_pred["predicted"])
            triggered = False

        prob_by_canon = dict(zip(canon_valid, final_canon_probs, strict=True))
        orig_probs = [float(prob_by_canon[transform_action(m, tid)]) for m in orig_valid]
        chosen_orig = orig_valid[max(range(len(orig_probs)), key=orig_probs.__getitem__)]
        chosen_canon = transform_action(chosen_orig, tid)
        max_canon_prob = max(final_canon_probs)
        if chosen_orig not in orig_valid or not math.isclose(
            prob_by_canon[chosen_canon], max_canon_prob, rel_tol=0.0, abs_tol=1e-12
        ):
            raise RuntimeError(
                f"Inverse TTA-2 action mismatch: chosen={chosen_orig}, canon={chosen_canon}, "
                f"p={prob_by_canon.get(chosen_canon)}, max_p={max_canon_prob}, valid={orig_valid}"
            )
        results.append(
            {
                "predicted": chosen_orig,
                "probabilities": orig_probs,
                "d4_transform_id": tid,
                "canon_predicted": chosen_canon,
                "canon_valid_moves": canon_valid,
                "canon_probabilities": final_canon_probs,
                "tta2_triggered": triggered,
            }
        )
    return results


def verify_tta2_seed_isolation(seeds: list[int], *, plan_dir: Path = DEFAULT_PLAN_DIR) -> dict[str, Any]:
    """Confirm 0 overlap between evaluation seeds and the 500 sealed final test seeds."""
    plan = load_plan(plan_dir)
    final_seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(final_seeds) != 500:
        raise RuntimeError(f"Unexpected final test seed count: {len(final_seeds)}")
    final_id = identity(final_seeds)
    if final_id != FINAL_TEST_IDENTITY:
        raise RuntimeError(f"Final test identity mismatch: {final_id} != {FINAL_TEST_IDENTITY}")
    overlap = len(set(int(s) for s in seeds) & set(final_seeds))
    if overlap != 0:
        raise RuntimeError(f"Seed leakage into sealed final test split: overlap={overlap}")
    return {
        "final_test_identity": final_id,
        "final_test_count": len(final_seeds),
        "eval_seed_count": len(seeds),
        "overlap_with_final_test": overlap,
        "final_test_seeds_used": 0,
    }


def _compute_mirror_rows_for_canon(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mirror_rows: list[dict[str, Any]] = []
    for row in rows:
        canon_board = [[int(v) for v in line] for line in row["board"]]
        mirror_board = transform_board(canon_board, MIRROR_TID)
        canon_valid = list(row["valid_moves"])
        mirror_valid = [d for d in DIRECTIONS if inverse_action(d, MIRROR_TID) in canon_valid]
        expected_legal = list(legal(flatten(mirror_board)))
        if mirror_valid != expected_legal:
            raise ValueError(f"Mirror legal move mismatch on row {row.get('row_id')}: {mirror_valid} vs {expected_legal}")
        mirror_rows.append({"board": mirror_board, "valid_moves": mirror_valid})
    return mirror_rows


def _combine_static_predictions(
    rows: list[dict[str, Any]],
    single_preds: list[dict[str, Any]],
    mirror_rows: list[dict[str, Any]],
    mirror_preds: list[dict[str, Any]],
    *,
    w_mirror: float,
    gate: str,
) -> tuple[list[dict[str, Any]], int]:
    combined: list[dict[str, Any]] = []
    triggered_count = 0
    for row, sp, mr, mp in zip(rows, single_preds, mirror_rows, mirror_preds, strict=True):
        canon_board = [[int(v) for v in line] for line in row["board"]]
        canon_valid = list(row["valid_moves"])
        if w_mirror > 0.0 and should_trigger_tta2(canon_board, gate):
            probs, pred_act = blend_canon_and_mirror_probs(
                canon_valid,
                [float(p) for p in sp["probabilities"]],
                mr["valid_moves"],
                [float(p) for p in mp["probabilities"]],
                w_mirror,
            )
            triggered_count += 1
        else:
            probs = [float(p) for p in sp["probabilities"]]
            pred_act = str(sp["predicted"])
        combined.append({"valid_moves": canon_valid, "probabilities": probs, "predicted": pred_act})
    return combined, triggered_count


def _compact_eval_view(ev: dict[str, Any]) -> dict[str, Any]:
    all_m = ev["all"]
    return {
        "n_rows": all_m["n_rows"],
        "mean_cost": all_m["mean_cost"],
        "teacher_ce_mean": all_m["teacher_ce_mean"],
        "best_hits": all_m["best_hits"],
        "best_rate": all_m["best_rate"],
        "severe_count": all_m["severe_count"],
        "severe_eligible_count": all_m["severe_eligible_count"],
        "corrected": all_m["corrected"],
        "regressed": all_m["regressed"],
        "action_flips_from_single": all_m["action_flips_from_previous"],
        "by_stage": {
            st: {
                "n_rows": d["n_rows"],
                "mean_cost": d["mean_cost"],
                "best_hits": d["best_hits"],
                "best_rate": d["best_rate"],
                "severe_count": d["severe_count"],
                "corrected": d["corrected"],
                "regressed": d["regressed"],
            }
            for st, d in ev.get("by_stage", {}).items()
        },
    }


def _select_best_tta2_variant(variants_report: dict[str, Any]) -> str:
    eligible = ["R2_tta2_avg", "R2_tta2_w75", "R2_tta2_boundary"]
    tie_rep = variants_report.get("R2_tta2_tie")
    if tie_rep is not None and tie_rep["dev_full_512"]["flip_rate_vs_single"] >= 0.02:
        eligible.append("R2_tta2_tie")
    return min(
        eligible,
        key=lambda name: (
            float(variants_report[name]["dev_full_512"]["mean_cost"])
            + float(variants_report[name]["onpolicy_dev_256"]["mean_cost"]),
            float(variants_report[name]["dev_full_512"]["mean_cost"]),
            -int(variants_report[name]["dev_full_512"]["best_hits"]),
        ),
    )


def run_static_tta2_eval(
    *,
    run_root: Path,
    run_id: str,
    ckpt_dir: Path = DEFAULT_R2_CKPT,
    dev512_path: Path = DEFAULT_DEV512,
    onpolicy256_path: Path = DEFAULT_ONPOLICY256,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 zero-training TTA-2 variants on dev_full_512 & onpolicy_dev_256."""
    t0 = time.perf_counter()
    if watch is not None:
        watch.emit("evaluation", "running", stage="tta2_static_start")

    dev_rows = read(dev512_path)
    onp_rows = read(onpolicy256_path)

    reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
    merged = _merge_reloaded_for_fast_fp32_inference(reloaded)
    try:
        dev_single = reloaded.predict_rows(
            [{"board": r["board"], "valid_moves": r["valid_moves"]} for r in dev_rows],
            batch_size=INFER_BATCH_STATIC,
        )
        dev_mirror_rows = _compute_mirror_rows_for_canon(dev_rows)
        dev_mirror = reloaded.predict_rows(dev_mirror_rows, batch_size=INFER_BATCH_STATIC)

        onp_single = reloaded.predict_rows(
            [{"board": r["board"], "valid_moves": r["valid_moves"]} for r in onp_rows],
            batch_size=INFER_BATCH_STATIC,
        )
        onp_mirror_rows = _compute_mirror_rows_for_canon(onp_rows)
        onp_mirror = reloaded.predict_rows(onp_mirror_rows, batch_size=INFER_BATCH_STATIC)
        torch.cuda.synchronize()
    finally:
        reloaded.close()
        gc.collect()
        torch.cuda.empty_cache()

    variants_report: dict[str, Any] = {}
    for name, cfg in TTA2_VARIANTS.items():
        w_m = float(cfg["w_mirror"])
        gate = str(cfg["gate"])
        dev_preds, dev_trig = _combine_static_predictions(
            dev_rows, dev_single, dev_mirror_rows, dev_mirror, w_mirror=w_m, gate=gate
        )
        onp_preds, onp_trig = _combine_static_predictions(
            onp_rows, onp_single, onp_mirror_rows, onp_mirror, w_mirror=w_m, gate=gate
        )
        dev_ev = evaluate_predictions(
            dev_rows,
            dev_preds,
            ref_predictions=dev_single,
            prev_predictions=dev_single,
            checkpoint_id=name,
            reference_checkpoint_id="R2_single",
        )
        onp_ev = evaluate_predictions(
            onp_rows,
            onp_preds,
            ref_predictions=onp_single,
            prev_predictions=onp_single,
            checkpoint_id=name,
            reference_checkpoint_id="R2_single",
        )
        dev_c = _compact_eval_view(dev_ev)
        onp_c = _compact_eval_view(onp_ev)
        dev_c["trigger_count"] = dev_trig
        dev_c["trigger_rate"] = dev_trig / len(dev_rows)
        dev_c["flip_rate_vs_single"] = dev_c["action_flips_from_single"] / len(dev_rows)
        onp_c["trigger_count"] = onp_trig
        onp_c["trigger_rate"] = onp_trig / len(onp_rows)
        onp_c["flip_rate_vs_single"] = onp_c["action_flips_from_single"] / len(onp_rows)
        variants_report[name] = {
            "w_mirror": w_m,
            "gate": gate,
            "desc": cfg["desc"],
            "dev_full_512": dev_c,
            "onpolicy_dev_256": onp_c,
        }
        print(
            f"[tta2-static] {name:16s} | dev512 cost={dev_c['mean_cost']:.4f} hit={dev_c['best_hits']}/512 "
            f"flips={dev_c['action_flips_from_single']} | onp256 cost={onp_c['mean_cost']:.4f} "
            f"hit={onp_c['best_hits']}/256 trig={dev_c['trigger_rate']:.1%}",
            flush=True,
        )

    selected = _select_best_tta2_variant(variants_report)
    if watch is not None:
        sel_dev = variants_report[selected]["dev_full_512"]
        watch.emit_evaluation(
            arm=selected,
            scale_n=len(dev_rows),
            train_seed=SEED_RUNTIME,
            epoch=1,
            dev_loss=sel_dev["mean_cost"],
            dev_best_rate=sel_dev["best_rate"],
            stage="tta2_static_dev512",
        )

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "ckpt_dir": str(ckpt_dir.resolve()),
        "merged_fp32_inference": merged,
        "dev_full_512_path": str(dev512_path),
        "onpolicy_dev_256_path": str(onpolicy256_path),
        "variants": variants_report,
        "selected_variant_for_gameplay": selected,
        "elapsed_seconds": time.perf_counter() - t0,
        "final_test_seeds_used": 0,
    }
    write(run_root / "static-tta2-summary.json", out)
    return out


def _play_tta2_over_seeds(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    w_mirror: float,
    gate: str,
    cap: int = GAME_CAP,
    infer_batch_size: int = INFER_BATCH_GAMEPLAY,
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
        reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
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
                    "triggered_moves": 0,
                    "total_moves": 0,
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
                        opts = list(legal(st["game"].state))
                        ready_items.append((seed, nested(st["game"].state), opts))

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
                        "w_mirror": w_mirror,
                        "gate": gate,
                        "merged_fp32_inference": merged_applied,
                        "infer_batch_size": infer_batch_size,
                        "seed": seed,
                        "start_board": st["start_board"],
                        "score": g.score,
                        "max_tile": max(g.state),
                        "steps": g.turn,
                        "first_reach_step": st["first_reach"],
                        "stop_reason": st["stop_reason"],
                        "tta2_triggered_moves": st["triggered_moves"],
                        "tta2_trigger_rate": float(st["triggered_moves"] / max(1, st["total_moves"])),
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
                        f"seed={seed}: score={g.score}, tile={max(g.state)}, steps={g.turn}, trig={ep_rec['tta2_trigger_rate']:.1%}",
                        flush=True,
                    )
                    if watch is not None:
                        watch.emit(
                            "gameplay",
                            "running",
                            stage=arm_label,
                            games=len(seeds) - len(needed) + done_in_run,
                            total_games=len(seeds),
                            seed=seed,
                            score=g.score,
                            tile=max(g.state),
                            turn=g.turn,
                        )

                if not ready_items:
                    continue

                boards = [b for _, b, _ in ready_items]
                opts_list = [o for _, _, o in ready_items]
                t_i0 = time.perf_counter()
                preds = predict_canonical_bl_tta2_batch(
                    reloaded,
                    boards,
                    opts_list,
                    w_mirror=w_mirror,
                    gate=gate,
                    batch_size=infer_batch_size,
                )
                torch.cuda.synchronize()
                per_item_dt = (time.perf_counter() - t_i0) / max(len(ready_items), 1)

                for (seed, before, opts), pred in zip(ready_items, preds, strict=True):
                    st = active[seed]
                    g = st["game"]
                    st["infer_sec"] += per_item_dt
                    st["total_moves"] += 1
                    if pred["tta2_triggered"]:
                        st["triggered_moves"] += 1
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
                        "tta2_triggered": pred["tta2_triggered"],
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


def run_gameplay_tta2_50(
    *,
    run_root: Path,
    run_id: str,
    variant_name: str,
    seed_isolation: dict[str, Any],
    ckpt_dir: Path = DEFAULT_R2_CKPT,
    r2_games_dir: Path = DEFAULT_R2_CONFIRM50_DIR,
    r2_confirm50_summary_path: Path = DEFAULT_R2_CONFIRM50_SUMMARY,
    seeds: list[int] = FRESH_DEV50_SEEDS,
    teacher_dir: Path = DEFAULT_TEACHER_DIR,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run 50-seed fresh dev gameplay for selected TTA-2 variant and compute paired CIs vs R2/R1/ep3."""
    if variant_name not in TTA2_VARIANTS or variant_name in ("R2_single", "R2_mirror_only"):
        raise ValueError(f"Invalid TTA-2 gameplay variant: {variant_name!r}")
    cfg = TTA2_VARIANTS[variant_name]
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
            "temperature": 1.0,
            "action_policy": "legal_argmax_without_teacher_search_canonical_bl_tta2",
            "variant": variant_name,
            "w_mirror": float(cfg["w_mirror"]),
            "gate": str(cfg["gate"]),
            "mirror_tid": MIRROR_TID,
            "inference_batch_size": INFER_BATCH_GAMEPLAY,
            "merge_adapter_for_inference": True,
            "cap": GAME_CAP,
            "target_tile": STOP_ON_TARGET,
            "seeds": list(seeds),
            "ckpt_dir": str(ckpt_dir.resolve()),
            "reused_baseline_games_dir": str(r2_games_dir.resolve()),
            "final_test_seeds_used": 0,
        },
    )

    t0 = time.perf_counter()
    cand_eps = _play_tta2_over_seeds(
        arm_label=variant_name,
        ckpt_dir=ckpt_dir,
        seeds=seeds,
        games_dir=games_dir,
        run_id=run_id,
        w_mirror=float(cfg["w_mirror"]),
        gate=str(cfg["gate"]),
        watch=watch,
    )
    cand_stats = _rollout_summary_stats(cand_eps, games_dir)
    total_triggered = sum(int(ep.get("tta2_triggered_moves", 0)) for ep in cand_eps)
    total_steps = sum(int(ep["steps"]) for ep in cand_eps)
    cand_stats["tta2_triggered_moves"] = total_triggered
    cand_stats["tta2_trigger_rate"] = float(total_triggered / max(1, total_steps))

    teacher = Teacher(teacher_dir, depth=3)
    cand_teacher_err = _trace_teacher_stage_metrics(games_dir=games_dir, episodes=cand_eps, teacher=teacher)

    r2_eps = _load_verified_ab_arm_episodes(r2_games_dir, "DAgger_BL_R2_Full24_1ep", seeds)
    r1_eps = _load_verified_ab_arm_episodes(r2_games_dir, "DAgger_BL_R1_Full24_1ep", seeds)
    ep3_eps = _load_verified_ab_arm_episodes(r2_games_dir, "Full24_LoRA_bal_ep3", seeds)
    ref_sum = _strict_parse_json(r2_confirm50_summary_path)

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "variant": variant_name,
        "w_mirror": float(cfg["w_mirror"]),
        "gate": str(cfg["gate"]),
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "arm_stats": {
            variant_name: cand_stats,
            "DAgger_BL_R2_Full24_1ep_reused": ref_sum["arm_stats"]["DAgger_BL_R2_Full24_1ep"],
            "DAgger_BL_R1_Full24_1ep_reused": ref_sum["arm_stats"]["DAgger_BL_R1_Full24_1ep"],
            "Full24_LoRA_bal_ep3_reused": ref_sum["arm_stats"]["Full24_LoRA_bal_ep3"],
        },
        "teacher_trace_errors": {
            variant_name: cand_teacher_err,
            "DAgger_BL_R2_Full24_1ep_reused": ref_sum["teacher_trace_errors"]["DAgger_BL_R2_Full24_1ep"],
            "DAgger_BL_R1_Full24_1ep_reused": ref_sum["teacher_trace_errors"]["DAgger_BL_R1_Full24_1ep"],
            "Full24_LoRA_bal_ep3_reused": ref_sum["teacher_trace_errors"]["Full24_LoRA_bal_ep3"],
        },
        "paired_comparisons": {
            f"{variant_name}_vs_DAgger_BL_R2_Full24_1ep": _summarize_cohort(
                cand_eps, r2_eps, f"{variant_name}_vs_DAgger_BL_R2_Full24_1ep"
            ),
            f"{variant_name}_vs_DAgger_BL_R1_Full24_1ep": _summarize_cohort(
                cand_eps, r1_eps, f"{variant_name}_vs_DAgger_BL_R1_Full24_1ep"
            ),
            f"{variant_name}_vs_Full24_LoRA_bal_ep3": _summarize_cohort(
                cand_eps, ep3_eps, f"{variant_name}_vs_Full24_LoRA_bal_ep3"
            ),
        },
        "elapsed_seconds": time.perf_counter() - t0,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "gameplay50-tta2-summary.json", out)
    return out


def run_tta2_audit(*, run_root: Path) -> dict[str, Any]:
    """Audit all JSON/JSONL outputs, 50 gameplay trace hashes, and final_test_seeds_used=0."""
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
            if not tp.is_file():
                errors.append(f"Missing gameplay trace {tp}")
            elif digest(tp) != rec["trace_sha256"]:
                errors.append(f"Trace SHA mismatch for {tp}")
            traces_verified += 1
        if len(eps) != 50:
            errors.append(f"Expected 50 gameplay traces, found {len(eps)}")

    passed = len(errors) == 0
    audit = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "audited_at": now_iso(),
        "run_root": str(run_root.resolve()),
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
        f"[tta2-audit] {'PASSED' if passed else 'FAILED'}: json={json_checked} jsonl={jsonl_checked} "
        f"traces={traces_verified} errors={errors}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"TTA-2 audit failed: {errors}")
    return audit


def run_short_trial_tta2(
    *,
    run_root: Path,
    ckpt_dir: Path = DEFAULT_R2_CKPT,
    dev512_path: Path = DEFAULT_DEV512,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Mandatory fast pre-flight: seed isolation, tid=7 involution, single-pass parity, and 2x5 smoke."""
    _configure_runtime(SEED_RUNTIME)
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    code_hashes = _snapshot_tta2_code(run_root, argv)

    with HeadCapacityWatch(run_root) as watch:
        seed_iso = verify_tta2_seed_isolation(FRESH_DEV50_SEEDS)
        dev_rows = read(dev512_path)[:32]

        # Pure D4 tid=7 involution and legal move check
        for row in dev_rows:
            b = [[int(v) for v in line] for line in row["board"]]
            mb = transform_board(b, MIRROR_TID)
            if transform_board(mb, MIRROR_TID) != b:
                raise RuntimeError("tid=7 is not an involution")
            if mb[3][0] != b[3][0] or mb[3][1] != b[2][0] or mb[2][0] != b[3][1]:
                raise RuntimeError("tid=7 corner/anchor mapping failed")

        reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
        merged = _merge_reloaded_for_fast_fp32_inference(reloaded)
        try:
            from .canonical_d4 import predict_canonical_bl_batch

            boards = [r["board"] for r in dev_rows]
            valids = [r["valid_moves"] for r in dev_rows]
            ref_preds = predict_canonical_bl_batch(reloaded, boards, valids, batch_size=16)
            tta0_preds = predict_canonical_bl_tta2_batch(
                reloaded, boards, valids, w_mirror=0.0, gate="never", batch_size=16
            )
            max_prob_diff = 0.0
            flips = 0
            for rp, tp in zip(ref_preds, tta0_preds, strict=True):
                if rp["predicted"] != tp["predicted"]:
                    flips += 1
                for a, b in zip(rp["probabilities"], tp["probabilities"], strict=True):
                    max_prob_diff = max(max_prob_diff, abs(float(a) - float(b)))
            if flips != 0 or max_prob_diff > 1e-6:
                raise RuntimeError(f"Zero-weight TTA-2 parity mismatch: flips={flips}, max_diff={max_prob_diff}")

            # 2-seed x 5-step smoke gameplay using R2_tta2_avg
            smoke_logs: list[dict[str, Any]] = []
            games = [Game.seeded(s) for s in FRESH_DEV50_SEEDS[:2]]
            for step in range(5):
                live = [(idx, nested(g.state), list(legal(g.state))) for idx, g in enumerate(games) if legal(g.state)]
                if not live:
                    break
                preds = predict_canonical_bl_tta2_batch(
                    reloaded,
                    [b for _, b, _ in live],
                    [o for _, _, o in live],
                    w_mirror=0.5,
                    gate="always",
                    batch_size=2,
                )
                for (idx, _, _), pr in zip(live, preds, strict=True):
                    games[idx].step(pr["predicted"])
                smoke_logs.append({"step": step + 1, "scores": [g.score for g in games]})
            torch.cuda.synchronize()
        finally:
            reloaded.close()
            gc.collect()
            torch.cuda.empty_cache()

        watch.emit_evaluation(
            arm="tta2_short_trial",
            scale_n=len(dev_rows),
            train_seed=SEED_RUNTIME,
            epoch=1,
            dev_loss=0.0,
            dev_best_rate=1.0,
            stage="short_trial_parity",
        )
        out = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "generated_at": now_iso(),
            "ckpt_dir": str(ckpt_dir.resolve()),
            "merged_fp32_inference": merged,
            "seed_isolation": seed_iso,
            "parity_rows": len(dev_rows),
            "parity_flips": flips,
            "parity_max_diff": max_prob_diff,
            "smoke_steps": smoke_logs,
            "code_hashes": code_hashes,
            "final_test_seeds_used": 0,
            "passed": True,
        }
        write(run_root / "short-trial-summary.json", out)
    write_artifacts_sha256(run_root)
    print(f"[tta2-short-trial] PASSED: flips={flips}, max_diff={max_prob_diff:.2e}", flush=True)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-training anti-diagonal mirror TTA-2 ablation on DAgger_BL_R2")
    p.add_argument("--mode", choices=["short-trial", "static", "gameplay", "audit", "all"], default="all")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--variant", default="auto", choices=["auto", "R2_tta2_avg", "R2_tta2_w75", "R2_tta2_boundary", "R2_tta2_tie"])
    p.add_argument("--ckpt", type=Path, default=DEFAULT_R2_CKPT)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    _configure_runtime(SEED_RUNTIME)

    if args.mode == "short-trial":
        run_short_trial_tta2(run_root=args.run_root, ckpt_dir=args.ckpt, argv=argv)
        return
    if args.mode == "audit":
        run_tta2_audit(run_root=args.run_root)
        return

    run_root = args.run_root
    run_id = run_root.name
    run_root.mkdir(parents=True, exist_ok=True)
    _snapshot_tta2_code(run_root, argv)
    seed_iso = verify_tta2_seed_isolation(FRESH_DEV50_SEEDS)

    with HeadCapacityWatch(run_root) as watch:
        static_path = run_root / "static-tta2-summary.json"
        if args.mode in ("static", "all"):
            static_res = run_static_tta2_eval(run_root=run_root, run_id=run_id, ckpt_dir=args.ckpt, watch=watch)
        else:
            static_res = _strict_parse_json(static_path)

        if args.mode in ("gameplay", "all"):
            chosen = static_res["selected_variant_for_gameplay"] if args.variant == "auto" else args.variant
            print(f"[tta2] Running 50-seed fresh dev gameplay for variant={chosen}", flush=True)
            run_gameplay_tta2_50(
                run_root=run_root,
                run_id=run_id,
                variant_name=chosen,
                seed_isolation=seed_iso,
                ckpt_dir=args.ckpt,
                watch=watch,
            )

    run_tta2_audit(run_root=run_root)


if __name__ == "__main__":
    main()
