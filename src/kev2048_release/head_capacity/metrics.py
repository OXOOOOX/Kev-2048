"""Unified metrics, stratified breakdowns, and top-20 error/correction extraction."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any


CUTOFFS = {"early": 9186.25, "middle": 31651.5}
SEVERE_NORMALIZED_MIN = 0.5
STAGES = ("early", "middle", "late")
MAX_TILES = (64, 128, 256, 512, 1024)
EMPTY_BUCKETS = ("0-2", "3-5", ">=6")


def empty_bucket(empty_count: int) -> str:
    if empty_count <= 2:
        return "0-2"
    if empty_count <= 5:
        return "3-5"
    return ">=6"


def row_empty_count(row: dict) -> int:
    if "empty_count" in row:
        return int(row["empty_count"])
    return sum(v == 0 for line in row["board"] for v in line)


def row_max_tile(row: dict) -> int:
    if "max_tile" in row:
        return int(row["max_tile"])
    return max(max(line) for line in row["board"])


def row_episode_key(row: dict) -> str:
    if "episode_id" in row and row["episode_id"]:
        return str(row["episode_id"])
    pol = row.get("source_policy", row.get("source_arm", "unknown"))
    return f"{pol}/{row['episode_seed']}"


def score_single_row(row: dict, pred: dict) -> dict[str, Any]:
    moves = row["valid_moves"]
    probs = pred["probabilities"]
    if len(probs) != len(moves):
        raise ValueError(f"Probability length mismatch on row {row.get('row_id')}")
    if not all(isinstance(p, (int, float)) and math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs):
        raise ValueError(f"Invalid probability values on row {row.get('row_id')}")
    if not math.isclose(sum(probs), 1.0, abs_tol=1e-4):
        raise ValueError(f"Probabilities do not sum to 1 on row {row.get('row_id')}: {sum(probs)}")

    pred_action = pred.get("predicted_action", pred.get("predicted"))
    best_idx = max(range(len(moves)), key=probs.__getitem__)
    if pred_action != moves[best_idx]:
        raise ValueError(f"Predicted action {pred_action} != argmax {moves[best_idx]} on row {row.get('row_id')}")

    vals = row["action_values"]
    best_actions = set(row["best_actions"])
    high = max(vals.values())
    low = min(vals.values())
    span = high - low

    hit = pred_action in best_actions
    raw_gap = float(high - vals[pred_action])
    if hit or span <= 0.0:
        cost = 0.0
    else:
        cost = float(raw_gap / span)

    best_mass = sum(p for m, p in zip(moves, probs, strict=True) if m in best_actions)
    teacher_ce = 0.0 if len(best_actions) == len(moves) else float(-math.log(max(1e-30, min(1.0, best_mass))))

    stage = row["stage"]
    cutoff = CUTOFFS.get(stage)
    if cutoff is None:
        severe = None
    else:
        severe = bool((not hit) and (cost >= SEVERE_NORMALIZED_MIN) and (raw_gap >= cutoff))

    return {
        "row_id": row.get("row_id"),
        "stage": stage,
        "max_tile": row_max_tile(row),
        "empty_count": row_empty_count(row),
        "empty_bucket": empty_bucket(row_empty_count(row)),
        "episode": row_episode_key(row),
        "predicted_action": pred_action,
        "hit": hit,
        "cost": cost,
        "raw_teacher_gap": raw_gap,
        "teacher_ce": teacher_ce,
        "severe": severe,
    }


def _aggregate_group(
    scored: list[dict[str, Any]],
    ref_scored: list[dict[str, Any]] | None,
    prev_scored: list[dict[str, Any]] | None,
    checkpoint_id: str | None,
    reference_checkpoint_id: str | None,
) -> dict[str, Any]:
    n = len(scored)
    if n == 0:
        return {
            "n_rows": 0,
            "n_episodes": 0,
            "teacher_ce_mean": None,
            "best_hits": 0,
            "best_rate": None,
            "mean_cost": None,
            "mean_cost_equal_episode": None,
            "severe_count": 0,
            "severe_eligible_count": 0,
            "corrected": None if ref_scored is None else 0,
            "regressed": None if ref_scored is None else 0,
            "both_wrong": None if ref_scored is None else 0,
            "action_flips_from_previous": None if prev_scored is None else 0,
            "checkpoint_id": checkpoint_id,
            "reference_checkpoint_id": reference_checkpoint_id,
        }

    episodes: dict[str, list[float]] = defaultdict(list)
    for item in scored:
        episodes[item["episode"]].append(item["cost"])

    best_hits = sum(1 for item in scored if item["hit"])
    severe_eligible = sum(1 for item in scored if item["severe"] is not None)
    severe_count = sum(1 for item in scored if item["severe"] is True)
    mean_cost = sum(item["cost"] for item in scored) / n
    mean_cost_eq_ep = sum(sum(v) / len(v) for v in episodes.values()) / len(episodes)
    ce_mean = sum(item["teacher_ce"] for item in scored) / n

    corrected = regressed = both_wrong = None
    if ref_scored is not None:
        corrected = sum(1 for c, r in zip(scored, ref_scored, strict=True) if (not r["hit"]) and c["hit"])
        regressed = sum(1 for c, r in zip(scored, ref_scored, strict=True) if r["hit"] and (not c["hit"]))
        both_wrong = sum(1 for c, r in zip(scored, ref_scored, strict=True) if (not r["hit"]) and (not c["hit"]))

    flips = None
    if prev_scored is not None:
        flips = sum(
            1 for c, p in zip(scored, prev_scored, strict=True) if c["predicted_action"] != p["predicted_action"]
        )

    return {
        "n_rows": n,
        "n_episodes": len(episodes),
        "teacher_ce_mean": ce_mean,
        "best_hits": best_hits,
        "best_rate": best_hits / n,
        "mean_cost": mean_cost,
        "mean_cost_equal_episode": mean_cost_eq_ep,
        "severe_count": severe_count,
        "severe_eligible_count": severe_eligible,
        "corrected": corrected,
        "regressed": regressed,
        "both_wrong": both_wrong,
        "action_flips_from_previous": flips,
        "checkpoint_id": checkpoint_id,
        "reference_checkpoint_id": reference_checkpoint_id,
    }


def evaluate_predictions(
    rows: list[dict],
    predictions: list[dict],
    *,
    ref_predictions: list[dict] | None = None,
    prev_predictions: list[dict] | None = None,
    checkpoint_id: str | None = None,
    reference_checkpoint_id: str | None = None,
) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError(f"Row/prediction count mismatch: {len(rows)} vs {len(predictions)}")
    scored = [score_single_row(r, p) for r, p in zip(rows, predictions, strict=True)]
    ref_scored = (
        [score_single_row(r, p) for r, p in zip(rows, ref_predictions, strict=True)]
        if ref_predictions is not None
        else None
    )
    prev_scored = (
        [score_single_row(r, p) for r, p in zip(rows, prev_predictions, strict=True)]
        if prev_predictions is not None
        else None
    )

    def _subset(predicate):
        idx = [i for i, item in enumerate(scored) if predicate(item)]
        s = [scored[i] for i in idx]
        rs = None if ref_scored is None else [ref_scored[i] for i in idx]
        ps = None if prev_scored is None else [prev_scored[i] for i in idx]
        return _aggregate_group(s, rs, ps, checkpoint_id, reference_checkpoint_id)

    return {
        "all": _aggregate_group(scored, ref_scored, prev_scored, checkpoint_id, reference_checkpoint_id),
        "by_stage": {st: _subset(lambda x, st=st: x["stage"] == st) for st in STAGES},
        "by_max_tile": {str(t): _subset(lambda x, t=t: x["max_tile"] == t) for t in MAX_TILES},
        "by_empty_bucket": {eb: _subset(lambda x, eb=eb: x["empty_bucket"] == eb) for eb in EMPTY_BUCKETS},
    }


def extract_error_cases(
    rows: list[dict],
    cand_preds: list[dict],
    ref_preds: list[dict],
    *,
    s0_preds: list[dict] | None = None,
    top_k: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    """Return top-k corrected high-cost boards and top-k newly regressed high-cost boards."""
    corrected = []
    regressed = []
    for i, (row, cp, rp) in enumerate(zip(rows, cand_preds, ref_preds, strict=True)):
        cs = score_single_row(row, cp)
        rs = score_single_row(row, rp)
        delta_cost = cs["cost"] - rs["cost"]  # negative = improved, positive = regressed
        if abs(delta_cost) < 1e-12:
            continue
        entry: dict[str, Any] = {
            "row_id": row.get("row_id", str(i)),
            "stage": row["stage"],
            "max_tile": cs["max_tile"],
            "empty_count": cs["empty_count"],
            "board": row["board"],
            "valid_moves": row["valid_moves"],
            "best_actions": row["best_actions"],
            "action_values": row["action_values"],
            "ref_action": rs["predicted_action"],
            "ref_cost": rs["cost"],
            "ref_severe": rs["severe"],
            "ref_probabilities": dict(zip(row["valid_moves"], rp["probabilities"], strict=True)),
            "cand_action": cs["predicted_action"],
            "cand_cost": cs["cost"],
            "cand_severe": cs["severe"],
            "cand_probabilities": dict(zip(row["valid_moves"], cp["probabilities"], strict=True)),
            "cost_delta": delta_cost,
        }
        if s0_preds is not None:
            s0p = s0_preds[i]
            s0s = score_single_row(row, s0p)
            entry["s0_action"] = s0s["predicted_action"]
            entry["s0_cost"] = s0s["cost"]
            entry["s0_probabilities"] = dict(zip(row["valid_moves"], s0p["probabilities"], strict=True))
        if delta_cost < 0:
            corrected.append(entry)
        else:
            regressed.append(entry)

    corrected.sort(key=lambda e: (e["cost_delta"], -e["ref_cost"], str(e["row_id"])))
    regressed.sort(key=lambda e: (-e["cost_delta"], -e["cand_cost"], str(e["row_id"])))
    return {
        "corrected_high_cost": corrected[:top_k],
        "regressed_high_cost": regressed[:top_k],
    }
