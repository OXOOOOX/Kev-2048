"""Locked growth, continuation, early-stop, scaling, and gameplay screening rules."""

from __future__ import annotations

from typing import Any


RULE_VERSION = "head-capacity-2026-11-24-v1"
TIE_EPS = 1e-6


def lr_multiplier(optimizer_step: int) -> float:
    """Learning rate multiplier for 1-indexed optimizer update t."""
    if optimizer_step < 1:
        raise ValueError(f"optimizer_step must be >= 1, got {optimizer_step}")
    return max(0.1, min(1.0, (1250.0 / float(optimizer_step)) ** 0.5))


def select_best_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select lowest fast_dev mean_cost with locked tie-breakers (< 1e-6)."""
    if not records:
        raise ValueError("Cannot select candidate from empty records")
    best = records[0]
    for rec in records[1:]:
        bm = best["fast_dev"]["all"]
        rm = rec["fast_dev"]["all"]
        if rm["mean_cost"] < bm["mean_cost"] - TIE_EPS:
            best = rec
        elif abs(rm["mean_cost"] - bm["mean_cost"]) <= TIE_EPS:
            r_key = (rm["severe_count"], rm["teacher_ce_mean"], rec["optimizer_step"])
            b_key = (bm["severe_count"], bm["teacher_ce_mean"], best["optimizer_step"])
            if r_key < b_key:
                best = rec
    return best


def check_fast_dev_growth(candidate_all: dict[str, Any], ref_all: dict[str, Any]) -> dict[str, Any]:
    """Check whether candidate achieves preregistered fast-dev growth over reference."""
    cost_delta = candidate_all["mean_cost"] - ref_all["mean_cost"]
    severe_delta = candidate_all["severe_count"] - ref_all["severe_count"]
    alt_cost = (cost_delta <= -0.005) and (severe_delta <= 1)
    alt_severe = (severe_delta <= -2) and (cost_delta <= 0.002)
    return {
        "rule_version": RULE_VERSION,
        "cost_delta": cost_delta,
        "severe_delta": severe_delta,
        "alt_cost_decrease_0.005_severe_le_plus1": alt_cost,
        "alt_severe_decrease_2_cost_le_plus0.002": alt_severe,
        "dev_growth": bool(alt_cost or alt_severe),
    }


def decide_after_epoch5(
    block_records: list[dict[str, Any]],
    s0_record: dict[str, Any],
    e5_record: dict[str, Any],
) -> dict[str, Any]:
    """Decision after completing initial 5-epoch block: extend to 10 or stop."""
    cand = select_best_candidate(block_records)
    growth = check_fast_dev_growth(cand["fast_dev"]["all"], s0_record["fast_dev"]["all"])

    s0_probe_ce = s0_record["train_probe"]["all"]["teacher_ce_mean"]
    e5_probe_ce = e5_record["train_probe"]["all"]["teacher_ce_mean"]
    probe_rel_drop = (s0_probe_ce - e5_probe_ce) / s0_probe_ce if s0_probe_ce > 0 else 0.0
    e5_cost_inc = e5_record["fast_dev"]["all"]["mean_cost"] - s0_record["fast_dev"]["all"]["mean_cost"]
    cand_cost_inc = cand["fast_dev"]["all"]["mean_cost"] - s0_record["fast_dev"]["all"]["mean_cost"]
    # Check both candidate and epoch5 dev cost guard (conservative: use cand vs S0 and e5 vs S0)
    one_time_obs = (probe_rel_drop >= 0.02) and (cand_cost_inc <= 0.02) and (e5_cost_inc <= 0.02)

    if growth["dev_growth"]:
        action = "extend_to_epoch_10"
        reason = "dev_growth_over_S0"
        category = "dev_growth"
    elif one_time_obs:
        action = "extend_to_epoch_10"
        reason = "训练在学，观察泛化"
        category = "observation_extension_not_improved"
    else:
        action = "stop_at_epoch_5"
        reason = "no_dev_growth_and_no_observation_trigger"
        category = "no_growth"

    return {
        "decision_type": "epoch5_continuation",
        "rule_version": RULE_VERSION,
        "candidate_checkpoint_id": cand["checkpoint_id"],
        "reference_checkpoint_id": s0_record["checkpoint_id"],
        "inputs": {
            "candidate_fast_dev_mean_cost": cand["fast_dev"]["all"]["mean_cost"],
            "candidate_fast_dev_severe": cand["fast_dev"]["all"]["severe_count"],
            "s0_fast_dev_mean_cost": s0_record["fast_dev"]["all"]["mean_cost"],
            "s0_fast_dev_severe": s0_record["fast_dev"]["all"]["severe_count"],
            "s0_train_probe_ce": s0_probe_ce,
            "e5_train_probe_ce": e5_probe_ce,
            "train_probe_ce_relative_decrease": probe_rel_drop,
            "e5_fast_dev_cost_delta_from_s0": e5_cost_inc,
            "candidate_fast_dev_cost_delta_from_s0": cand_cost_inc,
        },
        "thresholds": {
            "cost_absolute_decrease_min": 0.005,
            "severe_increase_max": 1,
            "severe_decrease_min": 2,
            "cost_increase_max": 0.002,
            "train_probe_ce_relative_decrease_min": 0.02,
            "dev_cost_increase_from_s0_max": 0.02,
        },
        "checks": {
            **growth,
            "one_time_observation_trigger": one_time_obs,
        },
        "action": action,
        "target_epochs": 10 if action == "extend_to_epoch_10" else 5,
        "category": category,
        "reason": reason,
    }


def decide_after_epoch10(
    block2_records: list[dict[str, Any]],
    block1_best: dict[str, Any],
) -> dict[str, Any]:
    """Decision after completing epochs 6-10: extend to 20 ONLY if dev growth over block1_best."""
    cand = select_best_candidate(block2_records)
    growth = check_fast_dev_growth(cand["fast_dev"]["all"], block1_best["fast_dev"]["all"])
    if growth["dev_growth"]:
        action = "extend_to_epoch_20"
        reason = "dev_growth_over_epochs_1_to_5_best"
        category = "dev_growth"
    else:
        action = "stop_at_epoch_10"
        reason = "no_dev_growth_over_epochs_1_to_5_best"
        category = "no_growth"

    return {
        "decision_type": "epoch10_continuation",
        "rule_version": RULE_VERSION,
        "candidate_checkpoint_id": cand["checkpoint_id"],
        "reference_checkpoint_id": block1_best["checkpoint_id"],
        "inputs": {
            "block2_candidate_fast_dev_mean_cost": cand["fast_dev"]["all"]["mean_cost"],
            "block2_candidate_fast_dev_severe": cand["fast_dev"]["all"]["severe_count"],
            "block1_best_fast_dev_mean_cost": block1_best["fast_dev"]["all"]["mean_cost"],
            "block1_best_fast_dev_severe": block1_best["fast_dev"]["all"]["severe_count"],
        },
        "thresholds": {
            "cost_absolute_decrease_min": 0.005,
            "severe_increase_max": 1,
            "severe_decrease_min": 2,
            "cost_increase_max": 0.002,
        },
        "checks": growth,
        "action": action,
        "target_epochs": 20 if action == "extend_to_epoch_20" else 10,
        "category": category,
        "reason": reason,
    }


def decide_full_dev_game_screen(
    cand_full_512: dict[str, Any],
    best_h0_full_512: dict[str, Any],
    cand_checkpoint_id: str,
    best_h0_checkpoint_id: str,
) -> dict[str, Any]:
    """Check whether a candidate qualifies for 10-seed paired gameplay screening."""
    c_all, h_all = cand_full_512["all"], best_h0_full_512["all"]
    cost_delta = c_all["mean_cost"] - h_all["mean_cost"]
    severe_delta = c_all["severe_count"] - h_all["severe_count"]
    early_delta = cand_full_512["by_stage"]["early"]["mean_cost"] - best_h0_full_512["by_stage"]["early"]["mean_cost"]
    middle_delta = cand_full_512["by_stage"]["middle"]["mean_cost"] - best_h0_full_512["by_stage"]["middle"]["mean_cost"]

    alt_cost = (cost_delta <= -0.01) and (severe_delta <= 0)
    alt_severe = (severe_delta <= -4) and (cost_delta <= 0.0)
    early_guard = early_delta <= 0.02
    middle_guard = middle_delta <= 0.02
    qualifies = bool((alt_cost or alt_severe) and early_guard and middle_guard)

    return {
        "decision_type": "full_dev_game_screen_gate",
        "rule_version": RULE_VERSION,
        "candidate_checkpoint_id": cand_checkpoint_id,
        "reference_checkpoint_id": best_h0_checkpoint_id,
        "inputs": {
            "cand_mean_cost": c_all["mean_cost"],
            "h0_mean_cost": h_all["mean_cost"],
            "cost_delta": cost_delta,
            "cand_severe": c_all["severe_count"],
            "h0_severe": h_all["severe_count"],
            "severe_delta": severe_delta,
            "early_cost_delta": early_delta,
            "middle_cost_delta": middle_delta,
        },
        "thresholds": {
            "cost_absolute_decrease_min": 0.01,
            "severe_increase_max": 0,
            "severe_decrease_min": 4,
            "cost_increase_max": 0.0,
            "early_and_middle_cost_increase_max": 0.02,
        },
        "checks": {
            "alt_cost_decrease_0.01_severe_le_0": alt_cost,
            "alt_severe_decrease_4_cost_le_0": alt_severe,
            "early_guard_le_0.02": early_guard,
            "middle_guard_le_0.02": middle_guard,
            "qualifies_for_gameplay_screen": qualifies,
        },
        "action": "enter_gameplay_screen_10" if qualifies else "skip_gameplay_screen",
        "category": "qualifies" if qualifies else "no_growth",
        "reason": "passed_full_512_gate_vs_best_H0" if qualifies else "failed_full_512_gate_vs_best_H0",
    }


def check_scale_growth(
    curr_full_512: dict[str, Any],
    prev_full_512: dict[str, Any],
    curr_id: str,
    prev_id: str,
) -> dict[str, Any]:
    """Check whether scaling (e.g., 4k->8k or 8k->20k) achieved growth on full 512 dev."""
    c_all, p_all = curr_full_512["all"], prev_full_512["all"]
    cost_delta = c_all["mean_cost"] - p_all["mean_cost"]
    severe_delta = c_all["severe_count"] - p_all["severe_count"]
    alt_cost = (cost_delta <= -0.005) and (severe_delta <= 0)
    alt_severe = (severe_delta <= -4) and (cost_delta <= 0.0)
    grew = bool(alt_cost or alt_severe)
    return {
        "decision_type": "scale_transition_growth",
        "rule_version": RULE_VERSION,
        "candidate_checkpoint_id": curr_id,
        "reference_checkpoint_id": prev_id,
        "inputs": {
            "curr_mean_cost": c_all["mean_cost"],
            "prev_mean_cost": p_all["mean_cost"],
            "cost_delta": cost_delta,
            "curr_severe": c_all["severe_count"],
            "prev_severe": p_all["severe_count"],
            "severe_delta": severe_delta,
        },
        "thresholds": {
            "cost_absolute_decrease_min": 0.005,
            "severe_increase_max": 0,
            "severe_decrease_min": 4,
            "cost_increase_max": 0.0,
        },
        "checks": {
            "alt_cost_decrease_0.005_severe_le_0": alt_cost,
            "alt_severe_decrease_4_cost_le_0": alt_severe,
            "scale_growth": grew,
        },
        "action": "scale_growth_detected" if grew else "no_scale_growth",
        "category": "scale_growth" if grew else "no_growth",
        "reason": "full_512_scale_growth" if grew else "no_full_512_scale_growth",
    }


def decide_game10_screen(cand_episodes: list[dict], h0_episodes: list[dict]) -> dict[str, Any]:
    """10-seed exploratory gameplay screening rule."""
    if len(cand_episodes) != 10 or len(h0_episodes) != 10:
        raise ValueError("10-seed screen requires exactly 10 paired episodes per arm")
    c_mean = sum(e["score"] for e in cand_episodes) / 10.0
    h_mean = sum(e["score"] for e in h0_episodes) / 10.0
    rel_gain = (c_mean - h_mean) / h_mean if h_mean > 0 else 0.0
    wins = sum(1 for c, h in zip(cand_episodes, h0_episodes, strict=True) if c["score"] > h["score"])
    losses = sum(1 for c, h in zip(cand_episodes, h0_episodes, strict=True) if c["score"] < h["score"])
    ties = 10 - wins - losses
    c_256 = sum(1 for e in cand_episodes if e["max_tile"] >= 256)
    h_256 = sum(1 for e in h0_episodes if e["max_tile"] >= 256)
    c_512 = sum(1 for e in cand_episodes if e["max_tile"] >= 512)
    h_512 = sum(1 for e in h0_episodes if e["max_tile"] >= 512)

    ok_mean = rel_gain >= 0.05
    ok_wl = wins > losses
    ok_256 = c_256 >= h_256
    ok_512 = c_512 >= h_512
    passed = bool(ok_mean and ok_wl and ok_256 and ok_512)

    return {
        "decision_type": "gameplay_10_screen",
        "rule_version": RULE_VERSION,
        "inputs": {
            "cand_mean_score": c_mean,
            "h0_mean_score": h_mean,
            "relative_mean_score_gain": rel_gain,
            "paired_wins": wins,
            "paired_losses": losses,
            "paired_ties": ties,
            "cand_reach_256": c_256,
            "h0_reach_256": h_256,
            "cand_reach_512": c_512,
            "h0_reach_512": h_512,
        },
        "thresholds": {
            "relative_mean_score_gain_min": 0.05,
            "require_wins_gt_losses": True,
            "require_reach_ge_h0_tiles": [256, 512],
        },
        "checks": {
            "mean_score_gain_ge_5pct": ok_mean,
            "wins_gt_losses": ok_wl,
            "reach_256_ge_h0": ok_256,
            "reach_512_ge_h0": ok_512,
            "positive_screen_signal": passed,
        },
        "action": "expand_to_30_fresh_seeds" if passed else "stop_after_10_screen_seeds",
        "category": "positive_signal" if passed else "no_growth",
        "reason": "passed_10_seed_exploratory_screen" if passed else "failed_10_seed_exploratory_screen",
    }
