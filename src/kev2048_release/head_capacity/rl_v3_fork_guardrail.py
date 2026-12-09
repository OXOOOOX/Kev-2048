"""V3 Pure Blind-Play Online RL (Direction 1 + Direction 2):
High-ratio Late-Focused State-Forked Counterfactual All-Action PPO (40% batch share)
+ Snake-Chain Structural Reward Shaping (targeting corner/2nd-tile/voluntary-up deaths)
+ Asymmetric Teacher Blunder-Only Guardrail (zero interference on safe moves cost <= 0.30,
  penalizing only unambiguous blunders cost > 0.30 using local depth-3/4 teacher.dll)
+ Cross-fitted Training-Only ValueCritic GAE + Persistent AdamW.
Strict native prompt, canonBL frame, zero Afterstate, zero search, CUDA FP32 deterministic, final_test_seeds_used=0.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .. import device as device_mod, improve_lora, native, round21_lora_fit as fit
from ..artifacts import stop_reason as game_stop_reason
from ..data import digest, write
from ..game import Game, flatten, legal, nested, slide
from ..teacher import Teacher, labels as teacher_labels
from ..training_progress import TrainingProgress
from .aux_prethink_r2 import BLIND_DEV50_SEEDS
from .aux_rowcol_ablation import _configure_runtime, live_hidden_and_logits
from .canonical_d4 import DIRECTIONS, canonicalize_board_bl, inverse_action
from .continue30 import BASE_DIR, _collect_environment
from .dagger_bl import (
    FRESH_DEV50_SEEDS,
    TEACHER_DIR,
    _trace_teacher_stage_metrics,
)
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP
from .explore_ab import (
    INFER_BATCH_GAMEPLAY,
    _check_disk_free,
    _play_arm_over_seeds_ab,
)
from .final_test_500 import compute_paired_final_stats, compute_rich_arm_stats
from .full24_lora import _partition_trainable_parameters, _resolve_init_ckpt, save_full24_lora_checkpoint
from .gameplay_eval import GAME_CAP
from .models import load_arm_checkpoint
from .online_rl_grpo import (
    RL_BLIND_DEV50_SEEDS,
    RL_TRAIN_SEEDS,
    RL_VAL_SEEDS,
    SHORT_VAL_SEEDS,
    _softmax_temp,
    _val_corner_rate,
    assert_all_dropout_zero,
    board_stage,
    verify_checkpoint_reload_parity,
    verify_rl_seed_isolation,
)
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .rl_grpo_v2 import (
    HIST_REP150_BLIND50,
    HIST_REP150_FRESH50,
    _cosine_lr_mult,
    _evaluate_greedy_seeds,
    _predict_logits_and_hdecide,
    _predict_value_head,
    attach_ref_logits,
    build_swa_checkpoint,
    compute_cross_fitted_gae_advantages,
    select_stratified_high_tile_transitions,
)
from .rl_replication_150 import (
    HIST_BLIND50_GAMES,
    HIST_FRESH50_GAMES,
    HIST_RL_BLIND50_GAMES,
    aggregate_teacher_stage_metrics,
    compute_rich_stats_multi_root,
    load_verified_historical_episodes,
)
from .trainer import BETAS, EPS, GRAD_CLIP, WEIGHT_DECAY, _append_jsonl, _atomic_torch, now_iso

PROTOCOL_ID = "rl-v3-fork-guardrail-v1"
TRIAL_LABEL = "V3_ForkGuardrail_fromP1"
TRAIN_SEED = 96730901
DEFAULT_TRAIN_SEED_OFFSET = 1000

DEFAULT_P1_CHAMP_CKPT = Path("runs/p1-rl-grpo-v2-20261202/checkpoints/iter-001")
EXPECTED_P1_HEAD_SHA256 = "ff6761659a046cb8f388a42dd64183a922b5f9d9464cecdfb164d19a016f9125"
EXPECTED_P1_ADAPTER_SHA256 = "c29282e5e22a333be087fd384add7dc8810f9f836136376bb4fdb90be63fbe3f"
HIST_P1_REP150_GAMES = Path("runs/p1-rl-grpo-v2-20261202/games_rep150")


def _snapshot_v3_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.rl_v3_fork_guardrail", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def compute_step_reward_v3(
    canon_before_flat: tuple[int, ...],
    canon_action: str,
    canon_valid: list[str],
    canon_after_slide_flat: tuple[int, ...],
    gain: int,
) -> float:
    """Snake-chain structural dense step reward in canonBL frame targeting corner/2nd-tile/voluntary-up failure modes."""
    r_merge = 0.70 * math.log1p(max(0, int(gain)))
    empty_frac = sum(1 for v in canon_after_slide_flat if v == 0) / 16.0

    max_before = max(canon_before_flat)
    max_after = max(canon_after_slide_flat)
    corner_kept = 1.0 if canon_after_slide_flat[12] == max_after else 0.0  # BL = (3, 0) = idx 12

    second_adj = 0.0
    bottom_mono = 0.0
    if max_after >= 64:
        sorted_vals = sorted(canon_after_slide_flat, reverse=True)
        second_val = sorted_vals[1]
        if second_val > 0 and (canon_after_slide_flat[13] == second_val or canon_after_slide_flat[8] == second_val):
            second_adj = 1.0
        # Bottom row monotonic non-increasing from BL (12 -> 13 -> 14 -> 15)
        b_row = (
            canon_after_slide_flat[12],
            canon_after_slide_flat[13],
            canon_after_slide_flat[14],
            canon_after_slide_flat[15],
        )
        mono_pairs = sum(1 for i in range(3) if b_row[i] >= b_row[i + 1] and b_row[i] > 0)
        bottom_mono = mono_pairs / 3.0

    vol_up_pen = 0.0
    if (
        canon_action == "up"
        and len(canon_valid) >= 2
        and max_before >= 64
        and canon_before_flat[12] == max_before
        and canon_after_slide_flat[12] != max_after
    ):
        vol_up_pen = -0.08

    return float(
        r_merge
        + 0.04 * empty_frac
        + 0.025 * corner_kept
        + 0.020 * second_adj
        + 0.015 * bottom_mono
        + vol_up_pen
    )


def compute_terminal_return_v3(final_score: int, max_tile: int) -> float:
    """Smooth log-score + sharpened high-tile (512/1024/2048) milestone bonus with early-death guard."""
    ret = math.log1p(max(0, int(final_score)))
    if max_tile >= 256:
        ret += 0.30
    if max_tile >= 512:
        ret += 0.90
    if max_tile >= 1024:
        ret += 2.20
    if max_tile >= 2048:
        ret += 4.00
    if max_tile < 128:
        ret -= 0.50
    return float(ret)


def compute_asymmetric_blunder_vector(
    action_values: dict[str, float],
    valid_moves: list[str],
    *,
    cost_threshold: float = 0.30,
) -> tuple[list[float], list[float]]:
    """Compute exact normalized teacher cost and asymmetric hinge blunder vector in [0, 1].
    Crucial property: ALL safe moves with cost <= cost_threshold receive EXACTLY 0.0 blunder penalty
    (zero teacher interference among safe blind-play moves).
    """
    if len(valid_moves) < 2:
        return [0.0 for _ in valid_moves], [0.0 for _ in valid_moves]
    vals = {m: float(action_values[m]) for m in valid_moves}
    _, best_set, _ = teacher_labels(vals)
    best_s = set(best_set)
    hi = max(vals.values())
    lo = min(vals.values())
    span = hi - lo
    denom = max(1e-6, 1.0 - float(cost_threshold))

    costs: list[float] = []
    blunders: list[float] = []
    for m in valid_moves:
        c = 0.0 if (m in best_s or span <= 0.0) else float((hi - vals[m]) / span)
        b = 0.0 if c <= float(cost_threshold) else min(1.0, float((c - float(cost_threshold)) / denom))
        costs.append(c)
        blunders.append(b)
    return costs, blunders


def select_late_focused_fork_candidates(
    transitions: list[dict[str, Any]],
    reservoir: list[dict[str, Any]],
    n_forks: int,
    *,
    seed: int,
    near1024_share: float = 0.0,
) -> list[dict[str, Any]]:
    """Select unique, multi-move critical states skewed toward late boards (and near-1024 512+256 states when near1024_share > 0)."""
    rng = random.Random(seed)
    seen_boards: set[tuple[int, ...]] = set()
    b_near1024_tight: list[dict[str, Any]] = []
    b_near1024_other: list[dict[str, Any]] = []
    b_hi_tight: list[dict[str, Any]] = []
    b_hi_other: list[dict[str, Any]] = []
    b_128: list[dict[str, Any]] = []
    b_64_tight: list[dict[str, Any]] = []
    b_any: list[dict[str, Any]] = []

    # Prioritize current iteration's transitions first, then draw supplementary >=256 boards from reservoir
    cur_list = list(transitions)
    res_list = list(reservoir)
    rng.shuffle(cur_list)
    rng.shuffle(res_list)

    n1024_frac = min(0.60, max(0.0, float(near1024_share)))
    for tr in cur_list + res_list:
        if len(tr["valid_moves"]) < 2:
            continue
        flat = tuple(int(v) for row in tr["board"] for v in row)
        if flat in seen_boards:
            continue
        seen_boards.add(flat)
        top2 = sorted(flat, reverse=True)
        mx = top2[0]
        second_max = top2[1]
        empty = sum(1 for v in flat if v == 0)
        if n1024_frac > 0.0 and mx >= 512 and (second_max >= 256 or empty <= 5):
            if empty <= 5:
                b_near1024_tight.append(tr)
            else:
                b_near1024_other.append(tr)
        elif mx >= 256:
            if empty <= 5:
                b_hi_tight.append(tr)
            else:
                b_hi_other.append(tr)
        elif mx >= 128:
            b_128.append(tr)
        elif mx >= 64 and empty <= 5:
            b_64_tight.append(tr)
        else:
            b_any.append(tr)

    b_near1024 = b_near1024_tight + b_near1024_other
    b_hi = b_hi_tight + b_hi_other
    if n1024_frac > 0.0:
        q_n1024 = min(len(b_near1024), int(round(n_forks * n1024_frac)))
        q_hi = min(len(b_hi), max(0, int(round(n_forks * 0.65)) - q_n1024))
        q_128 = min(len(b_128), int(round(n_forks * 0.25)))
        q_64 = min(len(b_64_tight), max(0, n_forks - q_n1024 - q_hi - q_128))
        chosen = b_near1024[:q_n1024] + b_hi[:q_hi] + b_128[:q_128] + b_64_tight[:q_64]
        if len(chosen) < n_forks:
            rest = b_near1024[q_n1024:] + b_hi[q_hi:] + b_128[q_128:] + b_64_tight[q_64:] + b_any
            chosen.extend(rest[: n_forks - len(chosen)])
        return chosen[:n_forks]

    q_hi = min(len(b_hi), int(round(n_forks * 0.60)))
    q_128 = min(len(b_128), int(round(n_forks * 0.30)))
    q_64 = min(len(b_64_tight), max(0, n_forks - q_hi - q_128))
    chosen = b_hi[:q_hi] + b_128[:q_128] + b_64_tight[:q_64]
    if len(chosen) < n_forks:
        rest = b_hi[q_hi:] + b_128[q_128:] + b_64_tight[q_64:] + b_any
        chosen.extend(rest[: n_forks - len(chosen)])
    return chosen[:n_forks]


def compute_ppo_v3_loss(
    logits: torch.Tensor,
    old_logp_t: float,
    ref_logits: torch.Tensor,
    action_idx: int,
    advantage: float,
    blunder_vec: torch.Tensor,
    *,
    sampling_temp: float,
    clip_eps: float,
    beta_kl: float,
    beta_ent: float,
    beta_blunder: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Temperature-corrected clipped PPO + KL anchor + asymmetric blunder-mass guardrail."""
    zf = logits.float()
    ref_f = ref_logits.float()
    b_vec = blunder_vec.float()

    logp_t = torch.log_softmax(zf / float(sampling_temp), dim=-1)[action_idx]
    log_ratio = logp_t - float(old_logp_t)
    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

    adv = float(advantage)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
    pg_loss = -float(sampling_temp) * torch.minimum(surr1, surr2)

    log_p_new = torch.log_softmax(zf, dim=-1)
    p_new = torch.exp(log_p_new)
    log_p_ref = torch.log_softmax(ref_f, dim=-1)
    kl = torch.sum(p_new * (log_p_new - log_p_ref))
    entropy = -torch.sum(p_new * log_p_new)
    blunder_mass = torch.sum(p_new * b_vec)

    loss = pg_loss + float(beta_kl) * kl + float(beta_blunder) * blunder_mass - float(beta_ent) * entropy

    with torch.no_grad():
        r_val = float(ratio.item())
        metrics = {
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "entropy": float(entropy.item()),
            "blunder_mass": float(blunder_mass.item()),
            "ratio": r_val,
            "clipped": 1.0 if abs(r_val - 1.0) > float(clip_eps) else 0.0,
            "is_fork": 0.0,
        }
    return loss, metrics


def compute_fork_v3_loss(
    logits: torch.Tensor,
    old_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    fork_advantages: torch.Tensor,
    blunder_vec: torch.Tensor,
    *,
    clip_eps: float,
    beta_kl: float,
    beta_ent: float,
    beta_blunder: float,
    fork_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rao-Blackwellized All-Action clipped PPO + KL anchor + asymmetric blunder-mass guardrail."""
    zf = logits.float()
    old_f = old_logits.float()
    ref_f = ref_logits.float()
    adv_v = fork_advantages.float()
    b_vec = blunder_vec.float()

    log_p_new = torch.log_softmax(zf, dim=-1)
    p_new = torch.exp(log_p_new)
    log_p_old = torch.log_softmax(old_f, dim=-1)
    p_old = torch.exp(log_p_old)

    log_ratio = log_p_new - log_p_old
    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

    surr1 = p_old * ratio * adv_v
    surr2 = p_old * torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_v
    pg_loss = -float(fork_loss_weight) * torch.sum(torch.minimum(surr1, surr2))

    log_p_ref = torch.log_softmax(ref_f, dim=-1)
    kl = torch.sum(p_new * (log_p_new - log_p_ref))
    entropy = -torch.sum(p_new * log_p_new)
    blunder_mass = torch.sum(p_new * b_vec)

    loss = pg_loss + float(beta_kl) * kl + float(beta_blunder) * blunder_mass - float(beta_ent) * entropy

    with torch.no_grad():
        mean_ratio = float(torch.sum(p_old * ratio).item())
        clipped_mass = float(torch.sum(p_old * (torch.abs(ratio - 1.0) > float(clip_eps)).float()).item())
        metrics = {
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "entropy": float(entropy.item()),
            "blunder_mass": float(blunder_mass.item()),
            "ratio": mean_ratio,
            "clipped": clipped_mass,
            "is_fork": 1.0,
        }
    return loss, metrics


def _attach_asymmetric_teacher_guardrail(
    records: list[dict[str, Any]],
    *,
    teacher_dir: Path = TEACHER_DIR,
    cost_threshold: float = 0.30,
    late_depth: int = 4,
    guardrail_weight_full: float = 0.80,
    guardrail_weight_fork: float = 0.90,
    early_guardrail_weight: float = -1.0,
) -> dict[str, float]:
    """Evaluate local C++ teacher on selected training records and apply asymmetric blunder-only guardrail."""
    t3 = Teacher(teacher_dir, depth=3)
    t_late = Teacher(teacher_dir, depth=late_depth) if late_depth != 3 else t3

    cache_vals: dict[tuple[tuple[int, ...], int], dict[str, float]] = {}
    full_blunder_hits = 0
    full_total = 0
    early_blunder_hits = 0
    early_total = 0
    fork_blunder_actions = 0
    fork_total_actions = 0

    for rec in records:
        c_flat = flatten(rec["board"])
        valid = list(rec["valid_moves"])
        if len(valid) < 2:
            rec["blunder_vec"] = [0.0 for _ in valid]
            rec["teacher_costs"] = [0.0 for _ in valid]
            continue

        mx_tile = int(rec.get("max_tile", max(c_flat)))
        use_d = late_depth if (rec.get("is_fork") and mx_tile >= 256) else 3
        ckey = (c_flat, use_d)
        if ckey not in cache_vals:
            teacher = t_late if use_d == late_depth else t3
            cache_vals[ckey] = teacher.values(c_flat)
        vals = cache_vals[ckey]
        costs, blunders = compute_asymmetric_blunder_vector(vals, valid, cost_threshold=cost_threshold)
        rec["teacher_costs"] = costs
        rec["blunder_vec"] = blunders

        if rec.get("is_fork"):
            p_old, _ = _softmax_temp(rec["old_logits"], 1.0)
            raw_a = [
                float(a_mc) - float(guardrail_weight_fork) * float(b)
                for a_mc, b in zip(rec["fork_advantages_mc"], blunders, strict=True)
            ]
            # Re-center under p_old so E_{p_old}[A_fork] == 0 identically!
            mean_a = sum(p * a for p, a in zip(p_old, raw_a, strict=True))
            rec["fork_advantages"] = [max(-3.0, min(3.0, float(a - mean_a))) for a in raw_a]
            best_idx = max(range(len(valid)), key=rec["fork_advantages"].__getitem__)
            rec["best_actions"] = [valid[best_idx]]
            fork_blunder_actions += sum(1 for b in blunders if b > 0.0)
            fork_total_actions += len(blunders)
        else:
            a_idx = int(rec["action_idx"])
            b_taken = float(blunders[a_idx])
            is_early = mx_tile <= 128
            w_full = (
                float(early_guardrail_weight)
                if (float(early_guardrail_weight) >= 0.0 and is_early)
                else float(guardrail_weight_full)
            )
            rec["advantage"] = max(-3.0, min(3.0, float(rec["advantage_gae"]) - w_full * b_taken))
            full_total += 1
            if b_taken > 0.0:
                full_blunder_hits += 1
            if is_early:
                early_total += 1
                if b_taken > 0.0:
                    early_blunder_hits += 1

    return {
        "unique_boards_scored": float(len(cache_vals)),
        "full_blunder_rate": float(full_blunder_hits / max(1, full_total)),
        "early_blunder_rate": float(early_blunder_hits / max(1, early_total)),
        "fork_blunder_action_rate": float(fork_blunder_actions / max(1, fork_total_actions)),
    }


def collect_v3_rollouts_and_forks(
    *,
    ckpt_dir: Path,
    iter_idx: int,
    iter_seeds: list[int],
    group_size: int,
    sampling_temp: float,
    gamma: float,
    gae_lambda: float,
    term_weight: float,
    fork_states_target: int,
    fork_rollouts_per_action: int,
    fork_horizon: int,
    fork_temp: float,
    init_critic_state: dict[str, torch.Tensor] | None,
    reservoir: list[dict[str, Any]],
    step_cap: int = GAME_CAP,
    infer_batch_size: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    near1024_fork_share: float = 0.0,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Collect full rollouts with V3 snake-chain reward, fit cross-fitted ValueCritic + GAE,
    then run late-focused state-forked counterfactual rollouts (with CRN) while merged model stays loaded.
    """
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device=device, merge_adapter=True)
    fit.no_dropout(reloaded.model)
    reloaded.model.eval().requires_grad_(False)

    episodes: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    h_chunks: list[torch.Tensor] = []

    try:
        total_games = len(iter_seeds) * group_size
        active: dict[str, dict[str, Any]] = {}
        for seed in iter_seeds:
            for g_idx in range(group_size):
                ep_id = f"v3_i{iter_idx:02d}_s{seed}_g{g_idx}"
                active[ep_id] = {
                    "episode_id": ep_id,
                    "seed": int(seed),
                    "group_idx": g_idx,
                    "game": Game.seeded(seed),
                    "rng": random.Random(iter_idx * 1000003 + int(seed) * 31 + g_idx),
                }

        done_games = 0
        last_watch_done = -1
        while active:
            ready: list[tuple[str, list[list[int]], list[str], int]] = []
            finished_ids: list[str] = []
            for ep_id, st in active.items():
                g = st["game"]
                if game_stop_reason(g, step_cap) is not None:
                    finished_ids.append(ep_id)
                else:
                    raw_board = nested(g.state)
                    canon_board, tid = canonicalize_board_bl(raw_board)
                    orig_set = set(legal(g.state))
                    canon_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
                    ready.append((ep_id, canon_board, canon_valid, tid))

            for ep_id in finished_ids:
                st = active.pop(ep_id)
                g = st["game"]
                mx = max(g.state)
                episodes.append(
                    {
                        "episode_id": ep_id,
                        "seed": st["seed"],
                        "group_idx": st["group_idx"],
                        "score": int(g.score),
                        "max_tile": int(mx),
                        "steps": int(g.turn),
                        "terminal_return": compute_terminal_return_v3(g.score, mx),
                        "corner_terminal": bool(mx in (g.state[0], g.state[3], g.state[12], g.state[15])),
                    }
                )
                done_games += 1

            if watch is not None and (done_games - last_watch_done >= 4 or not active):
                watch.emit_data_collection(
                    step=done_games,
                    total=total_games,
                    stage=f"v3-iter-{iter_idx}-rollout",
                    complete_games=done_games,
                    requested_games=total_games,
                )
                last_watch_done = done_games

            if not ready:
                continue

            canon_rows = [{"board": cb, "valid_moves": cv} for _, cb, cv, _ in ready]
            batch_logits, batch_h = _predict_logits_and_hdecide(
                reloaded, canon_rows, batch_size=infer_batch_size, amp_bf16=amp_bf16
            )
            h_chunks.append(batch_h)

            for (ep_id, canon_board, canon_valid, tid), logits in zip(ready, batch_logits, strict=True):
                st = active[ep_id]
                g = st["game"]
                turn_idx = int(g.turn)
                score_before = int(g.score)
                probs_t, logp_t = _softmax_temp(logits, sampling_temp)
                action_idx = st["rng"].choices(range(len(canon_valid)), weights=probs_t, k=1)[0]
                canon_action = canon_valid[action_idx]
                orig_action = inverse_action(canon_action, tid)

                canon_before_flat = flatten(canon_board)
                canon_after_flat, canon_gain = slide(canon_before_flat, canon_action)
                gained, _ = g.step(orig_action)
                if gained != canon_gain:
                    raise RuntimeError(f"Canonical slide gain mismatch: {gained} vs {canon_gain}")

                step_rw = compute_step_reward_v3(
                    canon_before_flat,
                    canon_action,
                    canon_valid,
                    canon_after_flat,
                    gained,
                )
                transitions.append(
                    {
                        "episode_id": ep_id,
                        "seed": st["seed"],
                        "group_idx": st["group_idx"],
                        "turn": turn_idx,
                        "board": canon_board,
                        "valid_moves": canon_valid,
                        "action": canon_action,
                        "action_idx": int(action_idx),
                        "best_actions": [canon_action],
                        "stage": board_stage(canon_board),
                        "max_tile": int(max(canon_before_flat)),
                        "empty_cells": int(sum(1 for v in canon_before_flat if v == 0)),
                        "score_before": score_before,
                        "source_policy": f"v3_iter{iter_idx}_T{sampling_temp:.2f}",
                        "old_logits": logits,
                        "old_logp_T": float(logp_t[action_idx]),
                        "step_reward": step_rw,
                        "is_fork": False,
                    }
                )

        h_all = torch.cat(h_chunks, dim=0) if h_chunks else torch.zeros((0, 1024), dtype=torch.float32)

        gae_stats, full_critic, full_ym, full_ys = compute_cross_fitted_gae_advantages(
            episodes,
            transitions,
            h_all,
            gamma=gamma,
            gae_lambda=gae_lambda,
            term_weight=term_weight,
            init_critic_state=init_critic_state,
            seed=TRAIN_SEED + iter_idx * 101,
            device=device,
        )
        for tr in transitions:
            tr["advantage_gae"] = float(tr["advantage"])
        critic_state_cpu = {k: v.detach().cpu().clone() for k, v in full_critic.state_dict().items()}

        # Select late-focused fork candidates (current iter + high-tile reservoir)
        fork_candidates = select_late_focused_fork_candidates(
            transitions,
            reservoir,
            fork_states_target,
            seed=TRAIN_SEED + iter_idx * 313,
            near1024_share=near1024_fork_share,
        )
        # Re-evaluate current policy logits on reservoir fork candidates so old_logits are 100% on-policy!
        if fork_candidates:
            fc_rows = [{"board": f["board"], "valid_moves": f["valid_moves"]} for f in fork_candidates]
            fc_preds = reloaded.predict_rows(fc_rows, batch_size=max(32, infer_batch_size), amp_bf16=amp_bf16)
            for f_tr, fp in zip(fork_candidates, fc_preds, strict=True):
                f_tr = dict(f_tr)
                f_tr["old_logits"] = [float(v) for v in fp["logits"]]
            # Store updated copies
            fork_candidates = [
                {**f_tr, "old_logits": [float(v) for v in fp["logits"]]}
                for f_tr, fp in zip(fork_candidates, fc_preds, strict=True)
            ]

        fork_records: list[dict[str, Any]] = []
        fork_branches_total = 0
        if fork_candidates and fork_rollouts_per_action > 0 and fork_horizon > 0:
            branches: dict[str, dict[str, Any]] = {}
            branch_returns: dict[tuple[int, int], list[float]] = defaultdict(list)

            for f_idx, f_tr in enumerate(fork_candidates):
                canon_flat = flatten(f_tr["board"])
                base_score = int(f_tr["score_before"])
                for a_idx, canon_move in enumerate(f_tr["valid_moves"]):
                    for r_idx in range(fork_rollouts_per_action):
                        spawn_seed = iter_idx * 10_000_003 + f_idx * 97 + r_idx
                        pol_seed = iter_idx * 20_000_003 + f_idx * 131 + a_idx * 17 + r_idx
                        fg = Game(state=canon_flat, rng=random.Random(spawn_seed), score=base_score, turn=0)
                        after_s, slide_g = slide(fg.state, canon_move)
                        gained0, _ = fg.step(canon_move)
                        if gained0 != slide_g:
                            raise RuntimeError(f"Fork forced slide mismatch: {gained0} vs {slide_g}")
                        r0 = compute_step_reward_v3(canon_flat, canon_move, f_tr["valid_moves"], after_s, gained0)
                        b_id = f"f{f_idx}_a{a_idx}_r{r_idx}"
                        branches[b_id] = {
                            "f_idx": f_idx,
                            "a_idx": a_idx,
                            "game": fg,
                            "rng": random.Random(pol_seed),
                            "rewards": [r0],
                            "steps_taken": 1,
                        }
                        fork_branches_total += 1

            finished_branches = 0
            last_fork_emit = -1
            horizon_bootstrap_pending: list[tuple[int, int, list[float], list[list[int]], list[str]]] = []

            while branches:
                ready_b: list[tuple[str, list[list[int]], list[str], int]] = []
                done_ids: list[str] = []
                for b_id, bst in branches.items():
                    fg = bst["game"]
                    if game_stop_reason(fg, step_cap) is not None:
                        done_ids.append(b_id)
                        mx = max(fg.state)
                        ret = float(term_weight * compute_terminal_return_v3(fg.score, mx))
                        for rw in reversed(bst["rewards"]):
                            ret = float(rw) + gamma * ret
                        branch_returns[(bst["f_idx"], bst["a_idx"])].append(ret)
                    elif bst["steps_taken"] >= fork_horizon:
                        done_ids.append(b_id)
                        raw_b = nested(fg.state)
                        cb, tid = canonicalize_board_bl(raw_b)
                        oset = set(legal(fg.state))
                        cv = [d for d in DIRECTIONS if inverse_action(d, tid) in oset]
                        horizon_bootstrap_pending.append((bst["f_idx"], bst["a_idx"], list(bst["rewards"]), cb, cv))
                    else:
                        raw_b = nested(fg.state)
                        cb, tid = canonicalize_board_bl(raw_b)
                        oset = set(legal(fg.state))
                        cv = [d for d in DIRECTIONS if inverse_action(d, tid) in oset]
                        ready_b.append((b_id, cb, cv, tid))

                for b_id in done_ids:
                    branches.pop(b_id)
                    finished_branches += 1

                if watch is not None and (finished_branches - last_fork_emit >= 32 or not branches):
                    watch.emit_data_collection(
                        step=finished_branches,
                        total=max(1, fork_branches_total),
                        stage=f"v3-iter-{iter_idx}-fork",
                        complete_games=finished_branches,
                        requested_games=max(1, fork_branches_total),
                    )
                    last_fork_emit = finished_branches

                if not ready_b:
                    continue

                b_rows = [{"board": cb, "valid_moves": cv} for _, cb, cv, _ in ready_b]
                b_preds = reloaded.predict_rows(b_rows, batch_size=max(32, infer_batch_size), amp_bf16=amp_bf16)
                for (b_id, cb, cv, tid), pred in zip(ready_b, b_preds, strict=True):
                    bst = branches[b_id]
                    fg = bst["game"]
                    probs_b, _ = _softmax_temp([float(v) for v in pred["logits"]], fork_temp)
                    a_i = bst["rng"].choices(range(len(cv)), weights=probs_b, k=1)[0]
                    canon_a = cv[a_i]
                    orig_a = inverse_action(canon_a, tid)
                    cb_flat = flatten(cb)
                    c_after, _ = slide(cb_flat, canon_a)
                    gained, _ = fg.step(orig_a)
                    bst["rewards"].append(compute_step_reward_v3(cb_flat, canon_a, cv, c_after, gained))
                    bst["steps_taken"] += 1

            if horizon_bootstrap_pending:
                boot_rows = [{"board": cb, "valid_moves": cv} for _, _, _, cb, cv in horizon_bootstrap_pending]
                _, boot_h = _predict_logits_and_hdecide(
                    reloaded, boot_rows, batch_size=max(32, infer_batch_size), amp_bf16=amp_bf16
                )
                boot_vs = _predict_value_head(full_critic, boot_h, full_ym, full_ys, device=device)
                for (f_idx, a_idx, rewards, _, _), bv in zip(horizon_bootstrap_pending, boot_vs, strict=True):
                    ret = float(bv)
                    for rw in reversed(rewards):
                        ret = float(rw) + gamma * ret
                    branch_returns[(f_idx, a_idx)].append(ret)

            for f_idx, f_tr in enumerate(fork_candidates):
                n_acts = len(f_tr["valid_moves"])
                q_mc = [float(statistics.mean(branch_returns[(f_idx, a_i)])) for a_i in range(n_acts)]
                p_old, _ = _softmax_temp(f_tr["old_logits"], 1.0)
                v_base = sum(p * q for p, q in zip(p_old, q_mc, strict=True))
                q_sd = float(np.asarray(q_mc, dtype=np.float64).std(ddof=0))
                adv_mc = [max(-3.0, min(3.0, float((q - v_base) / (q_sd + 0.15)))) for q in q_mc]
                best_idx = max(range(n_acts), key=q_mc.__getitem__)
                fork_records.append(
                    {
                        "episode_id": f"{f_tr['episode_id']}_fork{f_idx}",
                        "seed": f_tr["seed"],
                        "turn": f_tr["turn"],
                        "board": f_tr["board"],
                        "valid_moves": f_tr["valid_moves"],
                        "action": f_tr["valid_moves"][best_idx],
                        "action_idx": int(best_idx),
                        "best_actions": [f_tr["valid_moves"][best_idx]],
                        "stage": f_tr["stage"],
                        "max_tile": f_tr["max_tile"],
                        "empty_cells": f_tr["empty_cells"],
                        "source_policy": f"v3_fork_iter{iter_idx}",
                        "old_logits": list(f_tr["old_logits"]),
                        "fork_q_mc": q_mc,
                        "fork_advantages_mc": adv_mc,
                        "fork_advantages": list(adv_mc),
                        "is_fork": True,
                    }
                )
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()

    return {
        "episodes": episodes,
        "transitions": transitions,
        "fork_records": fork_records,
        "gae_stats": gae_stats,
        "critic_state": critic_state_cpu,
        "fork_branches_total": fork_branches_total,
    }


def run_ppo_v3_iteration(
    *,
    run_root: Path,
    iter_idx: int,
    total_iters: int,
    cur_ckpt: Path,
    ref_base_init: Path,
    train_records: list[dict[str, Any]],
    batch_size: int,
    microbatch: int,
    head_lr: float,
    adapter_lr: float,
    sampling_temp: float,
    clip_eps: float,
    beta_kl: float,
    beta_ent: float,
    beta_blunder: float,
    fork_loss_weight: float,
    kl_stop: float,
    global_step_offset: int,
    planned_steps_per_iter: int,
    opt_state_path: Path,
    trial_label: str = TRIAL_LABEL,
    min_steps_before_kl_stop: int = 24,
    device: str = "cuda",
    amp_bf16: bool = False,
    gradient_checkpointing: bool = True,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Run one V3 PPO epoch with persistent AdamW and asymmetric blunder guardrail."""
    tok, model, meta = improve_lora._unmerged(
        BASE_DIR, cur_ckpt, device=device, gradient_checkpointing=gradient_checkpointing
    )
    try:
        fit.no_dropout(model)
        dropout_checked = assert_all_dropout_zero(model)
        parts = _partition_trainable_parameters(model)
        model.requires_grad_(False)
        for p in parts["head_params"] + parts["adapter_params"]:
            p.requires_grad_(True)
        trainable_params = parts["head_params"] + parts["adapter_params"]

        opt = torch.optim.AdamW(
            [{"params": parts["head_params"], "lr": head_lr}, {"params": parts["adapter_params"], "lr": adapter_lr}],
            betas=BETAS,
            eps=EPS,
            weight_decay=WEIGHT_DECAY,
        )
        adam_restored = False
        if iter_idx > 1 and opt_state_path.is_file():
            saved_opt = torch.load(opt_state_path, map_location="cpu", weights_only=False)
            opt.load_state_dict(saved_opt)
            for st_dict in opt.state.values():
                for k, v in st_dict.items():
                    if isinstance(v, torch.Tensor):
                        st_dict[k] = v.to(device)
            adam_restored = True

        n_rows = len(train_records)
        steps_in_iter = max(1, n_rows // batch_size)
        encoded_all = [native.record(tok, model, tr) for tr in train_records[: steps_in_iter * batch_size]]

        device_mod.reset_peak_memory_stats(device)

        running_loss_sum = 0.0
        kl_window: list[float] = []
        all_pg: list[float] = []
        all_fork_pg: list[float] = []
        all_kl: list[float] = []
        all_ent: list[float] = []
        all_blunder: list[float] = []
        all_clip: list[float] = []
        all_ratio: list[float] = []
        grad_norms: list[float] = []
        early_stopped = False
        early_stop_reason: str | None = None
        step0_check: dict[str, float] | None = None

        active_micro = min(
            microbatch,
            batch_size,
            device_mod.max_safe_microbatch(device, gradient_checkpointing=gradient_checkpointing),
        )
        if amp_bf16:
            with torch.no_grad(), device_mod.autocast_context(device, amp_bf16=True):
                for s_i in range(0, len(encoded_all), active_micro):
                    sub_r = train_records[s_i : s_i + active_micro]
                    sub_e = encoded_all[s_i : s_i + active_micro]
                    outs = live_hidden_and_logits(model, sub_e)
                    for tr, (z, _, _) in zip(sub_r, outs, strict=True):
                        z_f32 = z.detach().float()
                        zf = [float(v) for v in z_f32.cpu().tolist()]
                        tr["old_logits"] = zf
                        if not tr.get("is_fork"):
                            tr["old_logp_T"] = float(
                                torch.log_softmax(z_f32 / float(sampling_temp), dim=-1)[int(tr["action_idx"])].item()
                            )
                        if iter_idx == 1:
                            tr["ref_logits"] = list(zf)
        for step_idx in range(1, steps_in_iter + 1):
            start_i = (step_idx - 1) * batch_size
            end_i = step_idx * batch_size
            batch_rows = train_records[start_i:end_i]
            batch_encs = encoded_all[start_i:end_i]
            batch_indices = list(range(start_i, end_i))

            global_step = global_step_offset + step_idx
            mult = _cosine_lr_mult(
                global_step,
                max(1, total_iters * planned_steps_per_iter),
                warmup_steps=min(16, max(1, planned_steps_per_iter // 8)),
            )
            opt.param_groups[0]["lr"] = head_lr * mult
            opt.param_groups[1]["lr"] = adapter_lr * mult

            ladder = [m for m in MICROBATCH_LADDER if m <= active_micro] or [1]
            last_exc: Exception | None = None
            pre_update_logits: list[list[float]] = []
            step_metrics: list[dict[str, float]] = []
            batch_loss_val = 0.0

            for mb in ladder:
                try:
                    opt.zero_grad(set_to_none=True)
                    pre_update_logits = []
                    step_metrics = []
                    batch_loss_sum = 0.0
                    for sub_s in range(0, batch_size, mb):
                        sub_r = batch_rows[sub_s : sub_s + mb]
                        sub_e = batch_encs[sub_s : sub_s + mb]
                        with device_mod.autocast_context(device, amp_bf16=amp_bf16):
                            outs = live_hidden_and_logits(model, sub_e)
                        micro_losses: list[torch.Tensor] = []
                        for tr, (z, _, _) in zip(sub_r, outs, strict=True):
                            z = z.float()
                            pre_update_logits.append([float(v) for v in z.detach().cpu().tolist()])
                            ref_z = torch.tensor(tr["ref_logits"], dtype=torch.float32, device=z.device)
                            b_vec = torch.tensor(tr["blunder_vec"], dtype=torch.float32, device=z.device)
                            if tr.get("is_fork"):
                                old_z = torch.tensor(tr["old_logits"], dtype=torch.float32, device=z.device)
                                adv_v = torch.tensor(tr["fork_advantages"], dtype=torch.float32, device=z.device)
                                l_i, m_i = compute_fork_v3_loss(
                                    z,
                                    old_z,
                                    ref_z,
                                    adv_v,
                                    b_vec,
                                    clip_eps=clip_eps,
                                    beta_kl=beta_kl,
                                    beta_ent=beta_ent,
                                    beta_blunder=beta_blunder,
                                    fork_loss_weight=fork_loss_weight,
                                )
                            else:
                                l_i, m_i = compute_ppo_v3_loss(
                                    z,
                                    float(tr["old_logp_T"]),
                                    ref_z,
                                    int(tr["action_idx"]),
                                    float(tr["advantage"]),
                                    b_vec,
                                    sampling_temp=sampling_temp,
                                    clip_eps=clip_eps,
                                    beta_kl=beta_kl,
                                    beta_ent=beta_ent,
                                    beta_blunder=beta_blunder,
                                )
                            micro_losses.append(l_i)
                            step_metrics.append(m_i)
                        msum = torch.stack(micro_losses).sum()
                        if not bool(torch.isfinite(msum)):
                            raise RuntimeError(f"Non-finite V3 loss at iter={iter_idx} step={step_idx}")
                        (msum / float(batch_size)).backward()
                        batch_loss_sum += float(msum.detach().item())
                    batch_loss_val = batch_loss_sum / float(batch_size)
                    active_micro = mb
                    last_exc = None
                    break
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if not device_mod.is_oom_error(exc):
                        raise
                    last_exc = exc
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
            if last_exc is not None:
                raise last_exc

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP, error_if_nonfinite=True).item())
            if not math.isfinite(grad_norm) or grad_norm <= 0.0:
                raise RuntimeError(f"Invalid grad norm at iter={iter_idx} step={step_idx}: {grad_norm}")
            opt.step()
            opt.zero_grad(set_to_none=True)

            step_pg = statistics.mean(m["pg_loss"] for m in step_metrics)
            fork_pgs = [m["pg_loss"] for m in step_metrics if m["is_fork"] > 0.5]
            step_kl = statistics.mean(m["kl"] for m in step_metrics)
            step_ent = statistics.mean(m["entropy"] for m in step_metrics)
            step_bl = statistics.mean(m["blunder_mass"] for m in step_metrics)
            step_clip = statistics.mean(m["clipped"] for m in step_metrics)
            step_ratio = statistics.mean(m["ratio"] for m in step_metrics)

            if iter_idx == 1 and step_idx == 1:
                step0_check = {
                    "ratio_mean": float(step_ratio),
                    "mean_kl": float(step_kl),
                    "dropout_modules_zero": dropout_checked,
                }
                if abs(step_ratio - 1.0) > 1e-3 or step_kl > 1e-3:
                    raise RuntimeError(f"V3 step-0 parity mismatch: ratio={step_ratio}, kl={step_kl}")

            running_loss_sum += batch_loss_val
            mean_running_loss = running_loss_sum / float(step_idx)
            all_pg.append(step_pg)
            if fork_pgs:
                all_fork_pg.extend(fork_pgs)
            all_kl.append(step_kl)
            all_ent.append(step_ent)
            all_blunder.append(step_bl)
            all_clip.append(step_clip)
            all_ratio.append(step_ratio)
            grad_norms.append(grad_norm)
            kl_window.append(step_kl)
            if len(kl_window) > 16:
                kl_window.pop(0)

            peak_vram = device_mod.peak_memory_gb(device)
            _append_jsonl(
                run_root / "train.jsonl",
                {
                    "iter": iter_idx,
                    "step": step_idx,
                    "steps_in_iter": steps_in_iter,
                    "global_step": global_step,
                    "samples_seen": end_i,
                    "loss": batch_loss_val,
                    "mean_loss": mean_running_loss,
                    "pg_loss": step_pg,
                    "fork_pg_loss": float(statistics.mean(fork_pgs)) if fork_pgs else None,
                    "blunder_mass": step_bl,
                    "kl": step_kl,
                    "entropy": step_ent,
                    "clip_frac": step_clip,
                    "ratio_mean": step_ratio,
                    "grad_norm": grad_norm,
                    "head_lr": head_lr * mult,
                    "adapter_lr": adapter_lr * mult,
                    "peak_vram_gb": peak_vram,
                    "microbatch": active_micro,
                    "adam_restored": adam_restored,
                    "timestamp": now_iso(),
                },
            )
            if watch is not None:
                watch.emit_optimizer(
                    trial=trial_label,
                    epoch=iter_idx,
                    optimizer_step=step_idx,
                    steps=steps_in_iter,
                    mean_training_loss=mean_running_loss,
                    samples_seen=end_i,
                    batch_rows=batch_rows,
                    batch_indices=batch_indices,
                    pre_update_logits=pre_update_logits,
                )

            if step_idx >= min_steps_before_kl_stop and len(kl_window) >= 8:
                win_kl = statistics.mean(kl_window)
                if win_kl > kl_stop:
                    early_stopped = True
                    early_stop_reason = f"kl_window={win_kl:.4f} > kl_stop={kl_stop:.4f} at step={step_idx}"
                    _append_jsonl(
                        run_root / "decisions.jsonl",
                        {"timestamp": now_iso(), "iter": iter_idx, "step": step_idx, "event": "kl_early_stop", "reason": early_stop_reason},
                    )
                    break

        opt_cpu = opt.state_dict()
        for st_dict in opt_cpu["state"].values():
            for k, v in list(st_dict.items()):
                if isinstance(v, torch.Tensor):
                    st_dict[k] = v.detach().cpu()
        _atomic_torch(opt_state_path, opt_cpu)

        ckpt_out = run_root / "checkpoints" / f"iter-{iter_idx:03d}"
        ckpt_info = save_full24_lora_checkpoint(
            ckpt_out,
            model,
            meta,
            ref_base_init,
            extra_meta={
                "checkpoint_id": f"iter-{iter_idx:03d}",
                "protocol_id": PROTOCOL_ID,
                "rl_iter": iter_idx,
                "steps_completed": len(all_kl),
            },
        )

        probe_n = min(8, len(train_records))
        probe_rows = [{"board": r["board"], "valid_moves": r["valid_moves"]} for r in train_records[:probe_n]]
        probe_encs = [native.record(tok, model, r) for r in probe_rows]
        model.eval()
        with torch.no_grad():
            mem_probe_logits = [
                [float(v) for v in z.float().cpu().tolist()]
                for z, _, _ in live_hidden_and_logits(model, probe_encs)
            ]
    finally:
        del opt, model, tok
        gc.collect()
        improve_lora._free_cuda()

    parity = verify_checkpoint_reload_parity(
        ckpt_dir=Path(ckpt_info["path"]),
        probe_rows=probe_rows,
        in_memory_logits=mem_probe_logits,
        device=device,
    )
    return {
        "iter": iter_idx,
        "checkpoint_id": f"iter-{iter_idx:03d}",
        "checkpoint_dir": ckpt_info["path"],
        "checkpoint_hashes": ckpt_info["files"],
        "steps_completed": len(all_kl),
        "steps_planned": steps_in_iter,
        "early_stopped": early_stopped,
        "early_stop_reason": early_stop_reason,
        "adam_restored": adam_restored,
        "step0_check": step0_check,
        "mean_loss": running_loss_sum / max(1, len(all_kl)),
        "mean_pg_loss": statistics.mean(all_pg),
        "mean_fork_pg_loss": float(statistics.mean(all_fork_pg)) if all_fork_pg else None,
        "mean_blunder_mass": statistics.mean(all_blunder),
        "mean_kl": statistics.mean(all_kl),
        "max_kl": max(all_kl),
        "mean_entropy": statistics.mean(all_ent),
        "clip_frac": statistics.mean(all_clip),
        "ratio_mean": statistics.mean(all_ratio),
        "mean_grad_norm": statistics.mean(grad_norms),
        "dropout_modules_zero": dropout_checked,
        "reload_parity": parity,
    }


def _run_v3_rep150(
    *,
    run_root: Path,
    best_label: str,
    best_ckpt: Path,
    run_id: str,
    device: str = "cuda",
    teacher_dir: Path = TEACHER_DIR,
    amp_bf16: bool = False,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Evaluate best V3 checkpoint on 150-seed cross-cohort dev pool vs R2, RL_GRPO_iter4, and P1_iter-001."""
    rep_dir = run_root / "games_rep150"
    rep_dir.mkdir(parents=True, exist_ok=True)
    cohorts = {
        "fresh50": list(FRESH_DEV50_SEEDS),
        "blind50": list(BLIND_DEV50_SEEDS),
        "rl_blind50": list(RL_BLIND_DEV50_SEEDS),
    }

    p1_pairs = {
        cname: [(e, HIST_P1_REP150_GAMES) for e in load_verified_historical_episodes(HIST_P1_REP150_GAMES, "P1_iter-001", cseeds)]
        for cname, cseeds in cohorts.items()
    }
    iter4_pairs = {
        "fresh50": [(e, HIST_REP150_FRESH50) for e in load_verified_historical_episodes(HIST_REP150_FRESH50, "RL_GRPO_iter4", cohorts["fresh50"])],
        "blind50": [(e, HIST_REP150_BLIND50) for e in load_verified_historical_episodes(HIST_REP150_BLIND50, "RL_GRPO_iter4", cohorts["blind50"])],
        "rl_blind50": [(e, HIST_RL_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "iter-004", cohorts["rl_blind50"])],
    }
    r2_pairs = {
        "fresh50": [(e, HIST_FRESH50_GAMES) for e in load_verified_historical_episodes(HIST_FRESH50_GAMES, "DAgger_BL_R2_Full24_1ep", cohorts["fresh50"])],
        "blind50": [(e, HIST_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_BLIND50_GAMES, "DAgger_BL_R2_Full24_1ep", cohorts["blind50"])],
        "rl_blind50": [(e, HIST_RL_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "DAgger_BL_R2", cohorts["rl_blind50"])],
    }

    cand_pairs: dict[str, list[tuple[dict[str, Any], Path]]] = {}
    for cname, cseeds in cohorts.items():
        eps = _play_arm_over_seeds_ab(
            arm_label=best_label,
            ckpt_dir=best_ckpt,
            canonical_bl=True,
            seeds=cseeds,
            games_dir=rep_dir,
            run_id=run_id,
            stage_name=f"v3-rep150-{cname}",
            cap=GAME_CAP,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            device=device,
            amp_bf16=amp_bf16,
            watch=None,
        )
        cand_pairs[cname] = [(e, rep_dir) for e in eps]

    teacher3 = Teacher(teacher_dir, depth=3)
    pooled_p1 = [p for c in cohorts for p in p1_pairs[c]]
    pooled_iter4 = [p for c in cohorts for p in iter4_pairs[c]]
    pooled_r2 = [p for c in cohorts for p in r2_pairs[c]]
    pooled_cand = [p for c in cohorts for p in cand_pairs[c]]

    stats_p1 = compute_rich_stats_multi_root(pooled_p1)
    stats_iter4 = compute_rich_stats_multi_root(pooled_iter4)
    stats_r2 = compute_rich_stats_multi_root(pooled_r2)
    stats_cand = compute_rich_stats_multi_root(pooled_cand)

    paired_vs_p1 = compute_paired_final_stats([e for e, _ in pooled_cand], [e for e, _ in pooled_p1], "v3_vs_p1")
    paired_vs_iter4 = compute_paired_final_stats([e for e, _ in pooled_cand], [e for e, _ in pooled_iter4], "v3_vs_iter4")

    t_cand = _trace_teacher_stage_metrics(games_dir=rep_dir, episodes=[e for e, _ in pooled_cand], teacher=teacher3)
    t_p1 = _trace_teacher_stage_metrics(games_dir=HIST_P1_REP150_GAMES, episodes=[e for e, _ in pooled_p1], teacher=teacher3)

    cohort_breakdown: dict[str, Any] = {}
    for cname in cohorts:
        c_p1 = compute_rich_stats_multi_root(p1_pairs[cname])
        c_ca = compute_rich_stats_multi_root(cand_pairs[cname])
        c_pair = compute_paired_final_stats([e for e, _ in cand_pairs[cname]], [e for e, _ in p1_pairs[cname]], f"{cname}_vs_p1")
        cohort_breakdown[cname] = {
            "n": len(cohorts[cname]),
            "p1_mean": c_p1["mean_score"],
            "cand_mean": c_ca["mean_score"],
            "p1_512": c_p1["tile_reach"]["512"],
            "cand_512": c_ca["tile_reach"]["512"],
            "p1_1024": c_p1["tile_reach"]["1024"],
            "cand_1024": c_ca["tile_reach"]["1024"],
            "paired_vs_p1": c_pair,
        }

    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "best_label": best_label,
        "best_ckpt": str(best_ckpt),
        "n_total": 150,
        "final_test_seeds_used": 0,
        "stats": {
            "DAgger_BL_R2": stats_r2,
            "RL_GRPO_iter4": stats_iter4,
            "P1_iter-001": stats_p1,
            best_label: stats_cand,
        },
        "paired_vs_p1": paired_vs_p1,
        "paired_vs_iter4": paired_vs_iter4,
        "teacher_traces": {
            "P1_iter-001": t_p1,
            best_label: t_cand,
        },
        "cohorts": cohort_breakdown,
    }
    write(run_root / "rep150-summary.json", summary)
    if watch is not None:
        watch.emit_evaluation(
            trial=TRIAL_LABEL,
            epoch=999,
            dev_loss=float(t_cand["all"]["mean_cost"]),
            dev_best_rate=float(stats_cand["tile_reach_rate"]["512"]),
            stage="v3-rep150-done",
        )
    return summary


def run_v3(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    if args.simulate_error:
        with TrainingProgress(run_root) as progress:
            progress.emit_data_collection(step=1, total=2, stage="v3-simulate-error", complete_games=1, requested_games=2)
            raise RuntimeError("Deliberate error injection for V3 workbench error-state verification")

    device = device_mod.require_available(getattr(args, "device", "cuda"))
    teacher_dir = Path(getattr(args, "teacher_dir", str(TEACHER_DIR)))
    _check_disk_free(MIN_FREE_BYTES_STOP, "rl-v3-start")
    _configure_runtime(TRAIN_SEED, device=device)
    code_hashes = _snapshot_v3_code(run_root)

    resolved_init, init_hashes = _resolve_init_ckpt(Path(args.init_ckpt))
    if Path(args.init_ckpt).resolve() == DEFAULT_P1_CHAMP_CKPT.resolve():
        if init_hashes["head.pt"] != EXPECTED_P1_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_P1_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected P1_iter-001 init hashes: {init_hashes}")

    if args.short_trial:
        iters = int(args.iters) if int(args.iters) != 4 else 1
        seeds_per_iter = 2
        group_size = 2
        rollout_cap = 16
        fork_states = 4
        fork_rollouts = 2
        fork_horizon = 6
        fork_repeat = 2
        full_budget = 8
        val_seeds = list(SHORT_VAL_SEEDS)
        val_cap = 20
        batch_size = 4
        microbatch = 4
        min_steps_kl_stop = 100
        run_rep150 = False
    else:
        iters = int(args.iters)
        seeds_per_iter = int(args.seeds_per_iter)
        group_size = int(args.group_size)
        rollout_cap = GAME_CAP
        fork_states = int(args.fork_states)
        fork_rollouts = int(args.fork_rollouts)
        fork_horizon = int(args.fork_horizon)
        fork_repeat = int(args.fork_repeat)
        full_budget = int(args.full_transitions_per_iter)
        val_seeds = list(RL_VAL_SEEDS)
        val_cap = GAME_CAP
        batch_size = int(args.batch_size)
        microbatch = int(args.microbatch)
        min_steps_kl_stop = 24
        run_rep150 = not bool(args.skip_rep150)

    train_seed_offset = int(args.train_seed_offset)
    train_slices = [
        RL_TRAIN_SEEDS[train_seed_offset + i * seeds_per_iter : train_seed_offset + (i + 1) * seeds_per_iter]
        for i in range(iters)
    ]
    used_train_seeds = [s for sl in train_slices for s in sl]
    if len(used_train_seeds) != iters * seeds_per_iter:
        raise RuntimeError("V3 train seed slice overflow")
    seed_iso = verify_rl_seed_isolation(used_train_seeds, val_seeds, RL_BLIND_DEV50_SEEDS)

    val_dir = run_root / "games_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    state_dir = run_root / "states"
    state_dir.mkdir(parents=True, exist_ok=True)
    opt_state_path = state_dir / "adam_state.pt"
    critic_state_path = state_dir / "critic_state.pt"
    reservoir_path = state_dir / "high_tile_reservoir.jsonl"

    epochs_file = run_root / "epochs.jsonl"
    existing_epochs: dict[int, dict[str, Any]] = {}
    existing_swa: dict[str, Any] | None = None
    if epochs_file.is_file():
        for rec in _strict_parse_jsonl(epochs_file):
            if isinstance(rec.get("iter"), int):
                existing_epochs[int(rec["iter"])] = rec
            elif rec.get("iter") == "swa":
                existing_swa = rec

    near1024_fork_share = float(getattr(args, "near1024_fork_share", 0.0))
    early_bucket_share = float(getattr(args, "early_bucket_share", -1.0))
    early_guardrail_weight = float(getattr(args, "early_guardrail_weight", -1.0))
    eval_swa = bool(getattr(args, "eval_swa", False))

    env_info = _collect_environment(device=device)
    amp_bf16 = bool(getattr(args, "amp_bf16", False))
    grad_ckpt_mode = str(getattr(args, "grad_checkpointing", "auto"))
    use_grad_ckpt = device_mod.should_use_grad_checkpointing(device, grad_ckpt_mode, microbatch)
    env_info["numeric_settings"]["autocast"] = amp_bf16
    env_info["numeric_settings"]["autocast_dtype"] = "bfloat16" if amp_bf16 else "float32"
    env_info["numeric_settings"]["eval_amp_bf16"] = False
    env_info["numeric_settings"]["eval_dtype"] = "float32"
    env_info["numeric_settings"]["gradient_checkpointing"] = use_grad_ckpt
    resolved_cfg = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "device": device,
        "teacher_dir": str(teacher_dir),
        "short_trial": bool(args.short_trial),
        "init_ckpt": str(resolved_init),
        "init_hashes": init_hashes,
        "trial_label": str(args.trial_label),
        "dtype": "bfloat16_amp" if amp_bf16 else "float32",
        "tf32": False,
        "autocast": amp_bf16,
        "autocast_dtype": "bfloat16" if amp_bf16 else "float32",
        "eval_amp_bf16": False,
        "eval_dtype": "float32",
        "gradient_checkpointing": use_grad_ckpt,
        "grad_checkpointing_mode": grad_ckpt_mode,
        "deterministic_algorithms": True,
        "deterministic_warn_only": bool(env_info["numeric_settings"].get("deterministic_warn_only", False)),
        "lora_dropout_forced": 0.0,
        "iters": iters,
        "seeds_per_iter": seeds_per_iter,
        "group_size": group_size,
        "train_seed_offset": train_seed_offset,
        "sampling_temp": float(args.sampling_temp),
        "gamma": float(args.gamma),
        "gae_lambda": float(args.gae_lambda),
        "term_weight": float(args.term_weight),
        "fork_states": fork_states,
        "fork_rollouts": fork_rollouts,
        "fork_horizon": fork_horizon,
        "fork_temp": float(args.fork_temp),
        "fork_repeat": fork_repeat,
        "fork_loss_weight": float(args.fork_loss_weight),
        "near1024_fork_share": near1024_fork_share,
        "early_bucket_share": early_bucket_share,
        "early_guardrail_weight": early_guardrail_weight,
        "eval_swa": eval_swa,
        "full_transitions_per_iter": full_budget,
        "blunder_cost_threshold": float(args.blunder_cost_threshold),
        "guardrail_weight_full": float(args.guardrail_weight_full),
        "guardrail_weight_fork": float(args.guardrail_weight_fork),
        "beta_blunder": float(args.beta_blunder),
        "late_teacher_depth": int(args.late_depth),
        "batch_size": batch_size,
        "microbatch": microbatch,
        "head_lr": float(args.head_lr),
        "adapter_lr": float(args.adapter_lr),
        "clip_eps": float(args.clip_eps),
        "beta_kl": float(args.beta_kl),
        "beta_ent": float(args.beta_ent),
        "kl_stop": float(args.kl_stop),
        "final_test_seeds_used": 0,
        "code_hashes": code_hashes,
    }
    write(run_root / "environment.json", env_info)
    (run_root / "data").mkdir(parents=True, exist_ok=True)
    write(run_root / "data/manifest.json", {"schema_version": 1, "protocol_id": PROTOCOL_ID, **seed_iso})
    write(run_root / "resolved-config.json", resolved_cfg)

    reservoir: list[dict[str, Any]] = []
    if reservoir_path.is_file():
        reservoir = _strict_parse_jsonl(reservoir_path)

    with TrainingProgress(run_root) as progress:
        if 0 not in existing_epochs:
            _, base_val_stats = _evaluate_greedy_seeds(
                arm_label="iter-000",
                ckpt_dir=resolved_init,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name="v3-val-base",
                cap=val_cap,
                device=device,
                amp_bf16=False,
            )
            ep0 = {
                "iter": 0,
                "checkpoint_id": "iter-000",
                "checkpoint_dir": str(resolved_init),
                "rollout_stats": None,
                "ppo_stats": None,
                "val_stats": base_val_stats,
                "final_test_seeds_used": 0,
            }
            _append_jsonl(epochs_file, ep0)
            existing_epochs[0] = ep0
            progress.emit_evaluation(
                trial=str(args.trial_label),
                epoch=0,
                dev_loss=0.0,
                dev_best_rate=float(base_val_stats["tile_reach_rate"]["512"]),
                stage="v3-val-base",
            )

        cur_ckpt = resolved_init
        global_step_offset = 0
        planned_steps_per_iter = max(1, (full_budget + fork_states * fork_repeat) // batch_size)
        ckpt_manifest: dict[str, Any] = {"iter-000": {"dir": str(resolved_init), "hashes": init_hashes}}

        init_critic_state: dict[str, torch.Tensor] | None = None
        if critic_state_path.is_file():
            init_critic_state = torch.load(critic_state_path, map_location="cpu", weights_only=False)

        for iter_idx in range(1, iters + 1):
            if iter_idx in existing_epochs:
                rec = existing_epochs[iter_idx]
                cur_ckpt = Path(rec["checkpoint_dir"])
                global_step_offset += int(rec["ppo_stats"]["steps_completed"])
                ckpt_manifest[rec["checkpoint_id"]] = {
                    "dir": str(cur_ckpt),
                    "hashes": rec["ppo_stats"]["checkpoint_hashes"],
                    "reload_parity": rec["ppo_stats"].get("reload_parity"),
                }
                continue

            collected = collect_v3_rollouts_and_forks(
                ckpt_dir=cur_ckpt,
                iter_idx=iter_idx,
                iter_seeds=train_slices[iter_idx - 1],
                group_size=group_size,
                sampling_temp=float(args.sampling_temp),
                gamma=float(args.gamma),
                gae_lambda=float(args.gae_lambda),
                term_weight=float(args.term_weight),
                fork_states_target=fork_states,
                fork_rollouts_per_action=fork_rollouts,
                fork_horizon=fork_horizon,
                fork_temp=float(args.fork_temp),
                init_critic_state=init_critic_state,
                reservoir=reservoir,
                step_cap=rollout_cap,
                infer_batch_size=32,
                device=device,
                amp_bf16=amp_bf16,
                near1024_fork_share=near1024_fork_share,
                watch=progress,
            )
            init_critic_state = collected["critic_state"]
            _atomic_torch(critic_state_path, init_critic_state)

            # Update high-tile reservoir with new >=256 boards (bounded to 1500 entries)
            seen_res = {flatten(r["board"]) for r in reservoir}
            for tr in collected["transitions"]:
                if int(tr["max_tile"]) >= 256 and len(tr["valid_moves"]) >= 2:
                    fl = flatten(tr["board"])
                    if fl not in seen_res:
                        seen_res.add(fl)
                        reservoir.append(
                            {
                                "episode_id": tr["episode_id"],
                                "seed": tr["seed"],
                                "turn": tr["turn"],
                                "board": tr["board"],
                                "valid_moves": tr["valid_moves"],
                                "stage": tr["stage"],
                                "max_tile": tr["max_tile"],
                                "empty_cells": tr["empty_cells"],
                                "score_before": tr["score_before"],
                                "old_logits": tr["old_logits"],
                            }
                        )
            if len(reservoir) > 1500:
                hi512 = [r for r in reservoir if int(r.get("max_tile", 0)) >= 512][-750:]
                other_res = [r for r in reservoir if int(r.get("max_tile", 0)) < 512]
                keep_other = max(0, 1500 - len(hi512))
                reservoir = (other_res[-keep_other:] if keep_other > 0 else []) + hi512
            with reservoir_path.open("w", encoding="utf-8") as f_res:
                for item in reservoir:
                    f_res.write(json.dumps(item, separators=(",", ":")) + "\n")

            selected_full, bucket_counts = select_stratified_high_tile_transitions(
                collected["transitions"],
                full_budget,
                seed=TRAIN_SEED + iter_idx * 997,
                early_share=early_bucket_share,
            )

            # Score selected full + unique fork records once with asymmetric teacher blunder guardrail
            unique_to_guard = list(selected_full) + list(collected["fork_records"])
            guard_stats = _attach_asymmetric_teacher_guardrail(
                unique_to_guard,
                teacher_dir=teacher_dir,
                cost_threshold=float(args.blunder_cost_threshold),
                late_depth=int(args.late_depth),
                guardrail_weight_full=float(args.guardrail_weight_full),
                guardrail_weight_fork=float(args.guardrail_weight_fork),
                early_guardrail_weight=early_guardrail_weight,
            )
            progress.emit_teacher_labeling(
                step=len(unique_to_guard),
                total=len(unique_to_guard),
                stage=f"v3-iter-{iter_idx}-blunder-guardrail",
            )

            fork_expanded: list[dict[str, Any]] = []
            for _ in range(fork_repeat):
                for fr in collected["fork_records"]:
                    fork_expanded.append(dict(fr))

            combined = selected_full + fork_expanded
            rng_mix = random.Random(TRAIN_SEED + iter_idx * 1777)
            rng_mix.shuffle(combined)
            usable_n = (len(combined) // batch_size) * batch_size
            if usable_n < batch_size:
                raise RuntimeError(f"Insufficient V3 training records ({len(combined)}) for batch_size={batch_size}")
            train_records = combined[:usable_n]
            fork_share = float(sum(1 for r in train_records if r.get("is_fork")) / len(train_records))

            attach_ref_logits(
                train_records,
                iter_idx=iter_idx,
                ref_ckpt=resolved_init,
                infer_batch_size=32,
                device=device,
                amp_bf16=amp_bf16,
                near1024_fork_share=near1024_fork_share,
                watch=progress,
            )

            ppo_stats = run_ppo_v3_iteration(
                run_root=run_root,
                iter_idx=iter_idx,
                total_iters=iters,
                cur_ckpt=cur_ckpt,
                ref_base_init=resolved_init,
                train_records=train_records,
                batch_size=batch_size,
                microbatch=microbatch,
                head_lr=float(args.head_lr),
                adapter_lr=float(args.adapter_lr),
                sampling_temp=float(args.sampling_temp),
                clip_eps=float(args.clip_eps),
                beta_kl=float(args.beta_kl),
                beta_ent=float(args.beta_ent),
                beta_blunder=float(args.beta_blunder),
                fork_loss_weight=float(args.fork_loss_weight),
                kl_stop=float(args.kl_stop),
                global_step_offset=global_step_offset,
                planned_steps_per_iter=planned_steps_per_iter,
                opt_state_path=opt_state_path,
                trial_label=str(args.trial_label),
                min_steps_before_kl_stop=min_steps_kl_stop,
                device=device,
                amp_bf16=amp_bf16,
                gradient_checkpointing=use_grad_ckpt,
                watch=progress,
            )
            global_step_offset += int(ppo_stats["steps_completed"])
            cur_ckpt = Path(ppo_stats["checkpoint_dir"])
            ckpt_manifest[ppo_stats["checkpoint_id"]] = {
                "dir": str(cur_ckpt),
                "hashes": ppo_stats["checkpoint_hashes"],
                "reload_parity": ppo_stats.get("reload_parity"),
            }

            _, val_stats = _evaluate_greedy_seeds(
                arm_label=ppo_stats["checkpoint_id"],
                ckpt_dir=cur_ckpt,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name=f"v3-val-iter{iter_idx}",
                cap=val_cap,
                device=device,
                amp_bf16=False,
            )

            ep_scores = [e["score"] for e in collected["episodes"]]
            rollout_stats = {
                "n_games": len(collected["episodes"]),
                "n_transitions_collected": len(collected["transitions"]),
                "n_transitions_selected": len(selected_full),
                "bucket_counts": bucket_counts,
                "n_fork_states": len(collected["fork_records"]),
                "fork_share": fork_share,
                "n_fork_branches": int(collected["fork_branches_total"]),
                "n_train_records": len(train_records),
                "reservoir_size": len(reservoir),
                "mean_score": float(statistics.mean(ep_scores)),
                "median_score": float(statistics.median(ep_scores)),
                "max_tile": max(e["max_tile"] for e in collected["episodes"]),
                "under_128": sum(1 for e in collected["episodes"] if e["max_tile"] < 128),
                "critic_oof_r2": float(collected["gae_stats"]["critic_oof_r2"]),
                "guardrail_stats": guard_stats,
                "gae_stats": collected["gae_stats"],
            }
            ep_rec = {
                "iter": iter_idx,
                "checkpoint_id": ppo_stats["checkpoint_id"],
                "checkpoint_dir": str(cur_ckpt),
                "rollout_stats": rollout_stats,
                "ppo_stats": ppo_stats,
                "val_stats": val_stats,
                "final_test_seeds_used": 0,
            }
            _append_jsonl(epochs_file, ep_rec)
            existing_epochs[iter_idx] = ep_rec
            progress.emit_evaluation(
                trial=str(args.trial_label),
                epoch=iter_idx,
                dev_loss=float(ppo_stats["mean_blunder_mass"]),
                dev_best_rate=float(val_stats["tile_reach_rate"]["512"]),
                stage=f"v3-val-iter{iter_idx}",
            )

        ordered_epochs = [existing_epochs[i] for i in sorted(existing_epochs)]
        rl_only = [e for e in ordered_epochs if e["iter"] >= 1]
        eligible = [e for e in rl_only if _val_corner_rate(e["val_stats"]) >= 0.90] or rl_only

        swa_rec: dict[str, Any] | None = existing_swa
        if swa_rec is not None:
            ckpt_manifest["iter-swa"] = {
                "dir": swa_rec["checkpoint_dir"],
                "hashes": swa_rec["ppo_stats"]["checkpoint_hashes"],
                "sources": swa_rec.get("swa_sources", []),
            }
            ordered_epochs.append(swa_rec)
        elif eval_swa and len(eligible) >= 2 and not args.short_trial:
            top2 = sorted(
                eligible,
                key=lambda e: (e["val_stats"]["mean_score"], e["val_stats"]["median_score"]),
                reverse=True,
            )[:2]
            swa_dir = run_root / "checkpoints" / "iter-swa"
            swa_info = build_swa_checkpoint(
                [Path(t["checkpoint_dir"]) for t in top2],
                swa_dir,
                template_dir=resolved_init,
            )
            _, swa_val = _evaluate_greedy_seeds(
                arm_label="iter-swa",
                ckpt_dir=swa_dir,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name="v3-val-swa",
                cap=val_cap,
                device=device,
                amp_bf16=False,
            )
            swa_rec = {
                "iter": "swa",
                "checkpoint_id": "iter-swa",
                "checkpoint_dir": str(swa_dir),
                "swa_sources": [t["checkpoint_id"] for t in top2],
                "rollout_stats": None,
                "ppo_stats": {"checkpoint_hashes": swa_info["files"]},
                "val_stats": swa_val,
                "final_test_seeds_used": 0,
            }
            _append_jsonl(epochs_file, swa_rec)
            ckpt_manifest["iter-swa"] = {"dir": str(swa_dir), "hashes": swa_info["files"], "sources": swa_rec["swa_sources"]}
            ordered_epochs.append(swa_rec)

        (run_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        write(run_root / "checkpoints/manifest.json", {"schema_version": 1, "checkpoints": ckpt_manifest})

        all_candidates = list(eligible) + (
            [swa_rec] if (swa_rec is not None and _val_corner_rate(swa_rec["val_stats"]) >= 0.90) else []
        )
        best_rec = max(all_candidates, key=lambda e: (e["val_stats"]["mean_score"], e["val_stats"]["median_score"]))
        _append_jsonl(
            run_root / "decisions.jsonl",
            {
                "timestamp": now_iso(),
                "event": "best_v3_checkpoint_selected",
                "best_checkpoint_id": best_rec["checkpoint_id"],
                "best_checkpoint_dir": best_rec["checkpoint_dir"],
                "val_mean_score": best_rec["val_stats"]["mean_score"],
                "base_val_mean_score": existing_epochs[0]["val_stats"]["mean_score"],
                "final_test_seeds_used": 0,
            },
        )

        rep150_summary: dict[str, Any] | None = None
        if run_rep150:
            rep150_summary = _run_v3_rep150(
                run_root=run_root,
                best_label=f"V3_{best_rec['checkpoint_id']}",
                best_ckpt=Path(best_rec["checkpoint_dir"]),
                run_id=run_id,
                device=device,
                teacher_dir=teacher_dir,
                amp_bf16=False,
                watch=progress,
            )

        # Write REPORT.md
        train_prec = "AMP-BF16 训练 + FP32 验证/评测" if amp_bf16 else "FP32"
        det_label = f"MPS {train_prec} (warn_only)" if device == "mps" else f"{device.upper()} {train_prec} 确定性"
        lines = [
            f"# V3 纯盲棋在线 RL 报告（方向 1 高占比后期分叉保链 + 方向 2 非对称老师防臭棋护栏）",
            "",
            f"- 运行目录：`{run_root}`",
            f"- 模式：`{'short-trial' if args.short_trial else 'formal-v3'}`",
            f"- 起点与 KL 锚点：`{resolved_init}`（原生 Prompt + `canonBL`，0 Afterstate，0 搜索，{det_label}）",
            "- `final_test_seeds_used = 0`",
            "",
            "## 1. 逐轮采样、分叉占比、护栏与 `RL_VAL_SEEDS` 验证曲线",
            "",
            "| Ckpt | Roll Mean | Critic R² | Fork% | BlunderMass | KL | Val Mean | Val Med | <128 | 256+ | 512+ | 1024+ | Corner% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for e in ordered_epochs:
            vs = e["val_stats"]
            tr = vs["tile_reach"]
            r = e.get("rollout_stats") or {}
            p = e.get("ppo_stats") or {}
            r2_s = f"{r['critic_oof_r2']:.3f}" if "critic_oof_r2" in r else "—"
            fk_s = f"{r['fork_share']*100:.1f}%" if "fork_share" in r else "—"
            bm_s = f"{p['mean_blunder_mass']:.4f}" if "mean_blunder_mass" in p else "—"
            lines.append(
                f"| {e['checkpoint_id']} | {r.get('mean_score', 0.0):.1f} | {r2_s} | {fk_s} | {bm_s} | "
                f"{p.get('mean_kl', 0.0):.4f} | {vs['mean_score']:.2f} | {vs['median_score']:.1f} | "
                f"{vs['under_128_count']} | {tr['256']} | {tr['512']} | {tr['1024']} | {_val_corner_rate(vs)*100:.2f}% |"
            )
        lines.extend(["", f"- 最优验证检查点：**`{best_rec['checkpoint_id']}`**（Val Mean = **{best_rec['val_stats']['mean_score']:.2f}**）"])

        if rep150_summary is not None:
            bl = rep150_summary["best_label"]
            st = rep150_summary["stats"]
            p_p1 = rep150_summary["paired_vs_p1"]
            b_p1 = p_p1["paired_bootstrap_score_diff"]
            p_i4 = rep150_summary["paired_vs_iter4"]
            b_i4 = p_i4["paired_bootstrap_score_diff"]
            t_p1 = rep150_summary["teacher_traces"]["P1_iter-001"]
            t_ca = rep150_summary["teacher_traces"][bl]
            lines.extend(
                [
                    "",
                    "## 2. 150 粒跨开发盲测池复核（`fresh50 + blind50 + rl_blind50`, `final_test_seeds_used = 0`）",
                    "",
                    "| Arm | Mean | Median | <128 | 256+ | 512+ | 1024+ | Corner% | D3 Cost (all / late) | D3 Sev>=0.25 (all / late) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, td in (
                ("DAgger_BL_R2", None),
                ("RL_GRPO_iter4", None),
                ("P1_iter-001", t_p1),
                (bl, t_ca),
            ):
                s = st[name]
                if td is not None:
                    dc = f"{td['all']['mean_cost']:.4f} / {td['late']['mean_cost']:.4f}"
                    ds = f"{td['all']['cost_ge_025_rate']*100:.2f}% / {td['late']['cost_ge_025_rate']*100:.2f}%"
                elif name == "RL_GRPO_iter4":
                    dc = "0.1168 / 0.1123"
                    ds = "13.97% / 12.88%"
                else:
                    dc = "0.1422 / 0.1257"
                    ds = "17.35% / 14.90%"
                lines.append(
                    f"| {name} | {s['mean_score']:.2f} | {s['median_score']:.1f} | "
                    f"{s['under_128_count']}/150 ({s['under_128_count']/1.5:.1f}%) | "
                    f"{s['tile_reach']['256']}/150 ({s['tile_reach']['256']/1.5:.1f}%) | "
                    f"{s['tile_reach']['512']}/150 ({s['tile_reach']['512']/1.5:.1f}%) | "
                    f"{s['tile_reach']['1024']}/150 | {_val_corner_rate(s)*100:.2f}% | {dc} | {ds} |"
                )
            lines.extend(
                [
                    "",
                    f"- **vs `P1_iter-001`**：**{p_p1['paired_wins']}W–{p_p1['paired_losses']}L–{p_p1['paired_ties']}T**，"
                    f"均分差 **`{b_p1['mean_diff']:+.2f}`**，95% CI `[{b_p1['ci95_low']:+.2f}, {b_p1['ci95_high']:+.2f}]`，p=`{b_p1['bootstrap_p_two_sided']:.4f}`",
                    f"- **vs `RL_GRPO_iter4`**：**{p_i4['paired_wins']}W–{p_i4['paired_losses']}L–{p_i4['paired_ties']}T**，"
                    f"均分差 **`{b_i4['mean_diff']:+.2f}`**，95% CI `[{b_i4['ci95_low']:+.2f}, {b_i4['ci95_high']:+.2f}]`，p=`{b_i4['bootstrap_p_two_sided']:.4f}`",
                ]
            )
        (run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Strict audit
        errors: list[str] = []
        json_checked = 0
        jsonl_checked = 0
        traces_verified = 0
        for p in sorted(run_root.rglob("*.json")):
            if "code-snapshot" in p.parts:
                continue
            try:
                obj = _strict_parse_json(p)
                json_checked += 1
                if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
                    errors.append(f"Non-zero final_test_seeds_used in {p}")
            except Exception as exc:
                errors.append(f"Invalid JSON {p}: {exc}")
        for p in sorted(run_root.rglob("*.jsonl")):
            if "code-snapshot" in p.parts or p.name == "progress.jsonl":
                continue
            try:
                _strict_parse_jsonl(p)
                jsonl_checked += 1
            except Exception as exc:
                errors.append(f"Invalid JSONL {p}: {exc}")
        for f in (run_root / "checkpoints").rglob("*"):
            if f.is_file() and any(k in f.name.lower() for k in ("critic", "value", "aux")):
                errors.append(f"Leaked training-only file: {f}")
        for gdir_name in ("games_val", "games_rep150"):
            gdir = run_root / gdir_name
            ep_file = gdir / "episodes.jsonl"
            if not ep_file.is_file():
                continue
            for rec in _strict_parse_jsonl(ep_file):
                tp = gdir / rec["trace_rel"]
                if rec.get("exception") is not None or not tp.is_file() or digest(tp) != rec["trace_sha256"]:
                    errors.append(f"Corrupted trace {tp}")
                else:
                    traces_verified += 1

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
            raise RuntimeError(f"V3 audit failed: {errors}")
        write_artifacts_sha256(run_root)

    return {
        "run_root": str(run_root),
        "best_checkpoint_id": best_rec["checkpoint_id"],
        "best_checkpoint_dir": best_rec["checkpoint_dir"],
        "best_val_mean": best_rec["val_stats"]["mean_score"],
        "rep150_mean": rep150_summary["stats"][rep150_summary["best_label"]]["mean_score"] if rep150_summary else None,
        "audit_passed": audit["passed"],
        "final_test_seeds_used": 0,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V3 Blind-Play RL: High-Ratio Late State-Forked + Snake Reward + Asymmetric Teacher Blunder Guardrail")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--init-ckpt", type=str, default=str(DEFAULT_P1_CHAMP_CKPT))
    p.add_argument("--trial-label", type=str, default=TRIAL_LABEL)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--seeds-per-iter", type=int, default=16)
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--train-seed-offset", type=int, default=DEFAULT_TRAIN_SEED_OFFSET)
    p.add_argument("--sampling-temp", type=float, default=0.50)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--term-weight", type=float, default=3.0)
    p.add_argument("--fork-states", type=int, default=128)
    p.add_argument("--fork-rollouts", type=int, default=2)
    p.add_argument("--fork-horizon", type=int, default=32)
    p.add_argument("--fork-temp", type=float, default=0.30)
    p.add_argument("--fork-repeat", type=int, default=8)
    p.add_argument("--fork-loss-weight", type=float, default=1.0)
    p.add_argument("--full-transitions-per-iter", type=int, default=1536)
    p.add_argument("--blunder-cost-threshold", type=float, default=0.30)
    p.add_argument("--guardrail-weight-full", type=float, default=0.80)
    p.add_argument("--guardrail-weight-fork", type=float, default=0.90)
    p.add_argument("--beta-blunder", type=float, default=0.15)
    p.add_argument("--late-depth", type=int, default=4, choices=(3, 4))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--head-lr", type=float, default=2.5e-6)
    p.add_argument("--adapter-lr", type=float, default=7.5e-7)
    p.add_argument("--clip-eps", type=float, default=0.15)
    p.add_argument("--beta-kl", type=float, default=0.05)
    p.add_argument("--beta-ent", type=float, default=0.004)
    p.add_argument("--kl-stop", type=float, default=0.08)
    p.add_argument("--near1024-fork-share", type=float, default=0.0, help="Target fork share for >=512+256/tight-512 near-1024 boards")
    p.add_argument("--early-bucket-share", type=float, default=-1.0, help="Optional target share (<0 keeps default 45/35/20) for <=128 early bucket")
    p.add_argument("--early-guardrail-weight", type=float, default=-1.0, help="Optional blunder guardrail weight on <=128 early boards (<0 uses --guardrail-weight-full)")
    p.add_argument("--eval-swa", action="store_true", help="Evaluate Top-2 SWA checkpoint in FP32 and allow selecting it")
    p.add_argument("--short-trial", action="store_true")
    p.add_argument("--simulate-error", action="store_true")
    p.add_argument("--skip-rep150", action="store_true")
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--teacher-dir", type=str, default=str(TEACHER_DIR))
    p.add_argument("--amp-bf16", action="store_true", help="Enable BF16 autocast (keeps pointer readout & losses FP32)")
    p.add_argument(
        "--grad-checkpointing",
        choices=("auto", "on", "off"),
        default="auto",
        help="Gradient checkpointing policy ('auto' disables on >=16 GiB MPS for microbatch<=8)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_v3(args)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
