"""Online GRPO-PPO reinforcement learning for pure blind-play 2048 (zero Afterstate, CUDA FP32)."""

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
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from .. import device as device_mod, improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan_seeds, stop_reason as game_stop_reason
from ..data import digest, write
from ..game import Game, legal, nested, slide
from ..teacher import Teacher
from ..training_progress import TrainingProgress
from .aux_prethink_r2 import (
    BLIND_DEV50_SEEDS,
    DEFAULT_PLAN_DIR,
    DEFAULT_R2_CKPT,
    EXPECTED_R2_ADAPTER_SHA256,
    EXPECTED_R2_HEAD_SHA256,
)
from .aux_rowcol_ablation import (
    N_PAUSE_DEFAULT,
    _configure_runtime,
    _play_rowcol_over_seeds,
    encode_rowcol_pause,
    live_hidden_and_logits,
)
from .canonical_d4 import DIRECTIONS, canonicalize_board_bl, inverse_action
from .continue30 import BASE_DIR, _collect_environment
from .dagger_bl import (
    DAGGER_DEV_SEEDS,
    DAGGER_R2_DEV_SEEDS,
    DAGGER_R2_TRAIN_SEEDS,
    DAGGER_TRAIN_SEEDS,
    EXPECTED_BASE_SHA256,
    FRESH_DEV50_SEEDS,
    TEACHER_DIR,
    _trace_teacher_stage_metrics,
)
from .explore_8h_p2 import MICROBATCH_LADDER, MIN_FREE_BYTES_STOP
from .explore_8h_p3 import FINAL_TEST_IDENTITY
from .explore_ab import (
    ENCODE_BATCH_FAST_FP32,
    INFER_BATCH_GAMEPLAY,
    _check_disk_free,
    _merge_reloaded_for_fast_fp32_inference,
    _play_arm_over_seeds_ab,
)
from .final_test_500 import compute_paired_final_stats, compute_rich_arm_stats
from .full24_lora import (
    _partition_trainable_parameters,
    _resolve_init_ckpt,
    save_full24_lora_checkpoint,
)
from .gameplay_eval import GAME_CAP, MILESTONE_TILES
from .models import load_arm_checkpoint
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import BETAS, EPS, GRAD_CLIP, WEIGHT_DECAY, _append_jsonl, _write_jsonl_atomic, now_iso

PROTOCOL_ID = "rl-grpo-blind-v1"
TRIAL_LABEL = "RL_GRPO_ArmA_fromR2"
VALID_PROMPT_MODES = ("native", "rowcol_pause4")
VALID_REWARD_MODES = ("standard", "high_tile")
DEFAULT_ROWCOL_CKPT = Path("runs/aux-rowcol-ablation-20261127-v2/trials/RowColPause_fromR1_1ep/checkpoints/epoch-001")
EXPECTED_ROWCOL_HEAD_SHA256 = "918f25eb9202f1993e39b1dade4db274a768342587d003458ed8afa80f444f21"
EXPECTED_ROWCOL_ADAPTER_SHA256 = "3d939fc8e4a0a78e538c5decb6e73fbd28fa0f94594b31bcf5bc687262b04764"
DEFAULT_ITER4_CKPT = Path("runs/rl-grpo-blind-20261127/checkpoints/iter-004")
EXPECTED_ITER4_HEAD_SHA256 = "ab363292405e8d2a8a89a51d2ba39e5a457b88812a72ad55563916d512065829"
EXPECTED_ITER4_ADAPTER_SHA256 = "bb0d206358aec772634d73dca6788dec76af66579484cb2a99b59b1010582fe2"
TRAIN_SEED = 96730501
SEED_RUNTIME = TRAIN_SEED

RL_TRAIN_SEEDS: list[int] = list(range(3111280000, 3111290000))
RL_VAL_SEEDS: list[int] = list(range(3111290000, 3111290030))
RL_BLIND_DEV50_SEEDS: list[int] = list(range(3111299000, 3111299050))
SHORT_VAL_SEEDS: list[int] = RL_VAL_SEEDS[:2]


def _snapshot_rl_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.online_rl_grpo", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def verify_rl_seed_isolation(
    train_seeds: list[int] = RL_TRAIN_SEEDS,
    val_seeds: list[int] = RL_VAL_SEEDS,
    blind_seeds: list[int] = RL_BLIND_DEV50_SEEDS,
    *,
    plan_dir: Path = DEFAULT_PLAN_DIR,
) -> dict[str, Any]:
    """Verify RL train/val/blind splits are pairwise disjoint and 100% isolated from final_test & prior runs."""
    plan = load_plan_seeds(plan_dir)
    final_seeds = [int(s) for s in plan["seeds"]["final_test"]]
    if len(final_seeds) != 500 or identity(final_seeds) != FINAL_TEST_IDENTITY:
        raise RuntimeError("Sealed final_test split verification failed")

    pools = {"train": train_seeds, "val": val_seeds, "blind": blind_seeds}
    pool_sets: dict[str, set[int]] = {}
    for pname, pvals in pools.items():
        pset = {int(s) for s in pvals}
        if len(pset) != len(pvals):
            raise RuntimeError(f"Duplicate seeds found in RL {pname} split")
        pool_sets[pname] = pset

    if pool_sets["train"] & pool_sets["val"]:
        raise RuntimeError("Overlap between RL train and val seeds")
    if pool_sets["train"] & pool_sets["blind"]:
        raise RuntimeError("Overlap between RL train and blind seeds")
    if pool_sets["val"] & pool_sets["blind"]:
        raise RuntimeError("Overlap between RL val and blind seeds")

    all_rl = pool_sets["train"] | pool_sets["val"] | pool_sets["blind"]
    if all_rl & set(final_seeds):
        raise RuntimeError("Forbidden overlap with sealed final_test seeds")

    for split_name, split_vals in plan["seeds"].items():
        if split_name == "final_test":
            continue
        if all_rl & {int(s) for s in split_vals}:
            raise RuntimeError(f"RL seeds overlap plan split {split_name}")

    prior_cohorts = {
        "DAGGER_TRAIN_SEEDS": DAGGER_TRAIN_SEEDS,
        "DAGGER_DEV_SEEDS": DAGGER_DEV_SEEDS,
        "DAGGER_R2_TRAIN_SEEDS": DAGGER_R2_TRAIN_SEEDS,
        "DAGGER_R2_DEV_SEEDS": DAGGER_R2_DEV_SEEDS,
        "FRESH_DEV50_SEEDS": FRESH_DEV50_SEEDS,
        "BLIND_DEV50_SEEDS": BLIND_DEV50_SEEDS,
    }
    for cname, cvals in prior_cohorts.items():
        if all_rl & {int(s) for s in cvals}:
            raise RuntimeError(f"RL seeds overlap prior cohort {cname}")

    return {
        "final_test_identity": FINAL_TEST_IDENTITY,
        "final_test_count": len(final_seeds),
        "rl_train_seed_count": len(train_seeds),
        "rl_val_seed_count": len(val_seeds),
        "rl_blind_seed_count": len(blind_seeds),
        "overlap_with_final_test": 0,
        "overlap_with_plan_and_prior_cohorts": 0,
        "final_test_seeds_used": 0,
    }


def assert_all_dropout_zero(model: nn.Module) -> int:
    """Ensure every nn.Dropout module (including LoRA dropout) has p == 0.0."""
    checked = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Dropout):
            if float(mod.p) != 0.0:
                raise RuntimeError(f"Non-zero Dropout detected at {name}: p={mod.p}")
            checked += 1
    return checked


def board_stage(board: list[list[int]] | tuple[int, ...]) -> str:
    flat = board if isinstance(board[0], int) else [v for row in board for v in row]
    mx = max(int(v) for v in flat)
    if mx < 64:
        return "early"
    if mx < 256:
        return "middle"
    return "late"


def compute_step_reward(
    after_slide_flat: tuple[int, ...],
    gain: int,
    *,
    reward_mode: str = "standard",
) -> float:
    """Compute dense rule-engine step reward from post-slide state (before random spawn)."""
    r_merge = math.log1p(max(0, int(gain)))
    empty_frac = sum(1 for v in after_slide_flat if v == 0) / 16.0
    if reward_mode == "high_tile":
        return float(0.5 * r_merge + 0.02 * empty_frac)
    if reward_mode != "standard":
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
    mx = max(after_slide_flat)
    corner_kept = 1.0 if mx in (after_slide_flat[0], after_slide_flat[3], after_slide_flat[12], after_slide_flat[15]) else 0.0
    return float(r_merge + 0.05 * empty_frac + 0.03 * corner_kept)


def compute_terminal_return(
    final_score: int,
    max_tile: int,
    *,
    reward_mode: str = "standard",
) -> float:
    """Compute episode-level return combining final score scaling, milestone tile bonuses, and early-death penalty."""
    if reward_mode == "high_tile":
        ret = (max(0, int(final_score)) / 1000.0) ** 0.75
        if max_tile >= 256:
            ret += 0.25
        if max_tile >= 512:
            ret += 1.00
        if max_tile >= 1024:
            ret += 3.00
        if max_tile >= 2048:
            ret += 6.00
        if max_tile < 128:
            ret -= 0.35
        return float(ret)
    if reward_mode != "standard":
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
    ret = math.log1p(max(0, int(final_score)))
    if max_tile >= 256:
        ret += 0.30
    if max_tile >= 512:
        ret += 0.60
    if max_tile >= 1024:
        ret += 1.20
    if max_tile >= 2048:
        ret += 2.00
    if max_tile < 128:
        ret -= 0.50
    return float(ret)


def compute_grpo_rtg_advantages(
    episodes: list[dict[str, Any]],
    transitions: list[dict[str, Any]],
    *,
    gamma: float = 0.98,
    adv_clip: float = 3.0,
    term_weight_in_rtg: float = 3.0,
) -> dict[str, Any]:
    """Populate normalized GRPO trajectory + stage-normalized discounted RTG advantages in-place."""
    trans_by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in transitions:
        trans_by_ep[str(tr["episode_id"])].append(tr)

    ep_by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        ep_by_seed[int(ep["seed"])].append(ep)
        ep_trs = sorted(trans_by_ep[str(ep["episode_id"])], key=lambda x: int(x["turn"]))
        trans_by_ep[str(ep["episode_id"])] = ep_trs
        running = float(term_weight_in_rtg * ep["terminal_return"])
        for tr in reversed(ep_trs):
            running = float(tr["step_reward"]) + gamma * running
            tr["rtg"] = running

    traj_adv_by_ep: dict[str, float] = {}
    for seed, grp_eps in ep_by_seed.items():
        rets = np.asarray([float(e["terminal_return"]) for e in grp_eps], dtype=np.float64)
        mu = float(rets.mean())
        sd = float(rets.std(ddof=0))
        for e, r in zip(grp_eps, rets, strict=True):
            traj_adv_by_ep[str(e["episode_id"])] = 0.0 if sd < 1e-8 else float((r - mu) / (sd + 1e-6))

        # Normalize discounted RTG within (seed_group, stage) when >= 2 distinct episodes contribute
        # to that stage, avoiding turn-depth bias and single-survivor zero-contrast distortion.
        by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in grp_eps:
            for tr in trans_by_ep[str(e["episode_id"])]:
                by_stage[str(tr["stage"])].append(tr)

        for st_name, st_trs in by_stage.items():
            distinct_eps = {str(t["episode_id"]) for t in st_trs}
            if len(distinct_eps) < 2:
                for t in st_trs:
                    t["rtg_adv"] = 0.0
                continue
            vals = np.asarray([float(t["rtg"]) for t in st_trs], dtype=np.float64)
            v_mu = float(vals.mean())
            v_sd = float(vals.std(ddof=0))
            for t, v in zip(st_trs, vals, strict=True):
                t["rtg_adv"] = 0.0 if v_sd < 1e-8 else float((v - v_mu) / (v_sd + 1e-6))

    advs: list[float] = []
    for tr in transitions:
        a_traj = traj_adv_by_ep[str(tr["episode_id"])]
        a_rtg = float(tr.get("rtg_adv", 0.0))
        a = max(-adv_clip, min(adv_clip, 0.5 * a_traj + 0.5 * a_rtg))
        if not math.isfinite(a):
            raise RuntimeError(f"Non-finite advantage on episode {tr['episode_id']} turn {tr['turn']}: {a}")
        tr["traj_adv"] = float(a_traj)
        tr["advantage"] = float(a)
        advs.append(float(a))

    arr = np.asarray(advs, dtype=np.float64) if advs else np.zeros(1, dtype=np.float64)
    return {
        "n_episodes": len(episodes),
        "n_transitions": len(transitions),
        "adv_mean": float(arr.mean()),
        "adv_std": float(arr.std(ddof=0)),
        "adv_min": float(arr.min()),
        "adv_max": float(arr.max()),
    }


def _softmax_temp(logits: list[float], temp: float) -> tuple[list[float], list[float]]:
    scaled = [float(v) / float(temp) for v in logits]
    mx = max(scaled)
    exps = [math.exp(v - mx) for v in scaled]
    z = math.fsum(exps)
    probs = [e / z for e in exps]
    log_probs = [s - mx - math.log(z) for s in scaled]
    return probs, log_probs


def compute_ppo_kl_loss(
    logits: torch.Tensor,
    old_logp_t: float,
    ref_logits: torch.Tensor,
    action_idx: int,
    advantage: float,
    *,
    sampling_temp: float,
    clip_eps: float,
    beta_kl: float,
    beta_ent: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped PPO surrogate + exact closed-form KL(pi_theta || pi_ref) - entropy bonus."""
    zf = logits.float()
    ref_f = ref_logits.float()

    logp_t = torch.log_softmax(zf / float(sampling_temp), dim=-1)[action_idx]
    log_ratio = logp_t - float(old_logp_t)
    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

    adv = float(advantage)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
    pg_loss = -torch.minimum(surr1, surr2)

    log_p_new = torch.log_softmax(zf, dim=-1)
    p_new = torch.exp(log_p_new)
    log_p_ref = torch.log_softmax(ref_f, dim=-1)
    kl = torch.sum(p_new * (log_p_new - log_p_ref))
    entropy = -torch.sum(p_new * log_p_new)

    loss = pg_loss + float(beta_kl) * kl - float(beta_ent) * entropy

    with torch.no_grad():
        r_val = float(ratio.item())
        lr_val = float(log_ratio.item())
        metrics = {
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "entropy": float(entropy.item()),
            "ratio": r_val,
            "approx_kl": float((r_val - 1.0) - lr_val),
            "clipped": 1.0 if abs(r_val - 1.0) > float(clip_eps) else 0.0,
        }
    return loss, metrics


def rollout_step_canonical_deterministic(
    game: Game,
    canon_logits: list[float],
    canon_valid: list[str],
    tid: int,
    rng: random.Random,
    *,
    sampling_temp: float,
    reward_mode: str = "standard",
) -> dict[str, Any]:
    """Pure helper: deterministically sample canonBL action from logits, inverse-map to orig, and step game."""
    probs_t, logp_t = _softmax_temp(canon_logits, sampling_temp)
    action_idx = rng.choices(range(len(canon_valid)), weights=probs_t, k=1)[0]
    canon_action = canon_valid[action_idx]
    orig_action = inverse_action(canon_action, tid)
    orig_valid = legal(game.state)
    if orig_action not in orig_valid:
        raise RuntimeError(f"Inverse-mapped action {orig_action!r} not in legal moves {orig_valid!r}")
    after_slide_flat, slide_gain = slide(game.state, orig_action)
    gained, spawn = game.step(orig_action)
    if gained != slide_gain:
        raise RuntimeError(f"Slide gain mismatch: {gained} vs {slide_gain}")
    return {
        "action_idx": int(action_idx),
        "canon_action": canon_action,
        "orig_action": orig_action,
        "old_logp_T": float(logp_t[action_idx]),
        "step_reward": compute_step_reward(after_slide_flat, gained, reward_mode=reward_mode),
        "gained": int(gained),
        "spawn": spawn,
    }


def _encode_rl_row(
    tok,
    model,
    row: dict[str, Any],
    *,
    prompt_mode: str = "native",
    n_pause: int = 0,
) -> dict[str, Any]:
    if prompt_mode == "native":
        return native.record(tok, model, row)
    if prompt_mode == "rowcol_pause4":
        return encode_rowcol_pause(tok, model, row, n_pause=n_pause)
    raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")


@torch.no_grad()
def _predict_rl_rows(
    reloaded,
    rows: list[dict[str, Any]],
    *,
    prompt_mode: str = "native",
    n_pause: int = 0,
    batch_size: int = 32,
    amp_bf16: bool = False,
) -> list[dict[str, Any]]:
    if prompt_mode == "native":
        return reloaded.predict_rows(rows, batch_size=batch_size, amp_bf16=amp_bf16)
    if prompt_mode != "rowcol_pause4":
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")

    encs = [_encode_rl_row(reloaded.tok, reloaded.model, r, prompt_mode=prompt_mode, n_pause=n_pause) for r in rows]
    dev = next(reloaded.model.parameters()).device.type
    results: list[dict[str, Any]] = []
    with device_mod.autocast_context(dev, amp_bf16=amp_bf16):
        for start in range(0, len(rows), batch_size):
            sub_rows = rows[start : start + batch_size]
            sub_encs = encs[start : start + batch_size]
            feats = fit.encoded_features(reloaded.model, sub_encs)
            for row, (q_v, k_v) in zip(sub_rows, feats, strict=True):
                zf = reloaded.model.head(q_v.float(), k_v.float()).float().cpu()
            probs = zf.softmax(-1).tolist()
            moves = row["valid_moves"]
            pred = moves[max(range(len(probs)), key=probs.__getitem__)]
            results.append(
                {
                    "predicted": pred,
                    "probabilities": probs,
                    "logits": [float(v) for v in zf.tolist()],
                }
            )
    return results


def collect_grouped_rollouts(
    *,
    ckpt_dir: Path,
    iter_idx: int,
    iter_seeds: list[int],
    group_size: int,
    sampling_temp: float,
    prompt_mode: str = "native",
    n_pause: int = 0,
    reward_mode: str = "standard",
    step_cap: int = GAME_CAP,
    infer_batch_size: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    watch: TrainingProgress | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect M x G stochastic rollouts in canonBL frame using merged FP32 batched inference."""
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device=device, merge_adapter=True)
    fit.no_dropout(reloaded.model)
    reloaded.model.eval().requires_grad_(False)

    episodes: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    total_games = len(iter_seeds) * group_size
    active: dict[str, dict[str, Any]] = {}

    try:
        for seed in iter_seeds:
            for g_idx in range(group_size):
                ep_id = f"iter{iter_idx:02d}_s{seed}_g{g_idx}"
                g = Game.seeded(seed)
                rng = random.Random(iter_idx * 1000003 + int(seed) * 31 + g_idx)
                active[ep_id] = {
                    "episode_id": ep_id,
                    "seed": int(seed),
                    "group_idx": g_idx,
                    "game": g,
                    "rng": rng,
                }

        done_games = 0
        last_watch_done = -1
        while active:
            ready: list[tuple[str, list[list[int]], list[str], int, list[list[int]]]] = []
            finished_ids: list[str] = []
            for ep_id, st in active.items():
                g = st["game"]
                sr = game_stop_reason(g, step_cap)
                if sr is not None:
                    finished_ids.append(ep_id)
                else:
                    raw_board = nested(g.state)
                    canon_board, tid = canonicalize_board_bl(raw_board)
                    orig_set = set(legal(g.state))
                    canon_valid = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
                    ready.append((ep_id, canon_board, canon_valid, tid, raw_board))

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
                        "terminal_return": compute_terminal_return(g.score, mx, reward_mode=reward_mode),
                        "corner_terminal": bool(mx in (g.state[0], g.state[3], g.state[12], g.state[15])),
                    }
                )
                done_games += 1

            if watch is not None and (done_games - last_watch_done >= 8 or not active):
                watch.emit_data_collection(
                    step=done_games,
                    total=total_games,
                    stage=f"iter-{iter_idx}-rollout",
                    complete_games=done_games,
                    requested_games=total_games,
                )
                last_watch_done = done_games

            if not ready:
                continue

            canon_rows = [{"board": cb, "valid_moves": cv} for _, cb, cv, _, _ in ready]
            preds = _predict_rl_rows(
                reloaded,
                canon_rows,
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                batch_size=infer_batch_size,
                amp_bf16=amp_bf16,
            )
            for (ep_id, canon_board, canon_valid, tid, _), pred in zip(ready, preds, strict=True):
                st = active[ep_id]
                g = st["game"]
                logits = [float(v) for v in pred["logits"]]
                turn_idx = int(g.turn)
                step_info = rollout_step_canonical_deterministic(
                    g,
                    logits,
                    canon_valid,
                    tid,
                    st["rng"],
                    sampling_temp=sampling_temp,
                    reward_mode=reward_mode,
                )
                transitions.append(
                    {
                        "episode_id": ep_id,
                        "seed": st["seed"],
                        "group_idx": st["group_idx"],
                        "turn": turn_idx,
                        "board": canon_board,
                        "valid_moves": canon_valid,
                        "action": step_info["canon_action"],
                        "action_idx": step_info["action_idx"],
                        "best_actions": [step_info["canon_action"]],
                        "stage": board_stage(canon_board),
                        "source_policy": f"rl_iter{iter_idx}_T{sampling_temp:.2f}",
                        "old_logits": logits,
                        "old_logp_T": step_info["old_logp_T"],
                        "step_reward": step_info["step_reward"],
                    }
                )
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()

    return episodes, transitions


@torch.no_grad()
def compute_ref_logits(
    selected: list[dict[str, Any]],
    *,
    iter_idx: int,
    ref_ckpt: Path,
    prompt_mode: str = "native",
    n_pause: int = 0,
    infer_batch_size: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    watch: TrainingProgress | None = None,
) -> None:
    """Attach frozen reference-policy logits to each selected transition."""
    n = len(selected)
    if iter_idx == 1:
        for tr in selected:
            tr["ref_logits"] = [float(v) for v in tr["old_logits"]]
        if watch is not None:
            watch.emit_cache(split=f"iter-{iter_idx}-ref-logits", done=n, total=n)
        return

    reloaded = load_arm_checkpoint(BASE_DIR, ref_ckpt, device=device, merge_adapter=True)
    fit.no_dropout(reloaded.model)
    reloaded.model.eval().requires_grad_(False)
    try:
        rows = [{"board": tr["board"], "valid_moves": tr["valid_moves"]} for tr in selected]
        done = 0
        for start in range(0, n, infer_batch_size * 8):
            chunk = rows[start : start + infer_batch_size * 8]
            preds = _predict_rl_rows(
                reloaded,
                chunk,
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                batch_size=infer_batch_size,
                amp_bf16=amp_bf16,
            )
            for tr, pred in zip(selected[start : start + len(chunk)], preds, strict=True):
                tr["ref_logits"] = [float(v) for v in pred["logits"]]
            done += len(chunk)
            if watch is not None:
                watch.emit_cache(split=f"iter-{iter_idx}-ref-logits", done=done, total=n)
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()


def verify_checkpoint_reload_parity(
    *,
    ckpt_dir: Path,
    probe_rows: list[dict[str, Any]],
    in_memory_logits: list[list[float]],
    prompt_mode: str = "native",
    n_pause: int = 0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Verify saved checkpoint matches in-memory FP32 unmerged AND merged inference with zero argmax flips."""
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device=device, merge_adapter=False)
    try:
        actual_base = improve_lora._base_digest(reloaded.model)
        if actual_base != EXPECTED_BASE_SHA256:
            raise RuntimeError(f"Frozen base SHA256 changed: {actual_base} != {EXPECTED_BASE_SHA256}")
        pb = min(16, max(1, len(probe_rows)))
        unmerged_preds = _predict_rl_rows(
            reloaded, probe_rows, prompt_mode=prompt_mode, n_pause=n_pause, batch_size=pb
        )
        merged_ok = _merge_reloaded_for_fast_fp32_inference(reloaded)
        merged_preds = (
            _predict_rl_rows(reloaded, probe_rows, prompt_mode=prompt_mode, n_pause=n_pause, batch_size=pb)
            if merged_ok
            else []
        )
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    flips = 0
    for row, mem_z, up, mp in zip(probe_rows, in_memory_logits, unmerged_preds, merged_preds, strict=True):
        diff_u = max(abs(a - b) for a, b in zip(mem_z, up["logits"], strict=True))
        diff_m = max(abs(a - b) for a, b in zip(up["probabilities"], mp["probabilities"], strict=True))
        max_logit_diff = max(max_logit_diff, diff_u)
        max_prob_diff = max(max_prob_diff, diff_m)
        if up["predicted"] != mp["predicted"]:
            flips += 1

    if max_logit_diff > 1e-4 or max_prob_diff > 1e-4 or flips > 0:
        raise RuntimeError(
            f"Checkpoint reload parity failed on {ckpt_dir}: logit_diff={max_logit_diff}, prob_diff={max_prob_diff}, flips={flips}"
        )
    return {
        "n_probe": len(probe_rows),
        "frozen_base_sha256": actual_base,
        "max_logit_diff_vs_in_memory": max_logit_diff,
        "max_prob_diff_merged_vs_unmerged": max_prob_diff,
        "argmax_flips": flips,
        "passed": True,
    }


def _cosine_lr_mult(global_step: int, total_planned_steps: int, warmup_steps: int = 16) -> float:
    if warmup_steps > 0 and global_step <= warmup_steps:
        return 0.2 + 0.8 * (global_step / warmup_steps)
    denom = max(1, total_planned_steps - warmup_steps)
    progress = min(1.0, max(0.0, (global_step - warmup_steps) / denom))
    return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_ppo_iteration(
    *,
    run_root: Path,
    iter_idx: int,
    total_iters: int,
    cur_ckpt: Path,
    ref_base_init: Path,
    transitions: list[dict[str, Any]],
    batch_size: int,
    microbatch: int,
    head_lr: float,
    adapter_lr: float,
    sampling_temp: float,
    clip_eps: float,
    beta_kl: float,
    beta_ent: float,
    kl_stop: float,
    global_step_offset: int,
    planned_steps_per_iter: int,
    prompt_mode: str = "native",
    n_pause: int = 0,
    trial_label: str = TRIAL_LABEL,
    min_steps_before_kl_stop: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    gradient_checkpointing: bool = True,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Run one PPO epoch over selected transitions on accelerator and save next checkpoint."""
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

        n_rows = len(transitions)
        steps_in_iter = max(1, n_rows // batch_size)
        encoded_all = [
            _encode_rl_row(tok, model, tr, prompt_mode=prompt_mode, n_pause=n_pause)
            for tr in transitions[: steps_in_iter * batch_size]
        ]

        device_mod.reset_peak_memory_stats(device)

        running_loss_sum = 0.0
        kl_window: list[float] = []
        all_pg: list[float] = []
        all_kl: list[float] = []
        all_ent: list[float] = []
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
                    sub_r = transitions[s_i : s_i + active_micro]
                    sub_e = encoded_all[s_i : s_i + active_micro]
                    outs = live_hidden_and_logits(model, sub_e)
                    for tr, (z, _, _) in zip(sub_r, outs, strict=True):
                        z_f32 = z.detach().float()
                        zf = [float(v) for v in z_f32.cpu().tolist()]
                        tr["old_logits"] = zf
                        tr["old_logp_T"] = float(
                            torch.log_softmax(z_f32 / float(sampling_temp), dim=-1)[int(tr["action_idx"])].item()
                        )
                        if iter_idx == 1:
                            tr["ref_logits"] = list(zf)
        for step_idx in range(1, steps_in_iter + 1):
            start_i = (step_idx - 1) * batch_size
            end_i = step_idx * batch_size
            batch_rows = transitions[start_i:end_i]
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

            # Retry smaller microbatch if CUDA OOM occurs
            ladder = [m for m in MICROBATCH_LADDER if m <= active_micro]
            if not ladder:
                ladder = [1]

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
                            l_i, m_i = compute_ppo_kl_loss(
                                z,
                                float(tr["old_logp_T"]),
                                ref_z,
                                int(tr["action_idx"]),
                                float(tr["advantage"]),
                                sampling_temp=sampling_temp,
                                clip_eps=clip_eps,
                                beta_kl=beta_kl,
                                beta_ent=beta_ent,
                            )
                            micro_losses.append(l_i)
                            step_metrics.append(m_i)
                        micro_sum = torch.stack(micro_losses).sum()
                        if not bool(torch.isfinite(micro_sum)):
                            raise RuntimeError(f"Non-finite PPO loss at iter={iter_idx} step={step_idx}")
                        (micro_sum / float(batch_size)).backward()
                        batch_loss_sum += float(micro_sum.detach().item())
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

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP, error_if_nonfinite=True).item()
            )
            if not math.isfinite(grad_norm) or grad_norm <= 0.0:
                raise RuntimeError(f"Invalid grad norm at iter={iter_idx} step={step_idx}: {grad_norm}")
            opt.step()
            opt.zero_grad(set_to_none=True)

            step_pg = statistics.mean(m["pg_loss"] for m in step_metrics)
            step_kl = statistics.mean(m["kl"] for m in step_metrics)
            step_ent = statistics.mean(m["entropy"] for m in step_metrics)
            step_clip = statistics.mean(m["clipped"] for m in step_metrics)
            step_ratio = statistics.mean(m["ratio"] for m in step_metrics)

            if iter_idx == 1 and step_idx == 1:
                step0_check = {
                    "ratio_mean": float(step_ratio),
                    "mean_kl": float(step_kl),
                    "dropout_modules_zero": dropout_checked,
                }
                if abs(step_ratio - 1.0) > 1e-3 or step_kl > 1e-3:
                    raise RuntimeError(
                        f"Iter-1 step-1 parity mismatch: ratio_mean={step_ratio}, kl={step_kl} "
                        "(expected ~1.0 and ~0.0 after dropout=0)"
                    )

            running_loss_sum += batch_loss_val
            mean_running_loss = running_loss_sum / float(step_idx)
            all_pg.append(step_pg)
            all_kl.append(step_kl)
            all_ent.append(step_ent)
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
                    "kl": step_kl,
                    "entropy": step_ent,
                    "clip_frac": step_clip,
                    "ratio_mean": step_ratio,
                    "grad_norm": grad_norm,
                    "head_lr": head_lr * mult,
                    "adapter_lr": adapter_lr * mult,
                    "peak_vram_gb": peak_vram,
                    "microbatch": active_micro,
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
                        {
                            "timestamp": now_iso(),
                            "iter": iter_idx,
                            "step": step_idx,
                            "event": "kl_early_stop",
                            "reason": early_stop_reason,
                        },
                    )
                    break

        ckpt_out = run_root / "checkpoints" / f"iter-{iter_idx:03d}"
        ckpt_info = save_full24_lora_checkpoint(
            ckpt_out,
            model,
            meta,
            ref_base_init,
            extra_meta={
                "checkpoint_id": f"iter-{iter_idx:03d}",
                "protocol_id": PROTOCOL_ID,
                "prompt_mode": prompt_mode,
                "n_pause": n_pause,
                "rl_iter": iter_idx,
                "steps_completed": len(all_kl),
            },
        )

        # In-memory logits on first <=8 rows for immediate reload verification
        probe_n = min(8, len(batch_rows))
        probe_rows = [{"board": r["board"], "valid_moves": r["valid_moves"]} for r in transitions[:probe_n]]
        probe_encs = [_encode_rl_row(tok, model, r, prompt_mode=prompt_mode, n_pause=n_pause) for r in probe_rows]
        model.eval()
        with torch.no_grad():
            mem_probe_logits = [[float(v) for v in z.float().cpu().tolist()] for z, _, _ in live_hidden_and_logits(model, probe_encs)]
    finally:
        del opt, model, tok
        gc.collect()
        improve_lora._free_cuda()

    parity = verify_checkpoint_reload_parity(
        ckpt_dir=Path(ckpt_info["path"]),
        probe_rows=probe_rows,
        in_memory_logits=mem_probe_logits,
        prompt_mode=prompt_mode,
        n_pause=n_pause,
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
        "step0_check": step0_check,
        "mean_loss": running_loss_sum / max(1, len(all_kl)),
        "mean_pg_loss": statistics.mean(all_pg),
        "mean_kl": statistics.mean(all_kl),
        "max_kl": max(all_kl),
        "mean_entropy": statistics.mean(all_ent),
        "clip_frac": statistics.mean(all_clip),
        "ratio_mean": statistics.mean(all_ratio),
        "mean_grad_norm": statistics.mean(grad_norms),
        "dropout_modules_zero": dropout_checked,
        "reload_parity": parity,
    }


def _evaluate_greedy_cohort(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    stage_name: str,
    prompt_mode: str = "native",
    n_pause: int = 0,
    cap: int = GAME_CAP,
    device: str = "cuda",
    amp_bf16: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if prompt_mode == "rowcol_pause4":
        episodes = _play_rowcol_over_seeds(
            arm_label=arm_label,
            ckpt_dir=ckpt_dir,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            n_pause=n_pause,
            cap=cap,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            device=device,
            watch=None,
        )
    else:
        episodes = _play_arm_over_seeds_ab(
            arm_label=arm_label,
            ckpt_dir=ckpt_dir,
            seeds=seeds,
            games_dir=games_dir,
            run_id=run_id,
            stage_name=stage_name,
            canonical_bl=True,
            cap=cap,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            device=device,
            amp_bf16=amp_bf16,
            watch=None,
        )
    stats = compute_rich_arm_stats(episodes, games_dir, canonical_bl=True)
    return episodes, stats


def audit_rl_run(run_root: Path, *, expected_val_n: int, expect_blind50: bool) -> dict[str, Any]:
    """Verify strict JSON/JSONL parses, trace SHA-256s, checkpoint digests, and final_test_seeds_used == 0."""
    run_root = Path(run_root).resolve()
    errors: list[str] = []
    json_checked = 0
    jsonl_checked = 0

    for p in sorted(run_root.rglob("*.json")):
        if p.name in ("audit.json", "artifacts.sha256.json"):
            continue
        obj = _strict_parse_json(p)
        json_checked += 1
        if isinstance(obj, dict) and "final_test_seeds_used" in obj and obj["final_test_seeds_used"] != 0:
            errors.append(f"Non-zero final_test_seeds_used in {p}")

    for p in sorted(run_root.rglob("*.jsonl")):
        _strict_parse_jsonl(p)
        jsonl_checked += 1

    traces_verified = 0
    for gdir_name in ("games_val", "games_blind50"):
        gdir = run_root / gdir_name
        ep_file = gdir / "episodes.jsonl"
        if not ep_file.is_file():
            if gdir_name == "games_blind50" and expect_blind50:
                errors.append(f"Missing expected {ep_file}")
            continue
        for rec in _strict_parse_jsonl(ep_file):
            tp = gdir / rec["trace_rel"]
            if rec.get("exception") is not None:
                errors.append(f"Episode exception in {gdir_name}/{rec['arm_label']} seed={rec['seed']}")
            elif not tp.is_file() or digest(tp) != rec["trace_sha256"]:
                errors.append(f"Missing/corrupted trace {tp}")
            else:
                traces_verified += 1

    epochs = _strict_parse_jsonl(run_root / "epochs.jsonl") if (run_root / "epochs.jsonl").is_file() else []
    if not epochs:
        errors.append("Missing epochs.jsonl records")
    else:
        for ep in epochs:
            if ep["val_stats"]["n_games"] != expected_val_n:
                errors.append(f"Val n_games mismatch at iter={ep['iter']}: {ep['val_stats']['n_games']} != {expected_val_n}")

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
        raise RuntimeError(f"RL run audit failed: {errors}")
    return audit


def _val_corner_rate(val_stats: dict[str, Any]) -> float:
    cr = val_stats.get("behavior", {}).get("corner_rate_tile_ge_32")
    if cr is not None:
        return float(cr)
    return float(val_stats.get("raw_terminal_corner_rate", 0.0))


def _write_report(
    *,
    run_root: Path,
    epochs_log: list[dict[str, Any]],
    best_iter: dict[str, Any],
    blind_summary: dict[str, Any] | None,
    short_trial: bool,
    init_ckpt_path: Path = DEFAULT_R2_CKPT,
    prompt_mode: str = "native",
    n_pause: int = 0,
    reward_mode: str = "standard",
) -> None:
    lines = [
        f"# 纯盲棋在线强化学习报告（{PROTOCOL_ID}）",
        "",
        f"- 运行目录：`{run_root}`",
        f"- 模式：`{'short-trial' if short_trial else 'formal-pilot'}`",
        f"- 编码 / 奖励：`prompt_mode={prompt_mode}`（`n_pause={n_pause}`）, `reward_mode={reward_mode}`",
        f"- 起点检查点：`{init_ckpt_path}`（纯盲棋单次前向，0 Afterstate，CUDA FP32 确定性）",
        "- `final_test_seeds_used = 0`",
        "",
        "## 1. 逐轮采样与验证曲线（canonBL 贪心）",
        "",
        "| Iter | Rollout Mean | KL Mean | Entropy | Clip Frac | Val N | Val Mean | Val Med | <128 | 256+ | 512+ | Corner% |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in epochs_log:
        vs = e["val_stats"]
        tr = vs["tile_reach"]
        roll = e.get("rollout_stats") or {}
        opt = e.get("ppo_stats") or {}
        lines.append(
            f"| {e['iter']} ({e['checkpoint_id']}) | "
            f"{roll.get('mean_score', 0.0):.1f} | "
            f"{opt.get('mean_kl', 0.0):.4f} | "
            f"{opt.get('mean_entropy', 0.0):.3f} | "
            f"{opt.get('clip_frac', 0.0):.3f} | "
            f"{vs['n_games']} | {vs['mean_score']:.2f} | {vs['median_score']:.1f} | "
            f"{vs['under_128_count']} | {tr['256']} | {tr['512']} | {_val_corner_rate(vs)*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            f"- 最优验证轮次：`{best_iter['checkpoint_id']}`（Val Mean = **{best_iter['val_stats']['mean_score']:.2f}**）",
        ]
    )

    if blind_summary is not None:
        ref_label = str(blind_summary.get("ref_arm_label", "DAgger_BL_R2"))
        r2_s = blind_summary["stats"][ref_label]
        rl_s = blind_summary["stats"][best_iter["checkpoint_id"]]
        paired = blind_summary["paired"]
        boot = paired["paired_bootstrap_score_diff"]
        t_r2 = blind_summary["teacher_traces"][ref_label]["all"]
        t_rl = blind_summary["teacher_traces"][best_iter["checkpoint_id"]]["all"]
        lines.extend(
            [
                "",
                "## 2. 独立 50 粒盲测配对终验（`RL_BLIND_DEV50_SEEDS`）",
                "",
                "| Arm | Mean | Median | Std | <128 | 256+ | 512+ | 1024+ | Corner% | D3 Cost | D3 Sev>=0.25 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                (
                    f"| {ref_label} | {r2_s['mean_score']:.2f} | {r2_s['median_score']:.1f} | {r2_s['std_score']:.2f} | "
                    f"{r2_s['under_128_count']}/50 | {r2_s['tile_reach']['256']}/50 | {r2_s['tile_reach']['512']}/50 | "
                    f"{r2_s['tile_reach']['1024']}/50 | {_val_corner_rate(r2_s)*100:.2f}% | "
                    f"{t_r2['mean_cost']:.4f} | {t_r2['cost_ge_025_rate']*100:.2f}% |"
                ),
                (
                    f"| {best_iter['checkpoint_id']} | {rl_s['mean_score']:.2f} | {rl_s['median_score']:.1f} | {rl_s['std_score']:.2f} | "
                    f"{rl_s['under_128_count']}/50 | {rl_s['tile_reach']['256']}/50 | {rl_s['tile_reach']['512']}/50 | "
                    f"{rl_s['tile_reach']['1024']}/50 | {_val_corner_rate(rl_s)*100:.2f}% | "
                    f"{t_rl['mean_cost']:.4f} | {t_rl['cost_ge_025_rate']*100:.2f}% |"
                ),
                "",
                (
                    f"- 配对战绩：**{paired['paired_wins']}W–{paired['paired_losses']}L–{paired['paired_ties']}T** "
                    f"（胜率 {paired['win_rate']*100:.1f}%），均分差 **`{boot['mean_diff']:+.2f}`**，"
                    f"95% CI `[{boot['ci95_low']:+.2f}, {boot['ci95_high']:+.2f}]`，"
                    f"p=`{boot['bootstrap_p_two_sided']:.4f}`"
                ),
            ]
        )
    (run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


IMMUTABLE_RESUME_FIELDS: tuple[str, ...] = (
    "protocol_id",
    "short_trial",
    "init_ckpt",
    "init_hashes",
    "dtype",
    "tf32",
    "autocast",
    "deterministic_algorithms",
    "lora_dropout_forced",
    "seeds_per_iter",
    "group_size",
    "sampling_temp",
    "gamma",
    "max_train_transitions",
    "batch_size",
    "head_lr",
    "adapter_lr",
    "clip_eps",
    "beta_kl",
    "beta_ent",
    "kl_stop",
    "final_test_seeds_used",
)


def verify_resume_identity(
    run_root: Path,
    new_cfg: dict[str, Any],
    existing_epochs: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Verify immutable config fields and prior checkpoint SHA-256 hashes before resuming in-place."""
    cfg_path = run_root / "resolved-config.json"
    if not cfg_path.is_file() and not existing_epochs:
        return {"resumed": False}
    if not cfg_path.is_file():
        raise RuntimeError(f"Cannot resume run without resolved-config.json in {run_root}")

    old_cfg = _strict_parse_json(cfg_path)
    for field in IMMUTABLE_RESUME_FIELDS:
        if old_cfg.get(field) != new_cfg.get(field):
            raise RuntimeError(
                f"Resume config mismatch for {field!r}: existing={old_cfg.get(field)!r} vs new={new_cfg.get(field)!r}"
            )
    if old_cfg.get("prompt_mode", "native") != new_cfg.get("prompt_mode", "native"):
        raise RuntimeError(
            f"Resume config mismatch for 'prompt_mode': existing={old_cfg.get('prompt_mode', 'native')!r} vs new={new_cfg.get('prompt_mode', 'native')!r}"
        )
    if int(old_cfg.get("n_pause", 0)) != int(new_cfg.get("n_pause", 0)):
        raise RuntimeError(
            f"Resume config mismatch for 'n_pause': existing={old_cfg.get('n_pause', 0)!r} vs new={new_cfg.get('n_pause', 0)!r}"
        )
    if old_cfg.get("reward_mode", "standard") != new_cfg.get("reward_mode", "standard"):
        raise RuntimeError(
            f"Resume config mismatch for 'reward_mode': existing={old_cfg.get('reward_mode', 'standard')!r} vs new={new_cfg.get('reward_mode', 'standard')!r}"
        )
    if int(old_cfg.get("train_seed_offset", 0)) != int(new_cfg.get("train_seed_offset", 0)):
        raise RuntimeError(
            f"Resume config mismatch for 'train_seed_offset': existing={old_cfg.get('train_seed_offset', 0)!r} vs new={new_cfg.get('train_seed_offset', 0)!r}"
        )
    if int(new_cfg["iters"]) < int(old_cfg["iters"]):
        raise RuntimeError(f"Resume target iters={new_cfg['iters']} < existing iters={old_cfg['iters']}")

    verified_ckpts: list[str] = []
    for iter_idx in sorted(existing_epochs):
        if iter_idx < 1:
            continue
        rec = existing_epochs[iter_idx]
        ckpt_dir = Path(rec["checkpoint_dir"])
        if not ckpt_dir.is_dir():
            raise RuntimeError(f"Missing prior checkpoint directory for iter {iter_idx}: {ckpt_dir}")
        expected_hashes = rec["ppo_stats"]["checkpoint_hashes"]
        for fname in ("head.pt", "adapter_model.safetensors"):
            fpath = ckpt_dir / fname
            if not fpath.is_file() or digest(fpath) != expected_hashes[fname]:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch for iter {iter_idx} {fname}: {fpath}")
        verified_ckpts.append(str(rec["checkpoint_id"]))

    _append_jsonl(
        run_root / "decisions.jsonl",
        {
            "timestamp": now_iso(),
            "event": "resume_verified",
            "previous_iters": int(old_cfg["iters"]),
            "target_iters": int(new_cfg["iters"]),
            "verified_checkpoints": verified_ckpts,
            "final_test_seeds_used": 0,
        },
    )
    return {
        "resumed": True,
        "previous_iters": int(old_cfg["iters"]),
        "verified_checkpoints": verified_ckpts,
    }


def run_online_rl(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    if args.simulate_error:
        with TrainingProgress(run_root) as progress:
            progress.emit_data_collection(step=1, total=2, stage="simulate-error-rollout", complete_games=1, requested_games=2)
            raise RuntimeError("Deliberate error injection for workbench error-state verification")

    device = device_mod.require_available(getattr(args, "device", "cuda"))
    teacher_dir = Path(getattr(args, "teacher_dir", str(TEACHER_DIR)))
    _check_disk_free(MIN_FREE_BYTES_STOP, "rl-grpo-start")
    _configure_runtime(TRAIN_SEED, device=device)
    code_hashes = _snapshot_rl_code(run_root)

    resolved_init, init_hashes = _resolve_init_ckpt(Path(args.init_ckpt))
    if Path(args.init_ckpt).resolve() == DEFAULT_R2_CKPT.resolve():
        if init_hashes["head.pt"] != EXPECTED_R2_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_R2_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected R2 init hashes: {init_hashes}")
    elif Path(args.init_ckpt).resolve() == DEFAULT_ROWCOL_CKPT.resolve():
        if init_hashes["head.pt"] != EXPECTED_ROWCOL_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_ROWCOL_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected RowColPause init hashes: {init_hashes}")
    elif Path(args.init_ckpt).resolve() == DEFAULT_ITER4_CKPT.resolve():
        if init_hashes["head.pt"] != EXPECTED_ITER4_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_ITER4_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected iter-004 init hashes: {init_hashes}")

    prompt_mode = str(args.prompt_mode)
    if prompt_mode not in VALID_PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")
    reward_mode = str(args.reward_mode)
    if reward_mode not in VALID_REWARD_MODES:
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")
    n_pause = int(args.n_pause) if prompt_mode == "rowcol_pause4" else 0
    trial_label = str(args.trial_label)
    train_seed_offset = int(args.train_seed_offset)
    if train_seed_offset < 0:
        raise ValueError(f"train_seed_offset must be >= 0, got {train_seed_offset}")

    if args.short_trial:
        iters = int(args.iters) if int(args.iters) != 4 else 1
        seeds_per_iter = 2
        group_size = 2
        rollout_cap = 15
        val_seeds = list(SHORT_VAL_SEEDS)
        val_cap = 20
        batch_size = 4
        microbatch = 4
        max_train_transitions = 8
        min_steps_kl_stop = 100
        run_blind50 = False
    else:
        iters = int(args.iters)
        seeds_per_iter = int(args.seeds_per_iter)
        group_size = int(args.group_size)
        rollout_cap = GAME_CAP
        val_seeds = list(RL_VAL_SEEDS)
        val_cap = GAME_CAP
        batch_size = int(args.batch_size)
        microbatch = int(args.microbatch)
        max_train_transitions = int(args.max_train_transitions)
        min_steps_kl_stop = 32
        run_blind50 = not bool(args.skip_blind50)

    train_slices = [
        RL_TRAIN_SEEDS[train_seed_offset + i * seeds_per_iter : train_seed_offset + (i + 1) * seeds_per_iter]
        for i in range(iters)
    ]
    used_train_seeds = [s for sl in train_slices for s in sl]
    if len(used_train_seeds) != iters * seeds_per_iter:
        raise RuntimeError(
            f"RL_TRAIN_SEEDS slice overflow: offset={train_seed_offset}, needed={iters * seeds_per_iter}, got={len(used_train_seeds)}"
        )
    seed_iso = verify_rl_seed_isolation(used_train_seeds, val_seeds, RL_BLIND_DEV50_SEEDS)

    val_dir = run_root / "games_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    epochs_file = run_root / "epochs.jsonl"
    existing_epochs: dict[int, dict[str, Any]] = {}
    if epochs_file.is_file():
        for rec in _strict_parse_jsonl(epochs_file):
            existing_epochs[int(rec["iter"])] = rec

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
        "prompt_mode": prompt_mode,
        "n_pause": n_pause,
        "reward_mode": reward_mode,
        "train_seed_offset": train_seed_offset,
        "trial_label": trial_label,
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
        "sampling_temp": float(args.sampling_temp),
        "gamma": float(args.gamma),
        "max_train_transitions": max_train_transitions,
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
    verify_resume_identity(run_root, resolved_cfg, existing_epochs)

    write(run_root / "environment.json", env_info)
    (run_root / "data").mkdir(parents=True, exist_ok=True)
    write(run_root / "data/manifest.json", {"schema_version": 1, "protocol_id": PROTOCOL_ID, **seed_iso})
    write(run_root / "resolved-config.json", resolved_cfg)

    with TrainingProgress(run_root) as progress:
        if 0 not in existing_epochs:
            _, base_val_stats = _evaluate_greedy_cohort(
                arm_label="iter-000",
                ckpt_dir=resolved_init,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name="rl-val-base",
                prompt_mode=prompt_mode,
                n_pause=n_pause,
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
                trial=trial_label,
                epoch=0,
                dev_loss=0.0,
                dev_best_rate=float(base_val_stats["tile_reach_rate"]["256"]),
                stage="rl-val-base",
            )

        cur_ckpt = resolved_init
        global_step_offset = 0
        planned_steps_per_iter = max(1, max_train_transitions // batch_size)
        ckpt_manifest_entries: dict[str, Any] = {"iter-000": {"dir": str(resolved_init), "hashes": init_hashes}}

        for iter_idx in range(1, iters + 1):
            if iter_idx in existing_epochs:
                rec = existing_epochs[iter_idx]
                cur_ckpt = Path(rec["checkpoint_dir"])
                global_step_offset += int(rec["ppo_stats"]["steps_completed"])
                ckpt_manifest_entries[rec["checkpoint_id"]] = {
                    "dir": str(cur_ckpt),
                    "hashes": rec["ppo_stats"]["checkpoint_hashes"],
                    "reload_parity": rec["ppo_stats"].get("reload_parity"),
                }
                continue

            episodes, transitions = collect_grouped_rollouts(
                ckpt_dir=cur_ckpt,
                iter_idx=iter_idx,
                iter_seeds=train_slices[iter_idx - 1],
                group_size=group_size,
                sampling_temp=float(args.sampling_temp),
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                reward_mode=reward_mode,
                step_cap=rollout_cap,
                infer_batch_size=32,
                device=device,
                amp_bf16=amp_bf16,
                watch=progress,
            )
            adv_stats = compute_grpo_rtg_advantages(episodes, transitions, gamma=float(args.gamma))

            rng_sel = random.Random(TRAIN_SEED + iter_idx * 997)
            rng_sel.shuffle(transitions)
            cap_n = min(len(transitions), max_train_transitions)
            cap_n = (cap_n // batch_size) * batch_size
            if cap_n < batch_size:
                raise RuntimeError(f"Insufficient transitions ({len(transitions)}) for batch_size={batch_size}")
            selected = transitions[:cap_n]

            compute_ref_logits(
                selected,
                iter_idx=iter_idx,
                ref_ckpt=resolved_init,
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                infer_batch_size=32,
                device=device,
                amp_bf16=amp_bf16,
                watch=progress,
            )

            ppo_stats = run_ppo_iteration(
                run_root=run_root,
                iter_idx=iter_idx,
                total_iters=iters,
                cur_ckpt=cur_ckpt,
                ref_base_init=resolved_init,
                transitions=selected,
                batch_size=batch_size,
                microbatch=microbatch,
                head_lr=float(args.head_lr),
                adapter_lr=float(args.adapter_lr),
                sampling_temp=float(args.sampling_temp),
                clip_eps=float(args.clip_eps),
                beta_kl=float(args.beta_kl),
                beta_ent=float(args.beta_ent),
                kl_stop=float(args.kl_stop),
                global_step_offset=global_step_offset,
                planned_steps_per_iter=planned_steps_per_iter,
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                trial_label=trial_label,
                min_steps_before_kl_stop=min_steps_kl_stop,
                device=device,
                amp_bf16=amp_bf16,
                gradient_checkpointing=use_grad_ckpt,
                watch=progress,
            )
            global_step_offset += int(ppo_stats["steps_completed"])
            cur_ckpt = Path(ppo_stats["checkpoint_dir"])
            ckpt_manifest_entries[ppo_stats["checkpoint_id"]] = {
                "dir": str(cur_ckpt),
                "hashes": ppo_stats["checkpoint_hashes"],
                "reload_parity": ppo_stats["reload_parity"],
            }

            _, val_stats = _evaluate_greedy_cohort(
                arm_label=ppo_stats["checkpoint_id"],
                ckpt_dir=cur_ckpt,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name=f"rl-val-iter{iter_idx}",
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                cap=val_cap,
                device=device,
                amp_bf16=False,
            )

            ep_scores = [e["score"] for e in episodes]
            rollout_stats = {
                "n_games": len(episodes),
                "n_transitions_collected": len(transitions),
                "n_transitions_trained": len(selected),
                "mean_score": float(statistics.mean(ep_scores)),
                "median_score": float(statistics.median(ep_scores)),
                "max_tile": max(e["max_tile"] for e in episodes),
                "under_128": sum(1 for e in episodes if e["max_tile"] < 128),
                "corner_terminal_rate": float(sum(1 for e in episodes if e["corner_terminal"]) / max(1, len(episodes))),
                "advantage_stats": adv_stats,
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
                trial=trial_label,
                epoch=iter_idx,
                dev_loss=float(ppo_stats["mean_kl"]),
                dev_best_rate=float(val_stats["tile_reach_rate"]["256"]),
                stage=f"rl-val-iter{iter_idx}",
            )

        (run_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        write(run_root / "checkpoints/manifest.json", {"schema_version": 1, "checkpoints": ckpt_manifest_entries})

        ordered_epochs = [existing_epochs[i] for i in sorted(existing_epochs)]
        rl_only = [e for e in ordered_epochs if e["iter"] >= 1]
        eligible = [
            e
            for e in rl_only
            if (e["val_stats"].get("behavior", {}).get("corner_rate_tile_ge_32") is None)
            or float(e["val_stats"]["behavior"]["corner_rate_tile_ge_32"]) >= 0.90
        ] or rl_only
        best_iter = max(eligible, key=lambda e: (e["val_stats"]["mean_score"], e["val_stats"]["median_score"]))
        _append_jsonl(
            run_root / "decisions.jsonl",
            {
                "timestamp": now_iso(),
                "event": "best_checkpoint_selected",
                "best_checkpoint_id": best_iter["checkpoint_id"],
                "val_mean_score": best_iter["val_stats"]["mean_score"],
                "base_val_mean_score": existing_epochs[0]["val_stats"]["mean_score"],
                "final_test_seeds_used": 0,
            },
        )

        blind_summary: dict[str, Any] | None = None
        if run_blind50:
            blind_dir = run_root / "games_blind50"
            blind_dir.mkdir(parents=True, exist_ok=True)
            if str(args.ref_arm_label).strip():
                ref_arm_label = str(args.ref_arm_label).strip()
            elif prompt_mode == "rowcol_pause4":
                ref_arm_label = "RowColPause_init"
            elif resolved_init == DEFAULT_ITER4_CKPT.resolve():
                ref_arm_label = "RL_GRPO_iter4"
            else:
                ref_arm_label = "DAgger_BL_R2"
            r2_eps, r2_stats = _evaluate_greedy_cohort(
                arm_label=ref_arm_label,
                ckpt_dir=resolved_init,
                seeds=RL_BLIND_DEV50_SEEDS,
                games_dir=blind_dir,
                run_id=run_id,
                stage_name="blind50-ref",
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                device=device,
                amp_bf16=False,
            )
            rl_eps, rl_stats = _evaluate_greedy_cohort(
                arm_label=best_iter["checkpoint_id"],
                ckpt_dir=Path(best_iter["checkpoint_dir"]),
                seeds=RL_BLIND_DEV50_SEEDS,
                games_dir=blind_dir,
                run_id=run_id,
                stage_name="blind50-rl-best",
                prompt_mode=prompt_mode,
                n_pause=n_pause,
                device=device,
                amp_bf16=False,
            )
            paired = compute_paired_final_stats(rl_eps, r2_eps, f"{best_iter['checkpoint_id']}_vs_{ref_arm_label}")
            teacher = Teacher(str(teacher_dir))
            teacher_traces = {
                ref_arm_label: _trace_teacher_stage_metrics(games_dir=blind_dir, episodes=r2_eps, teacher=teacher),
                best_iter["checkpoint_id"]: _trace_teacher_stage_metrics(
                    games_dir=blind_dir, episodes=rl_eps, teacher=teacher
                ),
            }
            blind_summary = {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "ref_arm_label": ref_arm_label,
                "seeds": RL_BLIND_DEV50_SEEDS,
                "stats": {ref_arm_label: r2_stats, best_iter["checkpoint_id"]: rl_stats},
                "paired": paired,
                "teacher_traces": teacher_traces,
                "final_test_seeds_used": 0,
            }
            write(run_root / "blind50-summary.json", blind_summary)

        _write_report(
            run_root=run_root,
            epochs_log=ordered_epochs,
            best_iter=best_iter,
            blind_summary=blind_summary,
            short_trial=bool(args.short_trial),
            init_ckpt_path=resolved_init,
            prompt_mode=prompt_mode,
            n_pause=n_pause,
            reward_mode=reward_mode,
        )
        audit = audit_rl_run(run_root, expected_val_n=len(val_seeds), expect_blind50=run_blind50)
        summary = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "short_trial": bool(args.short_trial),
            "best_iter": best_iter["checkpoint_id"],
            "base_val_mean": existing_epochs[0]["val_stats"]["mean_score"],
            "best_val_mean": best_iter["val_stats"]["mean_score"],
            "blind50_summary": blind_summary,
            "audit_passed": audit["passed"],
            "final_test_seeds_used": 0,
        }
        write(run_root / "summary.json", summary)

    write_artifacts_sha256(run_root)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Online GRPO-PPO RL for pure blind-play 2048.")
    p.add_argument("--out", required=True, help="Output run directory (must be fresh or valid resumed run)")
    p.add_argument("--init-ckpt", default=str(DEFAULT_R2_CKPT))
    p.add_argument("--prompt-mode", choices=VALID_PROMPT_MODES, default="native")
    p.add_argument("--n-pause", type=int, default=N_PAUSE_DEFAULT)
    p.add_argument("--reward-mode", choices=VALID_REWARD_MODES, default="standard")
    p.add_argument("--train-seed-offset", type=int, default=0)
    p.add_argument("--ref-arm-label", default="")
    p.add_argument("--trial-label", default=TRIAL_LABEL)
    p.add_argument("--short-trial", action="store_true")
    p.add_argument("--simulate-error", action="store_true")
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--seeds-per-iter", type=int, default=16)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--sampling-temp", type=float, default=0.70)
    p.add_argument("--max-train-transitions", type=int, default=6144)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--head-lr", type=float, default=5e-6)
    p.add_argument("--adapter-lr", type=float, default=1.5e-6)
    p.add_argument("--clip-eps", type=float, default=0.15)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--beta-ent", type=float, default=0.005)
    p.add_argument("--kl-stop", type=float, default=0.12)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--skip-blind50", action="store_true")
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
    summary = run_online_rl(args)
    print(
        f"[online-rl-grpo] DONE best={summary['best_iter']} "
        f"val={summary['base_val_mean']:.2f}->{summary['best_val_mean']:.2f} "
        f"final_test_seeds_used={summary['final_test_seeds_used']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
