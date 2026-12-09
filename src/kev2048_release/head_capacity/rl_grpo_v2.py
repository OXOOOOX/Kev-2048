"""P1 Upgraded Online RL for pure blind-play 2048:
State-Forked Counterfactual All-Action PPO + Cross-Fitted Value-GAE + Temperature-Scaled PPO-KL + Persistent AdamW + SWA.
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
import time
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from safetensors.torch import load_file as safetensors_load_file, save_file as safetensors_save_file
import torch
from torch import nn
from torch.nn import functional as F

from .. import device as device_mod, improve_lora, native, round21_lora_fit as fit
from ..artifacts import identity, load_plan, stop_reason as game_stop_reason
from ..data import digest, write
from ..game import Game, legal, nested, slide
from ..teacher import Teacher
from ..training_progress import TrainingProgress
from .aux_prethink_r2 import (
    BLIND_DEV50_SEEDS,
    DEFAULT_PLAN_DIR,
)
from .aux_rowcol_ablation import _configure_runtime, live_hidden_and_logits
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
    INFER_BATCH_GAMEPLAY,
    _check_disk_free,
    _merge_reloaded_for_fast_fp32_inference,
    _play_arm_over_seeds_ab,
)
from .final_test_500 import compute_paired_final_stats, compute_rich_arm_stats
from .full24_lora import _partition_trainable_parameters, _resolve_init_ckpt, save_full24_lora_checkpoint
from .gameplay_eval import GAME_CAP
from .models import load_arm_checkpoint
from .online_rl_grpo import (
    DEFAULT_ITER4_CKPT,
    EXPECTED_ITER4_ADAPTER_SHA256,
    EXPECTED_ITER4_HEAD_SHA256,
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
from .rl_replication_150 import (
    HIST_BLIND50_GAMES,
    HIST_FRESH50_GAMES,
    HIST_RL_BLIND50_GAMES,
    aggregate_teacher_stage_metrics,
    compute_rich_stats_multi_root,
    load_verified_historical_episodes,
)
from .trainer import BETAS, EPS, GRAD_CLIP, WEIGHT_DECAY, _append_jsonl, _atomic_torch, now_iso

PROTOCOL_ID = "rl-grpo-v2-fork-gae-v1"
TRIAL_LABEL = "P1_RL_ForkGAE_fromIter4"
TRAIN_SEED = 96730701
DEFAULT_TRAIN_SEED_OFFSET = 400

HIST_REP150_FRESH50 = Path("runs/rl-iter4-rep150-20261129/games_fresh50")
HIST_REP150_BLIND50 = Path("runs/rl-iter4-rep150-20261129/games_blind50")


class ValueCriticHead(nn.Module):
    """Training-only value critic on h_decide (1024 -> 256 -> 1). Never exported into checkpoints."""

    def __init__(self, hidden_dim: int = 1024, mlp_dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, 1),
        )

    def forward(self, h_decide: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(h_decide.float())).squeeze(-1)


def compute_step_reward_v2(after_slide_flat: tuple[int, ...], gain: int) -> float:
    """Balanced blind-play dense step reward preserving corner discipline and open space."""
    r_merge = math.log1p(max(0, int(gain)))
    empty_frac = sum(1 for v in after_slide_flat if v == 0) / 16.0
    mx = max(after_slide_flat)
    corner_kept = 1.0 if mx in (after_slide_flat[0], after_slide_flat[3], after_slide_flat[12], after_slide_flat[15]) else 0.0
    return float(0.75 * r_merge + 0.04 * empty_frac + 0.025 * corner_kept)


def compute_terminal_return_v2(final_score: int, max_tile: int) -> float:
    """Smooth log-score + progressive milestone bonus with early-death penalty."""
    ret = math.log1p(max(0, int(final_score)))
    if max_tile >= 256:
        ret += 0.30
    if max_tile >= 512:
        ret += 0.80
    if max_tile >= 1024:
        ret += 1.80
    if max_tile >= 2048:
        ret += 3.50
    if max_tile < 128:
        ret -= 0.50
    return float(ret)


def _snapshot_v2_code(run_root: Path, argv: list[str] | None = None) -> dict[str, str]:
    hc_dir = Path(__file__).parent
    code_files = [
        *sorted(hc_dir.glob("*.py")),
        hc_dir.parent / "artifacts.py",
        hc_dir.parent / "training_progress.py",
        hc_dir.parent / "teacher.py",
    ]
    cmd = " ".join(
        [sys.executable, "-m", "kev2048_release.head_capacity.rl_grpo_v2", *(argv if argv is not None else sys.argv[1:])]
    )
    return snapshot_code(run_root, code_files, cmd)


def _critic_device(device: str) -> torch.device:
    resolved = device_mod.normalize_device(device)
    return torch.device(resolved if device_mod.is_available(resolved) else "cpu")


def _fit_value_head_on_tensors(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    init_state: dict[str, torch.Tensor] | None = None,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = TRAIN_SEED,
    device: str = "cuda",
) -> tuple[ValueCriticHead, float, float]:
    """Fit a standardized ValueCriticHead on pre-extracted h_decide vectors (<1s on GPU)."""
    dev = _critic_device(device)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    y_mean = float(y_train.mean().item())
    y_std = float(y_train.std(unbiased=False).item())
    if y_std < 1e-6:
        y_std = 1.0
    y_norm = (y_train - y_mean) / y_std

    head = ValueCriticHead(hidden_dim=int(x_train.shape[-1]))
    if init_state is not None:
        head.load_state_dict(init_state)
    head.to(dev).train()

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    x_dev = x_train.to(dev, dtype=torch.float32)
    y_dev = y_norm.to(dev, dtype=torch.float32)
    n = int(x_dev.shape[0])

    for _ in range(max(1, epochs)):
        perm = torch.randperm(n, generator=gen).to(dev)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            pred = head(x_dev[idx])
            loss = F.smooth_l1_loss(pred, y_dev[idx], beta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()

    head.eval()
    return head, y_mean, y_std


@torch.no_grad()
def _predict_value_head(head: ValueCriticHead, x: torch.Tensor, y_mean: float, y_std: float, device: str = "cuda") -> np.ndarray:
    dev = _critic_device(device)
    head.to(dev).eval()
    preds: list[np.ndarray] = []
    for start in range(0, int(x.shape[0]), 512):
        xb = x[start : start + 512].to(dev, dtype=torch.float32)
        yb = head(xb).cpu().numpy() * y_std + y_mean
        preds.append(yb)
    return np.concatenate(preds, axis=0) if preds else np.zeros(0, dtype=np.float64)


def compute_cross_fitted_gae_advantages(
    episodes: list[dict[str, Any]],
    transitions: list[dict[str, Any]],
    h_decides: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    term_weight: float = 3.0,
    adv_clip: float = 3.0,
    init_critic_state: dict[str, torch.Tensor] | None = None,
    seed: int = TRAIN_SEED,
    device: str = "cuda",
) -> tuple[dict[str, Any], ValueCriticHead, float, float]:
    """Compute out-of-fold ValueCritic predictions via 2-fold episode cross-fitting and exact GAE(lambda)."""
    if len(transitions) != int(h_decides.shape[0]):
        raise ValueError(f"transitions ({len(transitions)}) != h_decides ({h_decides.shape[0]})")

    ep_meta = {str(e["episode_id"]): e for e in episodes}
    idx_by_ep: dict[str, list[int]] = defaultdict(list)
    for i, tr in enumerate(transitions):
        idx_by_ep[str(tr["episode_id"])].append(i)
    for ep_id in idx_by_ep:
        idx_by_ep[ep_id].sort(key=lambda idx: int(transitions[idx]["turn"]))

    # Compute exact discounted MC returns G_t per transition
    mc_returns = np.zeros(len(transitions), dtype=np.float32)
    for ep_id, idxs in idx_by_ep.items():
        running = float(term_weight * ep_meta[ep_id]["terminal_return"])
        for idx in reversed(idxs):
            running = float(transitions[idx]["step_reward"]) + gamma * running
            mc_returns[idx] = float(running)
            transitions[idx]["mc_return"] = float(running)

    y_all = torch.from_numpy(mc_returns)
    ep_ids = sorted(idx_by_ep.keys())
    rng = random.Random(seed)
    rng.shuffle(ep_ids)

    v_oof = np.zeros(len(transitions), dtype=np.float64)
    if len(ep_ids) >= 2:
        half = len(ep_ids) // 2
        folds = [ep_ids[:half], ep_ids[half:]]
        for fold_idx, val_eps in enumerate(folds):
            train_eps = folds[1 - fold_idx]
            tr_idx = [i for eid in train_eps for i in idx_by_ep[eid]]
            va_idx = [i for eid in val_eps for i in idx_by_ep[eid]]
            if not tr_idx or not va_idx:
                continue
            tr_t = torch.tensor(tr_idx, dtype=torch.long)
            va_t = torch.tensor(va_idx, dtype=torch.long)
            head_f, ym_f, ys_f = _fit_value_head_on_tensors(
                h_decides[tr_t],
                y_all[tr_t],
                init_state=init_critic_state,
                epochs=24,
                seed=seed + fold_idx * 17,
                device=device,
            )
            preds_va = _predict_value_head(head_f, h_decides[va_t], ym_f, ys_f, device=device)
            for pos, orig_i in enumerate(va_idx):
                v_oof[orig_i] = float(preds_va[pos])
    else:
        v_oof[:] = float(mc_returns.mean()) if len(mc_returns) else 0.0

    # Fit full critic on all collected data for fork-horizon bootstrapping & next-iter warm start
    full_critic, full_ym, full_ys = _fit_value_head_on_tensors(
        h_decides,
        y_all,
        init_state=init_critic_state,
        epochs=28,
        seed=seed + 99,
        device=device,
    )

    # Out-of-fold R^2 diagnostic
    y_np = mc_returns.astype(np.float64)
    ss_tot = float(np.sum((y_np - y_np.mean()) ** 2))
    ss_res = float(np.sum((y_np - v_oof) ** 2))
    oof_r2 = 0.0 if ss_tot < 1e-8 else float(1.0 - ss_res / ss_tot)

    # Exact GAE(lambda) per episode
    raw_adv = np.zeros(len(transitions), dtype=np.float64)
    for ep_id, idxs in idx_by_ep.items():
        term_v = float(term_weight * ep_meta[ep_id]["terminal_return"])
        gae = 0.0
        for pos in range(len(idxs) - 1, -1, -1):
            cur_i = idxs[pos]
            next_v = float(v_oof[idxs[pos + 1]]) if (pos + 1 < len(idxs)) else term_v
            delta = float(transitions[cur_i]["step_reward"]) + gamma * next_v - float(v_oof[cur_i])
            gae = delta + gamma * gae_lambda * gae
            raw_adv[cur_i] = gae

    mu = float(raw_adv.mean()) if len(raw_adv) else 0.0
    sd = float(raw_adv.std(ddof=0)) if len(raw_adv) else 1.0
    norm_advs: list[float] = []
    for i, tr in enumerate(transitions):
        a = 0.0 if sd < 1e-8 else float((raw_adv[i] - mu) / (sd + 1e-6))
        a = max(-adv_clip, min(adv_clip, a))
        if not math.isfinite(a):
            raise RuntimeError(f"Non-finite GAE advantage at transition {i}: {a}")
        tr["v_oof"] = float(v_oof[i])
        tr["raw_gae"] = float(raw_adv[i])
        tr["advantage"] = float(a)
        norm_advs.append(a)

    arr = np.asarray(norm_advs, dtype=np.float64) if norm_advs else np.zeros(1, dtype=np.float64)
    stats = {
        "n_episodes": len(episodes),
        "n_transitions": len(transitions),
        "critic_oof_r2": oof_r2,
        "mc_return_mean": float(y_np.mean()) if len(y_np) else 0.0,
        "mc_return_std": float(y_np.std(ddof=0)) if len(y_np) else 0.0,
        "adv_mean": float(arr.mean()),
        "adv_std": float(arr.std(ddof=0)),
        "adv_min": float(arr.min()),
        "adv_max": float(arr.max()),
    }
    return stats, full_critic, full_ym, full_ys


def select_stratified_high_tile_transitions(
    transitions: list[dict[str, Any]],
    max_transitions: int,
    *,
    seed: int,
    early_share: float = -1.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Retain rare high-tile (>=256) transitions first, then middle (128/tight-64), then early."""
    if len(transitions) <= max_transitions:
        counts = defaultdict(int)
        for tr in transitions:
            counts[str(tr["stage"])] += 1
        return list(transitions), dict(counts)

    rng = random.Random(seed)
    hi_bucket: list[dict[str, Any]] = []
    mid_bucket: list[dict[str, Any]] = []
    low_bucket: list[dict[str, Any]] = []
    for tr in transitions:
        mx = int(tr.get("max_tile", 0))
        empty = int(tr.get("empty_cells", 16))
        if mx >= 256:
            hi_bucket.append(tr)
        elif mx >= 128 or (mx >= 64 and empty <= 5):
            mid_bucket.append(tr)
        else:
            low_bucket.append(tr)

    rng.shuffle(hi_bucket)
    rng.shuffle(mid_bucket)
    rng.shuffle(low_bucket)

    if float(early_share) >= 0.0:
        low_share = min(0.50, max(0.0, float(early_share)))
        rem_share = 1.0 - low_share
        q_hi = min(len(hi_bucket), int(round(max_transitions * rem_share * (0.45 / 0.80))))
        q_mid = min(len(mid_bucket), int(round(max_transitions * rem_share * (0.35 / 0.80))))
    else:
        q_hi = min(len(hi_bucket), int(round(max_transitions * 0.45)))
        q_mid = min(len(mid_bucket), int(round(max_transitions * 0.35)))
    selected = hi_bucket[:q_hi] + mid_bucket[:q_mid]

    rem = max_transitions - len(selected)
    take_low = min(len(low_bucket), rem)
    selected.extend(low_bucket[:take_low])
    rem = max_transitions - len(selected)

    if rem > 0:
        leftovers = hi_bucket[q_hi:] + mid_bucket[q_mid:] + low_bucket[take_low:]
        rng.shuffle(leftovers)
        selected.extend(leftovers[:rem])

    rng.shuffle(selected)
    counts = {
        "total": len(selected),
        "hi_ge256": sum(1 for t in selected if int(t.get("max_tile", 0)) >= 256),
        "mid_128_tight64": sum(
            1
            for t in selected
            if int(t.get("max_tile", 0)) < 256 and (int(t.get("max_tile", 0)) >= 128 or (int(t.get("max_tile", 0)) >= 64 and int(t.get("empty_cells", 16)) <= 5))
        ),
        "early_other": 0,
    }
    counts["early_other"] = counts["total"] - counts["hi_ge256"] - counts["mid_128_tight64"]
    return selected, counts


def select_fork_candidates(
    transitions: list[dict[str, Any]],
    n_forks: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Select unique, multi-move critical mid/late states for state-forked counterfactual rollouts."""
    rng = random.Random(seed)
    seen_boards: set[tuple[int, ...]] = set()
    b_hi: list[dict[str, Any]] = []
    b_mid: list[dict[str, Any]] = []
    b_64: list[dict[str, Any]] = []
    b_any: list[dict[str, Any]] = []

    shuffled = list(transitions)
    rng.shuffle(shuffled)
    for tr in shuffled:
        if len(tr["valid_moves"]) < 2:
            continue
        flat = tuple(int(v) for row in tr["board"] for v in row)
        if flat in seen_boards:
            continue
        seen_boards.add(flat)
        mx = max(flat)
        empty = sum(1 for v in flat if v == 0)
        if mx >= 256:
            b_hi.append(tr)
        elif mx >= 128:
            b_mid.append(tr)
        elif mx >= 64 and empty <= 5:
            b_64.append(tr)
        else:
            b_any.append(tr)

    q_hi = min(len(b_hi), int(round(n_forks * 0.45)))
    q_mid = min(len(b_mid), int(round(n_forks * 0.35)))
    q_64 = min(len(b_64), max(0, n_forks - q_hi - q_mid))
    chosen = b_hi[:q_hi] + b_mid[:q_mid] + b_64[:q_64]
    if len(chosen) < n_forks:
        rest = b_hi[q_hi:] + b_mid[q_mid:] + b_64[q_64:] + b_any
        chosen.extend(rest[: n_forks - len(chosen)])
    return chosen[:n_forks]


def compute_ppo_v2_loss(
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
    """Temperature-corrected clipped PPO surrogate + exact KL(pi_theta || pi_ref) - entropy bonus.
    Multiplying pg_loss by sampling_temp preserves exact step-0 ratio=1.0 AND unit logit-gradient scaling.
    """
    zf = logits.float()
    ref_f = ref_logits.float()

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
            "is_fork": 0.0,
        }
    return loss, metrics


def compute_fork_all_action_ppo_loss(
    logits: torch.Tensor,
    old_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    fork_advantages: torch.Tensor,
    *,
    clip_eps: float,
    beta_kl: float,
    beta_ent: float,
    fork_loss_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Rao-Blackwellized All-Action clipped PPO loss for a state-forked counterfactual state (zero action-sampling variance)."""
    zf = logits.float()
    old_f = old_logits.float()
    ref_f = ref_logits.float()
    adv_v = fork_advantages.float()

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

    loss = pg_loss + float(beta_kl) * kl - float(beta_ent) * entropy

    with torch.no_grad():
        mean_ratio = float(torch.sum(p_old * ratio).item())
        clipped_mass = float(torch.sum(p_old * (torch.abs(ratio - 1.0) > float(clip_eps)).float()).item())
        metrics = {
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "entropy": float(entropy.item()),
            "ratio": mean_ratio,
            "approx_kl": float(torch.sum(p_old * ((ratio - 1.0) - log_ratio)).item()),
            "clipped": clipped_mass,
            "is_fork": 1.0,
        }
    return loss, metrics


@torch.no_grad()
def _predict_logits_and_hdecide(
    reloaded,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 32,
    amp_bf16: bool = False,
) -> tuple[list[list[float]], torch.Tensor]:
    """Single-pass merged forward returning per-row logits and stacked CPU float32 h_decide."""
    if not rows:
        return [], torch.zeros((0, 1024), dtype=torch.float32)
    encs = [native.record(reloaded.tok, reloaded.model, r) for r in rows]
    dev = next(reloaded.model.parameters()).device.type
    all_logits: list[list[float]] = []
    all_h: list[torch.Tensor] = []
    with device_mod.autocast_context(dev, amp_bf16=amp_bf16):
        for start in range(0, len(rows), batch_size):
            outs = live_hidden_and_logits(reloaded.model, encs[start : start + batch_size])
            if not outs:
                continue
            batch_h = torch.stack([h_d for _, h_d, _ in outs], dim=0).detach().float().cpu()
            all_h.append(batch_h)
            for z, _, _ in outs:
                all_logits.append([float(v) for v in z.float().cpu().tolist()])
    return all_logits, (torch.cat(all_h, dim=0) if all_h else torch.zeros((0, 1024), dtype=torch.float32))


def collect_full_and_forked_rollouts(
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
    step_cap: int = GAME_CAP,
    infer_batch_size: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Collect full rollouts (capturing h_decide in the same pass), fit cross-fitted ValueCritic + GAE,
    then run state-forked counterfactual rollouts on critical mid/late boards while merged model stays loaded.
    """
    reloaded = load_arm_checkpoint(BASE_DIR, ckpt_dir, device=device, merge_adapter=True)
    fit.no_dropout(reloaded.model)
    reloaded.model.eval().requires_grad_(False)

    episodes: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    h_chunks: list[torch.Tensor] = []

    try:
        # Phase 1: Full-episode stochastic rollouts in canonBL frame
        total_games = len(iter_seeds) * group_size
        active: dict[str, dict[str, Any]] = {}
        for seed in iter_seeds:
            for g_idx in range(group_size):
                ep_id = f"iter{iter_idx:02d}_s{seed}_g{g_idx}"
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
                        "terminal_return": compute_terminal_return_v2(g.score, mx),
                        "corner_terminal": bool(mx in (g.state[0], g.state[3], g.state[12], g.state[15])),
                    }
                )
                done_games += 1

            if watch is not None and (done_games - last_watch_done >= 4 or not active):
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
                after_slide_flat, slide_gain = slide(g.state, orig_action)
                gained, _ = g.step(orig_action)
                if gained != slide_gain:
                    raise RuntimeError(f"Slide gain mismatch: {gained} vs {slide_gain}")
                flat_cb = tuple(int(v) for row in canon_board for v in row)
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
                        "max_tile": int(max(flat_cb)),
                        "empty_cells": int(sum(1 for v in flat_cb if v == 0)),
                        "score_before": score_before,
                        "source_policy": f"p1_v2_iter{iter_idx}_T{sampling_temp:.2f}",
                        "old_logits": logits,
                        "old_logp_T": float(logp_t[action_idx]),
                        "step_reward": compute_step_reward_v2(after_slide_flat, gained),
                        "is_fork": False,
                    }
                )

        h_all = torch.cat(h_chunks, dim=0) if h_chunks else torch.zeros((0, 1024), dtype=torch.float32)

        # Phase 2: Cross-fitted ValueCritic + exact GAE(lambda)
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
        critic_state_cpu = {k: v.detach().cpu().clone() for k, v in full_critic.state_dict().items()}

        # Phase 3: State-Forked Counterfactual Rollouts on critical mid/late boards
        fork_candidates = select_fork_candidates(transitions, fork_states_target, seed=TRAIN_SEED + iter_idx * 313)
        fork_records: list[dict[str, Any]] = []
        fork_branches_total = 0

        if fork_candidates and fork_rollouts_per_action > 0 and fork_horizon > 0:
            branches: dict[str, dict[str, Any]] = {}
            branch_returns: dict[tuple[int, int], list[float]] = defaultdict(list)

            for f_idx, f_tr in enumerate(fork_candidates):
                canon_flat = tuple(int(v) for row in f_tr["board"] for v in row)
                base_score = int(f_tr["score_before"])
                for a_idx, canon_move in enumerate(f_tr["valid_moves"]):
                    for r_idx in range(fork_rollouts_per_action):
                        # Common random numbers across actions a_idx for the same (f_idx, r_idx)!
                        spawn_seed = iter_idx * 10_000_003 + f_idx * 97 + r_idx
                        pol_seed = iter_idx * 20_000_003 + f_idx * 131 + a_idx * 17 + r_idx
                        fg = Game(state=canon_flat, rng=random.Random(spawn_seed), score=base_score, turn=0)
                        after_s, slide_g = slide(fg.state, canon_move)
                        gained0, _ = fg.step(canon_move)
                        if gained0 != slide_g:
                            raise RuntimeError(f"Fork forced slide gain mismatch: {gained0} vs {slide_g}")
                        r0 = compute_step_reward_v2(after_s, gained0)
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
                    sr = game_stop_reason(fg, step_cap)
                    if sr is not None:
                        done_ids.append(b_id)
                        mx = max(fg.state)
                        ret = float(term_weight * compute_terminal_return_v2(fg.score, mx))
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

                if watch is not None and (finished_branches - last_fork_emit >= 16 or not branches):
                    watch.emit_data_collection(
                        step=finished_branches,
                        total=max(1, fork_branches_total),
                        stage=f"iter-{iter_idx}-fork",
                        complete_games=finished_branches,
                        requested_games=max(1, fork_branches_total),
                    )
                    last_fork_emit = finished_branches

                if not ready_b:
                    continue

                b_rows = [{"board": cb, "valid_moves": cv} for _, cb, cv, _ in ready_b]
                b_preds = reloaded.predict_rows(b_rows, batch_size=max(32, infer_batch_size), amp_bf16=amp_bf16)
                for (b_id, _, cv, tid), pred in zip(ready_b, b_preds, strict=True):
                    bst = branches[b_id]
                    fg = bst["game"]
                    probs_b, _ = _softmax_temp([float(v) for v in pred["logits"]], fork_temp)
                    a_i = bst["rng"].choices(range(len(cv)), weights=probs_b, k=1)[0]
                    orig_a = inverse_action(cv[a_i], tid)
                    after_s, _ = slide(fg.state, orig_a)
                    gained, _ = fg.step(orig_a)
                    bst["rewards"].append(compute_step_reward_v2(after_s, gained))
                    bst["steps_taken"] += 1

            # Bootstrap unfinished horizon branches with ValueCritic(h_decide(s_H))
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
                q_arr = np.asarray(q_mc, dtype=np.float64)
                q_sd = float(q_arr.std(ddof=0))
                adv_vec = [
                    max(-3.0, min(3.0, float((q - v_base) / (q_sd + 0.15))))
                    for q in q_mc
                ]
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
                        "source_policy": f"p1_v2_fork_iter{iter_idx}",
                        "old_logits": list(f_tr["old_logits"]),
                        "fork_q_mc": q_mc,
                        "fork_advantages": adv_vec,
                        "advantage": float(adv_vec[best_idx]),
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


@torch.no_grad()
def attach_ref_logits(
    records: list[dict[str, Any]],
    *,
    iter_idx: int,
    ref_ckpt: Path,
    infer_batch_size: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    watch: TrainingProgress | None = None,
) -> None:
    """Attach frozen reference-policy logits (anchor checkpoint) to every training record."""
    n = len(records)
    if iter_idx == 1:
        for tr in records:
            tr["ref_logits"] = [float(v) for v in tr["old_logits"]]
        if watch is not None:
            watch.emit_cache(split=f"iter-{iter_idx}-ref-logits", done=n, total=n)
        return

    reloaded = load_arm_checkpoint(BASE_DIR, ref_ckpt, device=device, merge_adapter=True)
    fit.no_dropout(reloaded.model)
    reloaded.model.eval().requires_grad_(False)
    try:
        rows = [{"board": tr["board"], "valid_moves": tr["valid_moves"]} for tr in records]
        done = 0
        for start in range(0, n, infer_batch_size * 8):
            chunk = rows[start : start + infer_batch_size * 8]
            preds = reloaded.predict_rows(chunk, batch_size=infer_batch_size, amp_bf16=amp_bf16)
            for tr, pred in zip(records[start : start + len(chunk)], preds, strict=True):
                tr["ref_logits"] = [float(v) for v in pred["logits"]]
            done += len(chunk)
            if watch is not None:
                watch.emit_cache(split=f"iter-{iter_idx}-ref-logits", done=done, total=n)
    finally:
        reloaded.close()
        gc.collect()
        improve_lora._free_cuda()


def _cosine_lr_mult(global_step: int, total_planned_steps: int, warmup_steps: int = 16) -> float:
    if warmup_steps > 0 and global_step <= warmup_steps:
        return 0.25 + 0.75 * (global_step / warmup_steps)
    denom = max(1, total_planned_steps - warmup_steps)
    progress = min(1.0, max(0.0, (global_step - warmup_steps) / denom))
    return 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_ppo_v2_iteration(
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
    fork_loss_weight: float,
    kl_stop: float,
    global_step_offset: int,
    planned_steps_per_iter: int,
    opt_state_path: Path,
    trial_label: str = TRIAL_LABEL,
    min_steps_before_kl_stop: int = 32,
    device: str = "cuda",
    amp_bf16: bool = False,
    gradient_checkpointing: bool = True,
    watch: TrainingProgress | None = None,
) -> dict[str, Any]:
    """Run one PPO-v2 epoch (mixed GAE + State-Forked All-Action PPO) with persistent AdamW state."""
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
                            if tr.get("is_fork"):
                                old_z = torch.tensor(tr["old_logits"], dtype=torch.float32, device=z.device)
                                adv_v = torch.tensor(tr["fork_advantages"], dtype=torch.float32, device=z.device)
                                l_i, m_i = compute_fork_all_action_ppo_loss(
                                    z,
                                    old_z,
                                    ref_z,
                                    adv_v,
                                    clip_eps=clip_eps,
                                    beta_kl=beta_kl,
                                    beta_ent=beta_ent,
                                    fork_loss_weight=fork_loss_weight,
                                )
                            else:
                                l_i, m_i = compute_ppo_v2_loss(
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
                            raise RuntimeError(f"Non-finite PPO-v2 loss at iter={iter_idx} step={step_idx}")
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
            fork_pgs = [m["pg_loss"] for m in step_metrics if m["is_fork"] > 0.5]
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
                        f"Iter-1 step-1 parity mismatch: ratio_mean={step_ratio}, kl={step_kl}"
                    )

            running_loss_sum += batch_loss_val
            mean_running_loss = running_loss_sum / float(step_idx)
            all_pg.append(step_pg)
            if fork_pgs:
                all_fork_pg.extend(fork_pgs)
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
                    "fork_pg_loss": float(statistics.mean(fork_pgs)) if fork_pgs else None,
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
                        {
                            "timestamp": now_iso(),
                            "iter": iter_idx,
                            "step": step_idx,
                            "event": "kl_early_stop",
                            "reason": early_stop_reason,
                        },
                    )
                    break

        # Persist AdamW state to CPU atomically for next iter / resume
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
        "mean_kl": statistics.mean(all_kl),
        "max_kl": max(all_kl),
        "mean_entropy": statistics.mean(all_ent),
        "clip_frac": statistics.mean(all_clip),
        "ratio_mean": statistics.mean(all_ratio),
        "mean_grad_norm": statistics.mean(grad_norms),
        "dropout_modules_zero": dropout_checked,
        "reload_parity": parity,
    }


def build_swa_checkpoint(
    ckpt_dirs: list[Path],
    out_dir: Path,
    *,
    template_dir: Path,
) -> dict[str, Any]:
    """Build an exact FP32 uniform weight-average (SWA) checkpoint over top-K checkpoints."""
    import shutil

    if len(ckpt_dirs) < 2:
        raise ValueError("SWA requires at least 2 checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_config.json", "tokenizer.json", "tokenizer_config.json"):
        src = template_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    n = float(len(ckpt_dirs))
    head_states = [torch.load(d / "head.pt", map_location="cpu", weights_only=False) for d in ckpt_dirs]
    avg_head = {}
    for k in head_states[0]:
        v0 = head_states[0][k]
        if isinstance(v0, torch.Tensor) and v0.is_floating_point():
            avg_head[k] = sum(hs[k].float() for hs in head_states) / n
        else:
            avg_head[k] = v0
    _atomic_torch(out_dir / "head.pt", avg_head)

    adapter_states = [safetensors_load_file(str(d / "adapter_model.safetensors"), device="cpu") for d in ckpt_dirs]
    avg_adapter = {}
    for k in adapter_states[0]:
        avg_adapter[k] = (sum(st[k].float() for st in adapter_states) / n).to(adapter_states[0][k].dtype)
    safetensors_save_file(avg_adapter, str(out_dir / "adapter_model.safetensors"))

    # Copy kev meta file if present
    meta_src = template_dir / "kev.json"
    if meta_src.is_file():
        meta = _strict_parse_json(meta_src)
        meta["swa_sources"] = [str(d) for d in ckpt_dirs]
        write(out_dir / "kev.json", meta)

    return {
        "path": str(out_dir.resolve()),
        "files": {
            "head.pt": digest(out_dir / "head.pt"),
            "adapter_model.safetensors": digest(out_dir / "adapter_model.safetensors"),
        },
        "sources": [str(d.resolve()) for d in ckpt_dirs],
    }


def _evaluate_greedy_seeds(
    *,
    arm_label: str,
    ckpt_dir: Path,
    seeds: list[int],
    games_dir: Path,
    run_id: str,
    stage_name: str,
    cap: int = GAME_CAP,
    device: str = "cuda",
    amp_bf16: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes = _play_arm_over_seeds_ab(
        arm_label=arm_label,
        ckpt_dir=ckpt_dir,
        canonical_bl=True,
        seeds=seeds,
        games_dir=games_dir,
        run_id=run_id,
        stage_name=stage_name,
        cap=cap,
        infer_batch_size=INFER_BATCH_GAMEPLAY,
        merge_for_inference=True,
        device=device,
        amp_bf16=amp_bf16,
        watch=None,
    )
    stats = compute_rich_arm_stats(episodes, games_dir, canonical_bl=True)
    return episodes, stats


def _run_150_replication(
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
    """Evaluate best P1 checkpoint on the 150-seed cross-cohort dev pool against verified RL_GRPO_iter4 & DAgger_BL_R2."""
    rep_dir = run_root / "games_rep150"
    rep_dir.mkdir(parents=True, exist_ok=True)
    cohorts = {
        "fresh50": list(FRESH_DEV50_SEEDS),
        "blind50": list(BLIND_DEV50_SEEDS),
        "rl_blind50": list(RL_BLIND_DEV50_SEEDS),
    }

    # Load verified historical RL_GRPO_iter4 episodes across all 3 cohorts
    iter4_pairs: dict[str, list[tuple[dict[str, Any], Path]]] = {
        "fresh50": [(e, HIST_REP150_FRESH50) for e in load_verified_historical_episodes(HIST_REP150_FRESH50, "RL_GRPO_iter4", cohorts["fresh50"])],
        "blind50": [(e, HIST_REP150_BLIND50) for e in load_verified_historical_episodes(HIST_REP150_BLIND50, "RL_GRPO_iter4", cohorts["blind50"])],
        "rl_blind50": [(e, HIST_RL_BLIND50_GAMES) for e in load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "iter-004", cohorts["rl_blind50"])],
    }
    r2_pairs: dict[str, list[tuple[dict[str, Any], Path]]] = {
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
            stage_name=f"rep150-{cname}",
            cap=GAME_CAP,
            infer_batch_size=INFER_BATCH_GAMEPLAY,
            merge_for_inference=True,
            device=device,
            amp_bf16=amp_bf16,
            watch=None,
        )
        cand_pairs[cname] = [(e, rep_dir) for e in eps]

    teacher = Teacher(teacher_dir, depth=3)
    pooled_iter4 = [p for c in cohorts for p in iter4_pairs[c]]
    pooled_r2 = [p for c in cohorts for p in r2_pairs[c]]
    pooled_cand = [p for c in cohorts for p in cand_pairs[c]]

    stats_iter4 = compute_rich_stats_multi_root(pooled_iter4)
    stats_r2 = compute_rich_stats_multi_root(pooled_r2)
    stats_cand = compute_rich_stats_multi_root(pooled_cand)

    paired_vs_iter4 = compute_paired_final_stats([e for e, _ in pooled_cand], [e for e, _ in pooled_iter4], "rep150_vs_iter4")
    paired_vs_r2 = compute_paired_final_stats([e for e, _ in pooled_cand], [e for e, _ in pooled_r2], "rep150_vs_r2")

    t_cand = _trace_teacher_stage_metrics(games_dir=rep_dir, episodes=[e for e, _ in pooled_cand], teacher=teacher)
    t_iter4 = aggregate_teacher_stage_metrics(
        [
            _trace_teacher_stage_metrics(games_dir=HIST_REP150_FRESH50, episodes=[e for e, _ in iter4_pairs["fresh50"]], teacher=teacher),
            _trace_teacher_stage_metrics(games_dir=HIST_REP150_BLIND50, episodes=[e for e, _ in iter4_pairs["blind50"]], teacher=teacher),
            _trace_teacher_stage_metrics(games_dir=HIST_RL_BLIND50_GAMES, episodes=[e for e, _ in iter4_pairs["rl_blind50"]], teacher=teacher),
        ]
    )

    cohort_breakdown: dict[str, Any] = {}
    for cname in cohorts:
        c_i4 = compute_rich_stats_multi_root(iter4_pairs[cname])
        c_ca = compute_rich_stats_multi_root(cand_pairs[cname])
        c_p = compute_paired_final_stats([e for e, _ in cand_pairs[cname]], [e for e, _ in iter4_pairs[cname]], f"{cname}_vs_iter4")
        cohort_breakdown[cname] = {
            "n": len(cohorts[cname]),
            "iter4_mean": c_i4["mean_score"],
            "cand_mean": c_ca["mean_score"],
            "iter4_512": c_i4["tile_reach"]["512"],
            "cand_512": c_ca["tile_reach"]["512"],
            "iter4_1024": c_i4["tile_reach"]["1024"],
            "cand_1024": c_ca["tile_reach"]["1024"],
            "paired": c_p,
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
            best_label: stats_cand,
        },
        "paired_vs_iter4": paired_vs_iter4,
        "paired_vs_r2": paired_vs_r2,
        "teacher_traces": {
            "RL_GRPO_iter4": t_iter4,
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
            stage="rep150-done",
        )
    return summary


def audit_v2_run(run_root: Path, *, expected_val_n: int, expect_rep150: bool) -> dict[str, Any]:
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

    # Verify zero critic/aux weights leaked into checkpoints
    ckpt_root = run_root / "checkpoints"
    if ckpt_root.is_dir():
        for f in ckpt_root.rglob("*"):
            if f.is_file() and ("critic" in f.name.lower() or "value" in f.name.lower() or "aux" in f.name.lower()):
                errors.append(f"Training-only weight leaked into checkpoint: {f}")

    for gdir_name in ("games_val", "games_rep150"):
        gdir = run_root / gdir_name
        ep_file = gdir / "episodes.jsonl"
        if not ep_file.is_file():
            if gdir_name == "games_rep150" and expect_rep150:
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
                errors.append(f"Val n_games mismatch at {ep['checkpoint_id']}")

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
        raise RuntimeError(f"P1 RL v2 audit failed: {errors}")
    return audit


def _write_v2_report(
    *,
    run_root: Path,
    epochs_log: list[dict[str, Any]],
    best_rec: dict[str, Any],
    rep150_summary: dict[str, Any] | None,
    short_trial: bool,
    init_ckpt_path: Path,
) -> None:
    lines = [
        f"# P1 纯盲棋在线强化学习 V2 报告（{PROTOCOL_ID}）",
        "",
        f"- 运行目录：`{run_root}`",
        f"- 模式：`{'short-trial' if short_trial else 'formal-p1'}`",
        f"- 起点与 KL 锚点：`{init_ckpt_path}`（原生 Prompt + `canonBL`，0 Afterstate，0 搜索，CUDA FP32 确定性）",
        "- `final_test_seeds_used = 0`",
        "",
        "## 1. 逐轮采样、Critic 拟合与验证曲线（`RL_VAL_SEEDS` 贪心）",
        "",
        "| Iter / Ckpt | Rollout Mean | Critic OOF R² | Forks | KL Mean | Entropy | Clip | Val Mean | Val Med | <128 | 256+ | 512+ | 1024+ | Corner% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in epochs_log:
        vs = e["val_stats"]
        tr = vs["tile_reach"]
        roll = e.get("rollout_stats") or {}
        opt = e.get("ppo_stats") or {}
        r2_str = f"{roll['critic_oof_r2']:.3f}" if "critic_oof_r2" in roll else "—"
        fk_str = str(roll.get("n_fork_states", "—"))
        lines.append(
            f"| {e['checkpoint_id']} | "
            f"{roll.get('mean_score', 0.0):.1f} | {r2_str} | {fk_str} | "
            f"{opt.get('mean_kl', 0.0):.4f} | {opt.get('mean_entropy', 0.0):.3f} | {opt.get('clip_frac', 0.0):.3f} | "
            f"{vs['mean_score']:.2f} | {vs['median_score']:.1f} | {vs['under_128_count']} | "
            f"{tr['256']} | {tr['512']} | {tr['1024']} | {_val_corner_rate(vs)*100:.2f}% |"
        )
    lines.extend(
        [
            "",
            f"- 最优验证检查点：**`{best_rec['checkpoint_id']}`**（Val Mean = **{best_rec['val_stats']['mean_score']:.2f}**, Val Med = **{best_rec['val_stats']['median_score']:.1f}**）",
        ]
    )

    if rep150_summary is not None:
        bl = rep150_summary["best_label"]
        st = rep150_summary["stats"]
        p_i4 = rep150_summary["paired_vs_iter4"]
        b_i4 = p_i4["paired_bootstrap_score_diff"]
        p_r2 = rep150_summary["paired_vs_r2"]
        b_r2 = p_r2["paired_bootstrap_score_diff"]
        t_i4 = rep150_summary["teacher_traces"]["RL_GRPO_iter4"]["all"]
        t_ca = rep150_summary["teacher_traces"][bl]["all"]
        lines.extend(
            [
                "",
                "## 2. 150 粒跨开发盲测池复核（`fresh50 + blind50 + rl_blind50`, `final_test_seeds_used = 0`）",
                "",
                "| Arm | Mean | Median | Std | <128 | 256+ | 512+ | 1024+ | Corner% | D3 Cost | D3 Sev>=0.25 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, d3_row in (("DAgger_BL_R2", None), ("RL_GRPO_iter4", t_i4), (bl, t_ca)):
            s = st[name]
            d3_c = f"{d3_row['mean_cost']:.4f}" if d3_row else "0.1422"
            d3_s = f"{d3_row['cost_ge_025_rate']*100:.2f}%" if d3_row else "17.35%"
            lines.append(
                f"| {name} | {s['mean_score']:.2f} | {s['median_score']:.1f} | {s['std_score']:.2f} | "
                f"{s['under_128_count']}/150 ({s['under_128_count']/1.5:.1f}%) | "
                f"{s['tile_reach']['256']}/150 ({s['tile_reach']['256']/1.5:.1f}%) | "
                f"{s['tile_reach']['512']}/150 ({s['tile_reach']['512']/1.5:.1f}%) | "
                f"{s['tile_reach']['1024']}/150 | {_val_corner_rate(s)*100:.2f}% | {d3_c} | {d3_s} |"
            )
        lines.extend(
            [
                "",
                f"- **vs `RL_GRPO_iter4`**：**{p_i4['paired_wins']}W–{p_i4['paired_losses']}L–{p_i4['paired_ties']}T** "
                f"（胜率 {p_i4['win_rate']*100:.1f}%），均分差 **`{b_i4['mean_diff']:+.2f}`**，"
                f"95% CI `[{b_i4['ci95_low']:+.2f}, {b_i4['ci95_high']:+.2f}]`，p=`{b_i4['bootstrap_p_two_sided']:.4f}`",
                f"- **vs `DAgger_BL_R2`**：**{p_r2['paired_wins']}W–{p_r2['paired_losses']}L–{p_r2['paired_ties']}T** "
                f"（胜率 {p_r2['win_rate']*100:.1f}%），均分差 **`{b_r2['mean_diff']:+.2f}`**，"
                f"95% CI `[{b_r2['ci95_low']:+.2f}, {b_r2['ci95_high']:+.2f}]`，p=`{b_r2['bootstrap_p_two_sided']:.4f}`",
                "",
                "### 分池明细",
                "",
                "| Cohort | N | iter4 Mean | Cand Mean | Mean Diff | W-L-T | iter4 512+ | Cand 512+ | Cand 1024+ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cname, cdata in rep150_summary["cohorts"].items():
            cp = cdata["paired"]
            cd = cp["paired_bootstrap_score_diff"]["mean_diff"]
            lines.append(
                f"| {cname} | {cdata['n']} | {cdata['iter4_mean']:.2f} | {cdata['cand_mean']:.2f} | "
                f"{cd:+.2f} | {cp['paired_wins']}-{cp['paired_losses']}-{cp['paired_ties']} | "
                f"{cdata['iter4_512']}/50 | {cdata['cand_512']}/50 | {cdata['cand_1024']}/50 |"
            )

    (run_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_p1_rl_v2(args: argparse.Namespace) -> dict[str, Any]:
    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_id = run_root.name

    if args.simulate_error:
        with TrainingProgress(run_root) as progress:
            progress.emit_data_collection(step=1, total=2, stage="simulate-error-rollout", complete_games=1, requested_games=2)
            raise RuntimeError("Deliberate error injection for P1 workbench error-state verification")

    device = device_mod.require_available(getattr(args, "device", "cuda"))
    teacher_dir = Path(getattr(args, "teacher_dir", str(TEACHER_DIR)))
    _check_disk_free(MIN_FREE_BYTES_STOP, "p1-rl-v2-start")
    _configure_runtime(TRAIN_SEED, device=device)
    code_hashes = _snapshot_v2_code(run_root)

    resolved_init, init_hashes = _resolve_init_ckpt(Path(args.init_ckpt))
    if Path(args.init_ckpt).resolve() == DEFAULT_ITER4_CKPT.resolve():
        if init_hashes["head.pt"] != EXPECTED_ITER4_HEAD_SHA256 or init_hashes["adapter_model.safetensors"] != EXPECTED_ITER4_ADAPTER_SHA256:
            raise RuntimeError(f"Unexpected iter-004 init hashes: {init_hashes}")

    if args.short_trial:
        iters = int(args.iters) if int(args.iters) != 4 else 1
        seeds_per_iter = 2
        group_size = 2
        rollout_cap = 16
        fork_states = 2
        fork_rollouts = 2
        fork_horizon = 6
        fork_repeat = 2
        val_seeds = list(SHORT_VAL_SEEDS)
        val_cap = 20
        batch_size = 4
        microbatch = 4
        max_train_transitions = 8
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
        val_seeds = list(RL_VAL_SEEDS)
        val_cap = GAME_CAP
        batch_size = int(args.batch_size)
        microbatch = int(args.microbatch)
        max_train_transitions = int(args.max_train_transitions)
        min_steps_kl_stop = 32
        run_rep150 = not bool(args.skip_rep150)

    train_seed_offset = int(args.train_seed_offset)
    train_slices = [
        RL_TRAIN_SEEDS[train_seed_offset + i * seeds_per_iter : train_seed_offset + (i + 1) * seeds_per_iter]
        for i in range(iters)
    ]
    used_train_seeds = [s for sl in train_slices for s in sl]
    if len(used_train_seeds) != iters * seeds_per_iter:
        raise RuntimeError("P1 train seed slice overflow")
    seed_iso = verify_rl_seed_isolation(used_train_seeds, val_seeds, RL_BLIND_DEV50_SEEDS)

    val_dir = run_root / "games_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    state_dir = run_root / "states"
    state_dir.mkdir(parents=True, exist_ok=True)
    opt_state_path = state_dir / "adam_state.pt"
    critic_state_path = state_dir / "critic_state.pt"

    epochs_file = run_root / "epochs.jsonl"
    existing_epochs: dict[int, dict[str, Any]] = {}
    existing_swa: dict[str, Any] | None = None
    if epochs_file.is_file():
        for rec in _strict_parse_jsonl(epochs_file):
            if isinstance(rec.get("iter"), int):
                existing_epochs[int(rec["iter"])] = rec
            elif rec.get("iter") == "swa":
                existing_swa = rec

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
    write(run_root / "environment.json", env_info)
    (run_root / "data").mkdir(parents=True, exist_ok=True)
    write(run_root / "data/manifest.json", {"schema_version": 1, "protocol_id": PROTOCOL_ID, **seed_iso})
    write(run_root / "resolved-config.json", resolved_cfg)

    with TrainingProgress(run_root) as progress:
        if 0 not in existing_epochs:
            _, base_val_stats = _evaluate_greedy_seeds(
                arm_label="iter-000",
                ckpt_dir=resolved_init,
                seeds=val_seeds,
                games_dir=val_dir,
                run_id=run_id,
                stage_name="rl-val-base",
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
                stage="rl-val-base",
            )

        cur_ckpt = resolved_init
        global_step_offset = 0
        planned_steps_per_iter = max(1, (max_train_transitions + fork_states * fork_repeat) // batch_size)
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

            collected = collect_full_and_forked_rollouts(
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
                step_cap=rollout_cap,
                infer_batch_size=32,
                device=device,
                amp_bf16=amp_bf16,
                watch=progress,
            )
            init_critic_state = collected["critic_state"]
            _atomic_torch(critic_state_path, init_critic_state)

            selected_full, bucket_counts = select_stratified_high_tile_transitions(
                collected["transitions"],
                max_train_transitions,
                seed=TRAIN_SEED + iter_idx * 997,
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
                raise RuntimeError(f"Insufficient combined training records ({len(combined)}) for batch_size={batch_size}")
            train_records = combined[:usable_n]

            attach_ref_logits(
                train_records,
                iter_idx=iter_idx,
                ref_ckpt=resolved_init,
                infer_batch_size=32,
                device=device,
                amp_bf16=amp_bf16,
                watch=progress,
            )

            ppo_stats = run_ppo_v2_iteration(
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
                stage_name=f"rl-val-iter{iter_idx}",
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
                "n_fork_branches": int(collected["fork_branches_total"]),
                "n_train_records": len(train_records),
                "mean_score": float(statistics.mean(ep_scores)),
                "median_score": float(statistics.median(ep_scores)),
                "max_tile": max(e["max_tile"] for e in collected["episodes"]),
                "under_128": sum(1 for e in collected["episodes"] if e["max_tile"] < 128),
                "critic_oof_r2": float(collected["gae_stats"]["critic_oof_r2"]),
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
                dev_loss=float(ppo_stats["mean_kl"]),
                dev_best_rate=float(val_stats["tile_reach_rate"]["512"]),
                stage=f"rl-val-iter{iter_idx}",
            )

        # Optional Top-2 SWA evaluation (zero extra training cost)
        ordered_epochs = [existing_epochs[i] for i in sorted(existing_epochs)]
        rl_only = [e for e in ordered_epochs if e["iter"] >= 1]
        eligible_rl = [
            e
            for e in rl_only
            if _val_corner_rate(e["val_stats"]) >= 0.90
        ] or rl_only

        swa_rec: dict[str, Any] | None = existing_swa
        if swa_rec is not None:
            ckpt_manifest["iter-swa"] = {
                "dir": swa_rec["checkpoint_dir"],
                "hashes": swa_rec["ppo_stats"]["checkpoint_hashes"],
                "sources": swa_rec.get("swa_sources", []),
            }
            ordered_epochs.append(swa_rec)
        elif len(eligible_rl) >= 2 and not args.short_trial:
            top2 = sorted(
                eligible_rl,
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
                stage_name="rl-val-swa",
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

        all_candidates = list(eligible_rl) + ([swa_rec] if (swa_rec is not None and _val_corner_rate(swa_rec["val_stats"]) >= 0.90) else [])
        best_rec = max(
            all_candidates,
            key=lambda e: (e["val_stats"]["mean_score"], e["val_stats"]["median_score"]),
        )
        _append_jsonl(
            run_root / "decisions.jsonl",
            {
                "timestamp": now_iso(),
                "event": "best_checkpoint_selected",
                "best_checkpoint_id": best_rec["checkpoint_id"],
                "best_checkpoint_dir": best_rec["checkpoint_dir"],
                "val_mean_score": best_rec["val_stats"]["mean_score"],
                "base_val_mean_score": existing_epochs[0]["val_stats"]["mean_score"],
                "final_test_seeds_used": 0,
            },
        )

        rep150_summary: dict[str, Any] | None = None
        if run_rep150:
            rep150_summary = _run_150_replication(
                run_root=run_root,
                best_label=f"P1_{best_rec['checkpoint_id']}",
                best_ckpt=Path(best_rec["checkpoint_dir"]),
                run_id=run_id,
                device=device,
                teacher_dir=teacher_dir,
                amp_bf16=False,
                watch=progress,
            )

        _write_v2_report(
            run_root=run_root,
            epochs_log=ordered_epochs,
            best_rec=best_rec,
            rep150_summary=rep150_summary,
            short_trial=bool(args.short_trial),
            init_ckpt_path=resolved_init,
        )
        audit = audit_v2_run(run_root, expected_val_n=len(val_seeds), expect_rep150=run_rep150)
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
    p = argparse.ArgumentParser(description="P1 Upgraded Pure Blind-Play Online RL (State-Forked + Value-GAE + PPO-KL)")
    p.add_argument("--out", type=str, required=True, help="Output run directory")
    p.add_argument("--init-ckpt", type=str, default=str(DEFAULT_ITER4_CKPT))
    p.add_argument("--trial-label", type=str, default=TRIAL_LABEL)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--seeds-per-iter", type=int, default=16)
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--train-seed-offset", type=int, default=DEFAULT_TRAIN_SEED_OFFSET)
    p.add_argument("--sampling-temp", type=float, default=0.55)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--term-weight", type=float, default=3.0)
    p.add_argument("--fork-states", type=int, default=32)
    p.add_argument("--fork-rollouts", type=int, default=2)
    p.add_argument("--fork-horizon", type=int, default=48)
    p.add_argument("--fork-temp", type=float, default=0.35)
    p.add_argument("--fork-repeat", type=int, default=4)
    p.add_argument("--fork-loss-weight", type=float, default=1.0)
    p.add_argument("--max-train-transitions", type=int, default=6144)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--head-lr", type=float, default=4.0e-6)
    p.add_argument("--adapter-lr", type=float, default=1.2e-6)
    p.add_argument("--clip-eps", type=float, default=0.15)
    p.add_argument("--beta-kl", type=float, default=0.045)
    p.add_argument("--beta-ent", type=float, default=0.004)
    p.add_argument("--kl-stop", type=float, default=0.10)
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
    res = run_p1_rl_v2(args)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
