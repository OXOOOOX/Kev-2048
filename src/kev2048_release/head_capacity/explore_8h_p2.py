"""8-hour exploration driver (Phase 2): anchored objective refinement, LoRA & multi-layer unfreezing, and 10-seed screen."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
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
import torch.nn as nn

from .. import improve_lora, native, round21_lora_fit as fit
from ..assets import FILES
from ..artifacts import identity, stop_reason as game_stop_reason
from ..data import digest, read, write
from ..game import Game, legal, nested, slide
from .cache import FullSequenceCache
from .continue30 import (
    BASE_DIR,
    DEFAULT_PARENT_ROOT,
    FINAL_TEST_PLAN,
    S0_DIR,
    S0_HEAD_SHA256,
    SCALE_N,
    TRAIN_SEED,
    _collect_environment,
    _open_verified_caches,
    _restore_rngs,
    _verify_seed_isolation,
)
from .decisions import lr_multiplier
from .explore_8h import (
    DATASET_ID,
    DEFAULT_CONTINUE30_ROOT,
    GAMEPLAY_SCREEN_SEEDS,
    _build_and_verify_s0_head,
    _compute_trace_behavior,
    _record_phase0_diagnosis,
    _verify_and_load_reused_s0_games,
    evaluate_extended_dev512,
    safe_trial_label,
)
from .gameplay_eval import GAME_CAP, MILESTONE_TILES, STOP_ON_TARGET, _summarize_cohort
from .metrics import evaluate_predictions
from .models import (
    LOADER_VERSION,
    ReloadedArmModel,
    get_base_lm,
    load_arm_checkpoint,
    load_unmerged_s0,
)
from .reporting import _strict_parse_json, _strict_parse_jsonl, snapshot_code, write_artifacts_sha256
from .trainer import (
    BETAS,
    EFFECTIVE_BATCH,
    EPS,
    GRAD_CLIP,
    MICROBATCH_LADDER,
    WEIGHT_DECAY,
    ArmRunner,
    _append_jsonl,
    _atomic_torch,
    _group_delta_norm,
    _group_grad_norm,
    _set_optimizer_lrs,
    _write_jsonl_atomic,
    now_iso,
)
from .watch import HeadCapacityWatch


PROTOCOL_ID = "explore-8h-phase2-v1"
PRE20_CACHE_ROOT = Path(".cache/head-capacity-pre20")
PRE20_FORMAT_VERSION = 1
S0_MEAN_COST_BASELINE = 0.14129014664422265
MIN_FREE_BYTES_FOR_PRE20 = 18 * (1024**3)
MIN_FREE_BYTES_STOP = 8 * (1024**3)

FLEX_ARM_SPECS: dict[str, dict[str, Any]] = {
    "U1": {
        "runner": "legacy",
        "start_layer": 23,
        "lora_layers": [],
        "base_layers": [23],
        "cache_kind": "pre23",
        "expected_params": 18_877_440,
        "default_lrs": {"head": 2e-5, "layer23_base": 2e-6},
    },
    "H1": {
        "runner": "legacy",
        "start_layer": 24,
        "lora_layers": [],
        "base_layers": [],
        "cache_kind": "final",
        "expected_params": 4_203_521,
        "default_lrs": {"head": 2e-5, "new_branch": 3e-5},
    },
    "L23_LoRA": {
        "runner": "flex",
        "start_layer": 23,
        "lora_layers": [23],
        "base_layers": [],
        "cache_kind": "pre23",
        "expected_params": 926_208,
        "default_lrs": {"head": 2e-5, "lora": 2e-5},
    },
    "L23_LoRA_U1": {
        "runner": "flex",
        "start_layer": 23,
        "lora_layers": [23],
        "base_layers": [23],
        "cache_kind": "pre23",
        "expected_params": 19_278_848,
        "default_lrs": {"head": 2e-5, "lora": 1e-5, "base_layers": 2e-6},
    },
    "Last4_LoRA": {
        "runner": "flex",
        "start_layer": 20,
        "lora_layers": [20, 21, 22, 23],
        "base_layers": [],
        "cache_kind": "pre20",
        "expected_params": 2_328_576,
        "default_lrs": {"head": 2e-5, "lora": 2e-5},
    },
    "Last4_LoRA_U1": {
        "runner": "flex",
        "start_layer": 20,
        "lora_layers": [20, 21, 22, 23],
        "base_layers": [23],
        "cache_kind": "pre20",
        "expected_params": 20_681_216,
        "default_lrs": {"head": 2e-5, "lora": 1e-5, "base_layers": 2e-6},
    },
}

PHASE2A_TRIALS: dict[str, dict[str, Any]] = {
    "P2A_U1_bal_8ep": {
        "trial_id": "P2A_U1_bal_8ep",
        "phase": "phase2a",
        "arm": "U1",
        "epochs": 8,
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "quad_cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.25,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.0},
        "lr_overrides": None,
        "description": "Anchored balanced 8 epochs on U1 (tau=0.20, cost=1.0, s0_kl=0.25, late=2.0)",
    },
    "P2A_U1_anchor05_late3": {
        "trial_id": "P2A_U1_anchor05_late3",
        "phase": "phase2a",
        "arm": "U1",
        "epochs": 6,
        "ce_weight": 0.0,
        "cost_weight": 1.0,
        "quad_cost_weight": 0.0,
        "soft_kl_weight": 1.0,
        "tau": 0.20,
        "s0_kl_weight": 0.50,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 3.0},
        "lr_overrides": None,
        "description": "Stronger S0 anchor (0.50) + late=3.0 on U1 for 6 epochs",
    },
    "P2A_U1_quad_anchor04": {
        "trial_id": "P2A_U1_quad_anchor04",
        "phase": "phase2a",
        "arm": "U1",
        "epochs": 6,
        "ce_weight": 0.0,
        "cost_weight": 0.5,
        "quad_cost_weight": 1.5,
        "soft_kl_weight": 1.0,
        "tau": 0.18,
        "s0_kl_weight": 0.40,
        "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.5},
        "lr_overrides": None,
        "description": "Quadratic cost (1.5) + linear cost (0.5) + tau=0.18 + s0_kl=0.40 + late=2.5 on U1",
    },
}

PHASE2B_ARCH_SPECS: list[dict[str, Any]] = [
    {
        "trial_id": "P2B_U1_cosine_6ep",
        "arm": "U1",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "lr_overrides": None,
        "description": "U1 (layer 23 base + head) with cosine_tail under best Phase-2A objective",
    },
    {
        "trial_id": "P2B_H1_6ep",
        "arm": "H1",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "lr_overrides": {"head": 2e-5, "new_branch": 3e-5},
        "description": "H1 enhanced pointer transformer branch (new_branch lr=3e-5) with cosine_tail under best Phase-2A objective",
    },
    {
        "trial_id": "P2B_L23_LoRA_6ep",
        "arm": "L23_LoRA",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "lr_overrides": None,
        "description": "Layer-23 official LoRA unfrozen + PointerHead with cosine_tail under best Phase-2A objective",
    },
    {
        "trial_id": "P2B_L23_LoRA_U1_6ep",
        "arm": "L23_LoRA_U1",
        "epochs": 6,
        "lr_schedule": "cosine_tail",
        "lr_overrides": None,
        "description": "Layer-23 LoRA + Layer-23 base + PointerHead with cosine_tail under best Phase-2A objective",
    },
    {
        "trial_id": "P2B_Last4_LoRA_5ep",
        "arm": "Last4_LoRA",
        "epochs": 5,
        "lr_schedule": "cosine_tail",
        "lr_overrides": None,
        "description": "Layers 20-23 official LoRA (3 linear + 1 full attn) + PointerHead with cosine_tail under best Phase-2A objective",
    },
    {
        "trial_id": "P2B_Last4_LoRA_U1_5ep",
        "arm": "Last4_LoRA_U1",
        "epochs": 5,
        "lr_schedule": "cosine_tail",
        "lr_overrides": None,
        "description": "Layers 20-23 LoRA + Layer-23 base + PointerHead with cosine_tail under best Phase-2A objective",
    },
]

SHORT_TRIAL_SPEC: dict[str, Any] = {
    "trial_id": "P2_short_L23_LoRA_U1",
    "phase": "short_trial",
    "arm": "L23_LoRA_U1",
    "epochs": 1,
    "ce_weight": 0.0,
    "cost_weight": 0.5,
    "quad_cost_weight": 1.5,
    "soft_kl_weight": 1.0,
    "tau": 0.18,
    "s0_kl_weight": 0.40,
    "stage_weights": {"early": 1.0, "middle": 1.0, "late": 2.5},
    "lr_overrides": None,
    "description": "Short trial: L23_LoRA_U1 + quad_cost=1.5 + s0_kl=0.40",
}


def compute_row_objective_p2(
    logits: torch.Tensor,
    row: dict[str, Any],
    *,
    objective_cfg: dict[str, Any],
    s0_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute strictly finite FP32 per-board objective with optional linear + quadratic cost & S0 KL."""
    moves = row["valid_moves"]
    vals = row["action_values"]
    best = set(row["best_actions"])
    hi = max(vals.values())
    lo = min(vals.values())
    span = float(hi - lo)

    costs = [
        0.0 if (m in best or span <= 0.0) else float((hi - vals[m]) / span)
        for m in moves
    ]
    c_tensor = torch.tensor(costs, dtype=torch.float32, device=logits.device)
    log_p = torch.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()

    total = logits.sum() * 0.0

    ce_w = float(objective_cfg.get("ce_weight", 0.0))
    if ce_w != 0.0:
        total = total + ce_w * fit.teacher_loss(logits.float(), row)

    cost_w = float(objective_cfg.get("cost_weight", 0.0))
    if cost_w != 0.0 and span > 0.0:
        total = total + cost_w * (p * c_tensor).sum()

    quad_w = float(objective_cfg.get("quad_cost_weight", 0.0))
    if quad_w != 0.0 and span > 0.0:
        total = total + quad_w * (p * (c_tensor * c_tensor)).sum()

    soft_w = float(objective_cfg.get("soft_kl_weight", 0.0))
    if soft_w != 0.0 and span > 0.0 and len(moves) > 1:
        tau = float(objective_cfg["tau"])
        q = torch.softmax(-c_tensor / tau, dim=-1)
        soft_kl = (q * (torch.log(q.clamp_min(1e-12)) - log_p)).sum()
        total = total + soft_w * soft_kl

    s0_w = float(objective_cfg.get("s0_kl_weight", 0.0))
    if s0_w != 0.0:
        if s0_probs is None:
            raise ValueError("s0_probs required when s0_kl_weight > 0")
        s0_p = s0_probs.to(device=logits.device, dtype=torch.float32)
        s0_kl = (s0_p * (torch.log(s0_p.clamp_min(1e-12)) - log_p)).sum()
        total = total + s0_w * s0_kl

    return total


class PrefixTail(nn.Module):
    """Exact prefix-cached tail for Qwen layers [start_layer..23] + final norm + PointerHead."""

    def __init__(self, base_lm: nn.Module, head: nn.Module, start_layer: int):
        super().__init__()
        self.start_layer = int(start_layer)
        num_layers = int(base_lm.config.num_hidden_layers)
        if not (0 <= self.start_layer < num_layers):
            raise ValueError(f"Invalid start_layer={start_layer} for {num_layers} layers")
        self.layers = nn.ModuleList([base_lm.layers[i] for i in range(self.start_layer, num_layers)])
        self.rotary_emb = base_lm.rotary_emb
        self.norm = base_lm.norm
        self.config = base_lm.config
        self.head = head

    def forward(
        self,
        h_in_padded: torch.Tensor,
        pos_padded: torch.Tensor,
        att_padded: torch.Tensor,
        decide_idx: list[int],
        opt_indices: list[list[int]],
    ) -> list[torch.Tensor]:
        from transformers.masking_utils import create_causal_mask
        from transformers.models.qwen3_5.modeling_qwen3_5 import create_recurrent_attention_mask

        position_ids_4 = pos_padded[None, ...].expand(4, pos_padded.shape[0], -1)
        text_position_ids = position_ids_4[0]
        position_ids_3 = position_ids_4[1:]

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": h_in_padded,
            "attention_mask": att_padded,
            "cache": None,
            "position_ids": text_position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        position_embeddings = self.rotary_emb(h_in_padded, position_ids_3)
        h = h_in_padded
        for offset_idx, layer in enumerate(self.layers):
            layer_idx = self.start_layer + offset_idx
            h = layer(
                h,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_ids=text_position_ids,
                cache=None,
                use_cache=False,
            )
        h = self.norm(h).float()

        logits = []
        for i in range(h.shape[0]):
            d = decide_idx[i]
            oi = torch.tensor(opt_indices[i], dtype=torch.long, device=h.device)
            logits.append(self.head(h[i, d], h[i, oi]))
        return logits


class Pre20Cache:
    """FP32 mmap prefix activations at layer-20 input paired with an existing FullSequenceCache index/h_final."""

    def __init__(self, folder: Path, full_cache: FullSequenceCache, expected_key: str | None = None):
        self.folder = Path(folder).resolve()
        self.full_cache = full_cache
        meta_path = self.folder / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing Pre20Cache meta.json in {self.folder}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if expected_key is not None and self.meta["cache_key"] != expected_key:
            raise ValueError(f"Pre20Cache key mismatch: {self.meta['cache_key']} != {expected_key}")
        if int(self.meta["row_count"]) != full_cache.row_count or int(self.meta["total_tokens"]) != full_cache.total_tokens:
            raise ValueError(
                f"Pre20Cache layout mismatch vs FullSequenceCache: "
                f"({self.meta['row_count']}, {self.meta['total_tokens']}) vs "
                f"({full_cache.row_count}, {full_cache.total_tokens})"
            )
        self.row_count = full_cache.row_count
        self.total_tokens = full_cache.total_tokens
        self.hidden_size = full_cache.hidden_size
        self.h_pre20 = np.memmap(
            self.folder / "h_pre20.fp32.bin",
            dtype=np.float32,
            mode="r",
            shape=(self.total_tokens, self.hidden_size),
        )

    def load_h0_batch(self, indices: list[int], device: str | torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self.full_cache.load_h0_batch(indices, device)

    def load_pre20_batch(
        self, indices: list[int], device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[list[int]]]:
        bsz = len(indices)
        lens = [int(self.full_cache.lengths[i]) for i in indices]
        max_len = max(lens)
        buf = np.zeros((bsz, max_len, self.hidden_size), dtype=np.float32)
        pos_buf = np.zeros((bsz, max_len), dtype=np.int64)
        att_buf = np.zeros((bsz, max_len), dtype=np.int64)
        dec_list = []
        opt_list = []
        for b, idx in enumerate(indices):
            s, e = int(self.full_cache.offsets[idx]), int(self.full_cache.offsets[idx + 1])
            L = e - s
            buf[b, :L] = self.h_pre20[s:e]
            pos_buf[b, :L] = self.full_cache.pos_ids[s:e]
            att_buf[b, :L] = 1
            dec_list.append(int(self.full_cache.decide_idx[idx]))
            opt_list.append(self.full_cache._opts_for(idx))
        return (
            torch.from_numpy(buf).to(device=device, dtype=torch.float32),
            torch.from_numpy(pos_buf).to(device=device, dtype=torch.long),
            torch.from_numpy(att_buf).to(device=device, dtype=torch.long),
            dec_list,
            opt_list,
        )

    def close(self) -> None:
        if hasattr(self, "h_pre20") and self.h_pre20 is not None:
            del self.h_pre20
            self.h_pre20 = None


def build_pre20_cache_key(
    *,
    base_dir: Path,
    adapter_dir: Path,
    rows_sha256: str,
    full_cache_key: str,
    encode_batch: int,
) -> str:
    from .. import feature_cache

    inputs = feature_cache.frozen_inputs(base_dir, adapter_dir)
    files = {name: digest(path) for name, (path, *_rest) in sorted(inputs.items())}
    return identity(
        {
            "format_version": PRE20_FORMAT_VERSION,
            "start_layer": 20,
            "dtype": "float32",
            "encode_batch": encode_batch,
            "rows_sha256": rows_sha256,
            "full_cache_key": full_cache_key,
            "files": files,
        }
    )


def _check_disk_free(min_bytes: int, context: str) -> int:
    free = shutil.disk_usage(Path(".").resolve()).free
    if free < min_bytes:
        raise RuntimeError(
            f"Disk free space {free / (1024**3):.2f} GiB < required {min_bytes / (1024**3):.2f} GiB at {context}"
        )
    return int(free)


def build_or_load_pre20_cache(
    cache_root: Path,
    split_name: str,
    rows: list[dict],
    rows_sha256: str,
    *,
    full_cache: FullSequenceCache,
    base_dir: Path,
    adapter_dir: Path,
    encode_batch: int = 8,
    watch: HeadCapacityWatch | None = None,
) -> tuple[Pre20Cache, dict[str, Any]]:
    """Build or load FP32 pre-layer-20 activation cache matching FullSequenceCache row ordering & lengths."""
    from kev.model import rows_of

    key = build_pre20_cache_key(
        base_dir=base_dir,
        adapter_dir=adapter_dir,
        rows_sha256=rows_sha256,
        full_cache_key=full_cache.meta["cache_key"],
        encode_batch=encode_batch,
    )
    folder = Path(cache_root).resolve() / f"{split_name}-{key[:16]}"
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("cache_key") == key and saved.get("row_count") == len(rows):
            cache = Pre20Cache(folder, full_cache, expected_key=key)
            return cache, {
                "status": "hit",
                "split": split_name,
                "cache_key": key,
                "folder": str(folder),
                "bytes_h_pre20": saved["bytes_h_pre20"],
                "encode_seconds": 0.0,
                "row_count": len(rows),
                "total_tokens": saved["total_tokens"],
            }

    _check_disk_free(MIN_FREE_BYTES_FOR_PRE20, f"before building Pre20Cache ({split_name})")
    if watch is not None:
        watch.emit("pre20_cache", "running", stage=f"encode_pre20_{split_name}", done=0, total=len(rows))

    folder.mkdir(parents=True, exist_ok=True)
    tok, model, _ = load_unmerged_s0(base_dir, adapter_dir, device="cuda")
    model.eval().requires_grad_(False)
    base_lm = get_base_lm(model)
    hidden_size = int(base_lm.config.hidden_size)

    tmp_bin = folder / "h_pre20.fp32.bin.tmp"
    sha = hashlib.sha256()
    total_tokens = 0
    t0 = time.perf_counter()

    try:
        with tmp_bin.open("wb") as f_out:
            for start in range(0, len(rows), encode_batch):
                chunk_rows = rows[start : start + encode_batch]
                chunk_enc = [native.record(tok, model, r) for r in chunk_rows]
                layouts = []
                lengths = []
                for enc in chunk_enc:
                    state, positions, questions = rows_of(enc)
                    if len(questions) != 1:
                        raise ValueError("Expected 1 question per board")
                    q = questions[0]
                    full_ids = state + q["ids"]
                    full_pos = positions + q["pos"]
                    layouts.append((full_ids, full_pos))
                    lengths.append(len(full_ids))

                captured: list[torch.Tensor] = []

                def _pre_hook(_mod, args):
                    captured.append(args[0].detach().float())

                handle = base_lm.layers[20].register_forward_pre_hook(_pre_hook)
                try:
                    with torch.no_grad():
                        _ = model._rows_hidden(layouts)
                finally:
                    handle.remove()

                if len(captured) != 1 or captured[0].shape[0] != len(layouts):
                    raise RuntimeError(f"Unexpected layer-20 pre-hook capture count={len(captured)}")
                pre20_pad = captured[0]

                for bi, L in enumerate(lengths):
                    idx_global = start + bi
                    if L != int(full_cache.lengths[idx_global]):
                        raise RuntimeError(
                            f"Length mismatch at row {idx_global}: {L} != {int(full_cache.lengths[idx_global])}"
                        )
                    t_slice = pre20_pad[bi, :L].contiguous()
                    if t_slice.dtype != torch.float32 or not bool(torch.isfinite(t_slice).all()):
                        raise RuntimeError(f"Nonfinite/non-FP32 h_pre20 at row {idx_global}")
                    raw = t_slice.cpu().numpy().tobytes()
                    f_out.write(raw)
                    sha.update(raw)
                    total_tokens += L

                done = min(start + encode_batch, len(rows))
                if done % 1024 == 0 or done == len(rows):
                    elapsed = time.perf_counter() - t0
                    print(f"[Pre20Cache {split_name}] {done}/{len(rows)} ({elapsed:.1f}s)", flush=True)
                    if watch is not None:
                        watch.emit("pre20_cache", "running", stage=f"encode_pre20_{split_name}", done=done, total=len(rows))
        torch.cuda.synchronize()
    finally:
        del tok, model, base_lm
        improve_lora._free_cuda()

    encode_seconds = time.perf_counter() - t0
    if total_tokens != full_cache.total_tokens:
        raise RuntimeError(f"Total tokens {total_tokens} != full_cache.total_tokens {full_cache.total_tokens}")

    bin_path = folder / "h_pre20.fp32.bin"
    tmp_bin.replace(bin_path)
    bytes_h_pre20 = bin_path.stat().st_size
    write(
        meta_path,
        {
            "format_version": PRE20_FORMAT_VERSION,
            "start_layer": 20,
            "split": split_name,
            "cache_key": key,
            "rows_sha256": rows_sha256,
            "full_cache_key": full_cache.meta["cache_key"],
            "row_count": len(rows),
            "total_tokens": total_tokens,
            "hidden_size": hidden_size,
            "dtype": "float32",
            "encode_batch": encode_batch,
            "encode_seconds": encode_seconds,
            "bytes_h_pre20": bytes_h_pre20,
            "sha256_h_pre20": sha.hexdigest(),
        },
    )
    _check_disk_free(MIN_FREE_BYTES_STOP, f"after building Pre20Cache ({split_name})")
    cache = Pre20Cache(folder, full_cache, expected_key=key)
    return cache, {
        "status": "miss_built",
        "split": split_name,
        "cache_key": key,
        "folder": str(folder),
        "bytes_h_pre20": bytes_h_pre20,
        "encode_seconds": encode_seconds,
        "row_count": len(rows),
        "total_tokens": total_tokens,
    }


@torch.no_grad()
def verify_pre20_cache_parity(
    pre20_dev_cache: Pre20Cache,
    dev_full_rows: list[dict],
    s0_dev_full_preds: list[dict],
    *,
    n_rows: int = 8,
) -> dict[str, Any]:
    """Verify PrefixTail(start_layer=20) on cached h_pre20 reproduces S0 live probabilities within 1e-5."""
    tok, model, _ = load_unmerged_s0(BASE_DIR, S0_DIR, device="cuda")
    try:
        model.eval().requires_grad_(False)
        tail = PrefixTail(get_base_lm(model), model.head, start_layer=20).to("cuda")
        tail.eval()
        h_in, pos_pad, att_pad, dec_idx, opt_idx = pre20_dev_cache.load_pre20_batch(list(range(n_rows)), "cuda")
        logits = tail(h_in, pos_pad, att_pad, dec_idx, opt_idx)
        max_diff = 0.0
        flips = 0
        for row, z, ref in zip(dev_full_rows[:n_rows], logits, s0_dev_full_preds[:n_rows], strict=True):
            probs = z.float().softmax(-1).cpu().tolist()
            d = max(abs(a - b) for a, b in zip(probs, ref["probabilities"], strict=True))
            max_diff = max(max_diff, d)
            pred = row["valid_moves"][max(range(len(probs)), key=probs.__getitem__)]
            if pred != ref["predicted_action"]:
                flips += 1
        res = {"n_rows": n_rows, "max_abs_prob_diff": max_diff, "argmax_flips": flips, "passed": max_diff <= 1e-4 and flips == 0}
        if not res["passed"]:
            raise RuntimeError(f"Pre20Cache 8-row parity check FAILED: {res}")
        return res
    finally:
        del tok, model
        improve_lora._free_cuda()


def save_flex_checkpoint(
    folder: Path,
    arm: str,
    meta,
    initial_dir: Path,
    *,
    head_state: dict[str, torch.Tensor],
    layer_deltas: dict[str, torch.Tensor],
    lora_layers: list[int],
    base_layers: list[int],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a flex LoRA/multi-layer checkpoint using loader_version=2 metadata."""
    from kev.checkpoint import write_meta
    from safetensors.torch import save_file

    folder = Path(folder)
    tmp = folder.parent / (folder.name + ".pending")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        shutil.copyfile(initial_dir / name, tmp / name)

    delta_path = tmp / "flex_deltas.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in layer_deltas.items()}, delta_path, metadata={"format": "pt"})

    hc_meta: dict[str, Any] = {
        "arm": arm,
        "loader_version": 2,
        "head_type": "pointer_head_v1",
        "lora_layers": list(lora_layers),
        "unfrozen_base_layer_indices": list(base_layers),
        "flex_delta_file": "flex_deltas.safetensors",
        "flex_delta_sha256": digest(delta_path),
        "flex_delta_keys": sorted(layer_deltas.keys()),
        **(extra_meta or {}),
    }

    saved_meta = replace_meta_head(meta, head_state, hc_meta)
    write_meta(str(tmp), saved_meta)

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

    file_hashes = {}
    total_bytes = 0
    for p in sorted(folder.iterdir()):
        if p.is_file():
            file_hashes[p.name] = digest(p)
            total_bytes += p.stat().st_size
    return {
        "path": str(folder),
        "arm": arm,
        "loader_version": 2,
        "head_type": "pointer_head_v1",
        "files": file_hashes,
        "total_bytes": total_bytes,
    }


def replace_meta_head(meta, head_state: dict[str, torch.Tensor], hc_meta: dict[str, Any]):
    from dataclasses import replace

    return replace(
        meta,
        head={k: v.detach().cpu().clone() for k, v in head_state.items()},
        temperature=1.0,
        extra={**meta.extra, "head_capacity": hc_meta},
    )


def load_flex_checkpoint(
    base_dir: Path,
    ckpt_dir: Path,
    device: str = "cuda",
) -> ReloadedArmModel:
    """Independently reload H0/H1/U1 or v2 Flex (LoRA/multi-layer) checkpoints from disk."""
    from kev.checkpoint import Checkpoint, LoadOptions
    from safetensors.torch import load_file

    ckpt_dir = Path(ckpt_dir).resolve()
    ck = Checkpoint(str(ckpt_dir))
    hc_meta = ck.meta.extra.get("head_capacity")
    if hc_meta is None or int(hc_meta.get("loader_version", 1)) < 2:
        return load_arm_checkpoint(base_dir, ckpt_dir, device=device, merge_adapter=False)

    arm = hc_meta["arm"]
    base_dir = Path(base_dir).resolve()
    ck.meta.base = str(base_dir)
    ck.meta.base_revision = None
    tok, model = ck.load(device, LoadOptions(dtype=torch.float32, merge=False, temperature=1.0))
    fit.no_dropout(model)
    model.eval().requires_grad_(False)
    model.lm.gradient_checkpointing_disable()

    dfile = ckpt_dir / hc_meta["flex_delta_file"]
    if digest(dfile) != hc_meta["flex_delta_sha256"]:
        raise ValueError(f"Flex delta SHA-256 mismatch: {dfile}")
    deltas = load_file(str(dfile))
    if sorted(deltas.keys()) != hc_meta["flex_delta_keys"]:
        raise ValueError(f"Flex delta keys mismatch for {arm}")

    base_lm = get_base_lm(model)
    param_map: dict[str, torch.nn.Parameter] = {}
    for layer_idx in range(int(base_lm.config.num_hidden_layers)):
        for n, p in base_lm.layers[layer_idx].named_parameters():
            param_map[f"layers.{layer_idx}.{n}"] = p

    with torch.no_grad():
        for k, tensor in deltas.items():
            if k not in param_map:
                raise ValueError(f"Unexpected flex delta key {k}")
            p = param_map[k]
            if tensor.shape != p.shape or tensor.dtype != torch.float32:
                raise ValueError(f"Shape/dtype mismatch on {k}: {tensor.shape}/{tensor.dtype} vs {p.shape}/{p.dtype}")
            p.copy_(tensor.to(device=p.device, dtype=p.dtype))

    return ReloadedArmModel(arm=arm, tok=tok, model=model, h1_head=None, ckpt_meta=hc_meta)


class FlexArmRunner:
    """Unified runner supporting H1, U1, L23_LoRA, L23_LoRA_U1, Last4_LoRA, and Last4_LoRA_U1."""

    def __init__(
        self,
        arm: str,
        train_seed: int,
        base_dir: Path,
        s0_dir: Path,
        device: str = "cuda",
        lr_overrides: dict[str, float] | None = None,
    ):
        if arm not in FLEX_ARM_SPECS:
            raise ValueError(f"Unknown arm: {arm}")
        self.arm = arm
        self.spec = FLEX_ARM_SPECS[arm]
        self.train_seed = train_seed
        self.base_dir = base_dir.resolve()
        self.s0_dir = s0_dir.resolve()
        self.device = device
        self.legacy_runner: ArmRunner | None = None
        self.tail: PrefixTail | None = None
        self.frozen_snapshot: dict[str, torch.Tensor] = {}

        if self.spec["runner"] == "legacy":
            r = ArmRunner(arm, train_seed, base_dir, s0_dir, device)
            self.legacy_runner = r
            self.meta = r.meta
            self.module = r.module
            self.groups = r.groups
            self.group_names = r.group_names
            lr_map = {**self.spec["default_lrs"], **(lr_overrides or {})}
            self.base_lrs = [float(lr_map[g]) for g in self.group_names]
            self.all_trainable = r.all_trainable
            self.init_params_by_group = r.init_params_by_group
            self.param_manifest = deepcopy(r.param_manifest)
            self.param_manifest["effective_base_lrs"] = lr_map
            return

        from kev.checkpoint import read_meta

        self.meta = read_meta(str(self.s0_dir))
        tok, full_model, _ = load_unmerged_s0(self.base_dir, self.s0_dir, device=device)
        full_model.requires_grad_(False)
        base_lm = get_base_lm(full_model)

        lora_set = set(self.spec["lora_layers"])
        base_set = set(self.spec["base_layers"])
        start_layer = int(self.spec["start_layer"])

        groups: dict[str, list[tuple[str, nn.Parameter]]] = {
            "head": [("head." + n, p) for n, p in full_model.head.named_parameters()]
        }
        for _, p in groups["head"]:
            p.requires_grad_(True)

        lora_list: list[tuple[str, nn.Parameter]] = []
        base_list: list[tuple[str, nn.Parameter]] = []
        for idx in sorted(lora_set | base_set):
            layer_mod = base_lm.layers[idx]
            for n, p in layer_mod.named_parameters():
                is_lora = bool(improve_lora._adapter_parameter(n))
                full_key = f"layers.{idx}.{n}"
                if is_lora and idx in lora_set:
                    p.requires_grad_(True)
                    lora_list.append((full_key, p))
                elif (not is_lora) and idx in base_set:
                    p.requires_grad_(True)
                    base_list.append((full_key, p))
        if lora_list:
            groups["lora"] = lora_list
        if base_list:
            groups["base_layers"] = base_list

        total_trainable = sum(p.numel() for items in groups.values() for _, p in items)
        if total_trainable != self.spec["expected_params"]:
            raise ValueError(
                f"{arm} trainable param count {total_trainable} != expected {self.spec['expected_params']}"
            )

        self.tail = PrefixTail(base_lm, full_model.head, start_layer=start_layer).to(device=device)
        self.module = self.tail

        # Snapshot every frozen parameter left inside PrefixTail (layers[start_layer..23] frozen weights + norm)
        for n, p in self.tail.named_parameters():
            if not p.requires_grad:
                self.frozen_snapshot[n] = p.detach().cpu().clone()

        del tok, full_model
        improve_lora._free_cuda()

        self.groups = groups
        self.group_names = list(groups.keys())
        lr_map = {**self.spec["default_lrs"], **(lr_overrides or {})}
        self.base_lrs = [float(lr_map[g]) for g in self.group_names]
        self.all_trainable = [p for g in self.group_names for _, p in self.groups[g]]
        self.init_params_by_group = {
            g: [p.detach().cpu().clone() for _, p in self.groups[g]] for g in self.group_names
        }
        self.param_manifest = {
            "arm": arm,
            "total_trainable_parameters": total_trainable,
            "expected_trainable_parameters": self.spec["expected_params"],
            "matches_expected": True,
            "effective_base_lrs": lr_map,
            "groups": {
                g: {"count": sum(p.numel() for _, p in self.groups[g]), "tensor_count": len(self.groups[g])}
                for g in self.group_names
            },
        }

    def make_optimizer(self) -> torch.optim.AdamW:
        pgs = [
            {"params": [p for _, p in self.groups[g]], "lr": self.base_lrs[i], "group_name": g}
            for i, g in enumerate(self.group_names)
        ]
        return torch.optim.AdamW(pgs, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)

    def verify_frozen_unchanged(self) -> bool:
        if self.legacy_runner is not None:
            return self.legacy_runner.verify_frozen_unchanged()
        assert self.tail is not None
        for n, p in self.tail.named_parameters():
            if n in self.frozen_snapshot:
                if p.requires_grad or p.grad is not None:
                    raise RuntimeError(f"{self.arm} frozen parameter acquired grad: {n}")
                if not torch.equal(p.detach().cpu(), self.frozen_snapshot[n]):
                    raise RuntimeError(f"{self.arm} frozen parameter mutated: {n}")
        return True

    def forward_cached(
        self,
        cache: FullSequenceCache | Pre20Cache,
        indices: list[int],
    ) -> list[torch.Tensor]:
        if self.legacy_runner is not None:
            assert isinstance(cache, FullSequenceCache)
            logits, _ = self.legacy_runner.forward_cached(cache, indices, return_h1_components=False)
            return logits
        if isinstance(cache, Pre20Cache):
            h_in, pos_pad, att_pad, dec_idx, opt_idx = cache.load_pre20_batch(indices, self.device)
        else:
            h_in, pos_pad, att_pad, dec_idx, opt_idx = cache.load_u1_batch(indices, self.device)
        return self.module(h_in, pos_pad, att_pad, dec_idx, opt_idx)

    @torch.no_grad()
    def predict_cached(
        self,
        cache: FullSequenceCache | Pre20Cache,
        rows: list[dict],
        row_indices: list[int] | None = None,
        batch_size: int = 16,
        *,
        run_id: str,
        dataset_id: str,
        checkpoint_id: str,
        split_name: str,
    ) -> list[dict[str, Any]]:
        if self.legacy_runner is not None:
            assert isinstance(cache, FullSequenceCache)
            return self.legacy_runner.predict_cached(
                cache,
                rows,
                row_indices,
                batch_size=batch_size,
                run_id=run_id,
                dataset_id=dataset_id,
                checkpoint_id=checkpoint_id,
                split_name=split_name,
            )
        self.module.eval()
        indices = list(range(len(rows))) if row_indices is None else list(row_indices)
        preds = []
        for start in range(0, len(indices), batch_size):
            sub_idx = indices[start : start + batch_size]
            sub_rows = [rows[start + j] for j in range(len(sub_idx))]
            logits = self.forward_cached(cache, sub_idx)
            for row, z in zip(sub_rows, logits, strict=True):
                z_f = z.float().cpu()
                probs = z_f.softmax(-1).tolist()
                moves = row["valid_moves"]
                if len(probs) != len(moves) or not all(math.isfinite(p) for p in probs):
                    raise ValueError(f"Nonfinite/invalid probs on row {row.get('row_id')}")
                pred_act = moves[max(range(len(probs)), key=probs.__getitem__)]
                preds.append(
                    {
                        "schema_version": 1,
                        "run_id": run_id,
                        "arm": self.arm,
                        "dataset_id": dataset_id,
                        "train_seed": self.train_seed,
                        "checkpoint_id": checkpoint_id,
                        "split": split_name,
                        "row_id": row["row_id"],
                        "valid_moves": moves,
                        "probabilities": probs,
                        "predicted_action": pred_act,
                        "logits": [float(v) for v in z_f.tolist()],
                    }
                )
        return preds

    def trainable_state_dict(self) -> dict[str, Any]:
        if self.legacy_runner is not None:
            return self.legacy_runner.trainable_state_dict()
        assert self.tail is not None
        head_st = {k: v.detach().cpu().clone() for k, v in self.tail.head.state_dict().items()}
        layer_st: dict[str, torch.Tensor] = {}
        for g in self.group_names:
            if g == "head":
                continue
            for full_key, p in self.groups[g]:
                layer_st[full_key] = p.detach().cpu().clone()
        return {"head": head_st, "layer_deltas": layer_st}

    def load_trainable_state_dict(self, state: dict[str, Any]) -> None:
        if self.legacy_runner is not None:
            self.legacy_runner.load_trainable_state_dict(state)
            return
        assert self.tail is not None
        self.tail.head.load_state_dict(state["head"], strict=True)
        param_map = {k: p for g in self.group_names if g != "head" for k, p in self.groups[g]}
        saved_deltas = state["layer_deltas"]
        if set(saved_deltas.keys()) != set(param_map.keys()):
            raise ValueError(f"{self.arm} recovery delta keys mismatch")
        with torch.no_grad():
            for k, p in param_map.items():
                p.copy_(saved_deltas[k].to(device=p.device, dtype=p.dtype))

    def save_checkpoint(self, folder: Path, extra_meta: dict[str, Any]) -> dict[str, Any]:
        if self.legacy_runner is not None:
            return self.legacy_runner.save_checkpoint(folder, extra_meta)
        st = self.trainable_state_dict()
        return save_flex_checkpoint(
            folder,
            self.arm,
            self.meta,
            self.s0_dir,
            head_state=st["head"],
            layer_deltas=st["layer_deltas"],
            lora_layers=self.spec["lora_layers"],
            base_layers=self.spec["base_layers"],
            extra_meta=extra_meta,
        )


def verify_flex_independent_reload_full512(
    *,
    base_dir: Path,
    ckpt_dir: Path,
    dev_full_rows: list[dict],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
    rows_limit: int | None = None,
) -> dict[str, Any]:
    """Independently reload any Phase-2 checkpoint and verify prob/argmax parity against cached eval predictions."""
    eval_rows = dev_full_rows if rows_limit is None else dev_full_rows[:rows_limit]
    cached_preds = read(cached_preds_path)[: len(eval_rows)]

    t0 = time.perf_counter()
    reloaded = load_flex_checkpoint(base_dir, ckpt_dir, device="cuda")
    load_sec = time.perf_counter() - t0
    try:
        t1 = time.perf_counter()
        live_preds = reloaded.predict_rows(eval_rows, batch_size=8, return_components=(reloaded.arm == "H1"))
        eval_sec = time.perf_counter() - t1
    finally:
        arm = reloaded.arm
        reloaded.close()

    diffs = []
    flips = []
    res_rms_sq = 0.0
    res_cnt = 0
    for row, lp, cp in zip(eval_rows, live_preds, cached_preds, strict=True):
        d = max(abs(a - b) for a, b in zip(lp["probabilities"], cp["probabilities"], strict=True))
        diffs.append(d)
        if lp["predicted"] != cp["predicted_action"]:
            flips.append(row["row_id"])
        if arm == "H1" and "residual_logits" in lp:
            for v in lp["residual_logits"]:
                res_rms_sq += v * v
                res_cnt += 1

    result = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_dir": str(ckpt_dir),
        "arm": arm,
        "n_rows": len(eval_rows),
        "load_seconds": load_sec,
        "eval_seconds": eval_sec,
        "max_abs_prob_diff_vs_cached_training_path": max(diffs),
        "mean_abs_prob_diff_vs_cached_training_path": sum(diffs) / len(diffs),
        "argmax_flips": len(flips),
        "flip_row_ids": flips,
        "h1_reloaded_residual_logit_rms": math.sqrt(res_rms_sq / res_cnt) if res_cnt > 0 else None,
        "passed": max(diffs) <= 1e-4 and len(flips) == 0,
    }
    if arm == "H1" and (result["h1_reloaded_residual_logit_rms"] is None or result["h1_reloaded_residual_logit_rms"] <= 0.0):
        raise RuntimeError(f"H1 independent reload has zero residual logits: {result}")
    if not result["passed"]:
        raise RuntimeError(f"Independent reload parity failed: {result}")

    v = json.loads(validation_json_path.read_text(encoding="utf-8")) if validation_json_path.is_file() else {}
    v["final_independent_reload"] = result
    write(validation_json_path, v)

    if ckpt_manifest_path.is_file():
        cm = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
        for item in cm.get("checkpoints", []):
            if item["checkpoint_id"] == checkpoint_id:
                item["independent_reload_verified"] = True
                item["independent_reload_max_prob_diff"] = result["max_abs_prob_diff_vs_cached_training_path"]
        write(ckpt_manifest_path, cm)
    return result


def lr_multiplier_p2(optimizer_step: int, total_steps: int, schedule: str = "inv_sqrt") -> float:
    if schedule == "inv_sqrt":
        return lr_multiplier(optimizer_step)
    if schedule == "cosine_tail":
        hold_steps = max(1, int(round(0.60 * total_steps)))
        if optimizer_step <= hold_steps or total_steps <= hold_steps:
            return lr_multiplier(optimizer_step)
        base_m = lr_multiplier(hold_steps)
        progress = min(1.0, (optimizer_step - hold_steps) / max(1, total_steps - hold_steps))
        return base_m * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(f"Unknown lr_schedule: {schedule}")


def _run_objective_step_p2(
    runner: FlexArmRunner,
    opt: torch.optim.Optimizer,
    cache: FullSequenceCache | Pre20Cache,
    rows: list[dict],
    group_indices: list[int],
    microbatch: int,
    optimizer_step: int,
    objective_cfg: dict[str, Any],
    s0_head: torch.nn.Module | None,
    *,
    total_steps: int = 1,
    lr_schedule: str = "inv_sqrt",
) -> dict[str, Any]:
    runner.module.train()
    mult = lr_multiplier_p2(optimizer_step, total_steps, lr_schedule)
    current_lrs = _set_optimizer_lrs(opt, runner.base_lrs, mult)
    opt.zero_grad(set_to_none=True)

    stage_weights = objective_cfg.get("stage_weights", {})
    row_weights = [float(stage_weights.get(rows[idx]["stage"], 1.0)) for idx in group_indices]
    total_weight = sum(row_weights)
    if total_weight <= 0.0:
        raise ValueError(f"Non-positive batch stage weight sum: {total_weight}")

    need_s0 = float(objective_cfg.get("s0_kl_weight", 0.0)) != 0.0
    if need_s0 and s0_head is None:
        raise ValueError("s0_head must be provided when s0_kl_weight != 0")

    weighted_loss_sum = 0.0
    unweighted_ce_sum = 0.0
    microsteps = 0
    pre_update_logits: list[list[float]] = []

    cursor = 0
    for start in range(0, len(group_indices), microbatch):
        sub = group_indices[start : start + microbatch]
        sub_weights = row_weights[cursor : cursor + len(sub)]
        cursor += len(sub)
        microsteps += 1

        if need_s0:
            assert s0_head is not None
            with torch.no_grad():
                # s0_head always consumes h_final regardless of tail cache kind!
                s0_feats = cache.load_h0_batch(sub, runner.device)
                s0_probs_list: list[torch.Tensor | None] = [s0_head(q, k).float().softmax(-1) for q, k in s0_feats]
        else:
            s0_probs_list = [None] * len(sub)

        logits = runner.forward_cached(cache, sub)
        losses = []
        for idx, z, w, s0_p in zip(sub, logits, sub_weights, s0_probs_list, strict=True):
            row = rows[idx]
            pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
            l_row = compute_row_objective_p2(z, row, objective_cfg=objective_cfg, s0_probs=s0_p)
            if not bool(torch.isfinite(l_row)):
                raise RuntimeError(f"Nonfinite objective at step {optimizer_step}, row {row['row_id']}")
            losses.append(w * l_row)
            with torch.no_grad():
                unweighted_ce_sum += float(fit.teacher_loss(z.detach().float(), row).item())

        loss_micro = torch.stack(losses).sum() / float(total_weight)
        loss_micro.backward()
        weighted_loss_sum += float(torch.stack([l.detach() for l in losses]).sum().item())

    grad_norms = {g: _group_grad_norm([p for _, p in runner.groups[g]]) for g in runner.group_names}
    total_grad_norm = float(
        torch.nn.utils.clip_grad_norm_(runner.all_trainable, GRAD_CLIP, error_if_nonfinite=True).item()
    )
    opt.step()

    return {
        "optimizer_step": optimizer_step,
        "microsteps": microsteps,
        "batch_rows": len(group_indices),
        "batch_weight_sum": total_weight,
        "weighted_loss_sum": weighted_loss_sum,
        "unweighted_ce_sum": unweighted_ce_sum,
        "lr_multiplier": mult,
        "current_lrs": dict(zip(runner.group_names, current_lrs, strict=True)),
        "grad_norm_total_before_clip": total_grad_norm,
        "grad_norms_by_group": grad_norms,
        "clipped": total_grad_norm > GRAD_CLIP,
        "pre_update_logits": pre_update_logits,
    }


def run_trial_p2(
    *,
    trial_cfg: dict[str, Any],
    run_root: Path,
    run_id: str,
    code_hashes: dict[str, str],
    train_rows: list[dict],
    train_cache: FullSequenceCache | Pre20Cache,
    dev_full_rows: list[dict],
    dev_fast_rows: list[dict],
    dev_fast_indices: list[int],
    dev_full_cache: FullSequenceCache | Pre20Cache,
    dev_hist_rows: list[dict],
    dev_hist_cache: FullSequenceCache | Pre20Cache,
    probe_rows: list[dict],
    probe_orig_indices: list[int],
    s0_refs: dict[str, list[dict]],
    s0_head: torch.nn.Module,
    train_seed: int = TRAIN_SEED,
    short_trial_steps: int | None = None,
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Run one Phase-2 trial from S0 with atomic recovery, extended dev-512 eval, and workbench logging."""
    trial_id = trial_cfg["trial_id"]
    arm = trial_cfg["arm"]
    is_short = short_trial_steps is not None
    target_epochs = 1 if is_short else int(trial_cfg["epochs"])

    trial_dir = run_root / "trials" / trial_id
    pred_dir = trial_dir / "predictions"
    ckpt_dir = trial_dir / "checkpoints"
    trial_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    summary_path = trial_dir / "summary.json"
    if summary_path.is_file() and not is_short:
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "completed":
            print(f"[{trial_id}] Already completed; reusing verified summary.", flush=True)
            return saved

    _check_disk_free(MIN_FREE_BYTES_STOP, f"before trial {trial_id}")

    train_log = trial_dir / "train.jsonl"
    epochs_log = trial_dir / "epochs.jsonl"
    stdout_log = trial_dir / "stdout.log"

    def _log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    runner = FlexArmRunner(
        arm,
        train_seed,
        BASE_DIR,
        S0_DIR,
        "cuda",
        lr_overrides=trial_cfg.get("lr_overrides"),
    )
    opt = runner.make_optimizer()
    micro = EFFECTIVE_BATCH
    updates_per_epoch = short_trial_steps if is_short else (SCALE_N // EFFECTIVE_BATCH)
    total_steps = target_epochs * updates_per_epoch
    lr_schedule = str(trial_cfg.get("lr_schedule", "inv_sqrt"))
    trial_label = safe_trial_label(arm, trial_id, train_seed)

    cfg_path = trial_dir / "resolved-config.json"
    if cfg_path.is_file() and not is_short:
        resolved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        resolved_cfg = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "trial_id": trial_id,
            "trial_label": trial_label,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "scale_n": SCALE_N,
            "train_seed": train_seed,
            "is_short_trial": is_short,
            "short_trial_steps": short_trial_steps,
            "created_at": now_iso(),
            "objective": trial_cfg,
            "optimization": {
                "optimizer": "AdamW",
                "betas": list(BETAS),
                "eps": EPS,
                "weight_decay": WEIGHT_DECAY,
                "base_lrs": dict(zip(runner.group_names, runner.base_lrs, strict=True)),
                "lr_schedule": lr_schedule,
                "lr_multiplier_formula": "max(0.1, min(1.0, sqrt(1250/t)))" if lr_schedule == "inv_sqrt" else "inv_sqrt(0.6T)+cosine_tail(0.05)",
                "effective_batch_size": EFFECTIVE_BATCH,
                "preferred_microbatch": EFFECTIVE_BATCH,
                "gradient_clip_norm": GRAD_CLIP,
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
            "parameter_manifest": runner.param_manifest,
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
    prev_full_preds: list[dict] = s0_refs["dev_full"]
    resumed_ep_loss_sum = 0.0
    resumed_ep_weight_sum = 0.0
    resumed_ep_seen = 0
    oom_events: list[dict[str, Any]] = []

    if rec_ptr_path.is_file() and not is_short:
        ptr = json.loads(rec_ptr_path.read_text(encoding="utf-8"))
        slot_path = ckpt_dir / ptr["file"]
        if digest(slot_path) != ptr["sha256"]:
            raise RuntimeError(f"{trial_id} recovery SHA-256 mismatch: {slot_path}")
        pl = torch.load(slot_path, map_location="cpu", weights_only=False)
        if pl["config_sha256"] != config_sha or pl["trial_id"] != trial_id:
            raise RuntimeError(f"{trial_id} recovery config mismatch")
        runner.load_trainable_state_dict(pl["trainable_state"])
        opt.load_state_dict(pl["optimizer_state"])
        _restore_rngs(pl)
        epoch = int(pl["epoch"])
        resume_offset = int(pl["offset"])
        opt_step = int(pl["optimizer_step"])
        examples_seen = int(pl["examples_seen_total"])
        cum_train_sec = float(pl.get("cumulative_train_seconds", 0.0))
        cum_eval_sec = float(pl.get("cumulative_eval_seconds", 0.0))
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
                p512_p = pred_dir / f"dev-full-512-{existing_eps[-1]['checkpoint_id']}.jsonl"
                if p512_p.is_file():
                    prev_full_preds = read(p512_p)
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
        _log(f"[{trial_id}] STARTED ({arm}, params={runner.param_manifest['total_trainable_parameters']}): {trial_cfg['description']}")

    def _save_recovery(
        cur_ep: int,
        cur_off: int,
        step_n: int,
        ex_n: int,
        order_sha: str,
        ep_ls: float,
        ep_ws: float,
        ep_sn: int,
    ) -> str:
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
            "trainable_state": runner.trainable_state_dict(),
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
            {
                "file": slot.name,
                "sha256": digest(slot),
                "epoch": cur_ep,
                "offset": cur_off,
                "optimizer_step": step_n,
                "generation": recovery_gen,
            },
        )
        return slot.name

    while epoch <= target_epochs:
        seq = fit.order(SCALE_N, train_seed, epoch)
        order_sha = identity(seq)
        epoch_end_offset = min(SCALE_N, short_trial_steps * EFFECTIVE_BATCH) if is_short else SCALE_N

        if resume_offset == 0:
            torch.manual_seed(train_seed + epoch)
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

        while offset < epoch_end_offset:
            grp = seq[offset : offset + EFFECTIVE_BATCH]
            opt_step += 1
            epoch_step += 1

            t_st0 = time.perf_counter()
            while True:
                try:
                    st = _run_objective_step_p2(
                        runner,
                        opt,
                        train_cache,
                        train_rows,
                        grp,
                        micro,
                        opt_step,
                        trial_cfg,
                        s0_head,
                        total_steps=total_steps,
                        lr_schedule=lr_schedule,
                    )
                    break
                except torch.OutOfMemoryError:
                    idx_m = MICROBATCH_LADDER.index(micro)
                    if idx_m + 1 >= len(MICROBATCH_LADDER):
                        raise
                    micro = MICROBATCH_LADDER[idx_m + 1]
                    oom_events.append({"epoch": epoch, "step": opt_step, "new_microbatch": micro})
                    _log(f"[{trial_id}] CUDA OOM at step {opt_step}; reducing microbatch to {micro}")
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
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

            if watch is not None:
                super(HeadCapacityWatch, watch).emit_optimizer(
                    trial=trial_label,
                    epoch=epoch,
                    optimizer_step=epoch_step,
                    steps=updates_per_epoch,
                    mean_training_loss=epoch_loss_sum / max(epoch_weight_sum, 1e-12),
                    samples_seen=offset,
                    batch_rows=[train_rows[i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=st["pre_update_logits"],
                )

            if opt_step % 250 == 0 and not is_short:
                last_recovery_file = _save_recovery(
                    epoch, offset, opt_step, examples_seen, order_sha, epoch_loss_sum, epoch_weight_sum, epoch_samples_seen
                )

            is_epoch_end = offset >= epoch_end_offset
            if (opt_step in (1, 2, 3)) or (opt_step % 50 == 0) or is_epoch_end:
                win_sec = time.perf_counter() - win_t0
                deltas = None
                if opt_step in (1, 2, 3) or is_epoch_end:
                    deltas = {
                        g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
                        for g in runner.group_names
                    }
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
                        "clipped": st["clipped"],
                        "nonfinite_count": 0,
                        "param_delta_norms_from_s0": deltas,
                        "window_train_seconds": win_sec,
                        "cumulative_train_seconds": cum_train_sec,
                        "cumulative_eval_seconds": cum_eval_sec,
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                        "actual_microbatch": micro,
                        "latest_recovery_checkpoint": last_recovery_file,
                        "order_sha256": order_sha,
                    },
                )
                win_examples = 0
                win_wsum = 0.0
                win_loss_sum = 0.0
                win_ce_sum = 0.0
                win_t0 = time.perf_counter()

        runner.verify_frozen_unchanged()
        if not is_short:
            last_recovery_file = _save_recovery(epoch + 1, 0, opt_step, examples_seen, order_sha, 0.0, 0.0, 0)

        cid = f"epoch-{epoch:03d}"
        t_ev0 = time.perf_counter()
        full_preds = runner.predict_cached(
            dev_full_cache,
            dev_full_rows,
            None,
            batch_size=16,
            run_id=run_id,
            dataset_id=DATASET_ID,
            checkpoint_id=cid,
            split_name="dev-full-512",
        )
        fast_preds = [full_preds[i] for i in dev_fast_indices]
        probe_preds = runner.predict_cached(
            train_cache,
            probe_rows,
            probe_orig_indices,
            batch_size=16,
            run_id=run_id,
            dataset_id=DATASET_ID,
            checkpoint_id=cid,
            split_name="train-probe-128",
        )
        hist_preds = None
        if epoch == target_epochs:
            hist_preds = runner.predict_cached(
                dev_hist_cache,
                dev_hist_rows,
                None,
                batch_size=16,
                run_id=run_id,
                dataset_id=DATASET_ID,
                checkpoint_id=cid,
                split_name="dev-historical-256",
            )
        torch.cuda.synchronize()
        ev_sec = time.perf_counter() - t_ev0
        cum_eval_sec += ev_sec

        full_m = evaluate_extended_dev512(
            dev_full_rows,
            full_preds,
            ref_preds=s0_refs["dev_full"],
            prev_preds=prev_full_preds,
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        fast_m = evaluate_predictions(
            dev_fast_rows,
            fast_preds,
            ref_predictions=s0_refs["dev_fast"],
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        probe_m = evaluate_predictions(
            probe_rows,
            probe_preds,
            ref_predictions=s0_refs["train_probe"],
            checkpoint_id=cid,
            reference_checkpoint_id="S0",
        )
        hist_m = (
            evaluate_predictions(
                dev_hist_rows,
                hist_preds,
                ref_predictions=s0_refs["dev_hist"],
                checkpoint_id=cid,
                reference_checkpoint_id="S0",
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

        ckpt_info = runner.save_checkpoint(
            ckpt_dir / cid,
            extra_meta={
                "protocol_id": PROTOCOL_ID,
                "run_id": run_id,
                "trial_id": trial_id,
                "train_seed": train_seed,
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
                "arm": arm,
                "trial_id": trial_id,
                "loader_version": ckpt_info["loader_version"],
                "epoch": epoch,
                "optimizer_step": opt_step,
                "examples_seen_total": examples_seen,
                "is_fixed_endpoint": (epoch == target_epochs),
                "total_bytes": ckpt_info["total_bytes"],
                "files_sha256": ckpt_info["files"],
                "independent_reload_verified": False,
            }
        )

        if watch is not None:
            watch.emit(
                "evaluate",
                "running",
                trial=trial_label,
                epoch=epoch,
                dev_loss=float(full_m["all"]["teacher_ce_mean"]),
                dev_best_rate=float(full_m["all"]["best_rate"]),
                stage="dev-full-512",
            )

        deltas_s0 = {
            g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
            for g in runner.group_names
        }
        event_id += 1
        ep_rec = {
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "trial_id": trial_id,
            "attempt_id": attempt_id,
            "arm": arm,
            "dataset_id": DATASET_ID,
            "train_seed": train_seed,
            "timestamp": now_iso(),
            "checkpoint_id": cid,
            "epoch": epoch,
            "optimizer_step": opt_step,
            "examples_seen_total": examples_seen,
            "order_sha256": order_sha,
            "param_delta_norms_from_s0": deltas_s0,
            "dev_full_512": full_m,
            "fast_dev": fast_m,
            "train_probe": probe_m,
            "dev_historical_256": hist_m,
            "eval_seconds": ev_sec,
            "cumulative_train_seconds": cum_train_sec,
            "cumulative_eval_seconds": cum_eval_sec,
        }
        _append_jsonl(epochs_log, ep_rec)
        epoch_records.append(ep_rec)

        d5 = full_m["all"]
        dg = full_m["diagnostics"]
        _log(
            f"[{trial_id}] ep={epoch}/{target_epochs} (step={opt_step}): dev512 cost={d5['mean_cost']:.4f} "
            f"(wrong={dg['wrong_mean_cost']:.4f}, >=0.8={dg['catastrophic_cost_ge_08_count']}, exp={dg['expected_cost_mean']:.4f}) "
            f"sev={d5['severe_count']}/416 hit={d5['best_hits']}/512 ({d5['best_rate']:.3f}) ce={d5['teacher_ce_mean']:.4f} "
            f"| late={full_m['by_stage']['late']['mean_cost']:.4f} s0_src={dg['by_source']['s0']['mean_cost']:.4f} t_src={dg['by_source']['teacher']['mean_cost']:.4f}"
        )
        _check_disk_free(MIN_FREE_BYTES_STOP, f"after {trial_id} epoch {epoch}")
        epoch += 1

    write(
        ckpt_dir / "manifest.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "run_id": run_id,
            "trial_id": trial_id,
            "arm": arm,
            "train_seed": train_seed,
            "checkpoints": ckpt_manifest,
        },
    )

    del opt, runner
    improve_lora._free_cuda()

    best_ep = min(
        epoch_records,
        key=lambda r: (
            r["dev_full_512"]["all"]["mean_cost"],
            r["dev_full_512"]["all"]["severe_count"],
            r["optimizer_step"],
        ),
    )
    endpoint_rec = epoch_records[-1]

    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "completed",
        "is_short_trial": is_short,
        "run_id": run_id,
        "trial_id": trial_id,
        "trial_label": trial_label,
        "phase": trial_cfg.get("phase"),
        "arm": arm,
        "dataset_id": DATASET_ID,
        "train_seed": train_seed,
        "completed_at": now_iso(),
        "config_sha256": config_sha,
        "objective": trial_cfg,
        "completed_epochs": int(endpoint_rec["epoch"]),
        "total_optimizer_updates": opt_step,
        "total_examples_seen": examples_seen,
        "actual_microbatch": micro,
        "oom_events": oom_events,
        "fixed_endpoint_checkpoint": endpoint_rec["checkpoint_id"],
        "fixed_endpoint_dev_full_512": endpoint_rec["dev_full_512"],
        "fixed_endpoint_dev_historical_256": endpoint_rec["dev_historical_256"],
        "supplementary_best_cost_checkpoint": best_ep["checkpoint_id"],
        "supplementary_best_cost_dev_full_512": best_ep["dev_full_512"],
        "timing": {
            "cumulative_train_seconds": cum_train_sec,
            "cumulative_eval_seconds": cum_eval_sec,
        },
        "final_test_seeds_used": 0,
    }
    write(summary_path, summary)
    return summary


def select_phase2a_winner(run_root: Path) -> dict[str, Any]:
    """Rank completed Phase-2A trials by ep4-6 mean dev-512 cost (tie-break ep6 expected_cost) and persist phase2a-winner.json."""
    candidates: list[dict[str, Any]] = []
    for tid in PHASE2A_TRIALS:
        tdir = run_root / "trials" / tid
        sp = tdir / "summary.json"
        ep_log = tdir / "epochs.jsonl"
        if not sp.is_file() or not ep_log.is_file():
            raise RuntimeError(f"Missing Phase-2A summary/epochs: {tdir}")
        s = _strict_parse_json(sp)
        eps = _strict_parse_jsonl(ep_log)
        ep456 = [r["dev_full_512"]["all"]["mean_cost"] for r in eps if int(r["epoch"]) in (4, 5, 6)]
        if len(ep456) != 3:
            raise RuntimeError(f"{tid} missing epochs 4..6 in epochs.jsonl")
        ep6 = next(r for r in eps if int(r["epoch"]) == 6)
        ep456_mean = float(statistics.mean(ep456))
        ep6_exp = float(ep6["dev_full_512"]["diagnostics"]["expected_cost_mean"])
        min_ep_cost = float(min(r["dev_full_512"]["all"]["mean_cost"] for r in eps))
        candidates.append(
            {
                "summary": s,
                "ep456_mean_cost": ep456_mean,
                "ep6_expected_cost": ep6_exp,
                "min_epoch_mean_cost": min_ep_cost,
            }
        )

    if all(c["min_epoch_mean_cost"] >= S0_MEAN_COST_BASELINE for c in candidates):
        raise RuntimeError(
            f"All 3 Phase-2A trials failed to beat S0 ({S0_MEAN_COST_BASELINE:.4f}) at any epoch"
        )

    ordered = sorted(
        candidates,
        key=lambda c: (c["ep456_mean_cost"], c["ep6_expected_cost"]),
    )
    win_entry = ordered[0]
    winner = win_entry["summary"]
    w_obj = winner["objective"]

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "generated_at": now_iso(),
        "selection_criterion": "ep456_mean_cost then ep6_expected_cost",
        "winner_trial_id": winner["trial_id"],
        "winner_ep456_mean_cost": win_entry["ep456_mean_cost"],
        "winner_min_epoch_mean_cost": win_entry["min_epoch_mean_cost"],
        "winner_ep6_expected_cost": win_entry["ep6_expected_cost"],
        "winner_mean_cost": winner["fixed_endpoint_dev_full_512"]["all"]["mean_cost"],
        "winner_severe_count": winner["fixed_endpoint_dev_full_512"]["all"]["severe_count"],
        "winning_objective": {
            "ce_weight": float(w_obj["ce_weight"]),
            "cost_weight": float(w_obj["cost_weight"]),
            "quad_cost_weight": float(w_obj.get("quad_cost_weight", 0.0)),
            "soft_kl_weight": float(w_obj["soft_kl_weight"]),
            "tau": float(w_obj["tau"]),
            "s0_kl_weight": float(w_obj["s0_kl_weight"]),
            "stage_weights": dict(w_obj["stage_weights"]),
        },
        "ranking": [
            {
                "trial_id": c["summary"]["trial_id"],
                "ep456_mean_cost": c["ep456_mean_cost"],
                "min_epoch_mean_cost": c["min_epoch_mean_cost"],
                "ep6_expected_cost": c["ep6_expected_cost"],
                "fixed_endpoint_mean_cost": c["summary"]["fixed_endpoint_dev_full_512"]["all"]["mean_cost"],
                "fixed_endpoint_severe_count": c["summary"]["fixed_endpoint_dev_full_512"]["all"]["severe_count"],
                "catastrophic_ge_08": c["summary"]["fixed_endpoint_dev_full_512"]["diagnostics"]["catastrophic_cost_ge_08_count"],
                "late_cost": c["summary"]["fixed_endpoint_dev_full_512"]["by_stage"]["late"]["mean_cost"],
                "best_hits": c["summary"]["fixed_endpoint_dev_full_512"]["all"]["best_hits"],
                "teacher_ce": c["summary"]["fixed_endpoint_dev_full_512"]["all"]["teacher_ce_mean"],
            }
            for c in ordered
        ],
    }
    write(run_root / "phase2a-winner.json", out)
    return out


def build_phase2b_trials(win_obj: dict[str, Any]) -> list[dict[str, Any]]:
    trials = []
    for spec in PHASE2B_ARCH_SPECS:
        trials.append(
            {
                "trial_id": spec["trial_id"],
                "phase": "phase2b",
                "arm": spec["arm"],
                "epochs": spec["epochs"],
                "lr_schedule": spec.get("lr_schedule", "cosine_tail"),
                "lr_overrides": spec["lr_overrides"],
                "description": spec["description"],
                **deepcopy(win_obj),
            }
        )
    return trials


def select_phase2_finalists(summaries: list[dict[str, Any]], max_finalists: int = 3) -> list[dict[str, Any]]:
    """Select Top 3 Phase-2 finalists with architectural diversity if a non-leader is within 0.005 or beats S0."""
    ordered = sorted(
        summaries,
        key=lambda s: (
            s["fixed_endpoint_dev_full_512"]["all"]["mean_cost"],
            s["fixed_endpoint_dev_full_512"]["all"]["severe_count"],
            s["fixed_endpoint_dev_full_512"]["diagnostics"]["catastrophic_cost_ge_08_count"],
        ),
    )
    if not ordered:
        return []
    leader_cost = ordered[0]["fixed_endpoint_dev_full_512"]["all"]["mean_cost"]
    chosen = [ordered[0]]
    seen_arms = {ordered[0]["arm"]}
    for s in ordered[1:]:
        if len(chosen) >= max_finalists:
            break
        c = s["fixed_endpoint_dev_full_512"]["all"]["mean_cost"]
        if s["arm"] not in seen_arms and (c < S0_MEAN_COST_BASELINE or (c - leader_cost) <= 0.005):
            chosen.append(s)
            seen_arms.add(s["arm"])
    for s in ordered[1:]:
        if len(chosen) >= max_finalists:
            break
        if all(x["trial_id"] != s["trial_id"] for x in chosen):
            chosen.append(s)
    return chosen


def run_phase2_screen(
    *,
    run_root: Path,
    run_id: str,
    parent_root: Path,
    c30_root: Path,
    dev_full_rows: list[dict],
    seed_isolation: dict[str, Any],
    watch: HeadCapacityWatch | None = None,
) -> dict[str, Any]:
    """Select top Phase-2 finalists, independently reload-verify on 512 dev, and play 10-seed screen vs S0."""
    trials_dir = run_root / "trials"
    summaries = []
    if trials_dir.is_dir():
        for sp in sorted(trials_dir.glob("*/summary.json")):
            s = _strict_parse_json(sp)
            if s.get("status") == "completed" and not s.get("is_short_trial"):
                summaries.append(s)
    if not summaries:
        raise RuntimeError("No completed Phase-2 trials found for phase2-screen")

    ordered = sorted(
        summaries,
        key=lambda s: (
            s["fixed_endpoint_dev_full_512"]["all"]["mean_cost"],
            s["fixed_endpoint_dev_full_512"]["all"]["severe_count"],
        ),
    )
    finalists = select_phase2_finalists(ordered, max_finalists=3)

    s0_eps = _verify_and_load_reused_s0_games(c30_root)
    s0_traces = [c30_root / "games" / e["trace_rel"] for e in s0_eps]
    s0_behavior = _compute_trace_behavior(s0_traces)

    games_dir = run_root / "games_phase2"
    moves_dir = games_dir / "moves"
    moves_dir.mkdir(parents=True, exist_ok=True)
    episodes_log = games_dir / "episodes.jsonl"

    stop_map = {"target": "target_2048", "terminal": "natural_terminal", "capped": "cap_5000"}
    gameplay_results: dict[str, Any] = {
        "S0_reused": {
            "reused_from": str(c30_root / "games"),
            "mean_score": float(statistics.mean(e["score"] for e in s0_eps)),
            "median_score": float(statistics.median(e["score"] for e in s0_eps)),
            "tile_reach": {str(t): sum(1 for e in s0_eps if e["max_tile"] >= t) for t in MILESTONE_TILES},
            "behavior": s0_behavior,
        }
    }

    existing_eps: dict[tuple[str, int], dict[str, Any]] = {}
    if episodes_log.is_file():
        for r in _strict_parse_jsonl(episodes_log):
            tp = games_dir / r["trace_rel"]
            if r.get("exception") is None and tp.is_file() and digest(tp) == r.get("trace_sha256"):
                existing_eps[(r["trial_id"], int(r["seed"]))] = r

    for s in finalists:
        tid = s["trial_id"]
        cid = s["fixed_endpoint_checkpoint"]
        trial_dir = run_root / "trials" / tid
        ckpt_dir = trial_dir / "checkpoints" / cid
        val_path = trial_dir / "validation.json"
        cm_path = trial_dir / "checkpoints" / "manifest.json"
        preds_path = trial_dir / "predictions" / f"dev-full-512-{cid}.jsonl"

        cm = _strict_parse_json(cm_path)
        already_rel = any(c["checkpoint_id"] == cid and c.get("independent_reload_verified") for c in cm["checkpoints"])
        if not already_rel:
            if watch is not None:
                watch.emit("evaluate", "running", trial=s["trial_label"], epoch=s["completed_epochs"], stage="independent-reload-512")
            rel_res = verify_flex_independent_reload_full512(
                base_dir=BASE_DIR,
                ckpt_dir=ckpt_dir,
                dev_full_rows=dev_full_rows,
                cached_preds_path=preds_path,
                validation_json_path=val_path,
                ckpt_manifest_path=cm_path,
                checkpoint_id=cid,
            )
            print(f"[{tid}] Independent reload PASSED on 512 dev: max_diff={rel_res['max_abs_prob_diff_vs_cached_training_path']:.2e}, flips={rel_res['argmax_flips']}", flush=True)

        needed = [seed for seed in GAMEPLAY_SCREEN_SEEDS if (tid, seed) not in existing_eps]
        t_arm0 = time.perf_counter()
        if needed:
            if watch is not None:
                watch.emit("gameplay", "running", stage=f"gameplay_{tid}", games=0, total_games=len(GAMEPLAY_SCREEN_SEEDS))
            reloaded = load_flex_checkpoint(BASE_DIR, ckpt_dir, device="cuda")
            try:
                for idx_g, seed in enumerate(needed, start=1):
                    trace_path = moves_dir / f"{tid}_seed_{seed}.jsonl"
                    g = Game.seeded(seed)
                    start_board = nested(g.state)
                    first_reach: dict[str, int | None] = {str(t): None for t in MILESTONE_TILES}
                    t_ep0 = time.perf_counter()
                    infer_sec = 0.0
                    exc_str = None
                    reason = "natural_terminal"
                    with trace_path.open("w", encoding="utf-8", newline="\n") as tf:
                        try:
                            while (sr := game_stop_reason(g, GAME_CAP)) is None:
                                opts = legal(g.state)
                                before = nested(g.state)
                                t_i0 = time.perf_counter()
                                pred = reloaded.predict_rows([{"board": before, "valid_moves": opts}], batch_size=1)[0]
                                torch.cuda.synchronize()
                                infer_sec += time.perf_counter() - t_i0
                                act = pred["predicted"]
                                if act not in opts:
                                    raise RuntimeError(f"Illegal action {act}")
                                after_slide_flat, _ = slide(g.state, act)
                                gained, spawn = g.step(act)
                                cur_max = max(g.state)
                                for t in MILESTONE_TILES:
                                    if cur_max >= t and first_reach[str(t)] is None:
                                        first_reach[str(t)] = g.turn
                                tf.write(
                                    json.dumps(
                                        {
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
                                        },
                                        allow_nan=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                            reason = stop_map[sr]
                        except Exception as exc:
                            exc_str = f"{type(exc).__name__}: {exc}"
                            reason = "exception"
                    ep_rec = {
                        "schema_version": 1,
                        "protocol_id": PROTOCOL_ID,
                        "run_id": run_id,
                        "trial_id": tid,
                        "arm": s["arm"],
                        "checkpoint_id": cid,
                        "seed": seed,
                        "start_board": start_board,
                        "score": g.score,
                        "max_tile": max(g.state),
                        "steps": g.turn,
                        "first_reach_step": first_reach,
                        "stop_reason": reason,
                        "total_seconds": time.perf_counter() - t_ep0,
                        "inference_seconds": infer_sec,
                        "exception": exc_str,
                        "trace_rel": trace_path.relative_to(games_dir).as_posix(),
                        "trace_sha256": digest(trace_path),
                    }
                    _append_jsonl(episodes_log, ep_rec)
                    existing_eps[(tid, seed)] = ep_rec
                    print(f"[phase2-screen {tid} {idx_g}/{len(needed)}] seed={seed}: score={g.score}, tile={max(g.state)}, steps={g.turn}", flush=True)
                    if watch is not None:
                        watch.emit("gameplay", "running", stage=f"gameplay_{tid}", games=idx_g, total_games=len(GAMEPLAY_SCREEN_SEEDS), seed=seed, score=g.score, tile=max(g.state), turn=g.turn)
            finally:
                reloaded.close()

        cand_eps = [existing_eps[(tid, seed)] for seed in GAMEPLAY_SCREEN_SEEDS]
        co = _summarize_cohort(cand_eps, s0_eps, f"{tid}_vs_S0")
        behavior = _compute_trace_behavior([games_dir / e["trace_rel"] for e in cand_eps])
        gameplay_results[tid] = {
            "arm": s["arm"],
            "checkpoint_id": cid,
            "wall_seconds": time.perf_counter() - t_arm0,
            "mean_score": co["cand_mean_score"],
            "median_score": co["cand_median_score"],
            "paired_vs_S0": {
                "wins": co["paired_wins"],
                "losses": co["paired_losses"],
                "ties": co["paired_ties"],
                "mean_diff": co["paired_bootstrap_score_diff"]["mean_diff"],
                "median_diff": co["paired_bootstrap_score_diff"]["median_diff"],
                "ci95_low": co["paired_bootstrap_score_diff"]["ci95_low"],
                "ci95_high": co["paired_bootstrap_score_diff"]["ci95_high"],
                "crosses_zero": co["paired_bootstrap_score_diff"]["crosses_zero"],
            },
            "tile_reach": co["cand_tile_reach"],
            "behavior": behavior,
            "per_seed": co["per_seed"],
        }

    leaderboard = []
    for s in ordered:
        m = s["fixed_endpoint_dev_full_512"]
        dg = m["diagnostics"]
        leaderboard.append(
            {
                "trial_id": s["trial_id"],
                "phase": s.get("phase"),
                "arm": s["arm"],
                "trainable_params": FLEX_ARM_SPECS[s["arm"]]["expected_params"],
                "epochs": s["completed_epochs"],
                "mean_cost": m["all"]["mean_cost"],
                "wrong_mean_cost": dg["wrong_mean_cost"],
                "catastrophic_ge_08": dg["catastrophic_cost_ge_08_count"],
                "expected_cost": dg["expected_cost_mean"],
                "severe": m["all"]["severe_count"],
                "best_hits": m["all"]["best_hits"],
                "best_rate": m["all"]["best_rate"],
                "teacher_ce": m["all"]["teacher_ce_mean"],
                "early_cost": m["by_stage"]["early"]["mean_cost"],
                "middle_cost": m["by_stage"]["middle"]["mean_cost"],
                "late_cost": m["by_stage"]["late"]["mean_cost"],
                "s0_src_cost": dg["by_source"]["s0"]["mean_cost"],
                "teacher_src_cost": dg["by_source"]["teacher"]["mean_cost"],
                "hist256_cost": s["fixed_endpoint_dev_historical_256"]["all"]["mean_cost"],
                "hist256_severe": s["fixed_endpoint_dev_historical_256"]["all"]["severe_count"],
                "train_seconds": s["timing"]["cumulative_train_seconds"],
                "best_epoch_within_run": s["supplementary_best_cost_checkpoint"],
                "best_epoch_mean_cost": s["supplementary_best_cost_dev_full_512"]["all"]["mean_cost"],
            }
        )

    out = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "run_id": run_id,
        "generated_at": now_iso(),
        "s0_baseline_mean_cost": S0_MEAN_COST_BASELINE,
        "selected_for_screen": [s["trial_id"] for s in finalists],
        "leaderboard": leaderboard,
        "gameplay_10_vs_s0": gameplay_results,
        "seed_isolation": seed_isolation,
        "final_test_seeds_used": 0,
    }
    write(run_root / "phase2-summary.json", out)
    return out


def _pick_caches_for_arm(
    arm: str,
    full_caches: dict[str, FullSequenceCache],
    pre20_caches: dict[str, Pre20Cache] | None,
) -> tuple[FullSequenceCache | Pre20Cache, FullSequenceCache | Pre20Cache, FullSequenceCache | Pre20Cache]:
    if FLEX_ARM_SPECS[arm]["cache_kind"] == "pre20":
        if pre20_caches is None:
            raise RuntimeError(f"Arm {arm} requires Pre20Cache")
        return pre20_caches["train"], pre20_caches["dev_full"], pre20_caches["dev_hist"]
    return full_caches["train"], full_caches["dev_full"], full_caches["dev_hist"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--parent-root", type=Path, default=DEFAULT_PARENT_ROOT)
    parser.add_argument("--c30-root", type=Path, default=DEFAULT_CONTINUE30_ROOT)
    parser.add_argument("--stage", choices=("phase2a", "phase2b", "phase2-screen", "all"), default="all")
    parser.add_argument("--phase2b-trials", type=str, default=None, help="Optional comma-separated Phase-2B trial_ids")
    parser.add_argument("--short-trial", action="store_true")
    parser.add_argument("--short-trial-steps", type=int, default=3)
    args = parser.parse_args(argv)

    run_root = args.run_root.resolve()
    parent_root = args.parent_root.resolve()
    c30_root = args.c30_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "data").mkdir(parents=True, exist_ok=True)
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
            " ".join([sys.executable, "-m", "kev2048_release.head_capacity.explore_8h_p2", *(argv if argv is not None else sys.argv[1:])]),
        )

        seed_iso = _verify_seed_isolation(
            parent_root,
            GAMEPLAY_SCREEN_SEEDS,
            "e42cf2e5a4d946c0b057304b97a8d2405a494cbcce1d8d4ef652001c889b932d",
        )
        if not (run_root / "phase0-diagnosis.json").is_file():
            _record_phase0_diagnosis(parent_root, c30_root, run_root)

        parent_manifest = _strict_parse_json(parent_root / "data" / "manifest.json")
        tpl_like = {
            "data": {
                "cache_root": ".cache/head-capacity-features",
                "train_sha256": parent_manifest["files_sha256"]["train-20000.jsonl"],
                "full_dev_sha256": parent_manifest["files_sha256"]["dev-full-512.jsonl"],
                "historical_dev_sha256": parent_manifest["files_sha256"]["dev-historical-256.jsonl"],
                "cache_keys": {
                    "train": "505cebb5d3939815c7ab802cdc4fe5b019ce53e650f9e0fb4f251a37e6b96df8",
                    "dev_full": "25b103e39bd87ebb10f6390c3ad96d032d33e66260732e01193a5a989850e2a5",
                    "dev_hist": "627d29e734323ef5fdc243c83c2df76a54e4a744759118f27bfe239a2de691ea",
                },
            }
        }
        train_rows = read(parent_root / "data" / "train-20000.jsonl")
        dev_full_rows = read(parent_root / "data" / "dev-full-512.jsonl")
        dev_fast_rows = read(parent_root / "data" / "dev-fast-128.jsonl")
        dev_hist_rows = read(parent_root / "data" / "dev-historical-256.jsonl")
        probe_rows = read(parent_root / "data" / "train-probe-128.jsonl")
        dev_fast_indices = parent_manifest["nested_membership_verified"]["dev_fast_128_indices_in_512"]
        probe_orig_indices = [int(r["orig_train_index"]) for r in probe_rows]
        s0_refs = {
            "dev_full": read(parent_root / "s0-dev-full-512-preds.jsonl"),
            "dev_fast": read(parent_root / "s0-dev-fast-128-preds.jsonl"),
            "dev_hist": read(parent_root / "s0-dev-historical-256-preds.jsonl"),
            "train_probe": read(parent_root / "s0-train-probe-128-preds.jsonl"),
        }

        full_caches, cache_summary = _open_verified_caches(tpl_like, parent_root, watch=watch)
        write(run_root / "cache-reuse-summary.json", cache_summary)
        pre20_caches: dict[str, Pre20Cache] = {}

        try:
            s0_head = _build_and_verify_s0_head(full_caches["dev_full"], dev_full_rows, s0_refs["dev_full"])

            if args.short_trial:
                st_summary = run_trial_p2(
                    trial_cfg=SHORT_TRIAL_SPEC,
                    run_root=run_root,
                    run_id=run_id,
                    code_hashes=code_hashes,
                    train_rows=train_rows,
                    train_cache=full_caches["train"],
                    dev_full_rows=dev_full_rows,
                    dev_fast_rows=dev_fast_rows,
                    dev_fast_indices=dev_fast_indices,
                    dev_full_cache=full_caches["dev_full"],
                    dev_hist_rows=dev_hist_rows,
                    dev_hist_cache=full_caches["dev_hist"],
                    probe_rows=probe_rows,
                    probe_orig_indices=probe_orig_indices,
                    s0_refs=s0_refs,
                    s0_head=s0_head,
                    short_trial_steps=args.short_trial_steps,
                    watch=watch,
                )
                tid = SHORT_TRIAL_SPEC["trial_id"]
                cid = st_summary["fixed_endpoint_checkpoint"]
                rel = verify_flex_independent_reload_full512(
                    base_dir=BASE_DIR,
                    ckpt_dir=run_root / "trials" / tid / "checkpoints" / cid,
                    dev_full_rows=dev_full_rows,
                    cached_preds_path=run_root / "trials" / tid / "predictions" / f"dev-full-512-{cid}.jsonl",
                    validation_json_path=run_root / "trials" / tid / "validation.json",
                    ckpt_manifest_path=run_root / "trials" / tid / "checkpoints" / "manifest.json",
                    checkpoint_id=cid,
                    rows_limit=32,
                )
                print(f"[SHORT TRIAL] independent reload (32 rows): max_diff={rel['max_abs_prob_diff_vs_cached_training_path']:.2e}, flips={rel['argmax_flips']}", flush=True)
                write_artifacts_sha256(run_root)
                return

            if args.stage in ("phase2a", "all"):
                for tid, cfg in PHASE2A_TRIALS.items():
                    run_trial_p2(
                        trial_cfg=cfg,
                        run_root=run_root,
                        run_id=run_id,
                        code_hashes=code_hashes,
                        train_rows=train_rows,
                        train_cache=full_caches["train"],
                        dev_full_rows=dev_full_rows,
                        dev_fast_rows=dev_fast_rows,
                        dev_fast_indices=dev_fast_indices,
                        dev_full_cache=full_caches["dev_full"],
                        dev_hist_rows=dev_hist_rows,
                        dev_hist_cache=full_caches["dev_hist"],
                        probe_rows=probe_rows,
                        probe_orig_indices=probe_orig_indices,
                        s0_refs=s0_refs,
                        s0_head=s0_head,
                        watch=watch,
                    )
                p2a_win = select_phase2a_winner(run_root)
                print(f"[Phase 2A Winner] {p2a_win['winner_trial_id']} mean_cost={p2a_win['winner_mean_cost']:.4f} sev={p2a_win['winner_severe_count']}", flush=True)

            if args.stage in ("phase2b", "all"):
                win_path = run_root / "phase2a-winner.json"
                if not win_path.is_file():
                    p2a_win = select_phase2a_winner(run_root)
                else:
                    p2a_win = _strict_parse_json(win_path)
                p2b_trials = build_phase2b_trials(p2a_win["winning_objective"])
                if args.phase2b_trials:
                    wanted = {t.strip() for t in args.phase2b_trials.split(",") if t.strip()}
                    p2b_trials = [t for t in p2b_trials if t["trial_id"] in wanted]

                needs_pre20 = any(FLEX_ARM_SPECS[t["arm"]]["cache_kind"] == "pre20" for t in p2b_trials)
                pre20_built_meta: dict[str, Any] = {}
                for cfg in p2b_trials:
                    if FLEX_ARM_SPECS[cfg["arm"]]["cache_kind"] == "pre20" and not pre20_caches and needs_pre20:
                        for split_k, rows_obj, sha_k in (
                            ("dev_full", dev_full_rows, tpl_like["data"]["full_dev_sha256"]),
                            ("dev_hist", dev_hist_rows, tpl_like["data"]["historical_dev_sha256"]),
                            ("train", train_rows, tpl_like["data"]["train_sha256"]),
                        ):
                            c_obj, c_info = build_or_load_pre20_cache(
                                PRE20_CACHE_ROOT,
                                split_k,
                                rows_obj,
                                sha_k,
                                full_cache=full_caches[split_k],
                                base_dir=BASE_DIR,
                                adapter_dir=S0_DIR,
                                encode_batch=8,
                                watch=watch,
                            )
                            pre20_caches[split_k] = c_obj
                            pre20_built_meta[split_k] = c_info
                        parity = verify_pre20_cache_parity(pre20_caches["dev_full"], dev_full_rows, s0_refs["dev_full"], n_rows=8)
                        pre20_built_meta["parity_8rows"] = parity
                        write(run_root / "pre20-cache-summary.json", pre20_built_meta)
                        print(f"[Pre20Cache] Verified 8-row parity: max_diff={parity['max_abs_prob_diff']:.2e}, flips={parity['argmax_flips']}", flush=True)

                    tr_c, df_c, dh_c = _pick_caches_for_arm(cfg["arm"], full_caches, pre20_caches)
                    run_trial_p2(
                        trial_cfg=cfg,
                        run_root=run_root,
                        run_id=run_id,
                        code_hashes=code_hashes,
                        train_rows=train_rows,
                        train_cache=tr_c,
                        dev_full_rows=dev_full_rows,
                        dev_fast_rows=dev_fast_rows,
                        dev_fast_indices=dev_fast_indices,
                        dev_full_cache=df_c,
                        dev_hist_rows=dev_hist_rows,
                        dev_hist_cache=dh_c,
                        probe_rows=probe_rows,
                        probe_orig_indices=probe_orig_indices,
                        s0_refs=s0_refs,
                        s0_head=s0_head,
                        watch=watch,
                    )
        finally:
            for c in pre20_caches.values():
                c.close()
            for c in full_caches.values():
                c.close()

        if args.stage in ("phase2-screen", "all"):
            run_phase2_screen(
                run_root=run_root,
                run_id=run_id,
                parent_root=parent_root,
                c30_root=c30_root,
                dev_full_rows=dev_full_rows,
                seed_isolation=seed_iso,
                watch=watch,
            )

        write_artifacts_sha256(run_root)


if __name__ == "__main__":
    main()
