"""Training, validation, benchmarking, checkpointing, and evaluation engine for H0, H1, U1."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from typing import Any

import numpy as np
import torch

from .. import improve_lora, native, round21_lora_fit as fit
from ..data import digest, read, write
from ..preparation import identity
from .cache import FullSequenceCache, build_or_load_cache, encode_batch_dual
from .decisions import (
    RULE_VERSION,
    decide_after_epoch5,
    decide_after_epoch10,
    lr_multiplier,
    select_best_candidate,
)
from .metrics import evaluate_predictions
from .models import (
    H1_ARCH_CONFIG,
    LOADER_VERSION,
    EnhancedPointerHead,
    Layer23Tail,
    configure_u1_trainable,
    frozen_parameter_digest,
    get_base_lm,
    layer23_base_state_dict,
    layer23_lora_named_parameters,
    layer23_original_named_parameters,
    live_full_hidden,
    load_arm_checkpoint,
    load_unmerged_s0,
    pad_hidden_batch,
    parameter_manifest,
    save_arm_checkpoint,
)


ARM_LRS = {
    "H0": {"head": 2e-5},
    "H1": {"head": 2e-5, "new_branch": 1e-4},
    "U1": {"head": 2e-5, "layer23_base": 2e-6},
}
EFFECTIVE_BATCH = 16
MICROBATCH_LADDER = (16, 8, 4)
WEIGHT_DECAY = 0.02
BETAS = (0.9, 0.999)
EPS = 1e-8
GRAD_CLIP = 1.0
NEW_BRANCH_INIT_OFFSET = 10000
COMMON_EXPOSURE_STEP = 1250


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _rss_bytes() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
    except Exception:
        return None
    return None


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _win_replace(src: Path, dst: Path) -> None:
    for delay in (0.05, 0.1, 0.25, 0.5, 1.0):
        try:
            src.replace(dst)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    src.replace(dst)


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    _win_replace(tmp, path)


def _atomic_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    _win_replace(tmp, path)


def _group_grad_norm(params: list[torch.nn.Parameter]) -> float:
    norms = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.stack(norms).norm().item())


def _group_delta_norm(params: list[torch.nn.Parameter], init_tensors: list[torch.Tensor]) -> float:
    sq = 0.0
    for p, p0 in zip(params, init_tensors, strict=True):
        diff = p.detach().float() - p0.to(device=p.device, dtype=torch.float32)
        sq += float((diff * diff).sum().item())
    return math.sqrt(sq)


def _set_optimizer_lrs(opt: torch.optim.Optimizer, base_lrs: list[float], mult: float) -> list[float]:
    actual = []
    for pg, base_lr in zip(opt.param_groups, base_lrs, strict=True):
        lr = base_lr * mult
        pg["lr"] = lr
        actual.append(lr)
    return actual


class ArmRunner:
    """Encapsulates trainable module, parameter groups, forward, prediction, and state snapshotting."""

    def __init__(self, arm: str, train_seed: int, base_dir: Path, s0_dir: Path, device: str = "cuda"):
        self.arm = arm
        self.train_seed = train_seed
        self.base_dir = base_dir.resolve()
        self.s0_dir = s0_dir.resolve()
        self.device = device

        from kev.checkpoint import read_meta
        from kev.model import PointerHead

        self.meta = read_meta(str(self.s0_dir))
        self.s0_head_state = {k: v.detach().cpu().clone() for k, v in self.meta.head.items()}
        self.backbone_unloaded = False
        self.u1_tail: Layer23Tail | None = None
        self.u1_frozen_l23_lora_init: dict[str, torch.Tensor] | None = None
        self.u1_frozen_norm_init: torch.Tensor | None = None

        if arm == "H0":
            self.module = PointerHead(1024, 256).to(device=device, dtype=torch.float32)
            self.module.load_state_dict(self.s0_head_state)
            self.module.temperature = 1.0
            self.backbone_unloaded = True
            self.groups = {
                "head": [("head." + n, p) for n, p in self.module.named_parameters()],
            }
        elif arm == "H1":
            base_h = PointerHead(1024, 256).to(device=device, dtype=torch.float32)
            base_h.load_state_dict(self.s0_head_state)
            base_h.temperature = 1.0
            self.module = EnhancedPointerHead(
                base_head=base_h,
                init_seed=train_seed + NEW_BRANCH_INIT_OFFSET,
                input_width=1024,
                width=512,
                nhead=8,
                ffn_width=2048,
                layer_norm_eps=1e-5,
            ).to(device=device, dtype=torch.float32)
            self.backbone_unloaded = True
            self.groups = {
                "head": [("head.base_head." + n, p) for n, p in self.module.base_head.named_parameters()],
                "new_branch": [
                    *[(f"head.proj.{n}", p) for n, p in self.module.proj.named_parameters()],
                    *[(f"head.encoder_layer.{n}", p) for n, p in self.module.encoder_layer.named_parameters()],
                    *[(f"head.norm.{n}", p) for n, p in self.module.norm.named_parameters()],
                    *[(f"head.out_proj.{n}", p) for n, p in self.module.out_proj.named_parameters()],
                ],
            }
        elif arm == "U1":
            tok, full_model, _ = load_unmerged_s0(self.base_dir, self.s0_dir, device=device)
            head_named, l23_named = configure_u1_trainable(full_model)
            base_lm = get_base_lm(full_model)
            # Extract ONLY layer 23, rotary_emb, norm, config, and head; drop layers 0..22 & embeddings to save VRAM!
            self.u1_tail = Layer23Tail(base_lm, full_model.head).to(device=device)
            self.u1_frozen_l23_lora_init = {
                n: p.detach().cpu().clone()
                for n, p in self.u1_tail.layer23.named_parameters()
                if improve_lora._adapter_parameter(n)
            }
            self.u1_frozen_norm_init = self.u1_tail.norm.weight.detach().cpu().clone()
            self.module = self.u1_tail
            self.groups = {
                "head": head_named,
                "layer23_base": l23_named,
            }
            # Free layers 0..22 & embed_tokens immediately
            del tok, full_model
            improve_lora._free_cuda()
            self.backbone_unloaded = True  # prefix layers 0..22 unloaded
        else:
            raise ValueError(f"Unknown arm: {arm}")

        self.param_manifest = parameter_manifest(arm, self.groups)
        self.init_params_by_group = {
            g: [p.detach().cpu().clone() for _, p in items] for g, items in self.groups.items()
        }
        self.all_trainable = [p for items in self.groups.values() for _, p in items]
        self.base_lrs = [ARM_LRS[arm][g] for g in self.groups]
        self.group_names = list(self.groups.keys())

    def make_optimizer(self) -> torch.optim.AdamW:
        pgs = [
            {"params": [p for _, p in self.groups[g]], "lr": ARM_LRS[self.arm][g], "group_name": g}
            for g in self.group_names
        ]
        return torch.optim.AdamW(pgs, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)

    def reset_to_init(self) -> None:
        with torch.no_grad():
            for g, items in self.groups.items():
                for (_, p), p0 in zip(items, self.init_params_by_group[g], strict=True):
                    p.copy_(p0.to(device=p.device, dtype=p.dtype))

    def verify_frozen_unchanged(self) -> bool:
        if self.arm == "U1":
            assert self.u1_tail is not None
            for n, p in self.u1_tail.layer23.named_parameters():
                if improve_lora._adapter_parameter(n):
                    if p.requires_grad or p.grad is not None:
                        raise RuntimeError(f"U1 frozen layer-23 LoRA acquired grad: {n}")
                    if not torch.equal(p.detach().cpu(), self.u1_frozen_l23_lora_init[n]):
                        raise RuntimeError(f"U1 frozen layer-23 LoRA weight mutated: {n}")
            if self.u1_tail.norm.weight.requires_grad or self.u1_tail.norm.weight.grad is not None:
                raise RuntimeError("U1 frozen outer norm acquired grad")
            if not torch.equal(self.u1_tail.norm.weight.detach().cpu(), self.u1_frozen_norm_init):
                raise RuntimeError("U1 frozen outer norm mutated")
        return True

    def forward_cached(
        self, cache: FullSequenceCache, indices: list[int], return_h1_components: bool = False
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        extra: dict[str, Any] = {}
        if self.arm == "H0":
            feats = cache.load_h0_batch(indices, self.device)
            logits = [self.module(q, k) for q, k in feats]
            return logits, extra
        if self.arm == "H1":
            h_pad, lengths, dec_idx, opt_idx = cache.load_h1_batch(indices, self.device)
            if return_h1_components:
                final_z, base_z, res_z = self.module.forward_components(h_pad, lengths, dec_idx, opt_idx)
                extra["base_logits"] = base_z
                extra["residual_logits"] = res_z
                return final_z, extra
            logits = self.module(h_pad, lengths, dec_idx, opt_idx)
            return logits, extra
        if self.arm == "U1":
            h_pre, pos_pad, att_pad, dec_idx, opt_idx = cache.load_u1_batch(indices, self.device)
            logits = self.module(h_pre, pos_pad, att_pad, dec_idx, opt_idx)
            return logits, extra
        raise ValueError(self.arm)

    @torch.no_grad()
    def predict_cached(
        self,
        cache: FullSequenceCache,
        rows: list[dict],
        row_indices: list[int] | None = None,
        batch_size: int = 16,
        *,
        run_id: str,
        dataset_id: str,
        checkpoint_id: str,
        split_name: str,
        include_h1_components: bool = False,
    ) -> list[dict[str, Any]]:
        self.module.eval()
        indices = list(range(len(rows))) if row_indices is None else list(row_indices)
        preds = []
        for start in range(0, len(indices), batch_size):
            sub_idx = indices[start : start + batch_size]
            sub_rows = [rows[start + j] for j in range(len(sub_idx))]
            logits, extra = self.forward_cached(cache, sub_idx, return_h1_components=(self.arm == "H1" and include_h1_components))
            for j, (row, z) in enumerate(zip(sub_rows, logits, strict=True)):
                z_f = z.float().cpu()
                probs = z_f.softmax(-1).tolist()
                moves = row["valid_moves"]
                if len(probs) != len(moves) or not all(math.isfinite(p) for p in probs):
                    raise ValueError(f"Nonfinite/invalid probs on row {row.get('row_id')}")
                pred_act = moves[max(range(len(probs)), key=probs.__getitem__)]
                rec: dict[str, Any] = {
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
                if self.arm == "H1" and include_h1_components:
                    rec["base_logits"] = [float(v) for v in extra["base_logits"][j].float().cpu().tolist()]
                    rec["residual_logits"] = [float(v) for v in extra["residual_logits"][j].float().cpu().tolist()]
                preds.append(rec)
        return preds

    def trainable_state_dict(self) -> dict[str, Any]:
        if self.arm == "H0":
            return {"head": {k: v.detach().cpu().clone() for k, v in self.module.state_dict().items()}}
        if self.arm == "H1":
            return {
                "head": {k: v.detach().cpu().clone() for k, v in self.module.base_head.state_dict().items()},
                "h1_branch": self.module.branch_state_dict(),
            }
        if self.arm == "U1":
            assert self.u1_tail is not None
            return {
                "head": {k: v.detach().cpu().clone() for k, v in self.u1_tail.head.state_dict().items()},
                "layer23_base": {
                    n: p.detach().cpu().clone()
                    for n, p in self.u1_tail.layer23.named_parameters()
                    if not improve_lora._adapter_parameter(n)
                },
            }
        raise ValueError(self.arm)

    def load_trainable_state_dict(self, state: dict[str, Any]) -> None:
        if self.arm == "H0":
            self.module.load_state_dict(state["head"], strict=True)
        elif self.arm == "H1":
            self.module.base_head.load_state_dict(state["head"], strict=True)
            self.module.load_branch_state_dict(state["h1_branch"])
        elif self.arm == "U1":
            assert self.u1_tail is not None
            self.u1_tail.head.load_state_dict(state["head"], strict=True)
            expected = {
                n: p for n, p in self.u1_tail.layer23.named_parameters() if not improve_lora._adapter_parameter(n)
            }
            if set(state["layer23_base"].keys()) != set(expected.keys()):
                raise ValueError("U1 recovery layer23_base keys mismatch")
            with torch.no_grad():
                for n, p in expected.items():
                    p.copy_(state["layer23_base"][n].to(device=p.device, dtype=p.dtype))
        else:
            raise ValueError(self.arm)

    def save_checkpoint(self, folder: Path, extra_meta: dict[str, Any]) -> dict[str, Any]:
        st = self.trainable_state_dict()
        return save_arm_checkpoint(
            folder,
            self.arm,
            self.meta,
            self.s0_dir,
            head_state=st["head"],
            h1_branch_state=st.get("h1_branch"),
            u1_layer23_state=st.get("layer23_base"),
            extra_meta=extra_meta,
        )


def run_step(
    runner: ArmRunner,
    opt: torch.optim.Optimizer,
    cache: FullSequenceCache,
    rows: list[dict],
    group_indices: list[int],
    microbatch: int,
    optimizer_step: int,
) -> dict[str, Any]:
    """Execute one optimizer update (effective batch 16 via microbatch accumulation) in FP32."""
    runner.module.train()
    mult = lr_multiplier(optimizer_step)
    current_lrs = _set_optimizer_lrs(opt, runner.base_lrs, mult)
    opt.zero_grad(set_to_none=True)

    loss_sum = 0.0
    microsteps = 0
    all_tied_count = 0
    nonfinite_count = 0
    base_logit_sq = 0.0
    res_logit_sq = 0.0
    logit_count = 0
    pre_update_logits: list[list[float]] = []

    for start in range(0, len(group_indices), microbatch):
        sub = group_indices[start : start + microbatch]
        microsteps += 1
        logits, extra = runner.forward_cached(cache, sub, return_h1_components=(runner.arm == "H1"))
        losses = []
        for j, (idx, z) in enumerate(zip(sub, logits, strict=True)):
            row = rows[idx]
            if len(row["best_actions"]) == len(row["valid_moves"]):
                all_tied_count += 1
            pre_update_logits.append([float(v) for v in z.detach().float().cpu().tolist()])
            l = fit.teacher_loss(z, row)
            if not bool(torch.isfinite(l)):
                nonfinite_count += 1
                raise RuntimeError(f"Nonfinite teacher loss at step {optimizer_step}, row {row['row_id']}")
            losses.append(l)
            if runner.arm == "H1":
                bz = extra["base_logits"][j].detach().float()
                rz = extra["residual_logits"][j].detach().float()
                base_logit_sq += float((bz * bz).sum().item())
                res_logit_sq += float((rz * rz).sum().item())
                logit_count += bz.numel()

        loss_batch = torch.stack(losses).sum() / float(len(group_indices))
        loss_batch.backward()
        loss_sum += float(torch.stack([l.detach() for l in losses]).sum().item())

    grad_norms = {
        g: _group_grad_norm([p for _, p in runner.groups[g]]) for g in runner.group_names
    }
    total_grad_norm = float(
        torch.nn.utils.clip_grad_norm_(runner.all_trainable, GRAD_CLIP, error_if_nonfinite=True).item()
    )
    clipped = total_grad_norm > GRAD_CLIP

    # Check zero-grad diagnostics
    zero_grad_notes: dict[str, str] = {}
    for g, gn in grad_norms.items():
        if gn == 0.0:
            if all_tied_count == len(group_indices):
                zero_grad_notes[g] = "all_tied_batch"
            elif runner.arm == "H1" and g == "new_branch" and optimizer_step == 1:
                zero_grad_notes[g] = "zero_init_step1"
            else:
                zero_grad_notes[g] = "unexpected_zero_grad"

    opt.step()

    out: dict[str, Any] = {
        "optimizer_step": optimizer_step,
        "microsteps": microsteps,
        "batch_rows": len(group_indices),
        "loss_sum": loss_sum,
        "lr_multiplier": mult,
        "current_lrs": dict(zip(runner.group_names, current_lrs, strict=True)),
        "grad_norm_total_before_clip": total_grad_norm,
        "grad_norms_by_group": grad_norms,
        "clipped": clipped,
        "nonfinite_count": nonfinite_count,
        "all_tied_rows_in_batch": all_tied_count,
        "zero_grad_notes": zero_grad_notes,
        "pre_update_logits": pre_update_logits,
    }
    if runner.arm == "H1" and logit_count > 0:
        base_rms = math.sqrt(base_logit_sq / logit_count)
        res_rms = math.sqrt(res_logit_sq / logit_count)
        out["h1_base_logit_rms"] = base_rms
        out["h1_residual_logit_rms"] = res_rms
        out["h1_residual_to_base_rms_ratio"] = (res_rms / base_rms) if base_rms > 0 else None
    return out


def run_pilot_validation_and_benchmark(
    *,
    arm: str,
    train_seed: int,
    base_dir: Path,
    s0_dir: Path,
    train_rows: list[dict],
    train_cache: FullSequenceCache,
    dev_fast_rows: list[dict],
    dev_cache: FullSequenceCache,
    dev_fast_indices: list[int],
    run_dir: Path,
    run_id: str,
    dataset_id: str,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Run all 6 required pre-training validation checks + warmup/timed training & latency benchmarks."""
    print(f"[{arm}/{dataset_id}] Running pilot validation & benchmark...", flush=True)
    probe_n = 32
    probe_indices = list(range(probe_n))
    probe_rows = [train_rows[i] for i in probe_indices]

    # 1. Legal action & teacher set loss check (including synthetic all-tied check)
    dummy_z = torch.tensor([0.5, -0.3, 1.2], dtype=torch.float32)
    tied_row = {"valid_moves": ["up", "down", "left"], "best_actions": ["up", "down", "left"]}
    tied_loss = float(fit.teacher_loss(dummy_z, tied_row).item())
    if tied_loss != 0.0:
        raise RuntimeError(f"All-tied teacher loss expected 0.0, got {tied_loss}")
    subset_row = {"valid_moves": ["up", "down", "left"], "best_actions": ["up", "left"]}
    probs_sub = dummy_z.softmax(-1)
    expected_sub_loss = float(-math.log(float(probs_sub[0] + probs_sub[2])))
    actual_sub_loss = float(fit.teacher_loss(dummy_z, subset_row).item())
    if abs(expected_sub_loss - actual_sub_loss) > 1e-6:
        raise RuntimeError(f"Best-set CE mismatch: {actual_sub_loss} vs {expected_sub_loss}")

    # Load full live S0 model once for live-vs-cached, batch-vs-single, step-0 parity, and inference latency
    t_load0 = time.perf_counter()
    tok, live_model, _ = load_unmerged_s0(base_dir, s0_dir, "cuda")
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - t_load0

    live_enc_32 = [native.record(tok, live_model, r) for r in probe_rows]
    # Live S0 probabilities at batch=8 and batch=1
    live_s0_b8 = fit.predict(live_model, live_enc_32, probe_rows, 8)
    live_s0_b1 = fit.predict(live_model, live_enc_32, probe_rows, 1)

    # Also measure single-board live inference latency (batch=1, 32 fixed boards from dev-fast)
    lat_rows = dev_fast_rows[:32]
    # Warmup 3 boards
    with torch.no_grad():
        for r in lat_rows[:3]:
            _ = fit.live_logits(live_model, [native.record(tok, live_model, r)])
    torch.cuda.synchronize()

    h1_tmp = None
    if arm == "H1":
        h1_tmp = EnhancedPointerHead(live_model.head, init_seed=train_seed + NEW_BRANCH_INIT_OFFSET).to("cuda")
        h1_tmp.eval()

    per_board_latencies = []
    with torch.no_grad():
        for r in lat_rows:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enc1 = native.record(tok, live_model, r)
            if arm == "H1":
                hl, di, oi = live_full_hidden(live_model, [enc1])
                hp, ln = pad_hidden_batch(hl)
                z = h1_tmp(hp, ln, di, oi)[0]
                _ = z.float().softmax(-1).cpu().tolist()
            else:
                z = fit.live_logits(live_model, [enc1])[0]
                _ = z.float().softmax(-1).cpu().tolist()
            torch.cuda.synchronize()
            per_board_latencies.append(time.perf_counter() - t0)

    # Check U1 live-24-layer 1-step update vs prefix-cached Layer23Tail 1-step update parity!
    u1_live_bench = None
    u1_live_vs_cached_step = None
    if arm == "U1":
        # Verify frozen digest on full 24-layer model
        live_head_named, live_l23_named = configure_u1_trainable(live_model)
        u1_train_names = {n for n, _ in live_head_named} | {n for n, _ in live_l23_named}
        frozen_before = frozen_parameter_digest(live_model, u1_train_names)
        live_init_head = {k: v.detach().cpu().clone() for k, v in live_model.head.state_dict().items()}
        live_init_l23 = layer23_base_state_dict(live_model)

        # Time 1 live U1 step (16 boards, micro=8) to record unoptimized live runtime honestly
        live_opt = torch.optim.AdamW(
            [
                {"params": [p for _, p in live_head_named], "lr": ARM_LRS["U1"]["head"]},
                {"params": [p for _, p in live_l23_named], "lr": ARM_LRS["U1"]["layer23_base"]},
            ],
            betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY,
        )
        live_model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_lu0 = time.perf_counter()
        live_opt.zero_grad(set_to_none=True)
        for s0_i in range(0, 16, 8):
            sub_e = live_enc_32[s0_i : s0_i + 8]
            sub_r = probe_rows[s0_i : s0_i + 8]
            zs = fit.live_logits(live_model, sub_e)
            loss_b = torch.stack([fit.teacher_loss(z, r) for z, r in zip(zs, sub_r, strict=True)]).sum() / 16.0
            loss_b.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for _, p in live_head_named] + [p for _, p in live_l23_named], GRAD_CLIP, error_if_nonfinite=True
        )
        live_opt.step()
        torch.cuda.synchronize()
        live_step_sec = time.perf_counter() - t_lu0
        live_peak_alloc = torch.cuda.max_memory_allocated()
        live_peak_res = torch.cuda.max_memory_reserved()
        live_opt.zero_grad(set_to_none=True)
        frozen_after = frozen_parameter_digest(live_model, u1_train_names)
        if frozen_after != frozen_before:
            raise RuntimeError("U1 live step mutated a frozen backbone/LoRA parameter!")
        live_after_head = {k: v.detach().cpu().clone() for k, v in live_model.head.state_dict().items()}
        live_after_l23 = layer23_base_state_dict(live_model)
        u1_live_bench = {
            "runtime_path": "live_full_24_layer_backbone_fp32_grad_checkpointing",
            "microbatch": 8,
            "effective_batch": 16,
            "seconds_per_update_single_sample": live_step_sec,
            "boards_per_second": 16.0 / live_step_sec,
            "peak_allocated_bytes": live_peak_alloc,
            "peak_reserved_bytes": live_peak_res,
            "frozen_backbone_and_lora_sha256_unchanged": True,
        }
        del live_opt
    del live_model, tok, h1_tmp
    improve_lora._free_cuda()

    # Now instantiate the actual ArmRunner (cached path)
    runner = ArmRunner(arm, train_seed, base_dir, s0_dir, "cuda")
    cached_b8 = runner.predict_cached(
        train_cache, probe_rows, probe_indices, batch_size=8,
        run_id=run_id, dataset_id=dataset_id, checkpoint_id="pilot_step0", split_name="pilot_32",
    )
    cached_b1 = runner.predict_cached(
        train_cache, probe_rows, probe_indices, batch_size=1,
        run_id=run_id, dataset_id=dataset_id, checkpoint_id="pilot_step0", split_name="pilot_32",
    )

    def _diff_stats(a_list, b_list):
        diffs = []
        flips = []
        for row, a, b in zip(probe_rows, a_list, b_list, strict=True):
            pa = a["probabilities"]
            pb = b["probabilities"]
            d = max(abs(x - y) for x, y in zip(pa, pb, strict=True))
            diffs.append(d)
            aa = a.get("predicted_action", a.get("predicted"))
            ba = b.get("predicted_action", b.get("predicted"))
            if aa != ba:
                flips.append(row["row_id"])
        return {
            "n_rows": len(probe_rows),
            "max_abs_prob_diff": max(diffs),
            "mean_abs_prob_diff": sum(diffs) / len(diffs),
            "argmax_flips": len(flips),
            "flip_row_ids": flips,
        }

    step0_vs_live_b8 = _diff_stats(cached_b8, live_s0_b8)
    step0_vs_live_b1 = _diff_stats(cached_b1, live_s0_b1)
    cached_b8_vs_b1 = _diff_stats(cached_b8, cached_b1)
    live_b8_vs_b1 = _diff_stats(live_s0_b8, live_s0_b1)

    for label, st in (
        ("step0_cached_b8_vs_live_s0_b8", step0_vs_live_b8),
        ("step0_cached_b1_vs_live_s0_b1", step0_vs_live_b1),
        ("cached_b8_vs_b1", cached_b8_vs_b1),
    ):
        if st["max_abs_prob_diff"] > 1e-4 or st["argmax_flips"] > 0:
            raise RuntimeError(f"Validation parity failed ({label}): {st}")

    # Check U1 1-step weight parity between prefix-cached Layer23Tail and full 24-layer live model!
    if arm == "U1":
        opt_u1 = runner.make_optimizer()
        run_step(runner, opt_u1, train_cache, train_rows, list(range(16)), 8, 1)
        cached_st = runner.trainable_state_dict()
        head_max_diff = max(
            float((cached_st["head"][k] - live_after_head[k]).abs().max().item()) for k in live_after_head
        )
        l23_max_diff = max(
            float((cached_st["layer23_base"][k] - live_after_l23[k]).abs().max().item()) for k in live_after_l23
        )
        u1_live_vs_cached_step = {
            "head_max_abs_weight_diff_after_1_step": head_max_diff,
            "layer23_max_abs_weight_diff_after_1_step": l23_max_diff,
            "passed_1e-4": (head_max_diff <= 1e-4 and l23_max_diff <= 1e-4),
        }
        if not u1_live_vs_cached_step["passed_1e-4"]:
            raise RuntimeError(f"U1 cached-prefix 1-step weight update differs from live 24-layer: {u1_live_vs_cached_step}")
        runner.reset_to_init()
        del opt_u1

    # 4. Gradient flow & update/frozen scope check across steps 1, 2, 3 (disposable)
    opt_g = runner.make_optimizer()
    grad_steps = []
    for s in (1, 2, 3):
        grp = list(range((s - 1) * 16, s * 16))
        st_info = run_step(runner, opt_g, train_cache, train_rows, grp, 8, s)
        deltas = {
            g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
            for g in runner.group_names
        }
        grad_steps.append({
            "step": s,
            "grad_norms_by_group": st_info["grad_norms_by_group"],
            "param_delta_norms_from_init": deltas,
            "zero_grad_notes": st_info["zero_grad_notes"],
            **({k: st_info[k] for k in ("h1_base_logit_rms", "h1_residual_logit_rms", "h1_residual_to_base_rms_ratio") if k in st_info}),
        })
        if arm == "H1" and s >= 2:
            # Verify gradient enters proj and encoder_layer (not just out_proj) at step 2-3!
            if st_info["grad_norms_by_group"]["new_branch"] <= 0:
                raise RuntimeError(f"H1 new_branch has zero grad at step {s}")
            if deltas["new_branch"] <= 0:
                raise RuntimeError(f"H1 new_branch weights did not move by step {s}")
        elif arm != "H1":
            for g, gn in st_info["grad_norms_by_group"].items():
                if gn <= 0:
                    raise RuntimeError(f"{arm} group {g} has zero grad at step {s}")
    runner.verify_frozen_unchanged()

    # Check H1 frontend (proj & encoder_layer) specifically moved by step 3
    h1_frontend_delta = None
    if arm == "H1":
        proj_d = _group_delta_norm(
            [p for n, p in runner.groups["new_branch"] if ".proj." in n],
            [p0 for (n, _), p0 in zip(runner.groups["new_branch"], runner.init_params_by_group["new_branch"]) if ".proj." in n],
        )
        enc_d = _group_delta_norm(
            [p for n, p in runner.groups["new_branch"] if ".encoder_layer." in n],
            [p0 for (n, _), p0 in zip(runner.groups["new_branch"], runner.init_params_by_group["new_branch"]) if ".encoder_layer." in n],
        )
        h1_frontend_delta = {"proj_delta_norm_step3": proj_d, "encoder_layer_delta_norm_step3": enc_d}
        if proj_d <= 0 or enc_d <= 0:
            raise RuntimeError(f"H1 frontend (proj/encoder_layer) did not update by step 3: {h1_frontend_delta}")

    # 5. Small resume continuity check (save after step 2 -> reload into fresh runner+opt -> run step 3 -> compare)
    runner.reset_to_init()
    opt_r1 = runner.make_optimizer()
    run_step(runner, opt_r1, train_cache, train_rows, list(range(0, 16)), 8, 1)
    run_step(runner, opt_r1, train_cache, train_rows, list(range(16, 32)), 8, 2)
    snap_state = runner.trainable_state_dict()
    snap_opt = deepcopy(opt_r1.state_dict())
    run_step(runner, opt_r1, train_cache, train_rows, list(range(32, 48)), 8, 3)
    cont_state = runner.trainable_state_dict()

    runner.reset_to_init()
    runner.load_trainable_state_dict(snap_state)
    opt_r2 = runner.make_optimizer()
    opt_r2.load_state_dict(snap_opt)
    run_step(runner, opt_r2, train_cache, train_rows, list(range(32, 48)), 8, 3)
    resumed_state = runner.trainable_state_dict()

    resume_max_diff = 0.0
    for k in cont_state:
        for tk in cont_state[k]:
            resume_max_diff = max(resume_max_diff, float((cont_state[k][tk] - resumed_state[k][tk]).abs().max().item()))
    if resume_max_diff > 1e-6:
        raise RuntimeError(f"Resume continuity check failed: max diff {resume_max_diff}")
    del opt_g, opt_r1, opt_r2

    # 6. Training speed benchmark: try microbatch 16 -> 8 -> 4, warmup 5 updates + 20 timed updates (disposable!)
    selected_micro = None
    bench_attempts = []
    for micro in MICROBATCH_LADDER:
        runner.reset_to_init()
        opt_b = runner.make_optimizer()
        torch.cuda.reset_peak_memory_stats()
        try:
            for s in range(1, 6):
                grp = [((s - 1) * 16 + j) % len(train_rows) for j in range(16)]
                run_step(runner, opt_b, train_cache, train_rows, grp, micro, s)
            torch.cuda.synchronize()
            step_times = []
            for s in range(6, 26):
                grp = [((s - 1) * 16 + j) % len(train_rows) for j in range(16)]
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                run_step(runner, opt_b, train_cache, train_rows, grp, micro, s)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - ts0)
            p50 = float(np.percentile(step_times, 50))
            p95 = float(np.percentile(step_times, 95))
            mean_t = float(sum(step_times) / len(step_times))
            bench_attempts.append({
                "microbatch": micro,
                "effective_batch": EFFECTIVE_BATCH,
                "status": "ok",
                "warmup_updates": 5,
                "timed_updates": 20,
                "mean_seconds_per_update": mean_t,
                "p50_seconds_per_update": p50,
                "p95_seconds_per_update": p95,
                "boards_per_second": EFFECTIVE_BATCH / mean_t,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "cpu_rss_bytes": _rss_bytes(),
                "backbone_unloaded": runner.backbone_unloaded,
            })
            selected_micro = micro
            del opt_b
            break
        except torch.OutOfMemoryError:
            bench_attempts.append({"microbatch": micro, "status": "cuda_out_of_memory"})
            opt_b.zero_grad(set_to_none=True)
            del opt_b
            improve_lora._free_cuda()

    if selected_micro is None:
        raise RuntimeError(f"All microbatches {MICROBATCH_LADDER} OOMed for {arm}")

    # Discard all pilot weights cleanly
    runner.reset_to_init()
    del runner
    improve_lora._free_cuda()

    validation = {
        "schema_version": 1,
        "run_id": run_id,
        "arm": arm,
        "dataset_id": dataset_id,
        "train_seed": train_seed,
        "timestamp": now_iso(),
        "legal_and_teacher_loss_check": {
            "all_tied_loss": tied_loss,
            "subset_ce_abs_error": abs(expected_sub_loss - actual_sub_loss),
            "passed": True,
        },
        "step0_parity": {
            "cached_b8_vs_live_s0_b8": step0_vs_live_b8,
            "cached_b1_vs_live_s0_b1": step0_vs_live_b1,
            "cached_b8_vs_cached_b1": cached_b8_vs_b1,
            "live_s0_b8_vs_b1": live_b8_vs_b1,
            "tolerance": {"max_abs_prob_diff": 1e-4, "allowed_flips": 0},
            "passed": True,
        },
        "u1_prefix_cache_vs_live_24layer_1step": u1_live_vs_cached_step,
        "gradient_and_scope_steps_1_to_3": grad_steps,
        "h1_frontend_update_check": h1_frontend_delta,
        "frozen_scope_verified": True,
        "resume_continuity_check": {
            "save_after_step": 2,
            "compare_after_step": 3,
            "max_abs_param_diff": resume_max_diff,
            "passed": True,
        },
        "discarded_pilot_state": True,
    }

    benchmark = {
        "schema_version": 1,
        "run_id": run_id,
        "arm": arm,
        "dataset_id": dataset_id,
        "train_seed": train_seed,
        "timestamp": now_iso(),
        "runtime_path": (
            "full_seq_fp32_mmap_cache_backbone_unloaded" if arm in ("H0", "H1")
            else "prefix_layer23_fp32_mmap_cache_layers_0_22_unloaded"
        ),
        "selected_microbatch": selected_micro,
        "training_benchmark_attempts": bench_attempts,
        "u1_live_24layer_comparison": u1_live_bench,
        "cache_bytes": {
            "train_cache_total_bytes": train_cache.meta["total_bytes"],
            "train_cache_h_final_bytes": train_cache.meta["bytes_h_final"],
            "train_cache_h_pre23_bytes": train_cache.meta["bytes_h_pre23"],
            "dev_cache_total_bytes": dev_cache.meta["total_bytes"],
        },
        "single_board_inference_latency_32": {
            "n_boards": 32,
            "batch_size": 1,
            "includes": "tokenization + live FP32 forward + softmax + cpu transfer (excludes model load)",
            "model_load_seconds": model_load_seconds,
            "mean_seconds": float(sum(per_board_latencies) / len(per_board_latencies)),
            "p50_seconds": float(np.percentile(per_board_latencies, 50)),
            "p95_seconds": float(np.percentile(per_board_latencies, 95)),
            "per_board_seconds": per_board_latencies,
        },
    }

    write(run_dir / "validation.json", validation)
    write(run_dir / "benchmark.json", benchmark)
    return validation, benchmark, selected_micro


def run_arm_experiment(
    *,
    arm: str,
    scale_n: int,
    train_seed: int,
    run_root: Path,
    run_id: str,
    base_dir: Path,
    s0_dir: Path,
    train_rows: list[dict],
    train_cache: FullSequenceCache,
    dev_full_rows: list[dict],
    dev_fast_rows: list[dict],
    dev_fast_indices: list[int],
    dev_full_cache: FullSequenceCache,
    dev_hist_rows: list[dict],
    dev_hist_cache: FullSequenceCache,
    probe_rows: list[dict],
    probe_orig_indices: list[int],
    protocol_info: dict[str, Any],
    environment_info: dict[str, Any],
    code_hashes: dict[str, str],
    forced_min_updates: int | None = None,
    reference_s0_preds: dict[str, list[dict]] | None = None,
    run_pilot: bool = True,
    cached_microbatch: int | None = None,
    eval_endpoints_full: bool = True,
    watch=None,
) -> dict[str, Any]:
    """Execute one complete arm × scale × seed trial with full logging, checkpointing, and continuation rules."""
    dataset_id = f"train-{scale_n}"
    arm_dir = run_root / arm / f"n-{scale_n}" / f"seed-{train_seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = arm_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    ckpt_dir = arm_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    summary_path = arm_dir / "summary.json"
    if summary_path.is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "completed":
            print(f"[{arm}/{dataset_id}/seed-{train_seed}] Already completed; reusing verified summary.", flush=True)
            return saved

    train_log = arm_dir / "train.jsonl"
    epochs_log = arm_dir / "epochs.jsonl"
    decisions_log = arm_dir / "decisions.jsonl"
    stdout_log = arm_dir / "stdout.log"
    stderr_log = arm_dir / "stderr.log"

    def _log(msg: str):
        line = f"[{now_iso()}] {msg}"
        print(line, flush=True)
        with stdout_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # 1. Pilot validation & benchmark (if not already present)
    val_path = arm_dir / "validation.json"
    bench_path = arm_dir / "benchmark.json"
    if run_pilot and (not val_path.is_file() or not bench_path.is_file()):
        validation, benchmark, micro = run_pilot_validation_and_benchmark(
            arm=arm,
            train_seed=train_seed,
            base_dir=base_dir,
            s0_dir=s0_dir,
            train_rows=train_rows,
            train_cache=train_cache,
            dev_fast_rows=dev_fast_rows,
            dev_cache=dev_full_cache,
            dev_fast_indices=dev_fast_indices,
            run_dir=arm_dir,
            run_id=run_id,
            dataset_id=dataset_id,
        )
    elif bench_path.is_file():
        benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
        validation = json.loads(val_path.read_text(encoding="utf-8")) if val_path.is_file() else {}
        micro = int(benchmark["selected_microbatch"])
    else:
        validation = {"status": "reused_verified_implementation_from_earlier_scale"}
        benchmark = {"status": "microbatch_inherited", "selected_microbatch": cached_microbatch or 16}
        micro = cached_microbatch or 16
        write(val_path, validation)
        write(bench_path, benchmark)

    # 2. Instantiate fresh runner from S0 & fresh AdamW
    runner = ArmRunner(arm, train_seed, base_dir, s0_dir, "cuda")
    opt = runner.make_optimizer()

    # Lock resolved-config.json BEFORE first official update
    resolved_cfg = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": 1,
        "arm": arm,
        "dataset_id": dataset_id,
        "scale_n": scale_n,
        "train_seed": train_seed,
        "new_branch_init_seed": (train_seed + NEW_BRANCH_INIT_OFFSET) if arm == "H1" else None,
        "created_at": now_iso(),
        "base": protocol_info["base"],
        "official_adapter": protocol_info["official_adapter"],
        "initial_checkpoint": protocol_info["initial_checkpoint"],
        "parameter_manifest": runner.param_manifest,
        "h1_arch": H1_ARCH_CONFIG if arm == "H1" else None,
        "u1_scope": {
            "unfrozen_base_layer_indices": [23],
            "train_lora": False,
            "outer_norm_frozen": True,
            "runtime_path": "prefix_layer23_fp32_mmap_cache",
            "export_format": "head.pt + layer23_base.safetensors + official adapter",
        } if arm == "U1" else None,
        "optimization": {
            "optimizer": "AdamW",
            "betas": list(BETAS),
            "eps": EPS,
            "weight_decay": WEIGHT_DECAY,
            "lrs": ARM_LRS[arm],
            "lr_multiplier_formula": "max(0.1, min(1.0, sqrt(1250/t))) for optimizer_step t>=1",
            "effective_batch_size": EFFECTIVE_BATCH,
            "actual_microbatch": micro,
            "gradient_clip_norm": GRAD_CLIP,
            "loss": "negative_log_probability_mass_on_teacher_best_action_set",
            "kl_weight": 0,
            "action_cost_weight": 0,
            "stage_weighting": False,
            "hard_replay": False,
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
        "cache_keys": {
            "train": train_cache.meta["cache_key"],
            "dev_full": dev_full_cache.meta["cache_key"],
            "dev_hist": dev_hist_cache.meta["cache_key"],
        },
        "decision_rule_version": RULE_VERSION,
        "forced_min_updates": forced_min_updates,
        "code_files_and_sha256": code_hashes,
        "final_test_seeds_used": 0,
    }
    resolved_cfg["config_sha256"] = identity(resolved_cfg)
    cfg_path = arm_dir / "resolved-config.json"
    if not cfg_path.is_file():
        write(cfg_path, resolved_cfg)

    updates_per_epoch = scale_n // EFFECTIVE_BATCH
    event_id = 0
    ckpt_manifest: list[dict[str, Any]] = []
    epoch_records: list[dict[str, Any]] = []
    prev_fast_preds: list[dict] | None = None
    s0_fast_preds: list[dict] | None = (
        reference_s0_preds["dev_fast"] if reference_s0_preds else None
    )
    s0_probe_preds: list[dict] | None = (
        reference_s0_preds["train_probe"] if reference_s0_preds else None
    )

    cumulative_train_seconds = 0.0
    cumulative_eval_seconds = 0.0
    recovery_gen = 0

    def _save_recovery(cur_epoch: int, cur_offset: int, opt_step: int, examples_seen: int, order_sha: str):
        nonlocal recovery_gen
        recovery_gen += 1
        slot = ckpt_dir / f"recovery-slot-{recovery_gen % 2}.pt"
        payload = {
            "run_id": run_id,
            "config_sha256": resolved_cfg["config_sha256"],
            "arm": arm,
            "dataset_id": dataset_id,
            "train_seed": train_seed,
            "epoch": cur_epoch,
            "offset": cur_offset,
            "optimizer_step": opt_step,
            "examples_seen_total": examples_seen,
            "order_sha256": order_sha,
            "trainable_state": runner.trainable_state_dict(),
            "optimizer_state": opt.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_cpu_rng": torch.random.get_rng_state(),
            "torch_cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "generation": recovery_gen,
        }
        _atomic_torch(slot, payload)
        write(ckpt_dir / "recovery-pointer.json", {
            "file": slot.name,
            "sha256": digest(slot),
            "optimizer_step": opt_step,
            "epoch": cur_epoch,
            "offset": cur_offset,
            "generation": recovery_gen,
        })
        return slot.name

    def _eval_and_record(
        ckpt_id: str,
        epoch_label: float,
        opt_step: int,
        examples_seen: int,
        *,
        is_endpoint: bool = False,
        is_common_exposure: bool = False,
        save_weights: bool = True,
        order_sha: str | None = None,
    ) -> dict[str, Any]:
        nonlocal cumulative_eval_seconds, prev_fast_preds, s0_fast_preds, s0_probe_preds, event_id
        t_ev0 = time.perf_counter()
        fast_preds = runner.predict_cached(
            dev_full_cache, dev_fast_rows, dev_fast_indices, batch_size=16,
            run_id=run_id, dataset_id=dataset_id, checkpoint_id=ckpt_id, split_name="dev-fast-128",
        )
        probe_preds = runner.predict_cached(
            train_cache, probe_rows, probe_orig_indices, batch_size=16,
            run_id=run_id, dataset_id=dataset_id, checkpoint_id=ckpt_id, split_name="train-probe-128",
        )
        torch.cuda.synchronize()
        ev_sec = time.perf_counter() - t_ev0
        cumulative_eval_seconds += ev_sec

        if s0_fast_preds is None and opt_step == 0:
            s0_fast_preds = fast_preds
        if s0_probe_preds is None and opt_step == 0:
            s0_probe_preds = probe_preds

        fast_m = evaluate_predictions(
            dev_fast_rows, fast_preds,
            ref_predictions=s0_fast_preds,
            prev_predictions=prev_fast_preds,
            checkpoint_id=ckpt_id,
            reference_checkpoint_id="S0",
        )
        probe_m = evaluate_predictions(
            probe_rows, probe_preds,
            ref_predictions=s0_probe_preds,
            checkpoint_id=ckpt_id,
            reference_checkpoint_id="S0",
        )
        prev_fast_preds = fast_preds

        _write_jsonl_atomic(pred_dir / f"dev-fast-128-{ckpt_id}.jsonl", fast_preds)

        ckpt_info = None
        if save_weights:
            ckpt_info = runner.save_checkpoint(
                ckpt_dir / ckpt_id,
                extra_meta={
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "train_seed": train_seed,
                    "checkpoint_id": ckpt_id,
                    "epoch": epoch_label,
                    "optimizer_step": opt_step,
                    "examples_seen_total": examples_seen,
                    "config_sha256": resolved_cfg["config_sha256"],
                },
            )
            ckpt_manifest.append({
                "checkpoint_id": ckpt_id,
                "path": ckpt_info["path"],
                "arm": arm,
                "loader_version": LOADER_VERSION,
                "head_type": ckpt_info["head_type"],
                "epoch": epoch_label,
                "optimizer_step": opt_step,
                "examples_seen_total": examples_seen,
                "is_fixed_endpoint": is_endpoint,
                "is_common_exposure": is_common_exposure,
                "total_bytes": ckpt_info["total_bytes"],
                "files_sha256": ckpt_info["files"],
                "independent_reload_verified": False,
            })

        deltas = {
            g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
            for g in runner.group_names
        }
        event_id += 1
        rec = {
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "attempt_id": 1,
            "arm": arm,
            "dataset_id": dataset_id,
            "train_seed": train_seed,
            "timestamp": now_iso(),
            "checkpoint_id": ckpt_id,
            "epoch": epoch_label,
            "optimizer_step": opt_step,
            "examples_seen_total": examples_seen,
            "is_common_exposure_20k": is_common_exposure,
            "order_sha256": order_sha,
            "param_delta_norms_from_init": deltas,
            "fast_dev": fast_m,
            "train_probe": probe_m,
            "eval_seconds": ev_sec,
            "cumulative_train_seconds": cumulative_train_seconds,
            "cumulative_eval_seconds": cumulative_eval_seconds,
        }
        _append_jsonl(epochs_log, rec)
        epoch_records.append(rec)
        if watch is not None:
            watch.emit_evaluation(
                arm=arm,
                scale_n=scale_n,
                train_seed=train_seed,
                epoch=epoch_label,
                dev_loss=fast_m["all"]["teacher_ce_mean"],
                dev_best_rate=fast_m["all"]["best_rate"],
                stage="dev-fast-128",
            )
        _log(
            f"[{arm}/{dataset_id}/s{train_seed}] {ckpt_id} (ep={epoch_label}, step={opt_step}): "
            f"fast_dev cost={fast_m['all']['mean_cost']:.4f} sev={fast_m['all']['severe_count']} "
            f"hit={fast_m['all']['best_rate']:.3f} ce={fast_m['all']['teacher_ce_mean']:.4f} | "
            f"probe ce={probe_m['all']['teacher_ce_mean']:.4f} cost={probe_m['all']['mean_cost']:.4f}"
        )
        return rec

    # Step 0 baseline evaluation OR clean recovery from last atomic recovery slot
    attempt_id = 1
    opt_step = 0
    examples_seen = 0
    target_epochs = 5
    if forced_min_updates is not None:
        forced_epochs = math.ceil(forced_min_updates / updates_per_epoch)
        target_epochs = max(target_epochs, forced_epochs)
    epoch = 1
    resume_offset = 0
    block1_best: dict[str, Any] | None = None
    extension_reference: dict[str, Any] | None = None
    epochs_without_growth_in_ext = 0
    stop_reason = "completed_scheduled_epochs"
    stop_category = "completed"
    common_exposure_saved = False
    last_recovery_file = None

    rec_ptr_path = ckpt_dir / "recovery-pointer.json"
    if rec_ptr_path.is_file() and epochs_log.is_file():
        ptr = json.loads(rec_ptr_path.read_text(encoding="utf-8"))
        slot_path = ckpt_dir / ptr["file"]
        if digest(slot_path) != ptr["sha256"]:
            raise RuntimeError(f"Recovery checkpoint SHA-256 mismatch: {slot_path}")
        payload = torch.load(slot_path, map_location="cpu", weights_only=False)
        if (payload["arm"], payload["dataset_id"], payload["train_seed"]) != (arm, dataset_id, train_seed):
            raise RuntimeError("Recovery checkpoint arm/dataset/seed mismatch")
        runner.load_trainable_state_dict(payload["trainable_state"])
        opt.load_state_dict(payload["optimizer_state"])
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.random.set_rng_state(payload["torch_cpu_rng"])
        if payload.get("torch_cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["torch_cuda_rng"])

        epoch = int(payload["epoch"])
        resume_offset = int(payload["offset"])
        opt_step = int(payload["optimizer_step"])
        examples_seen = int(payload["examples_seen_total"])
        recovery_gen = int(payload["generation"])
        last_recovery_file = slot_path.name

        # Reload existing epochs.jsonl & decisions.jsonl, and trim train.jsonl to <= opt_step
        existing_eps = [r for r in read(epochs_log) if int(r["optimizer_step"]) <= opt_step]
        _write_jsonl_atomic(epochs_log, existing_eps)
        epoch_records.extend(existing_eps)
        s0_rec = epoch_records[0]
        if existing_eps:
            cumulative_train_seconds = float(existing_eps[-1].get("cumulative_train_seconds", 0.0))
            cumulative_eval_seconds = float(existing_eps[-1].get("cumulative_eval_seconds", 0.0))
            last_cid = existing_eps[-1]["checkpoint_id"]
            pf_path = pred_dir / f"dev-fast-128-{last_cid}.jsonl"
            if pf_path.is_file():
                prev_fast_preds = read(pf_path)
        if train_log.is_file():
            existing_tr = [r for r in read(train_log) if int(r["optimizer_step"]) <= opt_step]
            _write_jsonl_atomic(train_log, existing_tr)
            attempt_id = max((int(r.get("attempt_id", 1)) for r in existing_tr), default=1) + 1
            if existing_tr:
                cumulative_train_seconds = max(cumulative_train_seconds, float(existing_tr[-1].get("cumulative_train_seconds", 0.0)))
                cumulative_eval_seconds = max(cumulative_eval_seconds, float(existing_tr[-1].get("cumulative_eval_seconds", 0.0)))
        existing_decs = read(decisions_log) if decisions_log.is_file() else []
        for d in existing_decs:
            if "target_epochs" in d:
                target_epochs = max(target_epochs, int(d["target_epochs"]))
        block1_eps = [r for r in epoch_records if isinstance(r["epoch"], int) and 1 <= r["epoch"] <= 5]
        if len(block1_eps) == 5:
            block1_best = select_best_candidate(block1_eps)
            extension_reference = block1_best
        if epoch > 10:
            eps_1_10 = [r for r in epoch_records if isinstance(r["epoch"], int) and 1 <= r["epoch"] <= 10]
            if eps_1_10:
                extension_reference = select_best_candidate(eps_1_10)
        event_id = max(
            [int(r.get("event_id", 0)) for r in existing_eps]
            + [int(r.get("event_id", 0)) for r in existing_decs]
            + ([int(r.get("event_id", 0)) for r in read(train_log)] if train_log.is_file() else [0])
        )
        # Rebuild ckpt_manifest for already-saved checkpoints
        for r in existing_eps:
            cid = r["checkpoint_id"]
            cf = ckpt_dir / cid
            if cf.is_dir():
                fhashes = {p.name: digest(p) for p in sorted(cf.iterdir()) if p.is_file()}
                tbytes = sum(p.stat().st_size for p in cf.iterdir() if p.is_file())
                ckpt_manifest.append({
                    "checkpoint_id": cid,
                    "path": str(cf),
                    "arm": arm,
                    "loader_version": LOADER_VERSION,
                    "head_type": "enhanced_pointer_transformer_v1" if arm == "H1" else "pointer_head_v1",
                    "epoch": r["epoch"],
                    "optimizer_step": r["optimizer_step"],
                    "examples_seen_total": r["examples_seen_total"],
                    "is_fixed_endpoint": r["epoch"] in (5, 10, 20),
                    "is_common_exposure": bool(r.get("is_common_exposure_20k")),
                    "total_bytes": tbytes,
                    "files_sha256": fhashes,
                    "independent_reload_verified": False,
                })
        common_exposure_saved = any(r.get("is_common_exposure_20k") for r in existing_eps)
        _log(
            f"[{arm}/{dataset_id}/s{train_seed}] RESUMED attempt={attempt_id} from {slot_path.name}: "
            f"epoch={epoch}, offset={resume_offset}, optimizer_step={opt_step}, target_epochs={target_epochs}"
        )
    else:
        s0_rec = _eval_and_record("epoch-000", 0, 0, 0, save_weights=False)

    def _record_decision(dec: dict[str, Any]):
        nonlocal event_id
        event_id += 1
        rec = {
            "schema_version": 1,
            "event_id": event_id,
            "run_id": run_id,
            "arm": arm,
            "dataset_id": dataset_id,
            "train_seed": train_seed,
            "timestamp": now_iso(),
            **dec,
        }
        _append_jsonl(decisions_log, rec)
        _log(f"[{arm}/{dataset_id}] DECISION {dec['decision_type']}: {dec['action']} ({dec['reason']})")

    while epoch <= target_epochs:
        seq = fit.order(scale_n, train_seed, epoch)
        order_sha = identity(seq)
        if resume_offset == 0:
            torch.manual_seed(train_seed + epoch)

        win_examples = 0
        win_loss_sum = 0.0
        win_microsteps = 0
        win_t0 = time.perf_counter()
        epoch_loss_sum = 0.0
        epoch_samples_seen = 0
        epoch_step = resume_offset // EFFECTIVE_BATCH
        torch.cuda.reset_peak_memory_stats()

        offset = resume_offset
        resume_offset = 0
        while offset < scale_n:
            grp = seq[offset : offset + EFFECTIVE_BATCH]
            opt_step += 1
            epoch_step += 1
            t_st0 = time.perf_counter()
            # OOM retry down microbatch ladder if needed
            step_stats = None
            while True:
                try:
                    step_stats = run_step(runner, opt, train_cache, train_rows, grp, micro, opt_step)
                    break
                except torch.OutOfMemoryError:
                    idx_m = MICROBATCH_LADDER.index(micro)
                    if idx_m + 1 >= len(MICROBATCH_LADDER):
                        raise
                    micro = MICROBATCH_LADDER[idx_m + 1]
                    _log(f"[{arm}/{dataset_id}] CUDA OOM at step {opt_step}; reducing microbatch to {micro}")
                    opt.zero_grad(set_to_none=True)
                    improve_lora._free_cuda()
            torch.cuda.synchronize()
            st_sec = time.perf_counter() - t_st0
            cumulative_train_seconds += st_sec

            offset += len(grp)
            examples_seen += len(grp)
            epoch_samples_seen += len(grp)
            epoch_loss_sum += step_stats["loss_sum"]
            win_examples += len(grp)
            win_loss_sum += step_stats["loss_sum"]
            win_microsteps += step_stats["microsteps"]

            if watch is not None:
                watch.emit_optimizer(
                    arm=arm,
                    scale_n=scale_n,
                    train_seed=train_seed,
                    epoch=epoch,
                    epoch_step=epoch_step,
                    steps_in_epoch=updates_per_epoch,
                    epoch_mean_loss=epoch_loss_sum / epoch_samples_seen,
                    samples_seen_in_epoch=offset,
                    batch_rows=[train_rows[i] for i in grp],
                    batch_indices=grp,
                    pre_update_logits=step_stats["pre_update_logits"],
                )

            if opt_step % 100 == 0:
                last_recovery_file = _save_recovery(epoch, offset, opt_step, examples_seen, order_sha)

            is_epoch_end = offset >= scale_n
            should_log = (opt_step in (1, 2, 3)) or (opt_step % 25 == 0) or is_epoch_end
            if should_log:
                win_sec = time.perf_counter() - win_t0
                deltas = None
                if opt_step in (1, 2, 3) or is_epoch_end:
                    deltas = {
                        g: _group_delta_norm([p for _, p in runner.groups[g]], runner.init_params_by_group[g])
                        for g in runner.group_names
                    }
                event_id += 1
                tr_rec = {
                    "schema_version": 1,
                    "event_id": event_id,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "arm": arm,
                    "dataset_id": dataset_id,
                    "train_seed": train_seed,
                    "timestamp": now_iso(),
                    "epoch": epoch,
                    "optimizer_step": opt_step,
                    "microsteps": win_microsteps,
                    "examples_seen_total": examples_seen,
                    "window_examples": win_examples,
                    "window_loss_sum": win_loss_sum,
                    "window_teacher_ce_mean": win_loss_sum / win_examples,
                    "current_lrs": step_stats["current_lrs"],
                    "lr_multiplier": step_stats["lr_multiplier"],
                    "grad_norm_total_before_clip": step_stats["grad_norm_total_before_clip"],
                    "grad_norms_by_group": step_stats["grad_norms_by_group"],
                    "clipped": step_stats["clipped"],
                    "nonfinite_count": step_stats["nonfinite_count"],
                    "zero_grad_notes": step_stats["zero_grad_notes"],
                    "param_delta_norms_from_init": deltas,
                    "window_train_seconds": win_sec,
                    "cumulative_train_seconds": cumulative_train_seconds,
                    "cumulative_eval_seconds": cumulative_eval_seconds,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                    "actual_microbatch": micro,
                    "latest_recovery_checkpoint": last_recovery_file,
                    "order_sha256": order_sha,
                }
                if arm == "H1" and "h1_base_logit_rms" in step_stats:
                    tr_rec["h1_base_logit_rms"] = step_stats["h1_base_logit_rms"]
                    tr_rec["h1_residual_logit_rms"] = step_stats["h1_residual_logit_rms"]
                    tr_rec["h1_residual_to_base_rms_ratio"] = step_stats["h1_residual_to_base_rms_ratio"]
                _append_jsonl(train_log, tr_rec)
                win_examples = 0
                win_loss_sum = 0.0
                win_microsteps = 0
                win_t0 = time.perf_counter()

            # Save common 20,000-exposure checkpoint (update 1250) if mid-epoch
            if opt_step == COMMON_EXPOSURE_STEP and not is_epoch_end:
                _eval_and_record(
                    f"step-{opt_step:05d}",
                    round(examples_seen / scale_n, 4),
                    opt_step,
                    examples_seen,
                    is_common_exposure=True,
                    save_weights=True,
                    order_sha=order_sha,
                )
                common_exposure_saved = True

        # End of epoch: verify frozen weights unchanged, save recovery, evaluate fast_dev & probe
        runner.verify_frozen_unchanged()
        last_recovery_file = _save_recovery(epoch + 1, 0, opt_step, examples_seen, order_sha)
        is_common = (opt_step == COMMON_EXPOSURE_STEP)
        if is_common:
            common_exposure_saved = True
        ep_rec = _eval_and_record(
            f"epoch-{epoch:03d}",
            epoch,
            opt_step,
            examples_seen,
            is_endpoint=(epoch in (5, 10, 20)),
            is_common_exposure=is_common,
            save_weights=True,
            order_sha=order_sha,
        )

        # Continuation & patience decisions (for H1/U1; H0 follows forced_min_updates if set, otherwise runs same rule)
        if forced_min_updates is None:
            if epoch == 5:
                block1 = [r for r in epoch_records if 1 <= r["epoch"] <= 5 and isinstance(r["epoch"], int)]
                dec5 = decide_after_epoch5(block1, s0_rec, ep_rec)
                _record_decision(dec5)
                block1_best = select_best_candidate(block1)
                if dec5["target_epochs"] == 10:
                    target_epochs = 10
                    extension_reference = block1_best
                    epochs_without_growth_in_ext = 0
                else:
                    stop_reason = dec5["reason"]
                    stop_category = dec5["category"]
            elif epoch == 10 and target_epochs == 10:
                block2 = [r for r in epoch_records if 6 <= r["epoch"] <= 10 and isinstance(r["epoch"], int)]
                assert block1_best is not None
                dec10 = decide_after_epoch10(block2, block1_best)
                _record_decision(dec10)
                if dec10["target_epochs"] == 20:
                    target_epochs = 20
                    extension_reference = select_best_candidate(
                        [r for r in epoch_records if 1 <= r["epoch"] <= 10 and isinstance(r["epoch"], int)]
                    )
                    epochs_without_growth_in_ext = 0
                else:
                    stop_reason = dec10["reason"]
                    stop_category = dec10["category"]
            elif epoch > 10:
                # Extension patience: 5 complete epochs without dev growth over extension_reference
                assert extension_reference is not None
                from .decisions import check_fast_dev_growth

                g_chk = check_fast_dev_growth(ep_rec["fast_dev"]["all"], extension_reference["fast_dev"]["all"])
                if g_chk["dev_growth"]:
                    epochs_without_growth_in_ext = 0
                    extension_reference = ep_rec
                else:
                    epochs_without_growth_in_ext += 1
                    if epochs_without_growth_in_ext >= 5 and epoch < target_epochs:
                        _record_decision({
                            "decision_type": "extension_early_stop",
                            "rule_version": RULE_VERSION,
                            "candidate_checkpoint_id": ep_rec["checkpoint_id"],
                            "reference_checkpoint_id": extension_reference["checkpoint_id"],
                            "inputs": {
                                "epochs_without_growth": epochs_without_growth_in_ext,
                                "current_epoch": epoch,
                            },
                            "thresholds": {"extension_patience_complete_epochs": 5},
                            "checks": g_chk,
                            "action": f"early_stop_at_epoch_{epoch}",
                            "category": "patience_early_stop",
                            "reason": "5_complete_extension_epochs_without_dev_growth",
                        })
                        stop_reason = "5_complete_extension_epochs_without_dev_growth"
                        stop_category = "patience_early_stop"
                        break
        else:
            # Paired control H0: record decision that it follows candidate max updates
            if epoch == target_epochs:
                _record_decision({
                    "decision_type": "paired_control_budget_match",
                    "rule_version": RULE_VERSION,
                    "candidate_checkpoint_id": ep_rec["checkpoint_id"],
                    "reference_checkpoint_id": s0_rec["checkpoint_id"],
                    "inputs": {"forced_min_updates": forced_min_updates, "completed_updates": opt_step},
                    "thresholds": {},
                    "checks": {"matched_candidate_budget": opt_step >= forced_min_updates},
                    "action": f"stop_paired_control_at_epoch_{epoch}",
                    "category": "paired_control_complete",
                    "reason": "H0_matched_max_updates_of_candidates_at_this_scale",
                })
                stop_reason = "H0_matched_max_updates_of_candidates_at_this_scale"
                stop_category = "paired_control_complete"

        epoch += 1

    # Select best candidate across all evaluated checkpoints (including epoch-000 S0)
    all_eval_ckpts = [r for r in epoch_records if r["optimizer_step"] > 0]
    best_trained = select_best_candidate(all_eval_ckpts)
    best_including_s0 = select_best_candidate(epoch_records)
    terminal_rec = epoch_records[-1]

    # Mark candidate in checkpoint manifest
    for item in ckpt_manifest:
        item["is_best_trained_candidate"] = item["checkpoint_id"] == best_trained["checkpoint_id"]
        item["is_terminal_endpoint"] = item["checkpoint_id"] == terminal_rec["checkpoint_id"]

    # Full-512 dev, Historical-256 dev, and Full-Train evaluation at scale endpoint & best candidate
    endpoint_evals: dict[str, Any] = {}
    if eval_endpoints_full:
        eval_targets = []
        # Always evaluate terminal endpoint and best_trained candidate (if different)
        eval_targets.append(("terminal", terminal_rec))
        if best_trained["checkpoint_id"] != terminal_rec["checkpoint_id"]:
            eval_targets.append(("best_candidate", best_trained))
        # Also evaluate epoch-005 if we extended past 5, for matched-epoch tables
        e5_rec = next((r for r in epoch_records if r["checkpoint_id"] == "epoch-005"), None)
        if e5_rec is not None and e5_rec["checkpoint_id"] not in {t[1]["checkpoint_id"] for t in eval_targets}:
            eval_targets.append(("epoch5_fixed", e5_rec))

        # Save terminal state so we can restore if loading earlier ckpt
        term_state = runner.trainable_state_dict()
        for tag, rec in eval_targets:
            cid = rec["checkpoint_id"]
            if cid != terminal_rec["checkpoint_id"]:
                # Load saved checkpoint weights into runner
                ck_folder = ckpt_dir / cid
                from kev.checkpoint import read_meta
                from safetensors.torch import load_file

                m_ck = read_meta(str(ck_folder))
                st_load: dict[str, Any] = {"head": m_ck.head}
                if arm == "H1":
                    st_load["h1_branch"] = load_file(str(ck_folder / "h1_branch.safetensors"))
                elif arm == "U1":
                    st_load["layer23_base"] = load_file(str(ck_folder / "layer23_base.safetensors"))
                runner.load_trainable_state_dict(st_load)
            else:
                runner.load_trainable_state_dict(term_state)

            t_fe0 = time.perf_counter()
            full_dev_preds = runner.predict_cached(
                dev_full_cache, dev_full_rows, None, batch_size=16,
                run_id=run_id, dataset_id=dataset_id, checkpoint_id=cid, split_name="dev-full-512",
                include_h1_components=(arm == "H1"),
            )
            hist_dev_preds = runner.predict_cached(
                dev_hist_cache, dev_hist_rows, None, batch_size=16,
                run_id=run_id, dataset_id=dataset_id, checkpoint_id=cid, split_name="dev-historical-256",
            )
            _write_jsonl_atomic(pred_dir / f"dev-full-512-{cid}.jsonl", full_dev_preds)
            _write_jsonl_atomic(pred_dir / f"dev-historical-256-{cid}.jsonl", hist_dev_preds)

            full_dev_m = evaluate_predictions(
                dev_full_rows, full_dev_preds,
                ref_predictions=reference_s0_preds["dev_full"] if reference_s0_preds else None,
                checkpoint_id=cid, reference_checkpoint_id="S0" if reference_s0_preds else None,
            )
            hist_dev_m = evaluate_predictions(
                dev_hist_rows, hist_dev_preds,
                ref_predictions=reference_s0_preds["dev_hist"] if reference_s0_preds else None,
                checkpoint_id=cid, reference_checkpoint_id="S0" if reference_s0_preds else None,
            )

            full_train_m = None
            if tag == "terminal":
                full_tr_preds = runner.predict_cached(
                    train_cache, train_rows, list(range(scale_n)), batch_size=16,
                    run_id=run_id, dataset_id=dataset_id, checkpoint_id=cid, split_name=dataset_id,
                )
                _write_jsonl_atomic(pred_dir / f"full-train-{cid}.jsonl", full_tr_preds)
                full_train_m = evaluate_predictions(
                    train_rows, full_tr_preds, checkpoint_id=cid, reference_checkpoint_id=None,
                )
            torch.cuda.synchronize()
            fe_sec = time.perf_counter() - t_fe0
            cumulative_eval_seconds += fe_sec

            endpoint_evals[tag] = {
                "checkpoint_id": cid,
                "epoch": rec["epoch"],
                "optimizer_step": rec["optimizer_step"],
                "examples_seen_total": rec["examples_seen_total"],
                "dev_full_512": full_dev_m,
                "dev_historical_256": hist_dev_m,
                "full_train": full_train_m,
                "eval_seconds": fe_sec,
            }
            _log(
                f"[{arm}/{dataset_id}/s{train_seed}] FULL EVAL {tag} ({cid}): "
                f"dev512 cost={full_dev_m['all']['mean_cost']:.4f} sev={full_dev_m['all']['severe_count']} "
                f"hit={full_dev_m['all']['best_rate']:.3f} | "
                f"hist256 cost={hist_dev_m['all']['mean_cost']:.4f} sev={hist_dev_m['all']['severe_count']}"
                + (f" | full_train hit={full_train_m['all']['best_rate']:.3f} ce={full_train_m['all']['teacher_ce_mean']:.4f}" if full_train_m else "")
            )

    write(ckpt_dir / "manifest.json", {
        "schema_version": 1,
        "run_id": run_id,
        "arm": arm,
        "dataset_id": dataset_id,
        "train_seed": train_seed,
        "checkpoints": ckpt_manifest,
    })

    # Clean up GPU memory before independent reload check
    del opt, runner
    improve_lora._free_cuda()

    # Select best full-512 candidate among evaluated checkpoints
    best_full_tag = min(
        endpoint_evals.keys(),
        key=lambda t: (
            endpoint_evals[t]["dev_full_512"]["all"]["mean_cost"],
            endpoint_evals[t]["dev_full_512"]["all"]["severe_count"],
            endpoint_evals[t]["optimizer_step"],
        ),
    ) if endpoint_evals else None

    summary = {
        "schema_version": 1,
        "status": "completed",
        "run_id": run_id,
        "arm": arm,
        "dataset_id": dataset_id,
        "scale_n": scale_n,
        "train_seed": train_seed,
        "completed_at": now_iso(),
        "config_sha256": resolved_cfg["config_sha256"],
        "completed_epochs": int(terminal_rec["epoch"]),
        "total_optimizer_updates": opt_step,
        "total_examples_seen": examples_seen,
        "actual_microbatch": micro,
        "stop_reason": stop_reason,
        "stop_category": stop_category,
        "common_exposure_20k_checkpoint": next(
            (r["checkpoint_id"] for r in epoch_records if r.get("is_common_exposure_20k")), None
        ),
        "best_fast_dev_trained_checkpoint": best_trained["checkpoint_id"],
        "best_fast_dev_including_s0": best_including_s0["checkpoint_id"],
        "terminal_checkpoint": terminal_rec["checkpoint_id"],
        "best_full_dev_tag": best_full_tag,
        "best_full_dev_checkpoint": endpoint_evals[best_full_tag]["checkpoint_id"] if best_full_tag else None,
        "endpoint_evaluations": endpoint_evals,
        "timing": {
            "cumulative_train_seconds": cumulative_train_seconds,
            "cumulative_eval_seconds": cumulative_eval_seconds,
        },
        "final_test_seeds_used": 0,
    }
    write(summary_path, summary)
    return summary


def verify_independent_reload_full512(
    *,
    base_dir: Path,
    ckpt_dir: Path,
    dev_full_rows: list[dict],
    cached_preds_path: Path,
    validation_json_path: Path,
    ckpt_manifest_path: Path,
    checkpoint_id: str,
) -> dict[str, Any]:
    """Independently reload a selected checkpoint from disk and verify parity on full 512 dev set."""
    t0 = time.perf_counter()
    reloaded = load_arm_checkpoint(base_dir, ckpt_dir, device="cuda", merge_adapter=False)
    load_sec = time.perf_counter() - t0
    try:
        t1 = time.perf_counter()
        live_preds = reloaded.predict_rows(dev_full_rows, batch_size=8, return_components=(reloaded.arm == "H1"))
        eval_sec = time.perf_counter() - t1
    finally:
        arm = reloaded.arm
        reloaded.close()

    cached_preds = read(cached_preds_path)
    diffs = []
    flips = []
    res_rms_sq = 0.0
    res_cnt = 0
    for row, lp, cp in zip(dev_full_rows, live_preds, cached_preds, strict=True):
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
        "n_rows": len(dev_full_rows),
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
        raise RuntimeError(f"H1 independent reload has zero residual logits (bypass bug?): {result}")
    if not result["passed"]:
        raise RuntimeError(f"Independent reload parity check failed on full 512 dev: {result}")

    # Update validation.json and checkpoints/manifest.json
    if validation_json_path.is_file():
        v = json.loads(validation_json_path.read_text(encoding="utf-8"))
        v["final_independent_reload_full512"] = result
        write(validation_json_path, v)
    if ckpt_manifest_path.is_file():
        cm = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
        for item in cm.get("checkpoints", []):
            if item["checkpoint_id"] == checkpoint_id:
                item["independent_reload_verified"] = True
                item["independent_reload_max_prob_diff"] = result["max_abs_prob_diff_vs_cached_training_path"]
        write(ckpt_manifest_path, cm)
    return result
