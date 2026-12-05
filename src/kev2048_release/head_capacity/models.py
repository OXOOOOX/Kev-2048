"""Model architectures, parameter scopes, and export/reload loaders for H0, H1, and U1."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import torch
import torch.nn as nn

from .. import device as device_mod, improve_lora, native
from ..assets import FILES
from ..data import digest


LOADER_VERSION = 1
H1_HEAD_TYPE = "enhanced_pointer_transformer_v1"
EXPECTED_PARAMS = {
    "H0": 524_800,
    "H1": 4_203_521,
    "U1": 18_877_440,
}

H1_ARCH_CONFIG = {
    "head_type": H1_HEAD_TYPE,
    "loader_version": LOADER_VERSION,
    "input": "full_final_hidden_sequence",
    "input_width": 1024,
    "width": 512,
    "layers": 1,
    "attention_heads": 8,
    "ffn_width": 2048,
    "activation": "gelu",
    "norm_first": True,
    "batch_first": True,
    "layer_norm_eps": 1e-5,
    "dropout": 0.0,
    "mask": "padding_only",
    "extra_learned_position_or_type_embedding": False,
    "readout": "layernorm_then_linear_at_legal_option_end_positions",
    "final_readout_zero_initialized": True,
    "composition": "old_pointer_logits_plus_residual_logits",
}


class EnhancedPointerHead(nn.Module):
    """H1: Original PointerHead + 1-layer width-512 Transformer residual branch over full sequence."""

    def __init__(
        self,
        base_head: nn.Module,
        init_seed: int,
        input_width: int = 1024,
        width: int = 512,
        nhead: int = 8,
        ffn_width: int = 2048,
        layer_norm_eps: float = 1e-5,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.base_head = deepcopy(base_head)
        self.input_width = input_width
        self.width = width
        self.nhead = nhead
        self.ffn_width = ffn_width
        self.layer_norm_eps = layer_norm_eps
        self.init_seed = init_seed
        self.residual_scale = float(residual_scale)

        # Isolate initialization RNG so creating H1 never perturbs global sample ordering.
        rng_state = device_mod.get_rng_state()
        try:
            torch.manual_seed(init_seed)
            self.proj = nn.Linear(input_width, width)
            self.encoder_layer = nn.TransformerEncoderLayer(
                d_model=width,
                nhead=nhead,
                dim_feedforward=ffn_width,
                dropout=0.0,
                activation="gelu",
                layer_norm_eps=layer_norm_eps,
                batch_first=True,
                norm_first=True,
            )
            self.norm = nn.LayerNorm(width, eps=layer_norm_eps)
            self.out_proj = nn.Linear(width, 1)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        finally:
            device_mod.set_rng_state(rng_state)

    def base_parameters(self) -> list[nn.Parameter]:
        return list(self.base_head.parameters())

    def branch_parameters(self) -> list[nn.Parameter]:
        return [
            *self.proj.parameters(),
            *self.encoder_layer.parameters(),
            *self.norm.parameters(),
            *self.out_proj.parameters(),
        ]

    def forward_components(
        self,
        hidden_padded: torch.Tensor,
        lengths: torch.Tensor,
        decide_idx: list[int],
        opt_indices: list[list[int]],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Compute (final_logits, base_logits, residual_logits) for a batch of full sequences."""
        bsz, max_len, _ = hidden_padded.shape
        pos = torch.arange(max_len, device=hidden_padded.device).unsqueeze(0)
        key_padding_mask = pos >= lengths.unsqueeze(1)  # True = padded

        x = self.proj(hidden_padded)
        # Padding-only mask, no causal mask, no extra learned position/type embeddings.
        x = self.encoder_layer(x, src_mask=None, src_key_padding_mask=key_padding_mask, is_causal=False)
        x = self.norm(x)

        final_logits: list[torch.Tensor] = []
        base_logits: list[torch.Tensor] = []
        res_logits: list[torch.Tensor] = []
        for i in range(bsz):
            oi = opt_indices[i]
            d = decide_idx[i]
            oi_t = torch.tensor(oi, dtype=torch.long, device=hidden_padded.device)
            b_z = self.base_head(hidden_padded[i, d], hidden_padded[i, oi_t])
            r_z = self.out_proj(x[i, oi_t]).squeeze(-1) * self.residual_scale
            base_logits.append(b_z)
            res_logits.append(r_z)
            final_logits.append(b_z + r_z)
        return final_logits, base_logits, res_logits

    def forward(
        self,
        hidden_padded: torch.Tensor,
        lengths: torch.Tensor,
        decide_idx: list[int],
        opt_indices: list[list[int]],
    ) -> list[torch.Tensor]:
        final_logits, _, _ = self.forward_components(hidden_padded, lengths, decide_idx, opt_indices)
        return final_logits

    def branch_state_dict(self) -> dict[str, torch.Tensor]:
        out = {}
        for prefix, mod in (
            ("proj", self.proj),
            ("encoder_layer", self.encoder_layer),
            ("norm", self.norm),
            ("out_proj", self.out_proj),
        ):
            for k, v in mod.state_dict().items():
                out[f"{prefix}.{k}"] = v.detach().cpu().clone()
        return out

    def load_branch_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        by_prefix: dict[str, dict[str, torch.Tensor]] = {
            "proj": {}, "encoder_layer": {}, "norm": {}, "out_proj": {}
        }
        for k, v in state.items():
            prefix, _, sub = k.partition(".")
            if prefix not in by_prefix:
                raise ValueError(f"Unexpected H1 branch key: {k}")
            by_prefix[prefix][sub] = v
        self.proj.load_state_dict(by_prefix["proj"], strict=True)
        self.encoder_layer.load_state_dict(by_prefix["encoder_layer"], strict=True)
        self.norm.load_state_dict(by_prefix["norm"], strict=True)
        self.out_proj.load_state_dict(by_prefix["out_proj"], strict=True)


def get_base_lm(model) -> nn.Module:
    """Return the underlying Qwen3_5TextModel whether PeftModel or merged."""
    lm = model.lm
    if hasattr(lm, "base_model") and hasattr(lm.base_model, "model"):
        return lm.base_model.model
    return lm


def layer23_original_named_parameters(model) -> list[tuple[str, nn.Parameter]]:
    """Return the exact 11 original base parameters of Qwen layer 23 (excluding all LoRA & outer norm)."""
    params = []
    for name, param in model.lm.named_parameters():
        if ".layers.23." in name and not improve_lora._adapter_parameter(name):
            params.append(("lm." + name, param))
    return params


def layer23_lora_named_parameters(model) -> list[tuple[str, nn.Parameter]]:
    params = []
    for name, param in model.lm.named_parameters():
        if ".layers.23." in name and improve_lora._adapter_parameter(name):
            params.append(("lm." + name, param))
    return params


def layer23_base_state_dict(model) -> dict[str, torch.Tensor]:
    """Snapshot the 11 trainable original parameters of layer 23 (keyed relative to base_lm.layers[23])."""
    base_lm = get_base_lm(model)
    l23 = base_lm.layers[23]
    out = {}
    for name, param in l23.named_parameters():
        if improve_lora._adapter_parameter(name):
            continue
        out[name] = param.detach().cpu().clone()
    return out


def load_layer23_base_state_dict(model, state: dict[str, torch.Tensor]) -> int:
    """Strictly load the 11 original layer-23 base parameters into an unmerged PeftModel."""
    base_lm = get_base_lm(model)
    l23 = base_lm.layers[23]
    expected = {n: p for n, p in l23.named_parameters() if not improve_lora._adapter_parameter(n)}
    if set(state.keys()) != set(expected.keys()):
        raise ValueError(
            f"Layer 23 state key mismatch: missing={sorted(set(expected) - set(state))}, "
            f"unexpected={sorted(set(state) - set(expected))}"
        )
    with torch.no_grad():
        for name, param in expected.items():
            src = state[name]
            if src.shape != param.shape or src.dtype != torch.float32:
                raise ValueError(f"Layer 23 tensor {name} shape/dtype mismatch: {src.shape}/{src.dtype} vs {param.shape}/{param.dtype}")
            param.copy_(src.to(device=param.device, dtype=param.dtype))
    return len(expected)


def frozen_parameter_digest(model, exclude_names: set[str]) -> str:
    """SHA-256 over all frozen parameters (names, shapes, dtypes, raw bytes) to prove zero drift."""
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if name in exclude_names:
            continue
        if param.requires_grad or param.grad is not None:
            raise ValueError(f"Frozen parameter acquired grad/requires_grad: {name}")
        h.update(f"{name}|{param.dtype}|{tuple(param.shape)}".encode("utf-8"))
        for chunk in param.detach().reshape(-1).split(1 << 20):
            h.update(memoryview(chunk.to("cpu").contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


class Layer23Tail(nn.Module):
    """Exact prefix-cached tail for U1: runs layer 23 (with frozen LoRA) + frozen final norm + PointerHead."""

    def __init__(self, base_lm: nn.Module, head: nn.Module):
        super().__init__()
        self.layer23 = base_lm.layers[23]
        self.rotary_emb = base_lm.rotary_emb
        self.norm = base_lm.norm
        self.config = base_lm.config
        self.head = head

    def forward(
        self,
        h_pre23_padded: torch.Tensor,
        pos_padded: torch.Tensor,
        att_padded: torch.Tensor,
        decide_idx: list[int],
        opt_indices: list[list[int]],
    ) -> list[torch.Tensor]:
        from transformers.masking_utils import create_causal_mask

        # Mirror Qwen3_5TextModel.forward lines 30-68 identically
        position_ids_4 = pos_padded[None, ...].expand(4, pos_padded.shape[0], -1)
        text_position_ids = position_ids_4[0]
        position_ids_3 = position_ids_4[1:]

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=h_pre23_padded,
            attention_mask=att_padded,
            cache=None,
            position_ids=text_position_ids,
        )
        position_embeddings = self.rotary_emb(h_pre23_padded, position_ids_3)
        h = self.layer23(
            h_pre23_padded,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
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


def configure_u1_trainable(model) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Set requires_grad for U1: head + layer 23 original base params ONLY; freeze everything else."""
    model.requires_grad_(False)
    head_named = [("head." + n, p) for n, p in model.head.named_parameters()]
    l23_named = layer23_original_named_parameters(model)
    for _, p in head_named:
        p.requires_grad_(True)
    for _, p in l23_named:
        p.requires_grad_(True)
    total = sum(p.numel() for _, p in head_named) + sum(p.numel() for _, p in l23_named)
    if total != EXPECTED_PARAMS["U1"]:
        raise ValueError(f"U1 trainable parameter count {total} != expected {EXPECTED_PARAMS['U1']}")
    return head_named, l23_named


def parameter_manifest(arm: str, groups: dict[str, list[tuple[str, nn.Parameter]]]) -> dict[str, Any]:
    total = 0
    manifest_groups = {}
    for gname, items in groups.items():
        g_total = sum(p.numel() for _, p in items)
        total += g_total
        manifest_groups[gname] = {
            "count": g_total,
            "tensor_count": len(items),
            "tensors": [{"name": n, "shape": list(p.shape), "numel": p.numel(), "dtype": str(p.dtype)} for n, p in items],
        }
    expected = EXPECTED_PARAMS[arm]
    if total != expected:
        raise ValueError(f"{arm} trainable parameter count {total} != expected {expected}")
    return {
        "arm": arm,
        "total_trainable_parameters": total,
        "expected_trainable_parameters": expected,
        "matches_expected": total == expected,
        "groups": manifest_groups,
    }


def load_unmerged_s0(base_dir: Path, s0_dir: Path, device: str = "cuda"):
    """Load Qwen base + official LoRA unmerged in FP32 with S0 head and dropout=0."""
    from .. import round21_lora_fit as fit

    device = device_mod.require_available(device)
    tok, model, meta = improve_lora._unmerged(base_dir.resolve(), s0_dir.resolve(), device=device)
    fit.no_dropout(model)
    model.lm.gradient_checkpointing_disable()
    return tok, model, meta


@torch.no_grad()
def live_full_hidden(model, encoded: list[dict]) -> tuple[list[torch.Tensor], list[int], list[list[int]]]:
    """Run live unmerged Qwen backbone returning full final hidden sequences [L_i, 1024] + readout positions."""
    from kev.model import rows_of

    layouts = []
    decide_idx = []
    opt_indices = []
    for enc in encoded:
        state, positions, questions = rows_of(enc)
        if len(questions) != 1:
            raise ValueError("Expected exactly 1 question per board")
        q = questions[0]
        layouts.append((state + q["ids"], positions + q["pos"]))
        decide_idx.append(len(state) + q["decide"])
        opt_indices.append([len(state) + p for p in q["opts"]])
    hidden_list = model._rows_hidden(layouts)
    return hidden_list, decide_idx, opt_indices


def pad_hidden_batch(hidden_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad list of [L_i, d] FP32 tensors into ([B, L_max, d], [B] lengths)."""
    device = hidden_list[0].device
    dtype = hidden_list[0].dtype
    d = hidden_list[0].shape[-1]
    lengths = torch.tensor([h.shape[0] for h in hidden_list], dtype=torch.long, device=device)
    max_len = int(lengths.max().item())
    padded = torch.zeros((len(hidden_list), max_len, d), dtype=dtype, device=device)
    for i, h in enumerate(hidden_list):
        padded[i, : h.shape[0]] = h
    return padded, lengths


def save_arm_checkpoint(
    folder: Path,
    arm: str,
    meta,
    initial_dir: Path,
    *,
    head_state: dict[str, torch.Tensor],
    h1_branch_state: dict[str, torch.Tensor] | None = None,
    u1_layer23_state: dict[str, torch.Tensor] | None = None,
    extra_meta: dict[str, Any] | None = None,
    residual_scale: float = 1.0,
) -> dict[str, Any]:
    """Atomically save a checkpoint for H0, H1, or U1 with full loader metadata & hashes."""
    from kev.checkpoint import write_meta
    from safetensors.torch import save_file

    folder = Path(folder)
    tmp = folder.parent / (folder.name + ".pending")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        shutil.copyfile(initial_dir / name, tmp / name)

    hc_meta: dict[str, Any] = {
        "arm": arm,
        "loader_version": LOADER_VERSION,
        "head_type": H1_HEAD_TYPE if arm == "H1" else "pointer_head_v1",
        **(extra_meta or {}),
    }

    if arm == "H1":
        if h1_branch_state is None:
            raise ValueError("H1 checkpoint requires h1_branch_state")
        branch_path = tmp / "h1_branch.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in h1_branch_state.items()}, branch_path, metadata={"format": "pt"})
        res_scale = float(residual_scale)
        hc_meta["h1_arch"] = {**H1_ARCH_CONFIG, "residual_scale": res_scale}
        hc_meta["h1_residual_scale"] = res_scale
        hc_meta["h1_branch_file"] = "h1_branch.safetensors"
        hc_meta["h1_branch_sha256"] = digest(branch_path)
        hc_meta["h1_branch_keys"] = sorted(h1_branch_state.keys())
    elif arm == "U1":
        if u1_layer23_state is None:
            raise ValueError("U1 checkpoint requires u1_layer23_state")
        l23_path = tmp / "layer23_base.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in u1_layer23_state.items()}, l23_path, metadata={"format": "pt"})
        hc_meta["unfrozen_base_layer_indices"] = [23]
        hc_meta["train_lora"] = False
        hc_meta["layer_delta_file"] = "layer23_base.safetensors"
        hc_meta["layer_delta_sha256"] = digest(l23_path)
        hc_meta["layer_delta_keys"] = sorted(u1_layer23_state.keys())
        hc_meta["load_order"] = [
            "load_qwen_base_fp32",
            "attach_official_lora_unmerged",
            "load_layer23_base_safetensors_strict",
            "load_pointer_head_pt",
        ]

    saved_meta = replace(
        meta,
        head={k: v.detach().cpu().clone() for k, v in head_state.items()},
        temperature=1.0,
        extra={**meta.extra, "head_capacity": hc_meta},
    )
    write_meta(str(tmp), saved_meta)

    if folder.exists():
        shutil.rmtree(folder)
    import time as _time
    for _delay in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        try:
            tmp.rename(folder)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            _time.sleep(_delay)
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
        "loader_version": LOADER_VERSION,
        "head_type": hc_meta["head_type"],
        "files": file_hashes,
        "total_bytes": total_bytes,
    }


class ReloadedArmModel:
    """Independent full-model evaluator for H0, H1, and U1 checkpoints (FP32, no shortcut bypass)."""

    def __init__(self, arm: str, tok, model, h1_head: EnhancedPointerHead | None, ckpt_meta: dict[str, Any]):
        self.arm = arm
        self.tok = tok
        self.model = model
        self.h1_head = h1_head
        self.ckpt_meta = ckpt_meta

    @torch.no_grad()
    def predict_rows(
        self,
        rows: list[dict],
        batch_size: int = 8,
        return_components: bool = False,
        amp_bf16: bool = False,
    ) -> list[dict]:
        from .. import round21_lora_fit as fit

        encoded = [native.record(self.tok, self.model, r) for r in rows]
        dev = next(self.model.parameters()).device.type
        results = []
        with device_mod.autocast_context(dev, amp_bf16=amp_bf16):
            for start in range(0, len(rows), batch_size):
                chunk_rows = rows[start : start + batch_size]
                chunk_enc = encoded[start : start + batch_size]
                if self.arm == "H1":
                    assert self.h1_head is not None
                    hidden_list, dec_idx, opt_idx = live_full_hidden(self.model, chunk_enc)
                    h_pad, lengths = pad_hidden_batch(hidden_list)
                    final_z, base_z, res_z = self.h1_head.forward_components(h_pad, lengths, dec_idx, opt_idx)
                    for row, z, bz, rz in zip(chunk_rows, final_z, base_z, res_z, strict=True):
                        probs = z.float().softmax(-1).cpu().tolist()
                        pred = row["valid_moves"][max(range(len(probs)), key=probs.__getitem__)]
                        rec = {
                            "predicted": pred,
                            "probabilities": probs,
                            "logits": z.float().cpu().tolist(),
                        }
                        if return_components:
                            rec["base_logits"] = bz.float().cpu().tolist()
                            rec["residual_logits"] = rz.float().cpu().tolist()
                        results.append(rec)
                else:
                    logits = fit.live_logits(self.model, chunk_enc)
                    for row, z in zip(chunk_rows, logits, strict=True):
                        probs = z.float().softmax(-1).cpu().tolist()
                        pred = row["valid_moves"][max(range(len(probs)), key=probs.__getitem__)]
                        results.append({
                            "predicted": pred,
                            "probabilities": probs,
                            "logits": z.float().cpu().tolist(),
                        })
        return results

    def close(self):
        del self.model, self.h1_head, self.tok
        improve_lora._free_cuda()


def load_arm_checkpoint(
    base_dir: Path,
    ckpt_dir: Path,
    device: str = "cuda",
    *,
    merge_adapter: bool = False,
) -> ReloadedArmModel:
    """Independently reload a saved H0, H1, or U1 checkpoint from disk with strict hash verification."""
    from kev.checkpoint import Checkpoint, LoadOptions
    from safetensors.torch import load_file
    from .. import round21_lora_fit as fit

    device = device_mod.require_available(device)
    base_dir = Path(base_dir).resolve()
    ckpt_dir = Path(ckpt_dir).resolve()
    ck = Checkpoint(str(ckpt_dir))
    hc_meta = ck.meta.extra.get("head_capacity")
    if hc_meta is None:
        # Legacy S0 or R21 checkpoint (H0 compatible)
        arm = "H0"
        hc_meta = {"arm": "H0", "loader_version": 0, "head_type": "pointer_head_v1"}
    else:
        arm = hc_meta["arm"]

    ck.meta.base = str(base_dir)
    ck.meta.base_revision = None
    # Load unmerged first so U1 can apply layer23_base.safetensors BEFORE any optional merge
    tok, model = ck.load(device, LoadOptions(dtype=torch.float32, merge=False, temperature=1.0))
    fit.no_dropout(model)
    model.eval().requires_grad_(False)
    model.lm.gradient_checkpointing_disable()

    h1_head = None
    if arm == "H1":
        bfile = ckpt_dir / hc_meta["h1_branch_file"]
        if digest(bfile) != hc_meta["h1_branch_sha256"]:
            raise ValueError(f"H1 branch file SHA-256 mismatch: {bfile}")
        arch = hc_meta["h1_arch"]
        res_scale = float(hc_meta.get("h1_residual_scale", arch.get("residual_scale", 1.0)))
        h1_head = EnhancedPointerHead(
            base_head=model.head,
            init_seed=0,
            input_width=arch["input_width"],
            width=arch["width"],
            nhead=arch["attention_heads"],
            ffn_width=arch["ffn_width"],
            layer_norm_eps=arch["layer_norm_eps"],
            residual_scale=res_scale,
        ).to(device=device, dtype=torch.float32)
        branch_state = load_file(str(bfile))
        h1_head.load_branch_state_dict(branch_state)
        h1_head.eval().requires_grad_(False)
        if merge_adapter:
            model.lm = model.lm.merge_and_unload()
    elif arm == "U1":
        lfile = ckpt_dir / hc_meta["layer_delta_file"]
        if digest(lfile) != hc_meta["layer_delta_sha256"]:
            raise ValueError(f"U1 layer23 delta SHA-256 mismatch: {lfile}")
        l23_state = load_file(str(lfile))
        if sorted(l23_state.keys()) != hc_meta["layer_delta_keys"]:
            raise ValueError("U1 layer23 delta keys differ from metadata")
        loaded_count = load_layer23_base_state_dict(model, l23_state)
        if loaded_count != 11:
            raise ValueError(f"Expected 11 layer23 base tensors, loaded {loaded_count}")
        if merge_adapter:
            model.lm = model.lm.merge_and_unload()
    elif arm == "H0":
        if merge_adapter:
            model.lm = model.lm.merge_and_unload()
    else:
        raise ValueError(f"Unsupported arm in checkpoint: {arm}")

    return ReloadedArmModel(arm=arm, tok=tok, model=model, h1_head=h1_head, ckpt_meta=hc_meta)
