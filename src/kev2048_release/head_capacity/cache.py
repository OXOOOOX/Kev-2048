"""Full-sequence FP32 mmap feature cache for H0, H1 (h_final), and U1 (h_pre23)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .. import native
from ..data import digest, write
from ..preparation import identity
from .models import get_base_lm


CACHE_FORMAT_VERSION = 1


def build_cache_key(
    *,
    base_dir: Path,
    adapter_dir: Path,
    rows_sha256: str,
    encode_batch: int,
    encoder_identity: dict[str, Any],
) -> str:
    from .. import feature_cache

    inputs = feature_cache.frozen_inputs(base_dir, adapter_dir)
    files = {}
    for name, (path, *_rest) in sorted(inputs.items()):
        files[name] = digest(path)
    return identity({
        "format_version": CACHE_FORMAT_VERSION,
        "code_sha256": digest(Path(__file__)),
        "files": files,
        "rows_sha256": rows_sha256,
        "encode_batch": encode_batch,
        "dtype": "float32",
        "include_pre23": True,
        "encoder": encoder_identity,
    })


@torch.no_grad()
def encode_batch_dual(model, encoded_chunk: list[dict]) -> tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]]]:
    """Run frozen backbone once to extract both h_final [L_i, d] and h_pre23 [L_i, d] plus metadata."""
    from kev.model import rows_of

    layouts = []
    meta_rows = []
    for enc in encoded_chunk:
        state, positions, questions = rows_of(enc)
        if len(questions) != 1:
            raise ValueError("Expected exactly one question per board")
        q = questions[0]
        full_ids = state + q["ids"]
        full_pos = positions + q["pos"]
        layouts.append((full_ids, full_pos))
        meta_rows.append({
            "length": len(full_ids),
            "decide_idx": len(state) + q["decide"],
            "opt_indices": [len(state) + p for p in q["opts"]],
            "pos_ids": full_pos,
        })

    base_lm = get_base_lm(model)
    captured: list[torch.Tensor] = []

    def _pre_hook(_mod, args):
        captured.append(args[0].detach().float())

    handle = base_lm.layers[23].register_forward_pre_hook(_pre_hook)
    try:
        h_final_list = model._rows_hidden(layouts)
    finally:
        handle.remove()

    if len(captured) != 1 or captured[0].shape[0] != len(layouts):
        raise RuntimeError(f"Expected 1 layer-23 pre-hook tensor of batch {len(layouts)}, got {len(captured)}")

    pre23_padded = captured[0]
    h_pre23_list = [pre23_padded[i, : m["length"]].clone() for i, m in enumerate(meta_rows)]
    return h_final_list, h_pre23_list, meta_rows


class FullSequenceCache:
    """Memory-mapped FP32 full-sequence cache serving H0, H1, and U1 batches on demand."""

    def __init__(self, folder: Path, expected_key: str | None = None):
        self.folder = Path(folder).resolve()
        meta_path = self.folder / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing cache meta.json in {self.folder}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if expected_key is not None and self.meta["cache_key"] != expected_key:
            raise ValueError(f"Cache key mismatch in {self.folder}: {self.meta['cache_key']} != {expected_key}")

        self.row_count = int(self.meta["row_count"])
        self.total_tokens = int(self.meta["total_tokens"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.has_pre23 = bool(self.meta.get("has_pre23", True))

        idx = np.load(self.folder / "index.npz")
        self.offsets = idx["offsets"]
        self.lengths = idx["lengths"]
        self.decide_idx = idx["decide_idx"]
        self.opt_offsets = idx["opt_offsets"]
        self.opt_indices = idx["opt_indices"]
        self.pos_ids = idx["pos_ids"]

        self.h_final = np.memmap(
            self.folder / "h_final.fp32.bin",
            dtype=np.float32,
            mode="r",
            shape=(self.total_tokens, self.hidden_size),
        )
        self.h_pre23 = (
            np.memmap(
                self.folder / "h_pre23.fp32.bin",
                dtype=np.float32,
                mode="r",
                shape=(self.total_tokens, self.hidden_size),
            )
            if self.has_pre23
            else None
        )

    def _opts_for(self, idx: int) -> list[int]:
        s, e = int(self.opt_offsets[idx]), int(self.opt_offsets[idx + 1])
        return self.opt_indices[s:e].tolist()

    def load_h0_batch(self, indices: list[int], device: str | torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return list of (h_decide [1024], h_opts [K, 1024]) on device."""
        out = []
        for idx in indices:
            off = int(self.offsets[idx])
            d = int(self.decide_idx[idx])
            opts = self._opts_for(idx)
            q_np = np.array(self.h_final[off + d], copy=True)
            k_np = np.array(self.h_final[[off + o for o in opts]], copy=True)
            out.append((
                torch.from_numpy(q_np).to(device=device, dtype=torch.float32),
                torch.from_numpy(k_np).to(device=device, dtype=torch.float32),
            ))
        return out

    def load_h1_batch(
        self, indices: list[int], device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, list[int], list[list[int]]]:
        """Return (h_padded [B, L_max, 1024], lengths [B], decide_idx, opt_indices) on device."""
        bsz = len(indices)
        lens = [int(self.lengths[i]) for i in indices]
        max_len = max(lens)
        buf = np.zeros((bsz, max_len, self.hidden_size), dtype=np.float32)
        dec_list = []
        opt_list = []
        for b, idx in enumerate(indices):
            s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
            buf[b, : e - s] = self.h_final[s:e]
            dec_list.append(int(self.decide_idx[idx]))
            opt_list.append(self._opts_for(idx))
        h_pad = torch.from_numpy(buf).to(device=device, dtype=torch.float32)
        lengths_t = torch.tensor(lens, dtype=torch.long, device=device)
        return h_pad, lengths_t, dec_list, opt_list

    def load_u1_batch(
        self, indices: list[int], device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[list[int]]]:
        """Return (h_pre23_padded [B, L_max, 1024], pos_padded [B, L_max], att_padded [B, L_max], decide_idx, opt_indices)."""
        if self.h_pre23 is None:
            raise RuntimeError("This cache does not contain h_pre23 for U1")
        bsz = len(indices)
        lens = [int(self.lengths[i]) for i in indices]
        max_len = max(lens)
        buf = np.zeros((bsz, max_len, self.hidden_size), dtype=np.float32)
        pos_buf = np.zeros((bsz, max_len), dtype=np.int64)
        att_buf = np.zeros((bsz, max_len), dtype=np.int64)
        dec_list = []
        opt_list = []
        for b, idx in enumerate(indices):
            s, e = int(self.offsets[idx]), int(self.offsets[idx + 1])
            L = e - s
            buf[b, :L] = self.h_pre23[s:e]
            pos_buf[b, :L] = self.pos_ids[s:e]
            att_buf[b, :L] = 1
            dec_list.append(int(self.decide_idx[idx]))
            opt_list.append(self._opts_for(idx))
        return (
            torch.from_numpy(buf).to(device=device, dtype=torch.float32),
            torch.from_numpy(pos_buf).to(device=device, dtype=torch.long),
            torch.from_numpy(att_buf).to(device=device, dtype=torch.long),
            dec_list,
            opt_list,
        )

    def close(self):
        # Release memmap handles on Windows before any file operations
        if hasattr(self, "h_final") and self.h_final is not None:
            del self.h_final
            self.h_final = None
        if hasattr(self, "h_pre23") and self.h_pre23 is not None:
            del self.h_pre23
            self.h_pre23 = None


def build_or_load_cache(
    cache_root: Path,
    split_name: str,
    rows: list[dict],
    rows_sha256: str,
    *,
    base_dir: Path,
    adapter_dir: Path,
    tok,
    model,
    meta,
    encode_batch: int = 8,
    include_pre23: bool = True,
    progress_cb=None,
) -> tuple[FullSequenceCache, dict[str, Any]]:
    """Build (streaming to disk) or load an existing verified full-sequence FP32 cache."""
    encoder_id = native._encoding_identity(tok, model, meta, "cuda")
    key = build_cache_key(
        base_dir=base_dir,
        adapter_dir=adapter_dir,
        rows_sha256=rows_sha256,
        encode_batch=encode_batch,
        encoder_identity=encoder_id,
    )
    folder = Path(cache_root).resolve() / f"{split_name}-{key[:16]}"
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("cache_key") == key and saved.get("row_count") == len(rows):
            if (not include_pre23) or saved.get("has_pre23", False):
                cache = FullSequenceCache(folder, expected_key=key)
                return cache, {
                    "status": "hit",
                    "split": split_name,
                    "cache_key": key,
                    "folder": str(folder),
                    "total_bytes": saved["total_bytes"],
                    "encode_seconds": 0.0,
                    "row_count": len(rows),
                    "total_tokens": saved["total_tokens"],
                }

    folder.mkdir(parents=True, exist_ok=True)
    hidden_size = int(model.lm.config.hidden_size)
    offsets = [0]
    lengths = []
    decide_list = []
    opt_offsets = [0]
    opt_indices = []
    pos_ids = []

    h_final_tmp = folder / "h_final.fp32.bin.tmp"
    h_pre23_tmp = folder / "h_pre23.fp32.bin.tmp"
    sha_final = hashlib.sha256()
    sha_pre23 = hashlib.sha256()

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    f_final = h_final_tmp.open("wb")
    f_pre23 = h_pre23_tmp.open("wb") if include_pre23 else None
    try:
        for start in range(0, len(rows), encode_batch):
            chunk_rows = rows[start : start + encode_batch]
            chunk_enc = [native.record(tok, model, r) for r in chunk_rows]
            h_final_list, h_pre23_list, mrows = encode_batch_dual(model, chunk_enc)
            for hf, hp, m in zip(h_final_list, h_pre23_list, mrows, strict=True):
                if hf.dtype != torch.float32 or not bool(torch.isfinite(hf).all()):
                    raise ValueError("Nonfinite or non-FP32 h_final encountered during caching")
                b_final = hf.detach().cpu().contiguous().numpy().tobytes()
                f_final.write(b_final)
                sha_final.update(b_final)
                if f_pre23 is not None:
                    if hp.dtype != torch.float32 or not bool(torch.isfinite(hp).all()):
                        raise ValueError("Nonfinite or non-FP32 h_pre23 encountered during caching")
                    b_pre = hp.detach().cpu().contiguous().numpy().tobytes()
                    f_pre23.write(b_pre)
                    sha_pre23.update(b_pre)
                L = m["length"]
                offsets.append(offsets[-1] + L)
                lengths.append(L)
                decide_list.append(m["decide_idx"])
                opt_indices.extend(m["opt_indices"])
                opt_offsets.append(len(opt_indices))
                pos_ids.extend(m["pos_ids"])
            done = min(start + encode_batch, len(rows))
            if progress_cb and (done % 512 == 0 or done == len(rows)):
                progress_cb(split_name, done, len(rows), time.perf_counter() - t0)
    finally:
        f_final.close()
        if f_pre23 is not None:
            f_pre23.close()

    torch.cuda.synchronize()
    encode_seconds = time.perf_counter() - t0

    h_final_path = folder / "h_final.fp32.bin"
    h_final_tmp.replace(h_final_path)
    h_pre23_path = folder / "h_pre23.fp32.bin"
    if include_pre23:
        h_pre23_tmp.replace(h_pre23_path)

    idx_path = folder / "index.npz"
    np.savez(
        idx_path,
        offsets=np.asarray(offsets, dtype=np.int64),
        lengths=np.asarray(lengths, dtype=np.int32),
        decide_idx=np.asarray(decide_list, dtype=np.int32),
        opt_offsets=np.asarray(opt_offsets, dtype=np.int64),
        opt_indices=np.asarray(opt_indices, dtype=np.int32),
        pos_ids=np.asarray(pos_ids, dtype=np.int32),
    )

    total_tokens = offsets[-1]
    bytes_final = h_final_path.stat().st_size
    bytes_pre23 = h_pre23_path.stat().st_size if include_pre23 else 0
    bytes_idx = idx_path.stat().st_size
    total_bytes = bytes_final + bytes_pre23 + bytes_idx

    meta_obj = {
        "format_version": CACHE_FORMAT_VERSION,
        "split": split_name,
        "cache_key": key,
        "rows_sha256": rows_sha256,
        "row_count": len(rows),
        "total_tokens": total_tokens,
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
        "mean_length": float(total_tokens / len(rows)),
        "hidden_size": hidden_size,
        "dtype": "float32",
        "encode_batch": encode_batch,
        "has_pre23": include_pre23,
        "encode_seconds": encode_seconds,
        "bytes_h_final": bytes_final,
        "bytes_h_pre23": bytes_pre23,
        "bytes_index": bytes_idx,
        "total_bytes": total_bytes,
        "sha256_h_final": sha_final.hexdigest(),
        "sha256_h_pre23": sha_pre23.hexdigest() if include_pre23 else None,
        "sha256_index": digest(idx_path),
    }
    write(meta_path, meta_obj)

    cache = FullSequenceCache(folder, expected_key=key)
    return cache, {
        "status": "miss_built",
        "split": split_name,
        "cache_key": key,
        "folder": str(folder),
        "total_bytes": total_bytes,
        "bytes_h_final": bytes_final,
        "bytes_h_pre23": bytes_pre23,
        "encode_seconds": encode_seconds,
        "row_count": len(rows),
        "total_tokens": total_tokens,
    }
