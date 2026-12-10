"""Cross-platform device, synchronization, runtime identity, and memory helpers.

All PyTorch imports are kept lazy inside functions so zero-dependency CLI
commands such as ``verify-data`` continue to run without ML dependencies.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import os
import platform
import subprocess
import sys


DEVICES = ("cpu", "cuda", "mps")
INFERENCE_BACKENDS = ("torch", "mlx", "auto")


def normalize_device(device: str) -> str:
    """Validate and return a supported compute device name."""
    if device not in DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {DEVICES}")
    return device


def mlx_available() -> bool:
    """Return True when both mlx and mlx-lm are importable."""
    return bool(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_lm"))


def is_available(device: str) -> bool:
    """Return whether the requested device is available in the current runtime."""
    device = normalize_device(device)
    if device == "cpu":
        return True
    import torch

    if device == "cuda":
        return bool(torch.cuda.is_available())
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def default_accelerator() -> str:
    """Return the preferred accelerator ('cuda', then 'mps', then 'cpu')."""
    if is_available("cuda"):
        return "cuda"
    if is_available("mps"):
        return "mps"
    return "cpu"


def require_available(device: str) -> str:
    """Validate device availability and raise an actionable RuntimeError if missing."""
    device = normalize_device(device)
    if is_available(device):
        return device
    if device == "cuda":
        raise RuntimeError("CUDA unavailable; install a compatible CUDA PyTorch wheel")
    raise RuntimeError(
        "Apple Silicon MPS unavailable; install macOS arm64 PyTorch with MPS support or pass --device cpu"
    )


def sync(device: str) -> None:
    """Synchronize queued accelerator kernels before timing or checkpoint boundaries."""
    device = normalize_device(device)
    if device == "cpu":
        return
    import torch

    if device == "cuda":
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        return
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "synchronize"):
        mps.synchronize()


def empty_cache(device: str) -> None:
    """Release cached allocator buffers back to the accelerator/unified memory pool."""
    device = normalize_device(device)
    if device == "cpu":
        return
    import torch

    if device == "cuda":
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        return
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "empty_cache"):
        mps.empty_cache()


def free_memory(device: str | None = None) -> None:
    """Run garbage collection and release cached memory on the target or active accelerator."""
    gc.collect()
    if device is not None:
        empty_cache(device)
        return
    import torch

    if torch.cuda.is_available():
        empty_cache("cuda")
    if is_available("mps"):
        empty_cache("mps")


def is_oom_error(exc: BaseException) -> bool:
    """Return True when exc represents a CUDA or Apple Silicon MPS out-of-memory failure."""
    import torch

    if isinstance(exc, torch.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(marker in msg for marker in ("out of memory", "mps backend out of memory"))
    return False


def reset_peak_memory_stats(device: str) -> None:
    """Reset peak device memory tracking where supported (CUDA)."""
    device = normalize_device(device)
    if device != "cuda":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb(device: str) -> float:
    """Return peak/current accelerator memory usage in GiB for CUDA or Apple Silicon MPS."""
    device = normalize_device(device)
    import torch

    if device == "cuda":
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024**3))
        return 0.0
    if device == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None:
            values = []
            for fn_name in ("current_allocated_memory", "driver_allocated_memory"):
                fn = getattr(mps, fn_name, None)
                if callable(fn):
                    try:
                        values.append(int(fn()))
                    except Exception:
                        pass
            if values:
                return float(max(values) / (1024**3))
        rss = rss_bytes()
        return float(rss / (1024**3)) if rss is not None else 0.0
    return 0.0


def manual_seed(device: str, seed: int) -> None:
    """Seed PyTorch CPU and active accelerator RNGs."""
    device = normalize_device(device)
    import torch

    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif device == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "manual_seed"):
            mps.manual_seed(seed)


def get_rng_state() -> dict:
    """Snapshot CPU, CUDA, and MPS RNG states for isolated initialization."""
    import torch

    state = {
        "cpu": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "mps": None,
    }
    mps = getattr(torch, "mps", None)
    if is_available("mps") and mps is not None and hasattr(mps, "get_rng_state"):
        try:
            state["mps"] = mps.get_rng_state()
        except Exception:
            state["mps"] = None
    return state


def set_rng_state(state: dict) -> None:
    """Restore CPU, CUDA, and MPS RNG states captured by get_rng_state()."""
    import torch

    torch.random.set_rng_state(state["cpu"])
    if state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state.get("mps") is not None:
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "set_rng_state"):
            mps.set_rng_state(state["mps"])


def configure_runtime(device: str, threads: int, seed: int = 96729100) -> dict:
    """Configure thread counts, seeding, precision, and determinism for a device."""
    device = normalize_device(device)
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(seed)

    if device == "mps":
        torch.use_deterministic_algorithms(True, warn_only=True)
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "manual_seed"):
            mps.manual_seed(seed)
        warn_only = True
    else:
        torch.use_deterministic_algorithms(True)
        warn_only = False
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    return {
        "device": device,
        "deterministic": True,
        "deterministic_warn_only": warn_only,
    }


def autocast_context(device: str, *, amp_bf16: bool = False):
    """Return a BF16 autocast context for CUDA/MPS when enabled, or a no-op context."""
    if not amp_bf16:
        return contextlib.nullcontext()
    device = normalize_device(device)
    if device == "cpu":
        raise ValueError("BF16 autocast requires cuda or mps")
    import torch

    return torch.autocast(device_type=device, dtype=torch.bfloat16)


def _cuda_total_memory_bytes() -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    try:
        return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        return 0


def should_use_grad_checkpointing(device: str, mode: str = "auto", microbatch: int = 8) -> bool:
    """Resolve whether gradient checkpointing should be enabled for the target device and microbatch."""
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"Unsupported gradient checkpointing mode {mode!r}; expected 'auto', 'on', or 'off'")
    if mode == "on":
        return True
    if mode == "off":
        return False
    device = normalize_device(device)
    if device == "cuda":
        total_mem = _cuda_total_memory_bytes()
        if total_mem >= 22 * (1024**3):
            return not (int(microbatch) <= 16)
        return not (total_mem >= 15 * (1024**3) and int(microbatch) <= 8)
    if device != "mps":
        return True
    import torch

    mps_mod = getattr(torch, "mps", None)
    rec_mem_fn = getattr(mps_mod, "recommended_max_memory", None)
    try:
        rec_mem = int(rec_mem_fn()) if callable(rec_mem_fn) else 0
    except Exception:
        rec_mem = 0
    return not (rec_mem >= 16 * (1024**3) and int(microbatch) <= 8)


def max_safe_microbatch(device: str, *, gradient_checkpointing: bool) -> int:
    """Return the upper microbatch cap avoiding OOM/swap without gradient checkpointing."""
    device = normalize_device(device)
    if not gradient_checkpointing:
        if device == "mps":
            return 8
        if device == "cuda":
            total_mem = _cuda_total_memory_bytes()
            if 0 < total_mem < 22 * (1024**3):
                return 8
    return 16


def resolve_inference_backend(device: str, backend: str = "torch") -> str:
    """Resolve and validate the inference backend for a given device."""
    device = normalize_device(device)
    if backend not in INFERENCE_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {INFERENCE_BACKENDS}")
    if backend == "torch":
        return "torch"
    if backend == "mlx":
        if device != "mps":
            raise RuntimeError("MLX backend requires --device mps on Apple Silicon")
        if not mlx_available():
            raise RuntimeError("MLX backend requires mlx and mlx-lm (pip install mlx-lm)")
        return "mlx"
    return "mlx" if device == "mps" and mlx_available() else "torch"


def _apple_chip_name() -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def runtime_identity(device: str, *, backend: str = "torch") -> dict:
    """Collect device-specific runtime metadata for feature-cache and artifact fingerprinting."""
    device = normalize_device(device)
    import torch

    warn_only_fn = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
    runtime = {
        "device": device,
        "backend": backend,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": bool(warn_only_fn()) if callable(warn_only_fn) else False,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device == "cuda":
        props = torch.cuda.get_device_properties(device)
        try:
            driver = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            driver = []
        runtime.update(
            gpu=props.name,
            compute_capability=[props.major, props.minor],
            gpu_uuid=str(getattr(props, "uuid", None)),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            driver=sorted(set(driver)),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            attention_kernels={
                name: getattr(torch.backends.cuda, name)()
                for name in ("flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled")
            },
            cuda_env={
                name: os.environ.get(name)
                for name in ("CUBLAS_WORKSPACE_CONFIG", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE")
            },
        )
    elif device == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        mps_mod = getattr(torch, "mps", None)
        rec_mem_fn = getattr(mps_mod, "recommended_max_memory", None)
        try:
            rec_mem = int(rec_mem_fn()) if callable(rec_mem_fn) else None
        except Exception:
            rec_mem = None
        runtime.update(
            mps_available=is_available("mps"),
            mps_built=bool(mps_backend is not None and mps_backend.is_built()),
            macos_version=platform.mac_ver()[0],
            chip=_apple_chip_name(),
            mps_recommended_max_bytes=rec_mem,
        )
    return runtime


def rss_bytes() -> int | None:
    """Return current process resident memory in bytes (working set on Windows, maxrss on POSIX)."""
    if os.name == "nt":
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
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage) if sys.platform == "darwin" else int(usage) * 1024
    except Exception:
        return None
