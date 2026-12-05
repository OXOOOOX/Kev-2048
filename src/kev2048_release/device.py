"""Cross-platform device, synchronization, runtime identity, and memory helpers.

All PyTorch imports are kept lazy inside functions so zero-dependency CLI
commands such as ``verify-data`` continue to run without ML dependencies.
"""

from __future__ import annotations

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
