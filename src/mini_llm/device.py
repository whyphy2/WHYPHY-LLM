"""Cross-platform device detection, safe precision selection, and memory reporting."""

from __future__ import annotations

import contextlib
import ctypes
import random
import sys
from typing import Iterator

import numpy as np
import torch


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve execution device in priority order cuda -> mps -> cpu."""
    choice = preferred.lower().strip()
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if choice == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Requested device 'cuda', but CUDA is not available.")
        return torch.device("cuda")
    if choice == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("Requested device 'mps', but Apple MPS is not available.")
        return torch.device("mps")
    if choice == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device '{preferred}'. Choose from: auto, cuda, mps, cpu.")


def _mps_supports_bf16() -> bool:
    """Verify bfloat16 matmul actually works without error/NaN on the current MPS backend."""
    try:
        x = torch.ones((2, 2), device="mps", dtype=torch.bfloat16)
        y = x @ x
        torch.mps.synchronize()
        return bool(torch.isfinite(y).all().item())
    except Exception:
        return False


def resolve_dtype(device: torch.device, preferred: str = "auto") -> torch.dtype:
    """Select numerically safe compute dtype for the target device.

    Apple MPS defaults strictly to float32 to avoid fp16 GradScaler/NaN issues
    while keeping peak RAM well under budget for 5M-15M parameter models.
    """
    choice = preferred.lower().strip()
    if choice == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    if choice in {"fp32", "float32"}:
        return torch.float32
    if choice in {"bf16", "bfloat16"}:
        if device.type == "mps" and not _mps_supports_bf16():
            raise ValueError("Requested dtype 'bf16' on MPS, but bfloat16 verification failed on this system.")
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("Requested dtype 'bf16' on CUDA, but this GPU does not support bfloat16.")
        return torch.bfloat16
    if choice in {"fp16", "float16"}:
        if device.type == "cpu":
            raise ValueError("fp16 training/autocast is not recommended on CPU; use fp32 or bf16.")
        return torch.float16

    raise ValueError(f"Unsupported dtype '{preferred}'. Choose from: auto, fp32, bf16, fp16.")


@contextlib.contextmanager
def autocast_context(device: torch.device, dtype: torch.dtype) -> Iterator[None]:
    """Safe autocast context manager (no-op for float32)."""
    if dtype == torch.float32:
        yield
        return
    with torch.amp.autocast(device_type=device.type, dtype=dtype):
        yield


def synchronize_device(device: torch.device) -> None:
    """Block until queued accelerator kernels complete (for accurate timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def _windows_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) on Windows via Win32 GetProcessMemoryInfo."""

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(  # type: ignore[attr-defined]
        handle, ctypes.byref(counters), counters.cb
    )
    if not ok:
        return 0.0, 0.0
    mb = 1024.0 * 1024.0
    return counters.WorkingSetSize / mb, counters.PeakWorkingSetSize / mb


def get_peak_rss_mb() -> float:
    """Cross-platform peak process resident set size (RSS) in megabytes."""
    if sys.platform == "win32":
        _, peak_mb = _windows_memory_mb()
        return peak_mb

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        # macOS reports ru_maxrss in bytes
        return float(usage) / (1024.0 * 1024.0)
    # Linux reports ru_maxrss in kilobytes
    return float(usage) / 1024.0


def get_accelerator_memory_mb(device: torch.device) -> float | None:
    """Return accelerator allocated/peak memory in MB if available, else None."""
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch, "mps"):
        if hasattr(torch.mps, "current_allocated_memory"):
            return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    return None
