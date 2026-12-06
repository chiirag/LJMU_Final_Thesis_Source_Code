"""Timers and background resource monitors (RAM, CPU, GPU memory and utilisation).

GPU timings synchronise the device before and after the timed region so asynchronous CUDA
kernels are not under-counted. Peak device memory uses PyTorch's allocator statistics;
utilisation uses NVML when the ``nvidia-ml-py`` package is present.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def cuda_sync() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


@dataclass
class TimedRegion:
    gpu: bool = False
    elapsed: float = 0.0

    def __enter__(self):
        if self.gpu:
            cuda_sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.gpu:
            cuda_sync()
        self.elapsed = time.perf_counter() - self._t0
        return False


@dataclass
class ResourceMonitor:
    """Samples process RSS, system CPU % and (optionally) GPU utilisation every ``interval`` s."""

    interval: float = 0.05
    gpu_index: int = 0
    samples: list[dict] = field(default_factory=list)

    def __enter__(self):
        import psutil

        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:  # noqa: BLE001 - NVML optional
            self._nvml = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        psutil.cpu_percent(None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        import psutil

        while not self._stop.is_set():
            rec = {"t": time.perf_counter(), "rss_gb": self._proc.memory_info().rss / 1e9,
                   "cpu_pct": psutil.cpu_percent(None)}
            if self._nvml is not None:
                try:
                    u = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                    m = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    rec.update({"gpu_util_pct": u.gpu, "gpu_mem_used_gb": m.used / 1e9})
                except Exception:  # noqa: BLE001
                    pass
            self.samples.append(rec)
            time.sleep(self.interval)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        return False

    def summary(self) -> dict:
        import numpy as np

        out = {"peak_ram_gb": max((s["rss_gb"] for s in self.samples), default=float("nan")),
               "cpu_util_mean": float(np.mean([s["cpu_pct"] for s in self.samples])) if self.samples else float("nan"),
               "gpu_util_mean": float(np.mean([s["gpu_util_pct"] for s in self.samples if "gpu_util_pct" in s]))
               if any("gpu_util_pct" in s for s in self.samples) else float("nan")}
        try:
            import torch

            if torch.cuda.is_available():
                out["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
                out["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
            else:
                out["peak_vram_gb"] = 0.0
        except ImportError:
            out["peak_vram_gb"] = 0.0
        return out


def directory_bytes(path) -> int:
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink()) + \
        sum(f.resolve().stat().st_size for f in p.rglob("*") if f.is_symlink() and f.resolve().is_file())
