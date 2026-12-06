"""Capture hardware specifications and software versions at execution time.

Nothing here is measured until a script runs; the functions only describe the machine
on which they are executed.
"""
from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
from typing import Any

PACKAGES = [
    "numpy", "pandas", "scipy", "statsmodels", "statsforecast", "lightgbm", "pyarrow",
    "torch", "transformers", "accelerate", "chronos", "gluonts", "lightning", "lag_llama",
    "huggingface_hub", "matplotlib", "psutil",
]


def package_versions(packages: list[str] | None = None) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in packages or PACKAGES:
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "installed (version attribute missing)")
        except Exception:  # noqa: BLE001 - optional packages may be absent in a given environment
            out[name] = None
    return out


def git_commit(repo_dir: str | None = None) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import psutil

        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 3)
        freq = psutil.cpu_freq()
        info["cpu_freq_mhz_max"] = getattr(freq, "max", None)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            info["gpus"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "total_memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 3),
                    "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                }
                for i in range(torch.cuda.device_count())
            ]
    except Exception:  # noqa: BLE001
        info["torch_cuda_available"] = False
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True,
        )
        info["nvidia_smi"] = out.strip().splitlines()
    except Exception:  # noqa: BLE001
        pass
    return info


def environment_snapshot(repo_dir: str | None = None) -> dict[str, Any]:
    return {
        "hardware": hardware_info(),
        "packages": package_versions(),
        "git_commit": git_commit(repo_dir),
        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
    }
