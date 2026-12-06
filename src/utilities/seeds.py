"""Deterministic seeding helpers.

Seeds derived for sub-tasks (a model, dataset and origin) are stable across processes,
so a resumed run reproduces the same draws for a given partition.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def derive_seed(base_seed: int, *keys: object) -> int:
    """Derive a 32-bit seed from a base seed and arbitrary hashable keys."""
    text = "|".join([str(base_seed), *[str(k) for k in keys]])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def rng(seed: int) -> np.random.Generator:
    """A freshly initialised NumPy default generator (the dissertation's convention)."""
    return np.random.default_rng(seed)
