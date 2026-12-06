"""Zero-shot Chronos-T5 (Ansari et al., 2024) via the official ``chronos-forecasting`` package.

* checkpoints: amazon/chronos-t5-{mini, small, base, large} - original T5 architecture
  (Chronos-Bolt and Chronos-2 are deliberately not supported here)
* weights frozen; inference only (``torch.inference_mode``), no target-specific updates
* up to ``context_length`` (512) observed steps; ``num_samples`` (100) trajectories per case
* trajectories are kept with their path identity across leads
* support: sales/units -> samples floored at zero (raw samples optionally stored);
  signed profit -> samples unchanged
* point functional: sample median (default) or mean
* batching with automatic halving on CUDA out-of-memory; the checkpoint is never swapped
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.data.panel import Panel
from src.models.base import Forecaster, ForecastOutput, Timer, apply_support, quantiles_from_samples
from src.utilities.logging_utils import get_logger
from src.utilities.seeds import derive_seed

log = get_logger("models.chronos")

DTYPES = {"float32": "float32", "bfloat16": "bfloat16", "float16": "float16"}


class ChronosForecaster(Forecaster):
    produces_samples = True
    produces_quantiles = True

    def __init__(self, checkpoint: str, name: str, revision: str = "main", device: str = "auto",
                 torch_dtype: str = "bfloat16", context_length: int = 512, num_samples: int = 100,
                 batch_size: int = 64, min_batch_size: int = 1, point_functional: str = "median",
                 temperature: float | None = None, top_k: int | None = None, top_p: float | None = None,
                 seed: int = 20261204, store_raw_samples: bool = False, cache_dir: str | None = None, **params: Any):
        super().__init__(checkpoint=checkpoint, revision=revision, device=device, torch_dtype=torch_dtype,
                         context_length=context_length, num_samples=num_samples, batch_size=batch_size,
                         point_functional=point_functional, **params)
        if "bolt" in checkpoint.lower() or "chronos-2" in checkpoint.lower():
            raise ValueError("Only original Chronos-T5 checkpoints are admissible in this study")
        self.checkpoint, self.name, self.revision = checkpoint, name, revision
        self.device, self.torch_dtype = device, torch_dtype
        self.context_length, self.num_samples = int(context_length), int(num_samples)
        self.batch_size, self.min_batch_size = int(batch_size), int(min_batch_size)
        self.point_fn = point_functional
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.seed = int(seed)
        self.store_raw_samples = store_raw_samples
        self.cache_dir = cache_dir
        self.pipeline = None
        self.load_seconds: float | None = None
        self.resolved_revision: str | None = None
        self.oom_events: list[dict] = []

    # ------------------------------------------------------------------ loading
    def _resolve_device(self) -> str:
        import torch

        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def load(self) -> float:
        import torch
        from chronos import ChronosPipeline

        dev = self._resolve_device()
        dtype = getattr(torch, DTYPES[self.torch_dtype])
        if dev == "cpu" and dtype in (torch.float16,):
            dtype = torch.float32
        with Timer() as t:
            self.pipeline = ChronosPipeline.from_pretrained(
                self.checkpoint, revision=self.revision, device_map=dev, torch_dtype=dtype, cache_dir=self.cache_dir)
            self.pipeline.model.eval()
            for p in self.pipeline.model.parameters():
                p.requires_grad_(False)
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
        self.load_seconds = t.elapsed
        try:
            from huggingface_hub import HfApi

            self.resolved_revision = HfApi().model_info(self.checkpoint, revision=self.revision).sha
        except Exception:  # noqa: BLE001 - offline runs keep the requested revision label
            self.resolved_revision = self.revision
        self.device = dev
        return t.elapsed

    def parameter_count(self) -> int:
        if self.pipeline is None:
            self.load()
        return int(sum(p.numel() for p in self.pipeline.model.parameters()))

    # ------------------------------------------------------------------ inference
    def _predict_batch(self, contexts: list[np.ndarray], horizon: int, seed: int) -> np.ndarray:
        import torch

        torch.manual_seed(seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        tensors = [torch.tensor(c, dtype=torch.float32) for c in contexts]
        with torch.inference_mode():
            out = self.pipeline.predict(
                tensors, prediction_length=horizon, num_samples=self.num_samples, temperature=self.temperature,
                top_k=self.top_k, top_p=self.top_p, limit_prediction_length=False)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return out.float().cpu().numpy()  # (b, S, H)

    def predict_samples(self, contexts: list[np.ndarray], horizon: int, partition_seed: int) -> np.ndarray:
        import torch

        if self.pipeline is None:
            self.load()
        out = np.zeros((len(contexts), self.num_samples, horizon), dtype=np.float32)
        bs = self.batch_size
        start = 0
        while start < len(contexts):
            end = min(start + bs, len(contexts))
            try:
                out[start:end] = self._predict_batch(contexts[start:end], horizon, derive_seed(partition_seed, start))
                start = end
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= self.min_batch_size:
                    raise
                self.oom_events.append({"batch_size": bs, "start": start})
                log.warning("%s: CUDA OOM at batch size %d; halving (checkpoint unchanged)", self.name, bs)
                bs = max(self.min_batch_size, bs // 2)
        return out

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        contexts = self.contexts(view, max_len=self.context_length)
        empty = [len(c) == 0 for c in contexts]
        contexts = [c if len(c) else np.zeros(1) for c in contexts]
        partition_seed = derive_seed(self.seed, self.name, int(np.max(view.extras.get("origin_times", [0]))), view.n_series)
        with Timer() as t:
            raw = self.predict_samples(contexts, horizon, partition_seed)
        samples = apply_support(raw, view.support)
        Q = quantiles_from_samples(samples)
        point = np.median(samples, axis=1) if self.point_fn == "median" else samples.mean(axis=1)
        fallback = ["empty_context_zero_input" if e else "none" for e in empty]
        out = ForecastOutput(point=point, point_functional=f"sample_{self.point_fn}", quantiles=Q, samples=samples,
                             raw_samples=raw if (self.store_raw_samples and view.support == "nonnegative") else None,
                             fallback=fallback, context_length=np.array([len(c) for c in contexts]),
                             runtime_s=t.elapsed, crps_method="samples")
        out.meta.update({"resolved_revision": self.resolved_revision, "load_seconds": self.load_seconds,
                         "oom_events": list(self.oom_events), "device": self.device, "dtype": self.torch_dtype})
        return out
