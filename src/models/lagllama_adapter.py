"""Zero-shot Lag-Llama (Rasul et al., 2024) via the official implementation and checkpoint.

The official code (github.com/time-series-foundation-models/lag-llama) builds on GluonTS;
it is installed in its own environment (``environment-lagllama.yml``) because its pins
conflict with the main environment. Both environments write the same forecast records.

* checkpoint ``lag-llama.ckpt`` from huggingface.co/time-series-foundation-models/Lag-Llama
* frozen weights; the estimator is only used to build the predictor (no training call)
* requested context caps: validation grid {32, 64, 128, 256}, capped at 256 (daily),
  128 (weekly) and 32 (monthly); RoPE linear scaling when context + horizon exceeds the
  checkpoint's training context
* 100 sample paths per case
* the network also reads lagged values up to ``max(lags_seq)`` beyond the context window;
  histories shorter than ``context + max_lag`` are left-padded with zeros and an observed-
  value mask by GluonTS. We record the requested cap, the genuinely observed context and the
  number of observed values available for lag construction separately.
* Dominick has no calendar start: a synthetic weekly start (``synthetic_start``) is supplied
  because GluonTS requires a timestamp; the resulting time features carry no real calendar
  information (documented assumption).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.panel import Panel
from src.models.base import Forecaster, ForecastOutput, Timer, apply_support, quantiles_from_samples
from src.utilities.logging_utils import get_logger
from src.utilities.seeds import derive_seed

log = get_logger("models.lagllama")

PANDAS_FREQ = {"D": "D", "W": "W", "M": "M"}
CONTEXT_CAPS = {"D": 256, "W": 128, "M": 32}


class LagLlamaForecaster(Forecaster):
    name = "lag_llama"
    produces_samples = True
    produces_quantiles = True

    def __init__(self, ckpt_path: str, repo_path: str | None = None, context_length: int | None = None,
                 context_grid: tuple[int, ...] = (32, 64, 128, 256), num_samples: int = 100, batch_size: int = 64,
                 device: str = "auto", rope_scaling: bool = True, point_functional: str = "median",
                 seed: int = 20261204, synthetic_start: str = "2000-01-02", store_raw_samples: bool = False,
                 revision: str = "unrecorded", **params: Any):
        super().__init__(ckpt_path=ckpt_path, context_length=context_length, context_grid=list(context_grid),
                         num_samples=num_samples, batch_size=batch_size, device=device, rope_scaling=rope_scaling,
                         point_functional=point_functional, **params)
        self.ckpt_path, self.repo_path = ckpt_path, repo_path
        self.context_length = context_length
        self.context_grid = tuple(int(c) for c in context_grid)
        self.num_samples, self.batch_size = int(num_samples), int(batch_size)
        self.device, self.use_rope = device, bool(rope_scaling)
        self.point_fn, self.seed = point_functional, int(seed)
        self.synthetic_start = synthetic_start
        self.store_raw_samples = store_raw_samples
        self.revision = revision
        self._predictors: dict[tuple[int, int], Any] = {}
        self._ckpt_args: dict | None = None
        self.max_lag: int | None = None
        self.load_seconds: float | None = None

    # ------------------------------------------------------------------ setup
    def _imports(self):
        if self.repo_path and str(Path(self.repo_path).resolve()) not in sys.path:
            sys.path.insert(0, str(Path(self.repo_path).resolve()))
        import torch
        from lag_llama.gluon.estimator import LagLlamaEstimator

        return torch, LagLlamaEstimator

    def _resolve_device(self, torch):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def capped_context(self, freq: str, requested: int | None = None) -> int:
        cap = CONTEXT_CAPS[freq]
        c = int(requested or self.context_length or cap)
        if c > cap:
            raise ValueError(f"Requested Lag-Llama context {c} exceeds the {freq} cap {cap}")
        return c

    def _predictor(self, context_length: int, horizon: int):
        key = (context_length, horizon)
        if key in self._predictors:
            return self._predictors[key]
        torch, LagLlamaEstimator = self._imports()
        dev = self._resolve_device(torch)
        with Timer() as t:
            ckpt = torch.load(self.ckpt_path, map_location=dev, weights_only=False)
            args = ckpt["hyper_parameters"]["model_kwargs"]
            self._ckpt_args = args
            rope = None
            if self.use_rope and context_length + horizon > args["context_length"]:
                rope = {"type": "linear", "factor": max(1.0, (context_length + horizon) / args["context_length"])}
            est = LagLlamaEstimator(
                ckpt_path=self.ckpt_path, prediction_length=horizon, context_length=context_length,
                input_size=args["input_size"], n_layer=args["n_layer"], n_embd_per_head=args["n_embd_per_head"],
                n_head=args["n_head"], scaling=args["scaling"], time_feat=args["time_feat"], rope_scaling=rope,
                batch_size=self.batch_size, num_parallel_samples=self.num_samples, device=dev)
            module = est.create_lightning_module()
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)
            predictor = est.create_predictor(est.create_transformation(), module)
        self.load_seconds = t.elapsed
        lags = getattr(module.model, "lags_seq", None)
        self.max_lag = int(max(lags)) if lags is not None and len(lags) else None
        self._predictors[key] = predictor
        return predictor

    def parameter_count(self, horizon: int = 28, context_length: int = 32) -> int:
        pred = self._predictor(context_length, horizon)
        return int(sum(p.numel() for p in pred.prediction_net.parameters()))

    # ------------------------------------------------------------------ inference
    def _dataset(self, contexts: list[np.ndarray], freq: str):
        from gluonts.dataset.common import ListDataset

        start = pd.Period(self.synthetic_start, freq=PANDAS_FREQ[freq])
        return ListDataset([{"start": start, "target": c.astype(np.float32), "item_id": str(k)}
                            for k, c in enumerate(contexts)], freq=PANDAS_FREQ[freq])

    def forecast_with_context(self, view: Panel, horizon: int, context_length: int) -> ForecastOutput:
        import torch

        context_length = self.capped_context(view.freq, context_length)
        predictor = self._predictor(context_length, horizon)
        full = self.contexts(view)  # entire observed prefix: needed for lag features
        contexts = [c if len(c) else np.zeros(1) for c in full]
        partition_seed = derive_seed(self.seed, "lag_llama", int(np.max(view.extras.get("origin_times", [0]))), view.n_series)
        torch.manual_seed(partition_seed)
        np.random.seed(partition_seed % (2**32))
        with Timer() as t:
            forecasts = list(predictor.predict(self._dataset(contexts, view.freq)))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        raw = np.stack([f.samples[: self.num_samples, :horizon] for f in forecasts]).astype(np.float32)
        samples = apply_support(raw, view.support)
        Q = quantiles_from_samples(samples)
        point = np.median(samples, axis=1) if self.point_fn == "median" else samples.mean(axis=1)
        observed_ctx = np.array([min(len(c), context_length) for c in full])
        lag_obs = np.array([len(c) for c in full])
        fb = ["empty_context_zero_input" if len(c) == 0 else ("short_history_padded" if len(c) < context_length else "none")
              for c in full]
        out = ForecastOutput(point=point, point_functional=f"sample_{self.point_fn}", quantiles=Q, samples=samples,
                             raw_samples=raw if (self.store_raw_samples and view.support == "nonnegative") else None,
                             fallback=fb, context_length=observed_ctx, runtime_s=t.elapsed, crps_method="samples")
        out.meta.update({"requested_context": context_length, "max_lag": self.max_lag,
                         "lag_observations_available": lag_obs, "load_seconds": self.load_seconds,
                         "checkpoint": self.ckpt_path, "revision": self.revision})
        return out

    def forecast(self, view: Panel, horizon: int) -> ForecastOutput:
        return self.forecast_with_context(view, horizon, self.capped_context(view.freq))
