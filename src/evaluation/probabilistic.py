"""Distributional scores (Section 3.5, Appendix D.2).

* pinball loss  rho_tau(u) = u * (tau - 1{u < 0}),  u = y - q_tau
* interval score IS_alpha = (u - l) + (2/alpha)(l - y)1{y < l} + (2/alpha)(y - u)1{y > u}
* WIS with K = 4 central intervals (alpha = 0.05, 0.10, 0.20, 0.50) and the median:
  WIS = [0.5|y - m| + sum_k (alpha_k / 2) IS_alpha_k] / (K + 0.5); identical to twice the mean
  pinball loss over the nine levels 0.025 ... 0.975
* CRPS from samples: E|X - y| - 0.5 E|X - X'|. The empirical-distribution ("nrg") form uses
  all n^2 pairs including zero self-distances; the "fair" form uses n(n-1). Sorting gives
  0.5 E|X - X'| = sum_j (2j - n - 1) x_(j) / n^2.
* CRPS is never approximated by rescaling WIS.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.utilities.forecast_store import QUANTILE_LEVELS

CENTRAL_ALPHAS = (0.05, 0.10, 0.20, 0.50)  # 95%, 90%, 80%, 50% central intervals


# ---------------------------------------------------------------- quantile scores
def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    u = y - q
    return u * (tau - (u < 0))


def interval_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    return (upper - lower) + (2.0 / alpha) * (lower - y) * (y < lower) + (2.0 / alpha) * (y - upper) * (y > upper)


def wis(y: np.ndarray, Q: np.ndarray, levels: tuple[float, ...] = QUANTILE_LEVELS) -> np.ndarray:
    """Weighted interval score for each row; ``Q`` has shape (n, len(levels)) and must be ordered."""
    levels = tuple(round(t, 6) for t in levels)
    idx = {t: i for i, t in enumerate(levels)}
    med = Q[:, idx[0.5]]
    total = 0.5 * np.abs(y - med)
    for a in CENTRAL_ALPHAS:
        lo, hi = round(a / 2, 6), round(1 - a / 2, 6)
        total = total + (a / 2.0) * interval_score(y, Q[:, idx[lo]], Q[:, idx[hi]], a)
    return total / (len(CENTRAL_ALPHAS) + 0.5)


def mean_pinball_x2(y: np.ndarray, Q: np.ndarray, levels: tuple[float, ...] = QUANTILE_LEVELS) -> np.ndarray:
    """Independent WIS check: twice the mean pinball loss over the common levels."""
    losses = np.stack([pinball(y, Q[:, i], t) for i, t in enumerate(levels)], axis=1)
    return 2.0 * losses.mean(axis=1)


def coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Closed-interval coverage indicator."""
    return ((y >= lower) & (y <= upper)).astype(float)


def quantile_hit_rates(y: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Empirical P(y <= q_tau) per level (reliability diagram input), averaged over rows."""
    return np.nanmean((y[:, None] <= Q).astype(float), axis=0)


# ---------------------------------------------------------------- crossing and rearrangement
def crossing_rate(Q: np.ndarray) -> float:
    """Share of rows whose quantiles are not non-decreasing."""
    return float(np.mean(np.any(np.diff(Q, axis=1) < 0, axis=1))) if len(Q) else np.nan


def rearrange(Q: np.ndarray) -> np.ndarray:
    """Monotone rearrangement (Chernozhukov et al., 2010): sort each row."""
    return np.sort(Q, axis=1)


# ---------------------------------------------------------------- CRPS
def crps_samples(y: np.ndarray, samples: np.ndarray, fair: bool = False) -> np.ndarray:
    """CRPS for each row of ``samples`` (n, S) against ``y`` (n,) via the sorted-sample identity."""
    x = np.sort(np.asarray(samples, dtype=np.float64), axis=1)
    n = x.shape[1]
    term1 = np.mean(np.abs(x - y[:, None]), axis=1)
    j = np.arange(1, n + 1)
    weights = (2 * j - n - 1).astype(np.float64)
    half_pair = (x * weights).sum(axis=1) / (n * (n - 1) if fair else n * n)
    return term1 - half_pair


def crps_normal(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of N(mu, sigma^2) (Gneiting and Raftery, 2007)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_empirical(y: float, sample: np.ndarray) -> float:
    """CRPS of the uniform empirical distribution over ``sample`` (n^2 convention)."""
    s = np.asarray(sample, dtype=np.float64)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return np.nan
    return float(crps_samples(np.array([y], dtype=np.float64), s[None, :])[0])


def quantile_grid_draws(ppf, n: int = 1000) -> np.ndarray:
    """Deterministic 'draws' x_j = F^{-1}((j - 0.5)/n) used to evaluate parametric CRPS after a
    support transformation (e.g. a Gaussian forecast floored at zero)."""
    u = (np.arange(1, n + 1) - 0.5) / n
    return ppf(u)


def empirical_quantiles(sample: np.ndarray, levels: tuple[float, ...] = QUANTILE_LEVELS) -> np.ndarray:
    """Inverse-empirical-CDF quantiles (type 1: smallest x with F_n(x) >= tau)."""
    s = np.sort(np.asarray(sample, dtype=np.float64)[~np.isnan(sample)])
    n = len(s)
    if n == 0:
        return np.full(len(levels), np.nan)
    idx = np.clip(np.ceil(np.asarray(levels) * n).astype(int) - 1, 0, n - 1)
    return s[idx]


def wis_crps_ratio(wis_value: float, crps_value: float) -> float:
    return float(wis_value / crps_value) if crps_value and np.isfinite(crps_value) else np.nan
