"""Single-cycle replenishment analysis (Section 6.2, eq. 6.1, Appendix D.3; Table 6.1, Figure 6.1).

For integer lead-time demand D, order-up-to position q, underage cost Cu and overage cost Co:

    expected loss  L(q) = Cu E[(D - q)+] + Co E[(q - D)+]
    critical fractile   = Cu / (Cu + Co); optimum = smallest q with F(q) >= fractile
    L(q + 1) - L(q)     = Co P(D <= q) - Cu P(D > q)
    cycle service       = P(D <= q);  fill rate = 1 - E[(D - q)+] / E[D]

Lead-time demand from forecasts is aggregated along sample paths (preserving dependence);
summing marginal quantiles is provided only as a contrast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DiscreteDistribution:
    support: np.ndarray
    pmf: np.ndarray

    def __post_init__(self):
        order = np.argsort(self.support)
        self.support = np.asarray(self.support, dtype=float)[order]
        self.pmf = np.asarray(self.pmf, dtype=float)[order]
        if not np.isclose(self.pmf.sum(), 1.0, atol=1e-9):
            raise ValueError(f"pmf sums to {self.pmf.sum()}")

    def cdf(self, q: float) -> float:
        return float(self.pmf[self.support <= q].sum())

    def mean(self) -> float:
        return float(np.dot(self.support, self.pmf))

    def quantile(self, p: float) -> float:
        c = np.cumsum(self.pmf)
        return float(self.support[np.searchsorted(c, p - 1e-12)])

    def expected_shortage(self, q: float) -> float:
        return float(np.dot(np.maximum(self.support - q, 0), self.pmf))

    def expected_surplus(self, q: float) -> float:
        return float(np.dot(np.maximum(q - self.support, 0), self.pmf))


def poisson(mean: float, tail: float = 1e-12) -> DiscreteDistribution:
    hi = int(stats.poisson.ppf(1 - tail, mean)) + 1
    k = np.arange(0, hi + 1)
    p = stats.poisson.pmf(k, mean)
    p[-1] += 1 - p.sum()
    return DiscreteDistribution(k, p)


def binomial_mixture(components: list[tuple[float, int, float]]) -> DiscreteDistribution:
    """components: (weight, n, p)."""
    n_max = max(n for _, n, _ in components)
    k = np.arange(0, n_max + 1)
    pmf = np.zeros(len(k))
    for w, n, p in components:
        pmf[: n + 1] += w * stats.binom.pmf(np.arange(n + 1), n, p)
    return DiscreteDistribution(k, pmf)


def expected_loss(d: DiscreteDistribution, q: float, cu: float, co: float) -> float:
    return cu * d.expected_shortage(q) + co * d.expected_surplus(q)


def newsvendor(d: DiscreteDistribution, cu: float, co: float) -> dict:
    fractile = cu / (cu + co)
    q_opt = d.quantile(fractile)
    q_med = d.quantile(0.5)
    mean = d.mean()
    return {
        "critical_fractile": fractile, "median": q_med, "optimal": q_opt,
        "loss_median": expected_loss(d, q_med, cu, co), "loss_optimal": expected_loss(d, q_opt, cu, co),
        "cycle_service_optimal": d.cdf(q_opt) * 100,
        "fill_rate_optimal": (1 - d.expected_shortage(q_opt) / mean) * 100 if mean > 0 else np.nan,
        "mean_demand": mean,
    }


def loss_curve(d: DiscreteDistribution, cu: float, co: float, q_values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"q": q_values, "expected_loss": [expected_loss(d, q, cu, co) for q in q_values],
                         "cycle_service": [d.cdf(q) for q in q_values]})


def scenarios_from_config(spec: list[dict]) -> list[tuple[str, DiscreteDistribution, float, float]]:
    out = []
    for s in spec:
        kind = s["distribution"]["kind"]
        if kind == "poisson":
            d = poisson(float(s["distribution"]["mean"]))
        elif kind == "binomial_mixture":
            d = binomial_mixture([(float(c["weight"]), int(c["n"]), float(c["p"])) for c in s["distribution"]["components"]])
        elif kind == "discrete":
            d = DiscreteDistribution(np.array(s["distribution"]["support"]), np.array(s["distribution"]["pmf"]))
        else:
            raise ValueError(kind)
        out.append((s["category"], d, float(s["cu"]), float(s["co"])))
    return out


def table_6_1(spec: list[dict]) -> pd.DataFrame:
    rows = []
    for name, d, cu, co in scenarios_from_config(spec):
        r = newsvendor(d, cu, co)
        rows.append({"category": name, "cu": cu, "co": co, **r})
    return pd.DataFrame(rows)


def figure_6_1_data(spec: list[dict], width: int = 3) -> pd.DataFrame:
    frames = []
    for name, d, cu, co in scenarios_from_config(spec):
        r = newsvendor(d, cu, co)
        lo = max(0, int(min(r["median"], r["optimal"])) - width)
        hi = int(max(r["median"], r["optimal"])) + width
        frames.append(loss_curve(d, cu, co, np.arange(lo, hi + 1)).assign(category=name, median=r["median"],
                                                                            optimal=r["optimal"]))
    return pd.concat(frames, ignore_index=True)


def service_level_sensitivity(d: DiscreteDistribution, cost_ratios: list[float], co: float = 1.0) -> pd.DataFrame:
    rows = []
    for ratio in cost_ratios:
        r = newsvendor(d, ratio * co, co)
        rows.append({"cu_over_co": ratio, **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- forecast-based lead-time demand
def lead_time_demand_from_paths(samples: np.ndarray, lead_time: int) -> np.ndarray:
    """(n, S, H) trajectories -> (n, S) cumulative demand over the first ``lead_time`` leads."""
    return samples[:, :, :lead_time].sum(axis=2)


def order_quantity_from_paths(samples: np.ndarray, lead_time: int, cu: float, co: float) -> np.ndarray:
    ltd = lead_time_demand_from_paths(samples, lead_time)
    tau = cu / (cu + co)
    return np.quantile(ltd, tau, axis=1, method="inverted_cdf")


def summed_marginal_quantile(samples: np.ndarray, lead_time: int, tau: float) -> np.ndarray:
    """Contrast only: summing per-lead quantiles ignores dependence along the path."""
    return np.quantile(samples[:, :, :lead_time], tau, axis=1).sum(axis=1)


def realised_decision_loss(order_q: np.ndarray, realised: np.ndarray, cu: float, co: float) -> np.ndarray:
    return cu * np.maximum(realised - order_q, 0) + co * np.maximum(order_q - realised, 0)


def cumulative_variance(per_period_var: float, autocov: list[float], L: int) -> float:
    """Var(sum_{t=1}^L D_t) = L*var + 2 * sum_{k=1}^{L-1} (L-k) gamma_k (Appendix D.3)."""
    return L * per_period_var + 2 * sum((L - k) * (autocov[k - 1] if k - 1 < len(autocov) else 0.0) for k in range(1, L))
