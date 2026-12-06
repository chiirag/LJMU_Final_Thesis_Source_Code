"""Annual active-compute cost model and break-even ("crossing") volumes.

For a system s and annual forecast volume N (complete series forecasts, not leads):

    C_s(N) = F_s + v_s N
    F_s    = loads * load_seconds * r(load tier)
             + R * allocation * refit_seconds * r(refit tier)        (refits: 4, 12, 52, 365 ...)
             + fixed annual overhead
    v_s    = serve_seconds_per_series * r(serve tier) + issue_feature_seconds * r(cpu)
    r(tier) = USD per hour / 3600 / utilisation   (proportionally allocated shared rental)

Crossing of a and b (eq. D.4): N* = (F_b - F_a) / (v_a - v_b). Equal slopes give no crossing
(or equality everywhere if fixed terms are equal); a non-positive N* gives no positive crossing.
A dedicated reservation is costed separately as hours x rate and is never combined with a
utilisation uplift for the same hours (Section 6.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


@dataclass
class Rates:
    gpu_per_hour: float
    cpu_per_hour: float
    gpu_utilisation: float = 1.0
    cpu_utilisation: float = 1.0

    def per_second(self, tier: str) -> float:
        if tier == "gpu":
            return self.gpu_per_hour / 3600.0 / self.gpu_utilisation
        if tier == "cpu":
            return self.cpu_per_hour / 3600.0 / self.cpu_utilisation
        raise ValueError(f"Unknown tier {tier}")


@dataclass
class SystemProfile:
    name: str
    serve_ms_per_series: float
    serve_tier: str
    load_seconds: float = 0.0
    load_tier: str | None = None
    loads_per_year: int = 1
    refit_seconds: float = 0.0          # feature preparation + fitting per full refit
    refit_tier: str = "cpu"
    refit_allocation: float = 1.0
    issue_feature_ms_per_series: float = 0.0
    fixed_overhead_usd: float = 0.0
    catalogue_reference: float | None = None
    refit_scaling_exponent: float = 1.0
    meta: dict = field(default_factory=dict)

    def fixed(self, rates: Rates, refits: float, catalogue: float | None = None) -> float:
        refit_s = self.refit_seconds
        if catalogue is not None and self.catalogue_reference:
            refit_s *= (catalogue / self.catalogue_reference) ** self.refit_scaling_exponent
        load = self.loads_per_year * self.load_seconds * rates.per_second(self.load_tier or self.serve_tier)
        return load + refits * self.refit_allocation * refit_s * rates.per_second(self.refit_tier) + self.fixed_overhead_usd

    def slope(self, rates: Rates) -> float:
        return (self.serve_ms_per_series / 1000.0) * rates.per_second(self.serve_tier) + \
            (self.issue_feature_ms_per_series / 1000.0) * rates.per_second("cpu")

    def annual_cost(self, n_forecasts: float, rates: Rates, refits: float, catalogue: float | None = None) -> float:
        return self.fixed(rates, refits, catalogue) + self.slope(rates) * n_forecasts


def crossing(a: SystemProfile, b: SystemProfile, rates: Rates, refits_a: float, refits_b: float,
             catalogue: float | None = None) -> dict:
    Fa, Fb = a.fixed(rates, refits_a, catalogue), b.fixed(rates, refits_b, catalogue)
    va, vb = a.slope(rates), b.slope(rates)
    if np.isclose(va, vb, rtol=0, atol=1e-18):
        return {"crossing": np.nan, "status": "equal_everywhere" if np.isclose(Fa, Fb) else "no_crossing_parallel",
                "Fa": Fa, "Fb": Fb, "va": va, "vb": vb}
    n_star = (Fb - Fa) / (va - vb)
    if n_star <= 0:
        cheaper = a.name if (Fa + va) < (Fb + vb) else b.name
        return {"crossing": np.nan, "status": f"no_positive_crossing ({cheaper} cheaper for all N>0)",
                "Fa": Fa, "Fb": Fb, "va": va, "vb": vb}
    below = a.name if va > vb else b.name  # the system with the higher slope is cheaper below N*
    return {"crossing": float(n_star), "status": f"{below} cheaper below crossing", "Fa": Fa, "Fb": Fb, "va": va, "vb": vb}


def dedicated_reservation_cost(rate_per_hour: float, hours: float = 8760.0) -> float:
    return rate_per_hour * hours


def cost_table(systems: list[SystemProfile], volumes: list[float], refit_schedules: dict[str, float], rates: Rates,
               frozen: set[str]) -> pd.DataFrame:
    """Table 5.11: annual cost by volume; frozen systems have one column ('all cadences')."""
    rows = []
    for N in volumes:
        row = {"annual_forecasts": N}
        for s in systems:
            if s.name in frozen:
                row[f"{s.name}, all cadences"] = s.annual_cost(N, rates, 0)
            else:
                for label, R in refit_schedules.items():
                    row[f"{s.name}, {label}"] = s.annual_cost(N, rates, R)
        rows.append(row)
    return pd.DataFrame(rows)


def crossing_table(frozen: SystemProfile, refitted: SystemProfile, refit_schedules: dict[str, float], rates: Rates) -> pd.DataFrame:
    rows = []
    for label, R in refit_schedules.items():
        c = crossing(frozen, refitted, rates, 0, R)
        rows.append({"cadence": label, "refits_per_year": R, **c})
    return pd.DataFrame(rows)


def sensitivity_grid(frozen: SystemProfile, refitted: SystemProfile, base: Rates, refits: float,
                     gpu_prices: list[float], gpu_utilisations: list[float], allocations: list[float]) -> pd.DataFrame:
    """Figure 6.2: crossing under GPU price, productive GPU utilisation and refit allocation."""
    rows = []
    for price in gpu_prices:
        for util in gpu_utilisations:
            for alloc in allocations:
                r = replace(base, gpu_per_hour=price, gpu_utilisation=util)
                ref = replace(refitted, refit_allocation=alloc)
                c = crossing(frozen, ref, r, 0, refits)
                rows.append({"gpu_per_hour": price, "gpu_utilisation": util, "refit_allocation": alloc,
                             "crossing": c["crossing"], "status": c["status"]})
    return pd.DataFrame(rows)


def load_frequency_cost(system: SystemProfile, rates: Rates, extra_loads: int = 364) -> float:
    return extra_loads * system.load_seconds * rates.per_second(system.load_tier or system.serve_tier)


def catalogue_growth(frozen: SystemProfile, refitted: SystemProfile, rates: Rates, refits: float,
                     catalogue_sizes: list[float], issues_per_series: float, exponents: list[float]) -> pd.DataFrame:
    """N = K x J with refit seconds scaling as (K/K0)^gamma (Appendix C.3)."""
    rows = []
    for gamma in exponents:
        ref = replace(refitted, refit_scaling_exponent=gamma)
        for K in catalogue_sizes:
            N = K * issues_per_series
            rows.append({"exponent": gamma, "catalogue": K, "annual_forecasts": N,
                         "cost_frozen": frozen.annual_cost(N, rates, 0, K),
                         "cost_refitted": ref.annual_cost(N, rates, refits, K)})
    return pd.DataFrame(rows)


def pareto_frontier(df: pd.DataFrame, x: str = "annual_cost", y: str = "wis") -> pd.DataFrame:
    """Mark non-dominated systems (lower is better on both axes)."""
    d = df.copy()
    flags = []
    for i, r in d.iterrows():
        dominated = ((d[x] <= r[x]) & (d[y] <= r[y]) & ((d[x] < r[x]) | (d[y] < r[y]))).any()
        flags.append(not dominated)
    d["pareto"] = flags
    return d
