"""Builders for every computational figure (dissertation numbering). Conceptual schematics
(Figures 1.1, 2.1, 3.1 and 3.3) are not data-driven and are not regenerated."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.utilities.config import get_dotted
from src.utilities.logging_utils import get_logger
from src.visualisation.style import (DATASET_LABELS, MODEL_COLOURS, PALETTE, apply_style, label, save_figure)
from src.visualisation.tables import Metrics, _longest

log = get_logger("visualisation.figures")


def _plt():
    import matplotlib.pyplot as plt

    apply_style()
    return plt


# ------------------------------------------------------------------ Chapter 3-4
def figure_3_2(m: Metrics):
    spec = get_dotted(m.cfg, "evaluation.origins.car_parts")
    times = (get_dotted(m.cfg, "reporting.figure_3_2_origins") or [32, 35, 39])
    H = 12
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    for k, t in enumerate(times):
        ax.barh(k, H, left=t + 0.5, color=PALETTE[k], alpha=0.8)
        ax.text(t + 0.6, k, f"origin {t}: months {t + 1}-{t + H}", va="center", fontsize=7, color="white")
    ax.set_yticks([])
    ax.set_xlabel("Month index")
    ax.set_xlim(min(times) - 1, max(times) + H + 2)
    ax.set_title("Overlap among illustrative Car Parts 12-month test windows")
    return fig


def figure_4_1(m: Metrics):
    from src.data.panel import Panel

    proc = Path(m.cfg["paths"]["processed"])
    plt = _plt()
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.4))
    for ax, (name, unit) in zip(axes, (("m5", "units/day"), ("dominick", "profit/week"), ("car_parts", "units/month"))):
        p = Panel.load(proc, name, mmap=True)
        y = np.asarray(p.Y[41, : int(p.lengths[41])], dtype=float)
        if name == "m5":
            y = np.asarray(p.Y[41, :1941], dtype=float)[-112:]
        ax.plot(np.arange(1, len(y) + 1), y, color=PALETTE[0], lw=0.9)
        ax.set_title(f"{DATASET_LABELS[name]} - archive row 42 ({p.ids[41]})", fontsize=8)
        ax.set_ylabel(unit)
    axes[-1].set_xlabel("Period within displayed history")
    fig.tight_layout()
    return fig


def figure_4_2(m: Metrics):
    from src.data.monash import car_parts_original_matrix
    from src.data.panel import Panel

    p = Panel.load(Path(m.cfg["paths"]["processed"]), "car_parts")
    orig = car_parts_original_matrix(m.cfg["paths"]["raw"], p.ids)
    code = np.where(np.isnan(orig), 2, np.where(p.Y > 0, 0, 1))
    order = np.lexsort((-(code == 2).sum(axis=1), (code == 0).sum(axis=1)))
    plt = _plt()
    from matplotlib.colors import ListedColormap

    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    ax.imshow(code[order], aspect="auto", interpolation="nearest", cmap=ListedColormap(["#0072B2", "#EEEEEE", "#D55E00"]))
    ax.set_xlabel("Month (1 = January 1998)")
    ax.set_ylabel("Series (sorted)")
    ax.set_title("Recorded sales (blue), observed zeros (grey), replaced gaps (orange)")
    ax.grid(False)
    return fig


def figure_4_3(m: Metrics):
    df = m.read("eda/adi_cv2.parquet")
    df = df[df["exposure"] == "full_grid"]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, panel in zip(axes, ("M5", "Car Parts")):
        d = df[(df["panel"] == panel) & np.isfinite(df["cv2"]) & np.isfinite(df["adi"])]
        ax.scatter(d["adi"].clip(upper=10), d["cv2"].clip(upper=3), s=2, alpha=0.3, color=PALETTE[0], rasterized=True)
        ax.axvline(1.32, color="k", lw=0.8, ls="--")
        ax.axhline(0.49, color="k", lw=0.8, ls="--")
        ax.set_xlim(0.9, 10)
        ax.set_ylim(0, 3)
        ax.set_title(panel)
        ax.set_xlabel("ADI")
    axes[0].set_ylabel("CV$^2$ of positive sizes")
    return fig


def figure_4_4(m: Metrics):
    df = m.read("eda/zero_share_per_series.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    bins = np.linspace(0, 100, 11)
    for k, panel in enumerate(["M5", "Dominick", "Car Parts"]):
        x = df.loc[df["panel"] == panel, "zero_share"]
        ax.hist(x, bins=bins, histtype="step", lw=1.4, color=PALETTE[k], label=panel, weights=np.ones(len(x)) / len(x))
    ax.set_xlabel("Share of zero observations in series (%)")
    ax.set_ylabel("Share of series")
    ax.legend()
    return fig


# ------------------------------------------------------------------ Chapter 5
def figure_5_1(m: Metrics):
    ps = m.read("benchmark_point_scores.parquet")
    w = m.read("benchmark_wrmsse_summary.parquet")
    ps = ps[(ps["mask"] == "all_targets") & (ps["group"] == "benchmark")]
    models = get_dotted(m.cfg, "reporting.figure_5_1_models") or ["ets", "lgbm_point", "chronos_base", "chronos_large", "lag_llama"]
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, ds in zip(axes, ["m5", "dominick", "car_parts"]):
        src = w[w["dataset"] == ds].rename(columns={"wrmsse": "score"}) if (ds == "m5" and w is not None) else \
            ps[ps["dataset"] == ds].rename(columns={"mase": "score"})
        for mdl in models:
            d = src[src["model"] == mdl].sort_values("horizon")
            if len(d):
                ax.plot(d["horizon"], d["score"], marker="o", ms=3, color=MODEL_COLOURS.get(mdl), label=label(mdl))
        ax.set_title(f"{DATASET_LABELS[ds]} ({'WRMSSE' if ds == 'm5' else 'MASE'})")
        ax.set_xlabel("Horizon")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    return fig


def figure_5_2(m: Metrics):
    from src.experiments.point_forecasts import chronos_size_table

    ps = m.read("benchmark_point_scores.parquet")
    t = chronos_size_table(ps[ps["group"] == "benchmark"], m.cfg)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for k, ds in enumerate(t["dataset"].unique()):
        d = t[t["dataset"] == ds].sort_values("nominal_params")
        ax.plot(d["nominal_params"], d["mase"], marker="o", color=PALETTE[k], label=DATASET_LABELS[ds])
    ax.set_xscale("log")
    ax.set_xlabel("Nominal parameters")
    ax.set_ylabel("MASE (longest horizon)")
    ax.legend()
    return fig


def figure_5_3(m: Metrics):
    df = m.read("robustness_table_5_5.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    cols = [c for c in ("scheduled_ratio", "shock_ratio", "shift_ratio") if c in df]
    x = np.arange(len(df))
    wbar = 0.8 / len(cols)
    for k, c in enumerate(cols):
        ax.bar(x + k * wbar, df[c], width=wbar, color=PALETTE[k], label=c.replace("_ratio", "").capitalize())
    ax.axhline(1, color="k", lw=0.7)
    ax.set_xticks(x + wbar * (len(cols) - 1) / 2)
    ax.set_xticklabels(df["model_group"], rotation=0)
    ax.set_ylabel("Event / normal MASE")
    ax.legend()
    return fig


def figure_5_4(m: Metrics):
    df = m.read("feature_access/by_cutoff.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    for k, arm in enumerate(df["arm"].unique()):
        d = df[df["arm"] == arm].sort_values("cutoff")
        ax.plot(d["cutoff"], d["mase"], marker="o", color=PALETTE[k], label=arm.replace("_", " "))
    ax.set_xlabel("Issue cutoff (day)")
    ax.set_ylabel("Mean MASE (80 series)")
    ax.legend(fontsize=7)
    return fig


def figure_5_5(m: Metrics):
    df = m.read("recovery/cumulative_return.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    units = {"m5": "days", "dominick": "weeks", "car_parts": "months"}
    for k, ds in enumerate(df["dataset"].unique()):
        d = df[df["dataset"] == ds]
        ax.step(d["lag"], d["proportion"], where="post", color=PALETTE[k], label=f"{DATASET_LABELS[ds]} ({units[ds]})")
    ax.set_xlabel("Periods after spike")
    ax.set_ylabel("Cumulative share returned")
    ax.set_ylim(0, 1)
    ax.legend()
    return fig


def figure_5_6(m: Metrics):
    df = m.read("benchmark_probabilistic_scores.parquet")
    L = _longest(m.cfg)
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, ds in zip(axes, ["m5", "dominick", "car_parts"]):
        d = df[(df["dataset"] == ds) & (df["horizon"] == L.get(ds)) & (df["mask"] == "all_targets") & (df["group"] == "benchmark")]
        for _, r in d.iterrows():
            ax.scatter(r["width_95"], r["cov_95"], color=MODEL_COLOURS.get(r["model"], "k"), s=18)
            ax.annotate(label(r["model"]), (r["width_95"], r["cov_95"]), fontsize=5, xytext=(2, 2), textcoords="offset points")
        ax.axhline(95, color="k", lw=0.7, ls="--")
        ax.set_title(DATASET_LABELS[ds])
        ax.set_xlabel("Mean 95% width (native units)")
    axes[0].set_ylabel("Coverage (%)")
    fig.tight_layout()
    return fig


def figure_5_7(m: Metrics):
    from src.experiments.probabilistic import wis_crps_ratios

    r = wis_crps_ratios(m.read("benchmark_probabilistic_scores.parquet"))
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.hist(r["wis_crps_ratio"], bins=15, color=PALETTE[0], alpha=0.8)
    ax.set_xlabel("WIS / CRPS")
    ax.set_ylabel("Model-dataset pairs")
    ax.set_title(f"{len(r)} pairs with full-distribution CRPS")
    return fig


def figure_5_8(m: Metrics):
    df = m.read("cost/figure_5_8.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for k, ((sysn, cad), d) in enumerate(df.groupby(["system", "cadence"])):
        ax.plot(d["annual_forecasts"], d["cost"], color=PALETTE[k % len(PALETTE)], label=f"{label(sysn)} ({cad})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Annual series-forecasts")
    ax.set_ylabel("Annual active-compute cost (USD)")
    ax.legend(fontsize=6)
    ax.set_title(f"Timing source: {df['timing_source'].iloc[0]}", fontsize=7)
    return fig


# ------------------------------------------------------------------ Chapter 6
def figure_6_1(m: Metrics):
    df = m.read("inventory/figure_6_1.parquet")
    plt = _plt()
    cats = df["category"].unique()
    fig, axes = plt.subplots(1, len(cats), figsize=(7.0, 2.6))
    for ax, c in zip(np.atleast_1d(axes), cats):
        d = df[df["category"] == c]
        ax.plot(d["q"], d["expected_loss"], marker="o", ms=3, color=PALETTE[0])
        ax.axvline(d["median"].iloc[0], color=PALETTE[1], ls="--", lw=0.8, label="median")
        ax.axvline(d["optimal"].iloc[0], color=PALETTE[2], ls="-", lw=0.8, label="critical fractile")
        ax.set_title(c)
        ax.set_xlabel("Order-up-to units")
    np.atleast_1d(axes)[0].set_ylabel("Expected loss (USD)")
    np.atleast_1d(axes)[0].legend(fontsize=6)
    fig.tight_layout()
    return fig


def figure_6_2(m: Metrics):
    df = m.read("cost/figure_6_2.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for k, ((util, alloc), d) in enumerate(df.groupby(["gpu_utilisation", "refit_allocation"])):
        ax.plot(d["gpu_per_hour"], d["crossing"] / 1e6, marker="o", ms=2, color=PALETTE[k % len(PALETTE)],
                label=f"util {util:.2f}, alloc {alloc:.2f}")
    ax.set_xlabel("GPU USD/hour")
    ax.set_ylabel("Weekly-refit crossing (million forecasts)")
    ax.legend(fontsize=6)
    return fig


def figure_6_3(m: Metrics):
    df = m.read("cost/figure_6_3.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for _, r in df.iterrows():
        ax.scatter(r["annual_cost"], r["wis"], s=30, color=MODEL_COLOURS.get(r["model"], "k"),
                   edgecolor="k" if r["pareto"] else "none")
        ax.annotate(label(r["model"]), (r["annual_cost"], r["wis"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    front = df[df["pareto"]].sort_values("annual_cost")
    ax.plot(front["annual_cost"], front["wis"], color="k", lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Annual active cost (USD)")
    ax.set_ylabel("M5 28-day WIS")
    return fig


def figure_6_4(m: Metrics):
    df = m.read("inventory/figure_6_4.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 0.6 + 0.5 * len(df)))
    ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=[c.replace("_", " ") for c in df.columns], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1, 1.4)
    return fig


# ------------------------------------------------------------------ Appendices
def figure_C_1(m: Metrics):
    df = m.read("supplementary/figure_C_1.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for k, (kk, d) in enumerate(df.groupby("post_break_obs")):
        ax.plot(d["context"], d["mse_shift"], color=PALETTE[k], label=f"{kk} post-break obs.")
    stable = df[df["post_break_obs"] == df["post_break_obs"].min()]
    ax.plot(stable["context"], stable["mse_stable"], color="k", ls="--", label="stable regime")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Context length c")
    ax.set_ylabel("One-step MSE")
    ax.legend(fontsize=6)
    return fig


def figure_C_2(m: Metrics):
    df = m.read("supplementary/figure_C_2.parquet")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for k, (s, d) in enumerate(df.groupby("sd")):
        ax.plot(d["nominal"], d["coverage"], color=PALETTE[k], label=f"SD {s}")
    ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls="--")
    ax.set_xlabel("Nominal central probability")
    ax.set_ylabel("Population coverage")
    ax.legend()
    return fig


def figure_C_3(m: Metrics):
    df = m.read("supplementary/figure_C_3.parquet")
    plt = _plt()
    fig, ax1 = plt.subplots(figsize=(5.0, 3.0))
    ax1.plot(df["batch"], df["memory_gb"], color=PALETTE[0], marker="o", ms=3, label="memory (GB)")
    ax1.axhline(df["device_gb"].iloc[0], color="k", ls=":", lw=0.8)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Batch size")
    ax1.set_ylabel("Projected memory (GB)")
    ax2 = ax1.twinx()
    ax2.plot(df["batch"], df["ms_per_series"], color=PALETTE[1], marker="s", ms=3, label="ms/series")
    ax2.set_ylabel("Amortised ms per series")
    return fig


def figure_H_1(m: Metrics):
    a = m.read("benchmark_control_scores.parquet")
    L = _longest(m.cfg).get("car_parts", 12)
    d = a[(a["dataset"] == "car_parts") & (a["horizon"] == L)]
    piv = d.pivot_table(index="model", columns="mask", values="mase")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(piv))
    ax.bar(x - 0.2, piv.get("all_targets"), 0.4, color=PALETTE[0], label="zero-filled targets")
    ax.bar(x + 0.2, piv.get("y_observed"), 0.4, color=PALETTE[1], label="observed targets")
    ax.set_xticks(x)
    ax.set_xticklabels([label(i) for i in piv.index], rotation=20)
    ax.set_ylabel(f"{L}-month MASE")
    ax.legend()
    return fig


def figure_reliability(m: Metrics):
    df = m.read("benchmark_probabilistic_scores.parquet")
    L = _longest(m.cfg)
    hits = [c for c in df.columns if c.startswith("hit_")]
    taus = [float(c[4:]) for c in hits]
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, ds in zip(axes, ["m5", "dominick", "car_parts"]):
        d = df[(df["dataset"] == ds) & (df["horizon"] == L.get(ds)) & (df["mask"] == "all_targets")]
        for _, r in d.iterrows():
            ax.plot(taus, [r[h] for h in hits], marker="o", ms=2, color=MODEL_COLOURS.get(r["model"], "k"), label=label(r["model"]))
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls="--")
        ax.set_title(DATASET_LABELS[ds])
        ax.set_xlabel("Nominal level")
    axes[0].set_ylabel("Observed P(y <= q)")
    axes[0].legend(fontsize=5)
    fig.tight_layout()
    return fig


BUILDERS: dict[str, tuple[str, Callable]] = {
    "figure_3_2": ("car_parts_window_overlap", figure_3_2),
    "figure_4_1": ("representative_series", figure_4_1),
    "figure_4_2": ("car_parts_missingness", figure_4_2),
    "figure_4_3": ("adi_cv2_classification", figure_4_3),
    "figure_4_4": ("zero_frequency", figure_4_4),
    "figure_5_1": ("horizon_comparison", figure_5_1),
    "figure_5_2": ("chronos_checkpoint_sizes", figure_5_2),
    "figure_5_3": ("event_degradation", figure_5_3),
    "figure_5_4": ("feature_access_by_cutoff", figure_5_4),
    "figure_5_5": ("cumulative_first_return", figure_5_5),
    "figure_5_6": ("coverage_width", figure_5_6),
    "figure_5_7": ("wis_crps_ratio", figure_5_7),
    "figure_5_8": ("annual_cost_curves", figure_5_8),
    "figure_6_1": ("replenishment_loss", figure_6_1),
    "figure_6_2": ("crossing_gpu_sensitivity", figure_6_2),
    "figure_6_3": ("accuracy_cost_pareto", figure_6_3),
    "figure_6_4": ("model_selection_framework", figure_6_4),
    "figure_C_1": ("context_length_shift", figure_C_1),
    "figure_C_2": ("population_coverage", figure_C_2),
    "figure_C_3": ("batch_scenario", figure_C_3),
    "figure_H_1": ("car_parts_scoring_mask", figure_H_1),
    "figure_X_1": ("reliability_diagrams", figure_reliability),
}


def build_all(cfg: dict, only: list[str] | None = None, formats=("png", "svg", "pdf")) -> list[Path]:
    m = Metrics(cfg)
    out_dir = Path(cfg["paths"]["figures"])
    written = []
    for fid, (suffix, fn) in BUILDERS.items():
        if only and fid not in only:
            continue
        try:
            fig = fn(m)
        except Exception as exc:  # noqa: BLE001 - one missing input must not stop other figures
            log.error("Could not build %s: %s", fid, exc)
            continue
        written += save_figure(fig, out_dir, f"{fid}_{suffix}", formats)
        log.info("Wrote %s", fid)
    return written
