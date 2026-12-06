"""Automated dissertation results report and manuscript comparison workbook.

Inputs: ``outputs/tables/results_long.csv`` (newly computed) and, *for manuscript comparison
only*, ``docs/dissertation_reported_values.csv`` (values printed in the dissertation). The
reported values are never read by any forecasting, selection or evaluation code; a test
enforces that only this module references the file.

Outputs
* ``outputs/reports/dissertation_results_report.md`` - findings per research question, rankings,
  percentage improvements, materiality, probabilistic results, computational measurements,
  cost crossings, references to tables/figures, assumptions, and claims to revisit
* ``outputs/reports/dissertation_results_comparison.xlsx`` - section, table, metric, original,
  new, absolute and percentage difference, source
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import materiality, relative_improvement, rounding_bounds
from src.utilities.config import REPO_ROOT, get_dotted
from src.visualisation.style import DATASET_LABELS, label

REPORTED_VALUES = REPO_ROOT / "docs" / "dissertation_reported_values.csv"


def _val(long: pd.DataFrame, t: str, r: str, c: str) -> float:
    s = long[(long["table_id"] == t) & (long["row_key"].astype(str) == r) & (long["column_key"] == c)]["value"]
    return float(s.iloc[0]) if len(s) else np.nan


def _col(long: pd.DataFrame, t: str, c: str) -> pd.Series:
    s = long[(long["table_id"] == t) & (long["column_key"] == c)].set_index("row_key")["value"]
    return s.astype(float)


def _fmt(x: float, d: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def comparison_table(long: pd.DataFrame) -> pd.DataFrame:
    if not REPORTED_VALUES.exists():
        return pd.DataFrame()
    rep = pd.read_csv(REPORTED_VALUES)
    rep["row_key"] = rep["row_key"].astype(str)
    new = long.copy()
    new["row_key"] = new["row_key"].astype(str)
    m = rep.merge(new.rename(columns={"value": "new_value", "source": "new_result_source"}),
                  on=["table_id", "row_key", "column_key"], how="left")
    m["absolute_difference"] = m["new_value"] - m["original_value"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m["percentage_difference"] = np.where(m["original_value"] != 0,
                                              100 * m["absolute_difference"] / m["original_value"].abs(), np.nan)
    m = m.rename(columns={"dissertation_section": "dissertation_section", "table_id": "table_or_figure",
                          "column_key": "metric"})
    m["metric"] = m["row_key"] + " | " + m["metric"]
    cols = ["dissertation_section", "table_or_figure", "metric", "original_value", "new_value", "absolute_difference",
            "percentage_difference", "new_result_source", "note"]
    return m[cols]


# ---------------------------------------------------------------------- claim checks
def claim_checks(long: pd.DataFrame, cfg: dict) -> list[dict]:
    """Directional claims in the dissertation re-evaluated on the new results."""
    out = []

    def add(claim, holds, evidence):
        out.append({"claim": claim, "holds_with_new_results": holds, "evidence": evidence})

    w = _col(long, "table_5_1", "m5_28_wrmsse")
    if len(w.dropna()):
        best = w.idxmin()
        add("Tree point leads 28-day M5 WRMSSE", best == "lgbm_point", f"lowest WRMSSE: {label(best)} ({_fmt(w.min())})")
        g = relative_improvement(w.get("lgbm_point", np.nan), w.get("chronos_large", np.nan))
        add("Tree vs Chronos large WRMSSE gain clears 5%", materiality(g) == "Yes", f"gain {_fmt(g, 2)}%")
    mm = _col(long, "table_5_1", "m5_28_mase")
    if len(mm.dropna()):
        g = relative_improvement(mm.get("lgbm_point", np.nan), mm.get("chronos_large", np.nan))
        add("Bottom-level M5 MASE gain of tree over Chronos large is below 5%", materiality(g) == "No", f"gain {_fmt(g, 2)}%")
    d = _col(long, "table_5_1", "dominick_13_mase")
    if len(d.dropna()):
        g = relative_improvement(d.get("chronos_large", np.nan), d.get("lgbm_point", np.nan))
        lo, hi = rounding_bounds(round(d.get("chronos_large", np.nan), 3), round(d.get("lgbm_point", np.nan), 3))
        add("Chronos large leads tree on 13-week Dominick MASE (borderline vs 5%)", g > 0,
            f"gain {_fmt(g, 2)}% (rounding range {_fmt(lo, 2)}-{_fmt(hi, 2)}%) -> {materiality(g, 5.0, (lo, hi))}")
    c = _col(long, "table_5_1", "car_parts_12_mase")
    if len(c.dropna()):
        add("Chronos base and large tie on 12-month Car Parts MASE (3 d.p.)",
            round(c.get("chronos_base", np.nan), 3) == round(c.get("chronos_large", np.nan), 3),
            f"base {_fmt(c.get('chronos_base', np.nan))}, large {_fmt(c.get('chronos_large', np.nan))}")
    cp = _col(long, "table_5_4", "mase_12")
    if len(cp.dropna()):
        add("Zero forecast has the lowest Car Parts control MASE", cp.idxmin() == "zero", f"lowest: {label(cp.idxmin())}")
    s = _col(long, "table_5_5", "scheduled_ratio")
    if len(s.dropna()):
        add("Refitted tree degrades least on scheduled M5 events", s.idxmin() == "Refit tree", f"lowest ratio: {s.idxmin()}")
    for reg in ("shock", "shift"):
        r = _col(long, "table_5_5", f"{reg}_ratio")
        if len(r.dropna()) and "Chronos" in r and "Refit tree" in r:
            add(f"Chronos degrades less than the refitted tree under {reg}s", r["Chronos"] < r["Refit tree"],
                f"Chronos {_fmt(r['Chronos'], 2)} vs refit tree {_fmt(r['Refit tree'], 2)}")
    fa = _col(long, "table_5_6", "mase")
    if len(fa.dropna()):
        g = relative_improvement(fa.get("full_refit", np.nan), fa.get("target_only", np.nan))
        add("Full-feature refit improves on target-only by less than 5%", 0 <= g < 5 if np.isfinite(g) else None, f"gain {_fmt(g, 2)}%")
    wis = long[(long["table_id"] == "table_5_8") & (long["column_key"] == "wis")].copy()
    if len(wis):
        wis[["dataset", "model"]] = wis["row_key"].str.split(":", expand=True)
        for ds, expect in (("m5", "lgbm_quantile"), ("dominick", "chronos_large"), ("car_parts", "chronos_large")):
            sub = wis[wis["dataset"] == ds]
            if len(sub):
                best = sub.loc[sub["value"].idxmin(), "model"]
                add(f"{label(expect)} has the lowest WIS on {DATASET_LABELS[ds]}", best == expect, f"lowest: {label(best)}")
    ratio = long[(long["table_id"] == "table_5_8") & (long["column_key"] == "wis_crps_ratio")]["value"].dropna()
    if len(ratio):
        add("WIS-to-CRPS ratio is nearly constant across model-dataset pairs (diagnostic)", float(ratio.max() - ratio.min()) < 0.02,
            f"range {_fmt(ratio.min(), 4)}-{_fmt(ratio.max(), 4)} over {len(ratio)} pairs")
    cr = _col(long, "table_5_12", "crossing")
    if len(cr.dropna()):
        add("A positive weekly-refit crossing exists between Chronos small and quantile trees",
            bool(np.isfinite(cr.get("weekly", np.nan))), f"weekly crossing {_fmt(cr.get('weekly', np.nan) / 1e6, 2)} million")
    return out


# ---------------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, cols: list[str] | None = None, decimals: int = 3) -> str:
    if df is None or df.empty:
        return "_not available - run the corresponding experiment first_\n"
    d = df[cols] if cols else df
    return d.round(decimals).to_markdown(index=False) + "\n"


def _read_table(cfg: dict, stem_prefix: str) -> pd.DataFrame | None:
    files = sorted(Path(cfg["paths"]["tables"]).glob(f"{stem_prefix}_*.csv"))
    return pd.read_csv(files[0]) if files else None


def write_report(cfg: dict) -> tuple[Path, Path]:
    tables_dir = Path(cfg["paths"]["tables"])
    long = pd.read_csv(tables_dir / "results_long.csv") if (tables_dir / "results_long.csv").exists() else pd.DataFrame(
        columns=["table_id", "row_key", "column_key", "value", "source"])
    out_dir = Path(cfg["paths"]["reports"])
    out_dir.mkdir(parents=True, exist_ok=True)
    thr = float(get_dotted(cfg, "evaluation.materiality_threshold", 5.0))
    t = {k: _read_table(cfg, k) for k in ("table_5_1", "table_5_1b", "table_5_2", "table_5_3", "table_5_4", "table_5_5",
                                          "table_5_6", "table_5_7", "table_5_8", "table_5_9", "table_5_10", "table_5_11",
                                          "table_5_12", "table_6_1", "table_H_1", "table_H_2", "table_H_3", "table_G_x")}
    lines = [f"# Dissertation results report\n",
             f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from `outputs/tables/results_long.csv` "
             f"(profile: `{get_dotted(cfg, 'profile.name')}`).\n",
             "All numbers below were recomputed from stored forecast records by this repository. "
             f"Practical materiality threshold: {thr:.0f}% relative loss reduction (comparator as denominator). "
             "Comparisons are descriptive unless `outputs/metrics/statistical_tests.parquet` exists.\n"]
    # RQ1
    lines += ["\n## RQ1 - Point-forecast accuracy\n", "### Longest-horizon results (Table 5.1)\n", _md_table(t["table_5_1"])]
    if t["table_5_1"] is not None:
        for col in [c for c in t["table_5_1"].columns if c.endswith(("_mase", "_wrmsse"))]:
            s = t["table_5_1"].set_index("row_key")[col].dropna().sort_values()
            if len(s):
                lines.append(f"- **{col}** ranking: " + " < ".join(f"{label(k)} ({v:.3f})" for k, v in s.items()))
        lines.append("")
    lines += ["### Arithmetic contrasts (Table 5.3)\n", _md_table(t["table_5_3"])]
    lines += ["### M5 final holdout (days 1,942-1,969)\n", _md_table(t["table_5_1b"]),
              "### M5 bottom-level controls (Table 5.2)\n", _md_table(t["table_5_2"]),
              "### Car Parts controls under both scoring masks (Table 5.4)\n", _md_table(t["table_5_4"]),
              "### Rolling horizons (Tables H.1-H.3)\n", _md_table(t["table_H_1"]), _md_table(t["table_H_2"]),
              _md_table(t["table_H_3"]), "### Completion and eligibility\n", _md_table(t["table_G_x"])]
    # RQ2
    lines += ["\n## RQ2 - Robustness and feature access\n", "### Event-to-normal ratios (Table 5.5)\n", _md_table(t["table_5_5"]),
              "### Controlled feature-access experiment (Table 5.6)\n", _md_table(t["table_5_6"]),
              "### Moving-average recovery control (Table 5.7)\n", _md_table(t["table_5_7"])]
    # RQ3
    lines += ["\n## RQ3 - Probabilistic forecasting\n", "### Distributional comparison (Table 5.8)\n", _md_table(t["table_5_8"]),
              "CRPS is computed from samples or full distributions only; quantile-only models have no CRPS. "
              "The WIS/CRPS ratio is a diagnostic.\n",
              "### Empirical-distribution control (Table 5.9)\n", _md_table(t["table_5_9"])]
    # RQ4
    lines += ["\n## RQ4 - Computation and operational cost\n", "### Warm serving characteristics (Table 5.10)\n",
              _md_table(t["table_5_10"]), "### Annual active-compute cost (Table 5.11)\n", _md_table(t["table_5_11"]),
              "### Cost crossings\n", _md_table(t["table_5_12"]), "### Replenishment scenarios (Table 6.1)\n",
              _md_table(t["table_6_1"])]
    # claims
    checks = claim_checks(long, cfg)
    lines += ["\n## Findings requiring review in the manuscript\n",
              "Each directional statement from the dissertation is re-evaluated; `False` marks a conclusion that the "
              "new results do not support and that should be revised.\n",
              _md_table(pd.DataFrame(checks)) if checks else "_no claims could be evaluated yet_\n"]
    lines += ["\n## Methodological assumptions and deviations\n",
              "See `IMPLEMENTATION_NOTES.md` (assumption register) and `methodology_mapping.csv`. Key run-time records: "
              "`outputs/manifests/`, `logs/*_events.jsonl`, `outputs/metrics/tuning/`, `outputs/metrics/context_selection/`.\n",
              "\n## Generated artefacts\n",
              "\n".join(f"- `{p.relative_to(REPO_ROOT)}`" for p in sorted(Path(cfg["paths"]["tables"]).glob("*.csv"))),
              "\n".join(f"- `{p.relative_to(REPO_ROOT)}`" for p in sorted(Path(cfg["paths"]["figures"]).glob("*.png")))]
    report_path = out_dir / "dissertation_results_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    comp = comparison_table(long)
    xlsx = out_dir / "dissertation_results_comparison.xlsx"
    with pd.ExcelWriter(xlsx) as xw:
        comp.to_excel(xw, sheet_name="comparison", index=False)
        pd.DataFrame(checks).to_excel(xw, sheet_name="claims", index=False)
        long.to_excel(xw, sheet_name="new_results_long", index=False)
    return report_path, xlsx
