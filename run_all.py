"""End-to-end pipeline:  python run_all.py --config configs/full.yaml

Each stage runs a script in ``scripts/`` as a subprocess so that a failure is isolated, logs
are per stage and completed forecast partitions are resumed automatically. Lag-Llama needs
its own environment; pass ``--lagllama-python /path/to/lagllama-env/bin/python`` to run its
forecasts (and its benchmark) there. Without it, Lag-Llama stages run in the current
interpreter and fail clearly if the package is absent.

Stages (``--stages`` / ``--skip`` accept these names):
  download validate prepare eda point lagllama evaluate probabilistic robustness
  feature_ablation recovery benchmarks lagllama_benchmark statistics cost supplementary
  tables figures report
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / "scripts"

STAGES = [
    ("download", [S / "download_datasets.py"], False),
    ("validate", [S / "validate_datasets.py"], True),
    ("prepare", [S / "prepare_data.py"], True),
    ("eda", [S / "run_eda.py"], True),
    ("point", [S / "run_point_forecasts.py", "--generate-only", "--exclude-lagllama"], True),
    ("lagllama", [S / "run_point_forecasts.py", "--generate-only", "--models", "lag_llama"], True),
    ("evaluate", [S / "run_point_forecasts.py", "--evaluate-only"], True),
    ("probabilistic", [S / "run_probabilistic_forecasts.py"], True),
    ("robustness", [S / "run_robustness_experiments.py"], True),
    ("feature_ablation", [S / "run_feature_ablation.py"], True),
    ("recovery", [S / "run_recovery_analysis.py"], True),
    ("benchmarks", [S / "run_compute_benchmarks.py", "--exclude-lagllama"], True),
    ("lagllama_benchmark", [S / "run_compute_benchmarks.py", "--models", "lag_llama"], True),
    ("statistics", [S / "run_statistical_tests.py"], True),
    ("cost", [S / "run_cost_analysis.py"], True),
    ("supplementary", [S / "run_supplementary_analyses.py"], True),
    ("tables", [S / "generate_tables.py"], True),
    ("figures", [S / "generate_figures.py"], True),
    ("report", [S / "generate_dissertation_report.py"], True),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--stages", nargs="*", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--download", action="store_true", help="include the download stage")
    ap.add_argument("--lagllama-python", default=None, help="python executable of the Lag-Llama environment")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    selected = [s for s, _, default in STAGES if (args.stages and s in args.stages) or
                (not args.stages and (default or (s == "download" and args.download)))]
    selected = [s for s in selected if s not in args.skip]
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    summary = []
    for name, cmd, _ in STAGES:
        if name not in selected:
            continue
        py = args.lagllama_python if (name.startswith("lagllama") and args.lagllama_python) else sys.executable
        full = [py, *[str(c) for c in cmd], "--config", args.config]
        full = [c for c in full if c != "--exclude-lagllama"]
        if "--exclude-lagllama" in [str(c) for c in cmd]:
            full += ["--set", "experiment.exclude_lagllama=true"]
        for s in args.set:
            full += ["--set", s]
        if args.no_resume and "run_" in str(cmd[0]):
            full.append("--no-resume")
        print(f"\n=== [{name}] {' '.join(full)}", flush=True)
        t0 = time.time()
        rc = subprocess.call(full, cwd=ROOT)
        summary.append((name, rc, time.time() - t0))
        if rc != 0:
            print(f"Stage {name} failed with exit code {rc}", flush=True)
            if not args.continue_on_error:
                break
    print("\nStage summary:")
    for name, rc, dt in summary:
        print(f"  {name:20s} {'ok' if rc == 0 else 'FAILED (' + str(rc) + ')':12s} {dt / 60:8.1f} min")
    if any(rc != 0 for _, rc, _ in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
