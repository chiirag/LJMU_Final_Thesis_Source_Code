# Zero-Shot Time-Series Foundation Models vs. Classical Baselines for Retail Forecasting

Source code for the MSc Artificial Intelligence dissertation by **Chirag Jain**
(Liverpool John Moores University, in collaboration with upGrad, 2026).

> **Status: code only, not runtime-validated.** This repository was written from the dissertation's
> methodology (Chapters 3-6, Appendices C-H) and reviewed by static inspection only. No dataset was
> downloaded, no model was fitted or run, no test was executed and no result file is included. Run the
> smoke-test profile first (see [Execution](#execution)) and expect to fix environment-specific issues.
> New results will not match the dissertation's printed numbers, and are not meant to.

## Research objectives

The study evaluates whether zero-shot foundation models (Chronos-T5 in four sizes, Lag-Llama) combine
point accuracy, robustness, probabilistic quality and computational efficiency well enough to justify
deployment alongside or instead of ARIMA, ETS and pooled LightGBM, on daily M5 unit sales, weekly
Dominick SKU profit and monthly Car Parts units.

| RQ | Question (abridged) | Main code |
|---|---|---|
| RQ1 | Point accuracy across datasets and horizons | `src/experiments/point_forecasts.py` |
| RQ2 | Normal vs scheduled/shock/shift regimes; value of exogenous covariates | `src/experiments/robustness.py`, `feature_ablation.py`, `recovery_analysis.py` |
| RQ3 | CRPS (full distributions only), WIS, coverage and width | `src/experiments/probabilistic.py` |
| RQ4 | Inference, refitting and resource costs; break-even volumes | `src/benchmarking/`, `src/experiments/cost_analysis.py` |

`methodology_mapping.csv` traces every computational element of the dissertation (section, page, RQ)
to its source file, configuration, output file and table/figure, with the assumptions made.

## Repository overview

```
configs/      datasets, models, evaluation, cost assumptions; profiles full / gpu / cpu / smoke_test
data/         README, sources.csv; raw/ and processed/ are filled by the scripts (nothing shipped)
src/data/           download, TSF parser, M5/Monash loaders, hierarchy, validation, leakage-barrier views
src/features/       prefix-only target features, calendar/price/SNAP with publication rules, direct design
src/models/         ARIMA/ETS, LightGBM (point, 9 quantiles, frozen), Chronos-T5, Lag-Llama, controls
src/evaluation/     origins, backtest runner, metrics, WRMSSE, probabilistic scores, events, recovery
src/experiments/    one driver per analysis (EDA, RQ1-RQ4, Appendix C, inventory, cost)
src/statistics/     optional Appendix F inference (bootstrap, Diebold-Mariano/HAC, Holm)
src/benchmarking/   timers and resource monitors, serving/refit benchmarks
src/economics/      cost/crossing/Pareto model and newsvendor analysis
src/visualisation/  numbered tables (CSV/XLSX/MD/LaTeX), figures (PNG/SVG/PDF), report
scripts/      one CLI per stage;  run_all.py  orchestrates them
notebooks/    six unexecuted notebooks that call src/ modules
tests/        pytest suite on synthetic fixtures (unit tests only)
outputs/      predictions, metrics, tables, figures, benchmarks, manifests, reports (empty)
```

## Installation

Two environments are required because the official Lag-Llama code pins older numpy/pandas/GluonTS.

```bash
# main environment (Python 3.11)
conda env create -f environment.yml && conda activate retail-forecasting
# Lag-Llama environment (Python 3.10)
conda env create -f environment-lagllama.yml
git clone https://github.com/time-series-foundation-models/lag-llama.git external/lag-llama
git -C external/lag-llama rev-parse HEAD        # record this commit in models.lag_llama.revision
huggingface-cli download time-series-foundation-models/Lag-Llama lag-llama.ckpt --local-dir data/model_cache/lag-llama
```

Both environments write the same Parquet forecast records (`src/utilities/forecast_store.py`), so
evaluation, tables and reports treat Lag-Llama like any other model. A `Dockerfile` builds both
environments in one CUDA image.

Pinned versions are in `requirements.txt` / `requirements-lagllama.txt`. They were selected for mutual
compatibility but not installed here; record the resolved set (`pip freeze`) in `outputs/manifests/`.

## Dataset acquisition

See `data/README.md` (sources, versions, checksums, licences, manual/authenticated routes).

```bash
python scripts/download_datasets.py --config configs/full.yaml
python scripts/validate_datasets.py --config configs/full.yaml
python scripts/prepare_data.py     --config configs/full.yaml
```

Official sources: M5 <https://www.kaggle.com/competitions/m5-forecasting-accuracy> (final 28 days via
<https://github.com/Nixtla/m5-forecasts>); Dominick <https://zenodo.org/records/4654802>; Car Parts
<https://zenodo.org/records/4656021> (filled) and <https://zenodo.org/records/4656022> (with missing values).

## Pretrained checkpoints

| Model | Checkpoint | Notes |
|---|---|---|
| Chronos-T5 mini/small/base/large | `amazon/chronos-t5-{mini,small,base,large}` | original T5 architecture; Chronos-Bolt and Chronos-2 are rejected by the adapter |
| Lag-Llama | `time-series-foundation-models/Lag-Llama` (`lag-llama.ckpt`) | official GluonTS estimator from <https://github.com/time-series-foundation-models/lag-llama> |

Weights are frozen; no target-specific fine-tuning is performed. Pin `revision` values to commit hashes
for an immutable record; the resolved Hugging Face revision is written into every forecast record.

## Hardware requirements

* **Full profile:** 16-32 CPU cores, 128 GB RAM (256 GB preferred for M5 LightGBM design matrices), one
  24-48 GB GPU (80 GB for comfortable Chronos-large batches), about 1 TB disk (sample trajectories for
  M5 dominate storage; disable with `storage.store_samples.m5=false` if needed, which removes M5 CRPS).
* **CPU profile:** 8+ cores, 32 GB RAM; reduced populations, Chronos mini/small only.
* **Smoke test:** a laptop; ~10 GB disk for the raw archives.

## Execution

```bash
# 1) verify the pipeline end-to-end on genuine data at tiny scale
python run_all.py --config configs/smoke_test.yaml --lagllama-python $(conda run -n retail-forecasting-lagllama which python)
python -m pytest            # unit tests (synthetic fixtures)

# 2) full research run
python run_all.py --config configs/full.yaml --lagllama-python /path/to/lagllama/env/bin/python
```

`python run_all.py --config configs/full.yaml` runs every stage in the current interpreter; without
`--lagllama-python` the Lag-Llama stages need `lag_llama` importable there. Stages can be selected
(`--stages point evaluate tables`) or skipped (`--skip benchmarks`). Every experiment group also runs
on its own:

| Stage | Command |
|---|---|
| EDA (Ch. 4) | `python scripts/run_eda.py` |
| RQ1 forecasts + point metrics | `python scripts/run_point_forecasts.py [--models ...] [--evaluate-only]` |
| RQ3 probabilistic | `python scripts/run_probabilistic_forecasts.py` |
| RQ2 robustness | `python scripts/run_robustness_experiments.py` |
| RQ2 feature access | `python scripts/run_feature_ablation.py` |
| RQ2 recovery control | `python scripts/run_recovery_analysis.py` |
| RQ4 benchmarks | `python scripts/run_compute_benchmarks.py` |
| Appendix F tests (optional) | `python scripts/run_statistical_tests.py --force` |
| RQ4 cost + inventory | `python scripts/run_cost_analysis.py` |
| Appendix C | `python scripts/run_supplementary_analyses.py` |
| Tables / figures / report | `python scripts/generate_tables.py`, `generate_figures.py`, `generate_dissertation_report.py` |

All scripts take `--config`, `--set key=value` overrides, `--datasets`, `--models` and `--no-resume`.
Completed forecast partitions are skipped on re-run (cache key = model config + series + origins), so
interrupted runs resume. Each run writes a config snapshot and environment manifest to
`outputs/manifests/` and JSON-lines events (fallbacks, failures, OOM, fit times) to `logs/`.

### Profiles

| Profile | Purpose |
|---|---|
| `smoke_test.yaml` | genuine data, 60/100/100 series, 2 origins, small models: plumbing check only |
| `cpu.yaml` | resource-conscious; explicit reduced populations; Chronos mini/small on CPU |
| `gpu.yaml` | full populations, CUDA bf16 inference, faster statsforecast engines and random LightGBM search |
| `full.yaml` | complete methodology; `validate_full_profile` refuses subsampling or checkpoint substitution |

### Google Colab and cloud GPUs

```python
!git clone <your fork> retail && %cd retail
!pip install -r requirements.txt
!python scripts/download_datasets.py --config configs/smoke_test.yaml
!python scripts/prepare_data.py --config configs/smoke_test.yaml
!python run_all.py --config configs/smoke_test.yaml --skip lagllama lagllama_benchmark
```
For Lag-Llama on Colab create a second virtualenv with `requirements-lagllama.txt` and pass its python
via `--lagllama-python`. On cloud GPUs, mount persistent storage at `data/` and `outputs/` so runs resume.

## Outputs

| Location | Content |
|---|---|
| `outputs/predictions/<experiment>/<dataset>/<model>/origin=*.parquet` | forecast records: ids, revision, origin, horizon, lead, actual, observed mask, point + functional, nine quantiles (+ raw pre-rearrangement), cell CRPS, scales, eligibility, context length, feature arm, refit policy, seed, fallback, runtime |
| `.../samples/origin=*.npz` | sample trajectories (and raw pre-support samples) with path identity |
| `outputs/metrics/` | case-level and aggregate scores, WRMSSE per cutoff, regimes, tuning, context selection, cost, inventory, supplementary |
| `outputs/tables/` | `table_<n>_<name>.{csv,xlsx,md,tex}` and `results_long.csv` |
| `outputs/figures/` | `figure_<n>_<name>.{png,svg,pdf}` |
| `outputs/benchmarks/` | raw and summarised timings, `environment.json` |
| `outputs/reports/` | `dissertation_results_report.md`, `dissertation_results_comparison.xlsx` |

Every reported number is recomputed from the stored forecast records. The comparison workbook places
each newly computed value next to the value printed in the dissertation
(`docs/dissertation_reported_values.csv`); those printed values are read only by the report module.

## Methodological assumptions

Assumptions, deviations and every place where the dissertation left a detail open are listed in
`IMPLEMENTATION_NOTES.md`. The most consequential: the M5 benchmark origin grid (1,577 + 28j), the
Dominick origin spacing (4 weeks, age-aligned), LightGBM objectives and training-origin windows,
the shock/shift detection rules, and the definition of the cost model's timing inputs.

## Troubleshooting

* **`sales_test_evaluation.csv` missing** - the final M5 holdout and the day-1,941 feature-access cutoff need it (Nixtla archive).
* **CUDA out of memory** - the Chronos adapter halves the batch automatically and logs the event; lower `batch_size` or use bf16. The checkpoint is never swapped.
* **Lag-Llama import errors** - run Lag-Llama stages with the Lag-Llama environment (`--lagllama-python`), check `models.lag_llama.repo_path` and `ckpt_path`.
* **`torch.load` refuses the Lag-Llama checkpoint** - the adapter passes `weights_only=False`; the checkpoint contains pickled GluonTS objects, so only load the official file.
* **ARIMA too slow** - set `models.arima.engine=statsforecast` (documented deviation) or raise `n_jobs`.
* **Memory pressure in LightGBM** - lower `train_series_fraction` or `train_origins` (recorded in the config snapshot).
* **Full profile refuses to start** - `validate_full_profile` found subsampling or a non-standard checkpoint; use another profile for reduced runs.

## Known limitations

* Not runtime-validated; API drift in `chronos-forecasting`, GluonTS or LightGBM may require small fixes.
* Retrospective regime labels and archival price-delay assumptions cannot reproduce historical publication vintages.
* WRMSSE is computed for M5 only; coherent probabilistic evaluation across hierarchy levels is out of scope (as in the dissertation).
* Serving timings depend on hardware and software versions; the cost model is conditional on stated rates.
* The optional statistical tests have few effective origins (Appendix F) and are disabled by default.

## Academic references (implementation sources)

Ansari et al. (2024) Chronos, *TMLR*; Rasul et al. (2024) Lag-Llama, arXiv:2310.08278; Ke et al. (2017)
LightGBM, *NeurIPS*; Hyndman et al. (2002), Hyndman and Khandakar (2008); Croston (1972); Syntetos and
Boylan (2005); Teunter et al. (2011); Syntetos et al. (2005); Hyndman and Koehler (2006); Makridakis et al.
(2022a) M5; Godahewa et al. (2021) Monash archive; Bracher et al. (2021) WIS; Gneiting and Raftery (2007);
Ferro (2014); Chernozhukov et al. (2010); Killick et al. (2012) PELT; Diebold and Mariano (1995); Harvey et
al. (1997); Newey and West (1987); Holm (1979); Politis and Romano (1994); Künsch (1989); Khouja (1999).
Full references are in the dissertation.

## Licence and citation

Code: MIT (`LICENSE`). Data and checkpoints: their own licences (`data/README.md`). Cite via `CITATION.cff`.
