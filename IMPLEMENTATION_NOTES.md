# Implementation notes, assumptions and deviations

## Validation status

This repository was produced from the dissertation text by **static development only**:

* no dataset or checkpoint was downloaded; no package was installed;
* no experiment, model fit, inference, benchmark, statistical test, notebook or unit test was executed;
* the only automated checks applied were Python syntax compilation and a static lint of names/imports
  (no code under `src/` was executed against data);
* `outputs/`, `logs/` and `data/` contain only placeholders.

Treat the first run of `configs/smoke_test.yaml` as integration testing. Library APIs
(`chronos-forecasting`, GluonTS/Lag-Llama, LightGBM, statsforecast, statsmodels) are used as documented
at the pinned versions; minor adjustments may be needed for other versions.

## Design principles

1. **Leakage barrier.** Adapters only receive `Panel.history_view`, where every value after each row's
   origin (targets, observed masks, prices) is NaN. Realised targets are attached by the runner after the
   model returns. Unit tests mutate future values and require identical features.
2. **Records first.** Every metric is recomputed from stored forecast records (and sample files), so
   any table can be re-scored without re-running a model.
3. **No silent population changes.** Failures are retained with the fallback that would have been issued;
   completion and eligibility denominators are reported; the full profile refuses subsampling.
4. **Analytical vs empirical.** Appendix C scenarios carry `evidence_type` = analytical | simulation.
5. **Printed results are not inputs.** `docs/dissertation_reported_values.csv` is read only by
   `src/visualisation/report.py` (enforced by `tests/test_regime_separation.py`).

## Assumption register

| # | Topic | Dissertation statement | Implementation decision (configurable) |
|---|---|---|---|
| A1 | M5 benchmark origins | "12 cutoffs per horizon, 28 days apart"; control grid "1,577 + 28j" | All horizons use 1,577 + 28j (j = 0..11); targets end by day 1,913. Validation origins 1,577 - H - 28k. `evaluation.origins.m5` |
| A2 | M5 final holdout | days 1,942-1,969 evaluated separately | Cutoff 1,941, H = 28, separate `final_holdout` store; models in `experiment.final_holdout_models` |
| A3 | Dominick origins | "up to 12 per horizon", aligned by series age | Tail-anchored per series: `L_i - H - 4*(11-j)`, kept if >= 26 observations; 4-week spacing is an assumption |
| A4 | Dominick sample | "samples up to 20,000 series" | 5 x 5 strata (length x volatility of first 50% of history), proportional allocation, seed 20261204, identifiers persisted |
| A5 | Car Parts origins | 37-48, 34-45, 32-39 | As stated; validation origins 29-27 (3 m), 26-24 (6 m), 20-18 (12 m) |
| A6 | Shared forecasts across horizons | not stated | Each (series, origin) is forecast once to the largest horizon whose grid contains it and sliced per horizon. For the shared direct tree this means models are trained on leads up to H_max |
| A7 | MASE scale | mean absolute seasonal difference of the training prefix | From the first observation; undefined (prefix <= m) or zero scales -> case ineligible for MASE (option: non-seasonal fallback). No epsilon |
| A8 | RMSSE / WRMSSE | squared one-step differences after first sale; revenue weights last 28 days; 1/12 per level | As stated, per cutoff; nodes with positive weight and undefined scale dropped and level weights renormalised (recorded as `affected_weight`) |
| A9 | Aggregation | equal weight per eligible series-origin for MASE, per cell for MAE | As stated; common-case mask across compared models; equal-series alternative available |
| A10 | ARIMA selection | p, q 0-3, d 0-2 (48 triples), AICc | AICc compared across all 48 triples as described (likelihoods with different d are not strictly comparable; `d_selection: kpss` available). Constant only when d = 0. Fallbacks ARIMA(0,1,1) -> random walk -> mean |
| A11 | ETS | admissible components, m = 7/52/12 | Seasonal only with >= 2m + 2 observations; multiplicative only for strictly positive prefixes; A-error with M-season excluded; simulated intervals for multiplicative models |
| A12 | Predictive support | non-negativity for sales | Point, quantiles and samples floored at zero for M5 and Car Parts; raw samples stored; Gaussian CRPS for floored distributions via 400-point quantile-grid draws |
| A13 | LightGBM objectives | "appropriate objectives for non-negative sales and signed profit" | Tweedie (power 1.1) for M5 and Car Parts; L1 for Dominick with prefix-mean target scaling |
| A14 | LightGBM training window | not stated for the main benchmark | 27 training origins x 14 days (M5, as in E.2); Dominick 26 x 4 weeks; Car Parts up to 24 x 1 month |
| A15 | LightGBM tuning | 81-point grid, chronological validation | Grid search with early stopping on validation origins preceding every test origin; selection by pooled scaled MAE; quantile models reuse the point model's structure parameters and rounds |
| A16 | Price availability | 14-day publication delay | Price effective at final observed day - 14 and its change from 28 days earlier; relative price over the visible year; target-date prices never used |
| A17 | Events and SNAP | usable "conditional on their dates having been published at issue" | Calendar events and SNAP schedules treated as published in advance (`event_publication_lead: null`) |
| A18 | Chronos | 512 context, 100 paths | bfloat16 by default; point = sample median; per-batch seeds derived from (seed, model, origin) |
| A19 | Lag-Llama | caps 256/128/32 chosen on validation | Validation sweep over admissible caps on identical validation series/origins, lowest mean MASE selected (ties -> smaller cap); whole observed prefix passed so lag features use genuine history; synthetic weekly timestamps for Dominick |
| A20 | Scheduled events | M5 calendar events | Target days with `event_name_1/2`; optional +/- window |
| A21 | Unannounced shocks | "pre-specified robust threshold" | Robust z = |y - median| / max(1.4826 MAD, 1 unit) over the preceding window (28 d / 13 w / 12 m) > 3.5, excluding scheduled days; 1-2 guard periods excluded from normal |
| A22 | Structural shifts | "change-point method with parameters fixed before test evaluation" | Penalised L2 mean-change (binary segmentation by default, PELT available), penalty 3 log(n) sigma^2, min segment 28/13/6, standardised change >= 1; shift regime = first 28/13/6 periods after the break |
| A23 | Model recovery | first origin within 10% of normal baseline (5%, 20% sensitivity) | Per model and series, origins issued after a break; baseline = model's normal-regime MASE for that series (pooled fallback) |
| A24 | Feature-access price change | "since 42 days before that day" / "28 days earlier" | Price at day s-14 minus price at day s-42 (both readings coincide) |
| A25 | Recovery median | "median time" | Kaplan-Meier median; uncensored-only median also stored |
| A26 | Empirical control quantiles | inverse empirical CDF | Type-1 inverse (smallest x with F_n(x) >= tau); CRPS with the n^2 convention |
| A27 | Cost model timings | measured warm medians | Read from the benchmark outputs by default; dissertation-printed timings available as a labelled scenario only |
| A28 | Pareto | WIS vs active cost at 1 M forecasts, weekly refits | Frozen models charged no refits; quantile tree charged weekly refits |
| A29 | Inventory forecast-based analysis | lead-time demand from sample paths | Optional extension: order at the critical fractile of path sums vs median and vs summed marginal quantiles; realised single-cycle loss |
| A30 | Gaussian and information simulations | stated sample sizes and seeds | Draw orders documented in `supplementary.py`; exact numeric reproduction of the printed tables is not expected |
| A31 | Benchmark workload | 28-day M5 warm serving, 100 paths | 4,096 series at cutoff 1,913, batch sizes 16-128 (reference 64), 3 warm-up and 20 timed repetitions; cold load in a fresh subprocess |
| A32 | Statistical tests | specified but not carried out | Implemented and disabled by default; HLN only when flagged as justified; bandwidth from horizon overlap in issue units |

## Known gaps relative to the proposal

* Coherent probabilistic evaluation across the M5 hierarchy (reconciliation) is not implemented, as in the dissertation.
* FLOP counts and tree-node-evaluation counts (proposal 7.12) are not measured; parameter counts and trees/leaves are recorded.
* Model confidence sets (Appendix F.2 mention) are not implemented.
