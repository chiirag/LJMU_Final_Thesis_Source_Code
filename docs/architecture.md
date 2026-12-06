# Architecture

```
raw archives --prepare--> Panel (Y, lengths, observed mask, calendar, prices, meta)
                                   |
                   build_origin_design (origins.py)  -> task table (series, origin, h_max, purpose)
                                   |
      for each model, task group:  Panel.history_view(rows, origins)   <- leakage barrier
                                   |
                     adapter.forecast(view, H) -> ForecastOutput(point, quantiles, samples, dist)
                                   |
         backtest.assemble_records: + realised targets, masks, prefix scales, cell CRPS
                                   |
               ForecastStore (Parquet partitions + NPZ samples, resumable)
                                   |
   evaluation (metrics, WRMSSE, probabilistic, regimes, recovery, statistics) -> outputs/metrics
                                   |
         visualisation.tables / figures / report -> outputs/tables, figures, reports
```

Shared interfaces

* `src/data/panel.Panel` - one representation for all panels; `history_view` hides the future.
* `src/models/base.ForecastOutput` - the only object an adapter returns.
* `src/utilities/forecast_store` - one record schema for all models and both environments.

Adding a model: implement `Forecaster.forecast(view, horizon)`, register its family in
`src/models/registry.py`, configure it in `configs/models.yaml` and list it in `experiment.models`.
