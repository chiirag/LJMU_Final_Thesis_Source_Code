# Convenience targets. Nothing here runs unless invoked.
CONFIG ?= configs/full.yaml
PY ?= python
LAGPY ?= $(HOME)/miniconda3/envs/retail-forecasting-lagllama/bin/python

.PHONY: env env-lagllama lagllama-code download validate prepare eda point lagllama evaluate probabilistic \
        robustness ablation recovery benchmarks statistics cost supplementary tables figures report all smoke test

env:            ; conda env create -f environment.yml
env-lagllama:   ; conda env create -f environment-lagllama.yml
lagllama-code:  ; git clone https://github.com/time-series-foundation-models/lag-llama.git external/lag-llama && \
                  huggingface-cli download time-series-foundation-models/Lag-Llama lag-llama.ckpt --local-dir data/model_cache/lag-llama
download:       ; $(PY) scripts/download_datasets.py --config $(CONFIG)
validate:       ; $(PY) scripts/validate_datasets.py --config $(CONFIG)
prepare:        ; $(PY) scripts/prepare_data.py --config $(CONFIG)
eda:            ; $(PY) scripts/run_eda.py --config $(CONFIG)
point:          ; $(PY) scripts/run_point_forecasts.py --config $(CONFIG) --generate-only --set experiment.exclude_lagllama=true
lagllama:       ; $(LAGPY) scripts/run_point_forecasts.py --config $(CONFIG) --generate-only --models lag_llama
evaluate:       ; $(PY) scripts/run_point_forecasts.py --config $(CONFIG) --evaluate-only
probabilistic:  ; $(PY) scripts/run_probabilistic_forecasts.py --config $(CONFIG)
robustness:     ; $(PY) scripts/run_robustness_experiments.py --config $(CONFIG)
ablation:       ; $(PY) scripts/run_feature_ablation.py --config $(CONFIG)
recovery:       ; $(PY) scripts/run_recovery_analysis.py --config $(CONFIG)
benchmarks:     ; $(PY) scripts/run_compute_benchmarks.py --config $(CONFIG) --set experiment.exclude_lagllama=true && \
                  $(LAGPY) scripts/run_compute_benchmarks.py --config $(CONFIG) --models lag_llama
statistics:     ; $(PY) scripts/run_statistical_tests.py --config $(CONFIG)
cost:           ; $(PY) scripts/run_cost_analysis.py --config $(CONFIG)
supplementary:  ; $(PY) scripts/run_supplementary_analyses.py --config $(CONFIG)
tables:         ; $(PY) scripts/generate_tables.py --config $(CONFIG)
figures:        ; $(PY) scripts/generate_figures.py --config $(CONFIG)
report:         ; $(PY) scripts/generate_dissertation_report.py --config $(CONFIG)
all:            ; $(PY) run_all.py --config $(CONFIG) --lagllama-python $(LAGPY)
smoke:          ; $(PY) run_all.py --config configs/smoke_test.yaml --lagllama-python $(LAGPY)
test:           ; $(PY) -m pytest
