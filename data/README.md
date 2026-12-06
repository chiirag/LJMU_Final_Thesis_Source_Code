# Data

No dataset is included in this repository. Acquire the archives with

```bash
python scripts/download_datasets.py --config configs/full.yaml
python scripts/validate_datasets.py --config configs/full.yaml
python scripts/prepare_data.py --config configs/full.yaml
```

`data/sources.csv` lists every source, version, URL, published checksum, licence and attribution.
The download script records MD5 and SHA-256 for each archive and member file in
`outputs/manifests/dataset_manifest.json`; later runs abort if an upstream file changes.

| Key | Dataset | Version | Expected layout after download |
|---|---|---|---|
| `m5` | M5 Forecasting - Accuracy (+ final 28 evaluation days) | Nixtla `m5-forecasts` archive | `data/raw/m5/{calendar.csv, sell_prices.csv, sales_train_evaluation.csv, sales_test_evaluation.csv}` |
| `dominick` | Dominick weekly SKU profit (Monash) | Zenodo 4654802 (v2) | `data/raw/dominick/dominick_dataset.tsf` |
| `car_parts_filled` | Car Parts without missing values (Monash) | Zenodo 4656021 (v2), MD5 59849a42... | `data/raw/car_parts/car_parts_dataset_without_missing_values.tsf` |
| `car_parts_missing` | Car Parts with missing values (Monash) | Zenodo 4656022 (v2), MD5 7b104f45... | `data/raw/car_parts/car_parts_dataset_with_missing_values.tsf` |

## Manual download and authentication

* **M5.** The default route (Nixtla archive on GitHub) needs no authentication. Alternatively accept the
  competition rules at <https://www.kaggle.com/competitions/m5-forecasting-accuracy/data> and run
  `kaggle competitions download -c m5-forecasting-accuracy` (needs `~/.kaggle/kaggle.json`). The Kaggle
  archive stops at day 1,941; the final holdout days 1,942-1,969 must be taken from the Nixtla
  `sales_test_evaluation.csv`. Without it the final-holdout stage and the 1,941 feature-access cutoff are skipped/fail.
* **Monash datasets.** Open Zenodo records; download the ZIPs manually into the folders above if the
  network blocks scripted access, then run `scripts/download_datasets.py` again to verify and extract.

## Processed files (`data/processed/`)

`prepare_data.py` writes `<dataset>_arrays.npz` (values, lengths, masks, prices), `<dataset>_meta.parquet`,
`<dataset>_calendar.parquet` and `<dataset>_info.json`, plus the persisted Dominick benchmark sample
`dominick_benchmark_sample_ids.csv` (up to 20,000 identifiers, stratified by history length and
training-window volatility, seed 20261204). Delete that file only if you intend to draw a new sample.

## Model checkpoints (`data/model_cache/`)

* Chronos-T5: downloaded on first use from `amazon/chronos-t5-{mini,small,base,large}` into
  `data/model_cache/huggingface` (pin `models.<name>.revision` to a commit hash for an immutable record).
* Lag-Llama: `huggingface-cli download time-series-foundation-models/Lag-Llama lag-llama.ckpt --local-dir data/model_cache/lag-llama`
  and `git clone https://github.com/time-series-foundation-models/lag-llama external/lag-llama`.

## Licensing and attribution

M5 data are attributed to Walmart and the M5 organisers and remain subject to the competition rules.
The Dominick extract is attributed to the Monash archive and the James M. Kilts Center for Marketing,
University of Chicago Booth School of Business. Car Parts derives from the `expsmooth` R package via the
Monash archive. Do not redistribute raw files with this repository.
