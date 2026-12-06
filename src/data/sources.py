"""Official dataset sources, versions, licences and published checksums.

Checksums marked ``None`` are not published by the provider; the download script records a
SHA-256 on first acquisition in ``outputs/manifests/dataset_manifest.json`` and verifies
every later run against that record (trust on first use).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DataSource:
    key: str
    name: str
    version: str
    url: str
    filename: str
    md5: str | None
    landing_page: str
    licence: str
    attribution: str
    requires_auth: bool = False
    manual_instructions: str = ""
    members: tuple[str, ...] = field(default_factory=tuple)


SOURCES: dict[str, DataSource] = {
    "m5": DataSource(
        key="m5",
        name="M5 Forecasting - Accuracy (with final 28-day evaluation targets)",
        version="Nixtla m5-forecasts archive (competition data + sales_test_evaluation)",
        url="https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip",
        filename="m5.zip",
        md5=None,
        landing_page="https://www.kaggle.com/competitions/m5-forecasting-accuracy/data",
        licence="Subject to the M5 competition rules (Kaggle/University of Nicosia); research use with attribution.",
        attribution="Walmart; Makridakis, Spiliotis and Assimakopoulos (2022) M5 accuracy competition, IJF 38(4).",
        requires_auth=False,
        manual_instructions=(
            "Alternative: accept the competition rules on Kaggle and run "
            "`kaggle competitions download -c m5-forecasting-accuracy` (requires ~/.kaggle/kaggle.json). "
            "The Kaggle archive contains days d_1..d_1941; the final realised days d_1942..d_1969 "
            "must come from the Nixtla archive file sales_test_evaluation.csv. Place all CSVs in data/raw/m5/."
        ),
        members=("calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv", "sales_test_evaluation.csv"),
    ),
    "dominick": DataSource(
        key="dominick",
        name="Dominick Dataset (Monash Time Series Forecasting Archive)",
        version="Zenodo record 4654802, version 2",
        url="https://zenodo.org/records/4654802/files/dominick_dataset.zip?download=1",
        filename="dominick_dataset.zip",
        md5=None,
        landing_page="https://zenodo.org/records/4654802",
        licence="Creative Commons Attribution 4.0 (Zenodo record); underlying data (c) Kilts Center, Chicago Booth.",
        attribution=(
            "Godahewa et al. (2021) Monash Time Series Forecasting Archive; James M. Kilts Center for Marketing, "
            "University of Chicago Booth School of Business, Dominick's dataset."
        ),
        members=("dominick_dataset.tsf",),
    ),
    "car_parts_filled": DataSource(
        key="car_parts_filled",
        name="Car Parts Dataset (without Missing Values)",
        version="Zenodo record 4656021, version 2",
        url="https://zenodo.org/records/4656021/files/car_parts_dataset_without_missing_values.zip?download=1",
        filename="car_parts_dataset_without_missing_values.zip",
        md5="59849a426b797fd5b89f7890fa35ae18",
        landing_page="https://zenodo.org/records/4656021",
        licence="Creative Commons Attribution 4.0 (Zenodo record); originally from R package expsmooth.",
        attribution="Godahewa et al. (2021); Hyndman (2015) expsmooth R package.",
        members=("car_parts_dataset_without_missing_values.tsf",),
    ),
    "car_parts_missing": DataSource(
        key="car_parts_missing",
        name="Car Parts Dataset (with Missing Values)",
        version="Zenodo record 4656022, version 2",
        url="https://zenodo.org/records/4656022/files/car_parts_dataset_with_missing_values.zip?download=1",
        filename="car_parts_dataset_with_missing_values.zip",
        md5="7b104f4549c0b10ad22299304d5fee63",
        landing_page="https://zenodo.org/records/4656022",
        licence="Creative Commons Attribution 4.0 (Zenodo record); originally from R package expsmooth.",
        attribution="Godahewa et al. (2021); Hyndman (2015) expsmooth R package.",
        members=("car_parts_dataset_with_missing_values.tsf",),
    ),
}

MODEL_CHECKPOINTS = {
    "chronos_mini": {"repo": "amazon/chronos-t5-mini", "nominal_params": 20e6,
                     "url": "https://huggingface.co/amazon/chronos-t5-mini"},
    "chronos_small": {"repo": "amazon/chronos-t5-small", "nominal_params": 46e6,
                      "url": "https://huggingface.co/amazon/chronos-t5-small"},
    "chronos_base": {"repo": "amazon/chronos-t5-base", "nominal_params": 200e6,
                     "url": "https://huggingface.co/amazon/chronos-t5-base"},
    "chronos_large": {"repo": "amazon/chronos-t5-large", "nominal_params": 710e6,
                      "url": "https://huggingface.co/amazon/chronos-t5-large"},
    "lag_llama": {"repo": "time-series-foundation-models/Lag-Llama", "file": "lag-llama.ckpt",
                  "url": "https://huggingface.co/time-series-foundation-models/Lag-Llama",
                  "code": "https://github.com/time-series-foundation-models/lag-llama"},
}


def sources_table() -> list[dict]:
    """Rows for data/sources.csv."""
    return [
        {
            "key": s.key, "name": s.name, "version": s.version, "url": s.url, "filename": s.filename,
            "published_md5": s.md5 or "", "landing_page": s.landing_page, "licence": s.licence,
            "attribution": s.attribution, "requires_auth": s.requires_auth,
        }
        for s in SOURCES.values()
    ]
