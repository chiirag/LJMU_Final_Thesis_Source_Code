"""Validate raw files and processed panels against the dissertation's dataset specifications."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.cli import base_parser, init  # noqa: E402
from src.data.download import verify_present  # noqa: E402
from src.data.monash import car_parts_original_matrix  # noqa: E402
from src.data.panel import Panel  # noqa: E402
from src.data.sources import SOURCES  # noqa: E402
from src.data.validation import validate_car_parts, validate_dominick, validate_m5  # noqa: E402
from src.utilities.io import write_parquet  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "validate_datasets")
    for key in SOURCES:
        missing = verify_present(key, cfg["paths"]["raw"])
        print(f"[raw] {key}: {'ok' if not missing else 'MISSING ' + ', '.join(missing)}")
    proc = Path(cfg["paths"]["processed"])
    reports = []
    if (proc / "m5_info.json").exists():
        reports.append(validate_m5(Panel.load(proc, "m5")))
    if (proc / "dominick_info.json").exists():
        reports.append(validate_dominick(Panel.load(proc, "dominick")))
    if (proc / "car_parts_info.json").exists():
        cp = Panel.load(proc, "car_parts")
        reports.append(validate_car_parts(cp, car_parts_original_matrix(cfg["paths"]["raw"], cp.ids)))
    if reports:
        df = pd.concat([r.frame() for r in reports], ignore_index=True)
        write_parquet(df.astype({"observed": str, "expected": str}), Path(cfg["paths"]["manifests"]) / "dataset_validation.parquet")
        print(df.to_string(index=False))
        if not all(r.ok for r in reports):
            raise SystemExit("Dataset validation failed (see errors above)")
    else:
        print("No processed panels yet: run scripts/prepare_data.py")


if __name__ == "__main__":
    main()
