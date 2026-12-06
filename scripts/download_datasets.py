"""Download, checksum and extract the benchmark archives (M5, Dominick, both Car Parts releases).

Usage: python scripts/download_datasets.py [--sources m5 dominick car_parts_filled car_parts_missing] [--force]
Nothing is downloaded unless this script is executed. See data/README.md for manual routes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.data.download import acquire  # noqa: E402
from src.data.sources import SOURCES  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--sources", nargs="*", default=list(SOURCES))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    cfg = init(args, "download_datasets")
    manifest = Path(cfg["paths"]["manifests"]) / "dataset_manifest.json"
    for key in args.sources:
        try:
            entry = acquire(key, cfg["paths"]["raw"], manifest, force=args.force)
            print(f"[ok] {key}: sha256={entry['sha256'][:16]}... members={entry['members']}")
        except Exception as exc:  # noqa: BLE001
            print(f"[failed] {key}: {exc}\n         Manual route: {SOURCES[key].manual_instructions or SOURCES[key].landing_page}")


if __name__ == "__main__":
    main()
