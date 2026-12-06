"""Convert raw archives into processed panels (data/processed/) and draw the persisted Dominick sample."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, datasets, init  # noqa: E402
from src.data.loaders import load_panel, prepare_all  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "prepare_data")
    ds = tuple(datasets(cfg, args))
    prepare_all(cfg, ds)
    if "dominick" in ds:
        p = load_panel(cfg, "dominick", "benchmark")  # draws and persists the benchmark sample identifiers
        print(f"Dominick benchmark sample: {p.n_series} series")


if __name__ == "__main__":
    main()
