"""RQ4: serving, refitting and resource benchmarks (Table 5.10). Records hardware and versions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cli import base_parser, init  # noqa: E402
from src.benchmarking import serving  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "run_compute_benchmarks")
    print(serving.run(cfg, args.models).to_string(index=False))


if __name__ == "__main__":
    main()
