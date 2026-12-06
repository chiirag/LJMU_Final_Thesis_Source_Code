"""Structured logging to console and per-run log files."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

_CONFIGURED = False


def setup_logging(log_dir: str | Path, run_name: str, level: str = "INFO") -> logging.Logger:
    """Configure root logging once per process and return the project logger."""
    global _CONFIGURED
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("rfd")
    if not _CONFIGURED:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(fmt)
        logger.addHandler(stream)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        fh = logging.FileHandler(log_dir / f"{run_name}_{stamp}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.propagate = False
        _CONFIGURED = True
    return logger


def get_logger(name: str = "rfd") -> logging.Logger:
    if name == "rfd" or name.startswith("rfd."):
        return logging.getLogger(name)
    return logging.getLogger(f"rfd.{name}")


class EventLog:
    """Append-only JSON-lines log for fit failures, fallbacks, OOM events and timings."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: Any) -> None:
        record = {"ts": time.time(), "event": event, **fields}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
