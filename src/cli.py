"""Shared command-line handling for scripts/ and run_all.py."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from src.utilities.config import REPO_ROOT, config_hash, get_dotted, load_config, save_config_snapshot, validate_full_profile
from src.utilities.hardware import environment_snapshot
from src.utilities.io import write_manifest
from src.utilities.logging_utils import setup_logging
from src.utilities.seeds import seed_everything


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/full.yaml", help="profile YAML (full, cpu, gpu, smoke_test)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="dotted override, repeatable")
    p.add_argument("--datasets", nargs="*", default=None, help="subset of m5 dominick car_parts")
    p.add_argument("--models", nargs="*", default=None, help="subset of configured model names")
    p.add_argument("--no-resume", action="store_true", help="recompute partitions even if cached")
    p.add_argument("--log-level", default="INFO")
    return p


def init(args: argparse.Namespace, run_name: str) -> dict:
    cfg = load_config(args.config, args.set)
    validate_full_profile(cfg)
    log = setup_logging(cfg["paths"]["logs"], run_name, args.log_level)
    threads = get_dotted(cfg, "compute.threads")
    if threads:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, str(threads))
    seed_everything(int(get_dotted(cfg, "experiment.seed", 20261204)))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    manifests = Path(cfg["paths"]["manifests"])
    save_config_snapshot(cfg, manifests / f"{run_name}_{stamp}_config.yaml")
    write_manifest(manifests / f"{run_name}_{stamp}_manifest.json", run_name, {
        "config_path": str(args.config), "config_hash": config_hash(cfg), "overrides": args.set,
        "datasets": args.datasets, "models": args.models, "environment": environment_snapshot(str(REPO_ROOT)),
    })
    log.info("%s | profile=%s | config hash %s", run_name, get_dotted(cfg, "profile.name"), config_hash(cfg))
    return cfg


def datasets(cfg: dict, args) -> list[str]:
    return args.datasets or list(get_dotted(cfg, "experiment.datasets", ["m5", "dominick", "car_parts"]))
