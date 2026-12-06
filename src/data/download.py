"""Download, extract and checksum-verify the benchmark archives.

Executed only by ``scripts/download_datasets.py``; nothing is downloaded on import.
"""
from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.data.sources import SOURCES, DataSource
from src.utilities.io import file_md5, file_sha256, read_json, write_json
from src.utilities.logging_utils import get_logger

log = get_logger("data.download")


def _target_dir(raw_dir: Path, source: DataSource) -> Path:
    group = "car_parts" if source.key.startswith("car_parts") else source.key
    return raw_dir / group


def download_file(url: str, dest: Path, timeout: int = 600) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "retail-forecasting-dissertation/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh, length=1 << 20)
    tmp.replace(dest)


def acquire(key: str, raw_dir: str | Path, manifest_path: str | Path, force: bool = False) -> dict:
    """Download (if needed), verify and extract one source; returns its manifest entry."""
    source = SOURCES[key]
    raw_dir = Path(raw_dir)
    target = _target_dir(raw_dir, source)
    archive = target / source.filename
    if force or not archive.exists():
        log.info("Downloading %s from %s", source.name, source.url)
        download_file(source.url, archive)
    else:
        log.info("Archive present, skipping download: %s", archive)
    md5 = file_md5(archive)
    sha = file_sha256(archive)
    if source.md5 and md5 != source.md5:
        raise RuntimeError(f"MD5 mismatch for {archive.name}: expected {source.md5}, got {md5}")
    manifest = read_json(manifest_path) if Path(manifest_path).exists() else {}
    prior = manifest.get(key)
    if prior and prior.get("sha256") and prior["sha256"] != sha:
        raise RuntimeError(
            f"SHA-256 for {archive.name} differs from the first recorded acquisition "
            f"({prior['sha256']} vs {sha}). The upstream file may have changed; review before continuing."
        )
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
        members = zf.namelist()
    entry = {
        "name": source.name, "version": source.version, "url": source.url, "archive": str(archive),
        "md5": md5, "sha256": sha, "published_md5": source.md5, "members": members,
        "member_sha256": {m: file_sha256(target / m) for m in members if (target / m).is_file()},
    }
    manifest[key] = entry
    write_json(manifest, manifest_path)
    return entry


def verify_present(key: str, raw_dir: str | Path) -> list[str]:
    """Return a list of expected files that are missing for a source."""
    source = SOURCES[key]
    target = _target_dir(Path(raw_dir), source)
    missing = []
    for member in source.members:
        if key == "m5" and member == "sales_test_evaluation.csv":
            continue  # optional; checked separately in validation (final holdout)
        if not (target / member).exists():
            missing.append(str(target / member))
    return missing
