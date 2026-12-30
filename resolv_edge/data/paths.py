"""Portable artifact roots; no implicit private checkout or hosted storage."""
import os
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("RESOLV_EDGE_DATA", "artifacts/resolv-edge/data"))


def benchmark_root() -> Path:
    return Path(os.environ.get("EDGEBENCH_RESULTS", "artifacts/edgebench"))
