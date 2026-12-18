"""Frozen constants and dependency-light helpers for the C2 RNA-control suite."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from eval.rna_control_v1.common import (
    file_sha256,
    stable_priority,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SPLIT = (
    PROJECT_ROOT / "processed_data/derived/c2_singlecell/split_manifest_seed42.json"
)

C2_SPLIT_SHA256 = "abf55186768bc355a1c9e0bf781714afd869addd5a13d7c5351be5c5dd371154"
EXPECTED_GENE_COUNT = 382
SPATIAL_GRID = 8


def stable_tie(seed: int, *parts: object) -> float:
    digest = hashlib.sha256(
        (str(int(seed)) + "\0" + "\0".join(str(value) for value in parts)).encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def quantile_spatial_blocks(coordinates: np.ndarray, grid: int = SPATIAL_GRID) -> list[str]:
    values = np.asarray(coordinates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values[:, :2]).all():
        raise ValueError("spatial coordinates must be finite [cells, >=2]")
    bins: list[np.ndarray] = []
    for axis in range(2):
        edges = np.unique(np.quantile(values[:, axis], np.linspace(0.0, 1.0, grid + 1)))
        bins.append(np.digitize(values[:, axis], edges[1:-1], right=False))
    return [f"x{int(x):02d}_y{int(y):02d}" for x, y in zip(bins[0], bins[1])]
