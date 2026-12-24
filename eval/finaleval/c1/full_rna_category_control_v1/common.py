"""Constants and small helpers for the full-RNA category-control suite."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from eval.rna_control_v1.common import (
    DEFAULT_ADATA,
    DEFAULT_HE2RNA_CHECKPOINT,
    DEFAULT_HE2RNA_SANITY,
    DEFAULT_IMAGE_PATHS,
    DEFAULT_SPLIT,
    REGISTERED_GENERATION_SEEDS,
    atomic_write_csv,
    atomic_write_json,
    canonical_json_sha256,
    file_sha256,
    ndarray_sha256,
    read_csv,
    read_json,
    require_files,
    stable_priority,
)

from . import (
    BASELINE_METHOD_KEY,
    COMPARISON_METHOD_KEYS,
    COMPARISON_NAME,
    IMPLEMENTATION_METHOD_KEY,
    METHOD_DISPLAY_NAMES,
    PAPER_METHOD_NAME,
    SUITE_NAME,
    SUITE_VERSION,
    TARGET_METHOD_KEY,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RESULT_ROOT = (
    PROJECT_ROOT / "eval/finaleval/c1/full_rna_category_control_v1/results"
)

CATEGORIES: tuple[str, ...] = (
    "Endothelial cells",
    "Epithelial/Keratinocytes",
    "Fibroblasts/Stromal cells",
    "Macrophages/Myeloid cells",
    "Melanoma cells",
)

CROSS_PAIRS_PER_CATEGORY_PAIR = 40
WITHIN_PAIRS_PER_CATEGORY = 20
MAX_PAIRS_PER_SPATIAL_BLOCK = 8
SELECTION_SEED = 260902
SPATIAL_GRID = 8


def suite_header(method_key: str | None = None) -> dict[str, Any]:
    """Return legacy panel identity or one explicit evaluated-method identity."""

    if method_key is None:
        return {
            "suite_name": SUITE_NAME,
            "suite_version": SUITE_VERSION,
            "paper_method_name": PAPER_METHOD_NAME,
            "implementation_method_key": IMPLEMENTATION_METHOD_KEY,
        }
    if method_key not in COMPARISON_METHOD_KEYS:
        raise ValueError(f"method is outside the frozen comparison: {method_key}")
    return {
        "suite_name": SUITE_NAME,
        "suite_version": SUITE_VERSION,
        "paper_method_name": METHOD_DISPLAY_NAMES[method_key],
        "implementation_method_key": method_key,
        **comparison_header(),
    }


def comparison_header() -> dict[str, Any]:
    return {
        "comparison_name": COMPARISON_NAME,
        "baseline_method_key": BASELINE_METHOD_KEY,
        "baseline_method_name": METHOD_DISPLAY_NAMES[BASELINE_METHOD_KEY],
        "target_method_key": TARGET_METHOD_KEY,
        "target_method_name": METHOD_DISPLAY_NAMES[TARGET_METHOD_KEY],
    }


def validate_suite_protocol(
    payload: Mapping[str, Any],
    *,
    expected_stage: str | None = None,
    expected_method: str | None = None,
) -> str:
    if payload.get("suite_name") != SUITE_NAME:
        raise ValueError("wrong full-RNA category-control suite")
    if int(payload.get("suite_version", -1)) != SUITE_VERSION:
        raise ValueError("wrong full-RNA category-control suite version")
    if expected_method is None:
        if payload.get("paper_method_name") != PAPER_METHOD_NAME:
            raise ValueError("frozen panel paper method must be GeneFlowV2")
        if payload.get("implementation_method_key") != IMPLEMENTATION_METHOD_KEY:
            raise ValueError("frozen panel must resolve to implementation full_v2")
    else:
        expected_header = suite_header(expected_method)
        for field, expected_value in expected_header.items():
            if payload.get(field) != expected_value:
                raise ValueError(
                    f"{field} differs for evaluated method {expected_method}"
                )
    if expected_stage is not None and payload.get("stage") != expected_stage:
        raise ValueError(f"wrong protocol stage: {payload.get('stage')!r}")
    expected = str(payload.get("protocol_sha256", ""))
    body = dict(payload)
    body.pop("protocol_sha256", None)
    observed = canonical_json_sha256(body)
    if expected != observed:
        raise ValueError("protocol payload differs from protocol_sha256")
    return observed


def finalize_protocol(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("protocol_sha256", None)
    result["protocol_sha256"] = canonical_json_sha256(result)
    return result


def smooth_l1_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    absolute = np.abs(left - right)
    return np.mean(np.where(absolute < 1.0, 0.5 * absolute**2, absolute - 0.5), axis=-1)


def cosine_similarity_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    numerator = np.sum(left * right, axis=-1)
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator > 0,
    )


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


def macro_mean(values: Sequence[float], groups: Sequence[str]) -> float:
    array = np.asarray(values, dtype=np.float64)
    labels = np.asarray(groups, dtype=str)
    unique = sorted(set(labels.tolist()))
    if not unique or len(array) != len(labels):
        raise ValueError("macro_mean received empty or inconsistent inputs")
    return float(np.mean([np.mean(array[labels == label]) for label in unique]))


__all__ = [
    "BASELINE_METHOD_KEY",
    "CATEGORIES",
    "COMPARISON_METHOD_KEYS",
    "COMPARISON_NAME",
    "CROSS_PAIRS_PER_CATEGORY_PAIR",
    "DEFAULT_ADATA",
    "DEFAULT_HE2RNA_CHECKPOINT",
    "DEFAULT_HE2RNA_SANITY",
    "DEFAULT_IMAGE_PATHS",
    "DEFAULT_RESULT_ROOT",
    "DEFAULT_SPLIT",
    "IMPLEMENTATION_METHOD_KEY",
    "MAX_PAIRS_PER_SPATIAL_BLOCK",
    "METHOD_DISPLAY_NAMES",
    "PAPER_METHOD_NAME",
    "PROJECT_ROOT",
    "REGISTERED_GENERATION_SEEDS",
    "SELECTION_SEED",
    "SPATIAL_GRID",
    "TARGET_METHOD_KEY",
    "WITHIN_PAIRS_PER_CATEGORY",
    "atomic_write_csv",
    "atomic_write_json",
    "canonical_json_sha256",
    "cosine_similarity_rows",
    "comparison_header",
    "file_sha256",
    "finalize_protocol",
    "macro_mean",
    "ndarray_sha256",
    "quantile_spatial_blocks",
    "read_csv",
    "read_json",
    "require_files",
    "smooth_l1_rows",
    "stable_priority",
    "stable_tie",
    "suite_header",
    "validate_suite_protocol",
]
