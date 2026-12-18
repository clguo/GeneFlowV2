"""Frozen constants and authenticated I/O for C1 within-type control."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from eval.finaleval.c1.newrnacontrol.protocol import (
    ADATA,
    CONDITIONS,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EXPECTED_GENE_COUNT,
    GENEFLOW_CHECKPOINT,
    GENEFLOWV4_CHECKPOINT,
    IMAGE_PATHS,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    UNI2H_ROOT,
    UNI2H_WEIGHTS_SHA256,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

CATEGORIES: tuple[str, ...] = (
    "Endothelial cells",
    "Epithelial/Keratinocytes",
    "Fibroblasts/Stromal cells",
    "Macrophages/Myeloid cells",
    "Melanoma cells",
)

PAIRS_PER_CATEGORY = 32
ENDPOINTS_PER_CATEGORY = 2 * PAIRS_PER_CATEGORY
AUDIT_CELLS_PER_CATEGORY = 2 * PAIRS_PER_CATEGORY
QUALITY_REFERENCES_PER_CATEGORY = 2 * PAIRS_PER_CATEGORY
PCA_COMPONENTS = 20
SPATIAL_GRID = 8
SELECTION_SEED = 260923
GENERATION_SEEDS: tuple[int, ...] = tuple(range(1000, 8001, 1000))
MIN_BLOCKS_PER_ROLE = 8
MAX_PAIRS_PER_BLOCK_PER_ROLE = 8
# Calipers are absolute differences after train-only, cell-type-specific robust
# scaling. The first four coordinates are log total counts, detected genes,
# log cell area, and log nucleus area. The last two are x/y position.
PAIRING_CALIPERS: tuple[tuple[float, float], ...] = (
    (0.50, 0.75),
    (0.75, 1.00),
    (1.00, 1.25),
)
COARSE_RETENTION_NONINFERIORITY_MARGIN = 0.05

# Re-export as a plain dict to ensure no caller mutates the source constants.
EXPERIMENT_CONDITIONS: Mapping[str, Mapping[str, Any]] = {
    key: dict(value) for key, value in CONDITIONS.items()
}

EXPECTED_GENERATED_IMAGES = (
    len(CATEGORIES)
    * PAIRS_PER_CATEGORY
    * 2
    * len(GENERATION_SEEDS)
    * len(EXPERIMENT_CONDITIONS)
)

__all__ = [
    "ADATA",
    "AUDIT_CELLS_PER_CATEGORY",
    "CATEGORIES",
    "ENDPOINTS_PER_CATEGORY",
    "EVALUATOR_CHECKPOINT",
    "EVALUATOR_CHECKPOINT_SHA256",
    "EXPECTED_GENERATED_IMAGES",
    "EXPECTED_GENE_COUNT",
    "EXPERIMENT_CONDITIONS",
    "GENEFLOW_CHECKPOINT",
    "GENEFLOWV4_CHECKPOINT",
    "GENERATION_SEEDS",
    "HERE",
    "IMAGE_PATHS",
    "OUTER_SPLIT",
    "OUTER_SPLIT_MANIFEST_SHA256",
    "PAIRS_PER_CATEGORY",
    "PAIRING_CALIPERS",
    "PCA_COMPONENTS",
    "PROJECT_ROOT",
    "QUALITY_REFERENCES_PER_CATEGORY",
    "SELECTION_SEED",
    "SPATIAL_GRID",
    "MIN_BLOCKS_PER_ROLE",
    "MAX_PAIRS_PER_BLOCK_PER_ROLE",
    "COARSE_RETENTION_NONINFERIORITY_MARGIN",
    "UNI2H_ROOT",
    "UNI2H_WEIGHTS_SHA256",
    "atomic_csv",
    "atomic_json",
    "canonical_json_sha256",
    "read_csv",
    "read_json",
    "sha256_array",
    "sha256_file",
    "stable_priority",
]
