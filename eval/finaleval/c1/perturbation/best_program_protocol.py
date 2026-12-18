"""Frozen protocol for the C1 marker-program direction screen.

GeneFlowV4 is the implementation name of GeneFlowV2 in the manuscript.
The screen compares two data-supported cell-type axes and uses explicit
cross-category-neutral gene controls selected from outer-training data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from eval.finaleval.c1.perturbation.protocol import (
    ADATA,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_METRICS,
    GENERATOR_CHECKPOINT,
    OUTER_SPLIT,
    RNA_PANEL,
    RNA_PANEL_PROTOCOL,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
    stable_int_seed,
    write_npz,
)


HERE = Path(__file__).resolve().parent
EXPERIMENT_ROOT = HERE / "best_program_screen"
RESULTS = EXPERIMENT_ROOT / "results"
DESIGN_DIR = RESULTS / "design"
GENERATION_DIR = RESULTS / "generation"
EVALUATION_DIR = RESULTS / "evaluation"
SUMMARY_DIR = RESULTS / "summary"
PAPER_CONTENT_DIR = EXPERIMENT_ROOT / "paper_content"

SUITE_NAME = "c1_best_marker_program_direction_screen_v1"
SOURCE_COUNT_PER_DIRECTION = 16
SELECTION_SEED = 314159
DISPLAY_SEED = 1101
GENERATION_SEEDS: tuple[int, ...] = (1101, 2202, 3303)
DOSES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
PRIMARY_CFG = 2.0
DIAGNOSTIC_CFG = 1.0
TARGET_QUANTILE = 0.90

# Every marker is present in the frozen C1 282-gene generator panel. Programs
# were selected using outer-training category separation, then checked for
# standard cell-identity interpretation.
PROGRAMS: Mapping[str, tuple[str, ...]] = {
    "epithelial": ("KRT5", "KRT17", "KRT15", "DSP", "TP63"),
    "fibroblast": ("LUM", "COL6A2", "COL6A3", "PDGFRA", "THY1"),
    "myeloid": ("CD68", "CD52", "ALOX5AP", "AIF1", "TYROBP"),
}

DIRECTIONS: Mapping[str, Mapping[str, str]] = {
    "epithelial_to_fibroblast": {
        "source_category": "Epithelial/Keratinocytes",
        "target_category": "Fibroblasts/Stromal cells",
        "target_program": "fibroblast",
    },
    "fibroblast_to_epithelial": {
        "source_category": "Fibroblasts/Stromal cells",
        "target_category": "Epithelial/Keratinocytes",
        "target_program": "epithelial",
    },
    "epithelial_to_myeloid": {
        "source_category": "Epithelial/Keratinocytes",
        "target_category": "Macrophages/Myeloid cells",
        "target_program": "myeloid",
    },
    "myeloid_to_epithelial": {
        "source_category": "Macrophages/Myeloid cells",
        "target_category": "Epithelial/Keratinocytes",
        "target_program": "epithelial",
    },
}

# These controls are matched to the target genes in global/source-category
# mean, variance, and detection frequency, while being constrained to weak
# association with every one of the five C1 categories and with the requested
# target program. Cell-cycle genes and known identity markers are excluded.
CONTROL_PROGRAMS: Mapping[str, tuple[str, ...]] = {
    "epithelial_to_fibroblast": (
        "FKBP8",
        "CRYAB",
        "PBXIP1",
        "NR4A2",
        "PKIB",
    ),
    "fibroblast_to_epithelial": (
        "C11orf96",
        "INSIG1",
        "ZNF667-AS1",
        "LEPR",
        "PLAC9",
    ),
    "epithelial_to_myeloid": (
        "S100A13",
        "DUSP2",
        "ZNF667-AS1",
        "LEPR",
        "PLAC9",
    ),
    "myeloid_to_epithelial": (
        "C11orf96",
        "ZNF667-AS1",
        "LEPR",
        "INSIG1",
        "PLAC9",
    ),
}

