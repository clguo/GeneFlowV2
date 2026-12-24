"""Frozen constants for the HEST-1K epoch-12 disease-state RNA-control study.

The study is the RNA-control companion of
``newcf/results_disease_state_epoch12_uni2h_last2_v1``: it uses the same four
organ/state strata, the same generator checkpoints, the same CFG settings and
the same independent fine-tuned UNI2-h H&E-to-RNA evaluator.  Unlike newcf it
starts from Gaussian noise instead of an inverted real image, following the
C1/C2/P1 fixed-latent K-way RNA-control design.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Mapping

from protocol import DATASET_ROOT, PROJECT_ROOT

SUITE = "hest1k_disease_state_rnacontrol_epoch12_uni2h_last2_v1"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results_disease_state_epoch12_uni2h_last2_v1"
NEWCF_RESULTS = DATASET_ROOT / "newcf/results_disease_state_epoch12_uni2h_last2_v1"

# Ordered strata.  Index order defines the K-way panel order everywhere.
STRATA: tuple[tuple[str, str], ...] = (
    ("Kidney", "Healthy"),
    ("Kidney", "Cancer"),
    ("Liver", "Healthy"),
    ("Liver", "Cancer"),
)
STRATUM_NAMES = tuple(f"{organ}/{state}" for organ, state in STRATA)
STATE_SEMANTICS = {
    "Kidney": {"Healthy": "non-diseased kidney", "Cancer": "PRCC"},
    "Liver": {"Healthy": "non-diseased liver", "Cancer": "HCC"},
}
ORGANS = ("Kidney", "Liver")

RNA_DONORS_PER_STRATUM = 64
REAL_REFERENCES_PER_STRATUM = 256
AUDIT_CELLS_PER_STRATUM = 128
GENERATION_SEEDS = tuple(range(1000, 8001, 1000))
SELECTION_SEED = 261105
# Same audit seed as newcf, so the independent real-label audit cells match.
AUDIT_SEED = 261102
SPATIAL_GRID = 4
STEPS = 50

V2_EPOCH = 12
V2_CHECKPOINT = (
    PROJECT_ROOT
    / "HEST1K/geneflowv2_fullsamples_training/checkpoints/checkpoint_epoch_12.pt"
)
HE2RNA_CHECKPOINT = (
    PROJECT_ROOT
    / "HEST1K/he2rna_uni2h_last2_fullsamples_v2_c1c2_aligned_seed1701/best_he2rna_validator.pt"
)
HE2RNA_EPOCH = 19
NESTED_SPLIT = DATASET_ROOT / "he2rna_nested_split_seed31415.json"

CONDITIONS: Mapping[str, Mapping[str, Any]] = {
    "geneflow_cfg1": {
        "method": "geneflow_fullsamples",
        "cfg": 1.0,
        "display_name": "GeneFlow (CFG=1)",
        "role": "baseline",
    },
    "geneflowv2_cfg1": {
        "method": "full_v2",
        "cfg": 1.0,
        "display_name": "GeneFlowV2 epoch 12 (CFG=1)",
        "role": "same_cfg_diagnostic",
    },
    "geneflowv2_cfg2": {
        "method": "full_v2",
        "cfg": 2.0,
        "display_name": "GeneFlowV2 epoch 12 (CFG=2)",
        "role": "primary",
    },
}

CELL_ID = re.compile(r"^TENX\d+::\S+$")


def stratum_index(organ: str, state: str) -> int:
    return STRATA.index((organ, state))


def pair_type(first: int, second: int) -> str:
    """Within-organ state pair (the newcf contrast) or cross-organ pair."""
    return "within_organ_state" if STRATA[first][0] == STRATA[second][0] else "cross_organ"


def cell_ids_in_csv(path: str | Path) -> set[str]:
    """Collect every HEST cell id that appears anywhere in a manifest CSV."""
    found: set[str] = set()
    with Path(path).open(newline="") as handle:
        for row in csv.reader(handle):
            found.update(value for value in row if CELL_ID.match(value))
    return found
