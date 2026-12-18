"""Shared helpers for the TENX125 zero-shot generation wrappers.

The wrappers reuse the frozen HEST full-validation generators unchanged and
only replace (1) the validation-ID source with the fixed TENX125 panel and
(2) the checks that tie the generation dataset to the training dataset, which
are instead verified against paired_377_fullsamples_v2 (the training data).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LATEST = PROJECT / "HEST1K" / "paired_377_fullsamples_v2"
LATEST_SPLIT_SHA256 = "50da82ec5ec57132d570ae23cd59003b8d8fa920577586e9b62e7e73037fbf7d"
PANEL_PATH = HERE / "panel" / "panel_manifest.json"
EVALUATION_LABEL = "TENX125 unseen-slide / unseen-patient zero-shot generation (panel of 8,192 cells)"


def load_panel(_path: Any = None, dataset_cell_ids: Sequence[str] | None = None) -> dict[str, Any]:
    panel = json.loads(PANEL_PATH.read_text())
    ids = [str(v) for v in panel["val_cell_ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Panel contains duplicate IDs")
    if dataset_cell_ids is not None:
        missing = set(ids) - set(map(str, dataset_cell_ids))
        if missing:
            raise ValueError(f"Panel cells absent from the TENX125 root: {sorted(missing)[:5]}")
    if int(panel["overlap_audit_train_cells_with_val_overlap"]) != 0:
        raise ValueError("Panel overlap audit is not zero")
    return panel


def panel_size() -> int:
    return len(json.loads(PANEL_PATH.read_text())["val_cell_ids"])
