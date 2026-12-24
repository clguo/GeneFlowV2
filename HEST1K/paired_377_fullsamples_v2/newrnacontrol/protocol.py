"""Frozen protocol helpers for the guarded HEST-1K full-sample controls.

This module deliberately lives below ``paired_377_fullsamples_v2`` so that
none of the breast3 (280-gene) control artifacts can be imported by accident.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
DATASET_ROOT = PROJECT_ROOT / "HEST1K/paired_377_fullsamples_v2"
HERE = Path(__file__).resolve().parent
ADATA = DATASET_ROOT / "rna.h5ad"
TRAIN_ROWS = DATASET_ROOT / "splits/train.parquet"
VAL_ROWS = DATASET_ROOT / "splits/val.parquet"
OUTER_SPLIT = DATASET_ROOT / "split_manifest_seed42.json"
OUTER_SPLIT_MANIFEST_SHA256 = (
    "50da82ec5ec57132d570ae23cd59003b8d8fa920577586e9b62e7e73037fbf7d"
)
GENEFLOW_TRAINING_ROOT = PROJECT_ROOT / "HEST1K/geneflow_fullsamples_training"
GENEFLOW_CHECKPOINT = GENEFLOW_TRAINING_ROOT / "checkpoints/best_checkpoint.pt"
GENEFLOWV2_TRAINING_ROOT = PROJECT_ROOT / "HEST1K/geneflowv2_fullsamples_training"
# Pin the immutable epoch-3 snapshot.  The moving best_checkpoint.pt may be
# replaced if the still-running trainer finds a better epoch.
GENEFLOWV2_CHECKPOINT = (
    GENEFLOWV2_TRAINING_ROOT / "checkpoints/checkpoint_epoch_3.pt"
)
UNI2H_ROOT = PROJECT_ROOT / "pretrained/UNI2-h"
UNI2H_WEIGHTS_SHA256 = (
    "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
)

ORGANS = (
    "Bone",
    "Heart",
    "Kidney",
    "Liver",
    "Lung",
    "Lymphoid",
    "Pancreas",
    "Skin",
)
CATEGORIES = ORGANS
EXPECTED_GENE_COUNT = 377
RNA_DONORS_PER_CATEGORY = 16
REAL_REFERENCES_PER_CATEGORY = 32
EVALUATOR_AUDIT_PER_CATEGORY = 16
GENERATION_SEEDS = tuple(range(1000, 8001, 1000))
SELECTION_SEED = 261014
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
        "display_name": "GeneFlowV2 epoch 3 (CFG=1)",
        "role": "same_cfg_diagnostic",
    },
    "geneflowv2_cfg2": {
        "method": "full_v2",
        "cfg": 2.0,
        "display_name": "GeneFlowV2 epoch 3 (CFG=2)",
        "role": "primary",
    },
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: Any) -> str:
    import numpy as np

    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def stable_priority(seed: int, *parts: object) -> str:
    text = "\0".join((str(int(seed)), *(str(value) for value in parts)))
    return hashlib.sha256(text.encode()).hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open() as handle:
        return json.load(handle)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body.pop("protocol_sha256", None)
    body["protocol_sha256"] = canonical_json_sha256(body)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(body, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_csv(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"refusing to write empty CSV: {target}")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise ValueError("CSV rows do not have one stable schema")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(materialized)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def normalized_expression(adata: Any, rows: list[int]) -> "Any":
    """Read raw common-377 counts and apply the generator's frozen transform."""
    import numpy as np
    import scipy.sparse

    order = np.argsort(np.asarray(rows, dtype=np.int64), kind="stable")
    sorted_rows = np.asarray(rows, dtype=np.int64)[order]
    matrix = adata.X[sorted_rows]
    if scipy.sparse.issparse(matrix):
        matrix = matrix.toarray()
    counts = np.asarray(matrix, dtype=np.float32)
    totals = counts.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("selected cell has zero common-377 library size")
    values = np.log1p(counts * (10000.0 / totals)).astype(np.float32)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return values[inverse]


def add_spatial_blocks(frame: "Any", grid: int = 4) -> "Any":
    """Add deterministic within-slide quantile blocks from native WSI centers."""
    import numpy as np

    result = frame.copy()
    labels = np.empty(len(result), dtype=object)
    for sample_id, positions in result.groupby("sample_id", sort=True).groups.items():
        indices = np.asarray(list(positions), dtype=np.int64)
        current = result.loc[indices]
        axis_bins = []
        for name in ("he_x", "he_y"):
            values = current[name].to_numpy(dtype=np.float64)
            edges = np.unique(np.quantile(values, np.linspace(0, 1, grid + 1)))
            axis_bins.append(np.digitize(values, edges[1:-1], right=False))
        for offset, index in enumerate(indices):
            labels[index] = (
                f"{sample_id}__x{int(axis_bins[0][offset]):02d}_"
                f"y{int(axis_bins[1][offset]):02d}"
            )
    result["spatial_block"] = labels
    return result


def validate_new_split() -> dict[str, Any]:
    split = read_json(OUTER_SPLIT)
    if split.get("manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("full-sample HEST outer split digest changed")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("full-sample HEST outer split overlap audit failed")
    if int(split.get("val_count", -1)) != 207072:
        raise ValueError("unexpected full-sample HEST validation count")
    return split
