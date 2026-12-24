"""Frozen constants and small helpers for the P1 seven-category experiment."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

EXPERIMENT_VARIANT = os.environ.get(
    "PERTURBFLOW_P1_EXPERIMENT_VARIANT", "legacy_spatial"
)
if EXPERIMENT_VARIANT not in {"legacy_spatial", "multiblock_20261007"}:
    raise ValueError(
        "PERTURBFLOW_P1_EXPERIMENT_VARIANT must be legacy_spatial or "
        "multiblock_20261007"
    )

FULL_PATCH_EVALUATION = EXPERIMENT_VARIANT == "multiblock_20261007"

ADATA = (
    PROJECT_ROOT
    / "processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad"
)
IMAGE_PATHS = PROJECT_ROOT / "processed_data/derived/p1_singlecell/cell_image_paths.json"
if EXPERIMENT_VARIANT == "multiblock_20261007":
    OUTER_SPLIT = (
        PROJECT_ROOT
        / "eval/finaleval/p1/he2rna/splits/"
        "p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json"
    )
    OUTER_SPLIT_MANIFEST_SHA256 = (
        "936c11ce218ce5c4aa5c0cbf1136a10d3b1f484d28c72433a4f49cb720462266"
    )
    OUTER_SPLIT_STRATEGY = (
        "label_stratified_multiblock_spatial_holdout_with_real_coordinate_guard_band"
    )
    OUTER_VALIDATION_COUNT = 18_548
    EVALUATOR_ROOT = (
        PROJECT_ROOT
        / "eval/finaleval/p1/he2rna/results/"
        "uni2h_last2_full_patch_multiblock_stratified_v1_seed1701"
    )
    EVALUATOR_CHECKPOINT_SHA256 = (
        "125fa4b8116071dd5625a59ecf659343fb8cbaa8d633fbd10694a2552c0faaec"
    )
else:
    OUTER_SPLIT = (
        PROJECT_ROOT / "processed_data/derived/p1_singlecell/split_manifest_seed42.json"
    )
    OUTER_SPLIT_MANIFEST_SHA256 = (
        "081502d6e640826a1f98a37d027d457b3c7062642d7cd3d16780c9684b507d24"
    )
    OUTER_SPLIT_STRATEGY = "spatial_contiguous_holdout_with_guard_band"
    OUTER_VALIDATION_COUNT = 18_220
    EVALUATOR_ROOT = (
        PROJECT_ROOT
        / "eval/finaleval/p1/he2rna/results/"
        "uni2h_seven_category_aware_spatial_block_v3_seed2718"
    )
    EVALUATOR_CHECKPOINT_SHA256 = (
        "fd3201de6e016bef366af7cf3a6950fcf6aba3b1adcbfca63b44d45c10c40f36"
    )

EVALUATOR_CHECKPOINT = EVALUATOR_ROOT / "best_he2rna_validator.pt"
EVALUATOR_PROTOCOL = EVALUATOR_ROOT / "training_protocol.json"
EVALUATOR_METRICS = EVALUATOR_ROOT / "independent_test_metrics.json"

if EXPERIMENT_VARIANT == "multiblock_20261007":
    GENEFLOW_CHECKPOINT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflow_official_arch_v2_hparams_p1_multiblock_80_20_splitseed424242/"
        "checkpoints/best_checkpoint.pt"
    )
else:
    GENEFLOW_CHECKPOINT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflow_official_arch_v2_hparams_p1_spatial_80_20_seed42/"
        "checkpoints/best_checkpoint.pt"
    )
if EXPERIMENT_VARIANT == "multiblock_20261007":
    GENEFLOWV2_CHECKPOINT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflowv2_p1_expression_routed_k128_multiblock_80_20_"
        "splitseed424242_trainseed42_batch4/checkpoints/best_checkpoint.pt"
    )
else:
    GENEFLOWV2_CHECKPOINT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflowv2_p1_expression_routed_spatial_80_20_seed42_"
        "patience15_from_best17/checkpoints/generation_snapshot_epoch21/"
        "best_checkpoint_epoch21.pt"
    )
UNI2H_ROOT = PROJECT_ROOT / "pretrained/UNI2-h"
UNI2H_WEIGHTS_SHA256 = (
    "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
)

CATEGORIES: tuple[str, ...] = (
    "B cells/Plasma cells",
    "Endothelial cells",
    "Epithelial cells",
    "Fibroblasts",
    "Melanoma cells",
    "Monocytes/Macrophages",
    "T cells",
)
EXPECTED_GENE_COUNT = 5006
RNA_DONORS_PER_CATEGORY = 64
REAL_REFERENCES_PER_CATEGORY = 256
EVALUATOR_AUDIT_PER_CATEGORY = 64
GENERATION_SEEDS: tuple[int, ...] = tuple(range(1000, 8001, 1000))
SELECTION_SEED = 260914
SPATIAL_GRID = 8

# The first comparison is the deployed-system comparison.  The middle row is
# the prespecified same-CFG diagnostic that separates GeneFlowV2 from CFG amplification.
_LEGACY_CONDITIONS: Mapping[str, Mapping[str, Any]] = {
    "geneflow_cfg1": {
        "method": "official_arch_v2_hparams",
        "cfg": 1.0,
        "display_name": "GeneFlow (CFG=1)",
        "role": "baseline",
    },
    "geneflowv2_cfg1": {
        "method": "full_v2",
        "cfg": 1.0,
        "display_name": "GeneFlowV2 (CFG=1)",
        "role": "same_cfg_diagnostic",
    },
    "geneflowv2_cfg2": {
        "method": "full_v2",
        "cfg": 2.0,
        "display_name": "GeneFlowV2 (CFG=2)",
        "role": "primary",
    },
}

if EXPERIMENT_VARIANT == "multiblock_20261007":
    CONDITIONS: Mapping[str, Mapping[str, Any]] = {
        "geneflow_cfg1": {
            "method": "official_arch_v2_hparams",
            "cfg": 1.0,
            "display_name": "GeneFlow (P1 multiblock, CFG=1)",
            "role": "baseline",
        },
        "geneflowv2_cfg1": {
            "method": "full_v2",
            "cfg": 1.0,
            "display_name": "GeneFlowV2 k=128 (P1 multiblock, CFG=1)",
            "role": "same_cfg_diagnostic",
        },
        "geneflowv2_cfg2": {
            "method": "full_v2",
            "cfg": 2.0,
            "display_name": "GeneFlowV2 k=128 (P1 multiblock, CFG=2)",
            "role": "primary",
        },
    }
else:
    CONDITIONS = _LEGACY_CONDITIONS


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


def quantile_spatial_blocks(coordinates: "Any", grid: int = SPATIAL_GRID) -> list[str]:
    """Assign deterministic two-dimensional quantile blocks."""
    import numpy as np
    values = np.asarray(coordinates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values[:, :2]).all():
        raise ValueError("spatial coordinates must be finite [cells, >=2]")
    bins = []
    for axis in range(2):
        edges = np.unique(np.quantile(values[:, axis], np.linspace(0.0, 1.0, grid + 1)))
        bins.append(np.digitize(values[:, axis], edges[1:-1], right=False))
    return [f"x{int(x):02d}_y{int(y):02d}" for x, y in zip(bins[0], bins[1])]
