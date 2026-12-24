"""Frozen constants and small helpers for the C2 six-category experiment."""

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

ADATA = (
    PROJECT_ROOT
    / "processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE/adata.h5ad"
)
IMAGE_PATHS = PROJECT_ROOT / "processed_data/derived/c2_singlecell/cell_image_paths.json"
OUTER_SPLIT = PROJECT_ROOT / "processed_data/derived/c2_singlecell/split_manifest_seed42.json"
OUTER_SPLIT_MANIFEST_SHA256 = (
    "abf55186768bc355a1c9e0bf781714afd869addd5a13d7c5351be5c5dd371154"
)

EVALUATOR_ROOT = (
    PROJECT_ROOT
    / "eval/finaleval/c2/he2rna/results/uni2h_last2_full_patch_spatial_block_v1_seed1701"
)
EVALUATOR_CHECKPOINT = EVALUATOR_ROOT / "best_he2rna_validator.pt"
EVALUATOR_PROTOCOL = EVALUATOR_ROOT / "training_protocol.json"
EVALUATOR_METRICS = EVALUATOR_ROOT / "independent_test_metrics.json"
EVALUATOR_CHECKPOINT_SHA256 = (
    "e26e2e74a2966174958cdc737401cf49566124318d8b622268742e3a0dbd663e"
)

GENEFLOW_CHECKPOINT = (
    PROJECT_ROOT
    / "h100_results/geneflow_official_arch_v2_hparams_c2_spatial_80_20_seed42/checkpoints/best_checkpoint.pt"
)
GENEFLOWV2_CHECKPOINT = (
    PROJECT_ROOT
    / "h100_results/geneflowv2_c2_expression_routed_spatial_80_20_seed42_v2/checkpoints/best_checkpoint.pt"
)
UNI2H_ROOT = PROJECT_ROOT / "pretrained/UNI2-h"
UNI2H_WEIGHTS_SHA256 = (
    "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
)

CATEGORIES: tuple[str, ...] = (
    "Endothelial cells",
    "Epithelial/Keratinocytes",
    "Fibroblasts",
    "Macrophages/Monocytes",
    "Melanoma cells",
    "T cells",
)
EXPECTED_GENE_COUNT = 382
RNA_DONORS_PER_CATEGORY = 64
REAL_REFERENCES_PER_CATEGORY = 256
EVALUATOR_AUDIT_PER_CATEGORY = 64
GENERATION_SEEDS: tuple[int, ...] = tuple(range(1000, 8001, 1000))
SELECTION_SEED = 260914
SPATIAL_GRID = 8

# The first comparison is the deployed-system comparison.  The middle row is
# the prespecified same-CFG diagnostic that separates GeneFlowV2 from CFG amplification.
CONDITIONS: Mapping[str, Mapping[str, Any]] = {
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

