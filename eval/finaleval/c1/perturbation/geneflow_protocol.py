"""Frozen design constants and small I/O helpers for the C1 perturbation study."""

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

ADATA = PROJECT_ROOT / (
    "processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE/adata.h5ad"
)
OUTER_SPLIT = PROJECT_ROOT / "h100_results/splits/c1_spatial_80_20_seed42.json"
RNA_PANEL = HERE.parent / "newrnacontrol/results/panel/rna_panel_manifest.csv"
RNA_PANEL_PROTOCOL = HERE.parent / "newrnacontrol/results/panel/panel_protocol.json"
GENERATOR_CHECKPOINT = PROJECT_ROOT / (
    "h100_results/geneflow_official_arch_v4_hparams_spatial_80_20_seed42/"
    "checkpoints/best_checkpoint.pt"
)
EVALUATOR_CHECKPOINT = HERE.parent / (
    "he2rna/results/uni2h_last2_full_patch_spatial_block_v1_seed1701/"
    "best_he2rna_validator.pt"
)
EVALUATOR_METRICS = EVALUATOR_CHECKPOINT.with_name("independent_test_metrics.json")

RESULTS = HERE / "results" / "geneflow_baseline"
DESIGN_DIR = HERE / "results" / "design"
GENERATION_DIR = RESULTS / "generation"
EVALUATION_DIR = RESULTS / "evaluation"
SUMMARY_DIR = RESULTS / "summary"
PAPER_CONTENT_DIR = HERE / "paper_content"

SOURCE_COUNT_PER_DIRECTION = 12
SELECTION_SEED = 271828
DISPLAY_SEED = 1101
GENERATION_SEEDS: tuple[int, ...] = (1101, 2202, 3303)
DOSES: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
PRIMARY_CFG = 1.0
DIAGNOSTIC_CFG = 1.0
TARGET_QUANTILE = 0.90

PROGRAMS: Mapping[str, tuple[str, ...]] = {
    "melanoma": ("MITF", "MLANA", "PMEL", "TYR", "DCT"),
    "epithelial": ("KRT5", "KRT14", "KRT17", "KRT19", "EPCAM"),
}

DIRECTIONS: Mapping[str, Mapping[str, str]] = {
    "epithelial_to_melanoma": {
        "source_category": "Epithelial/Keratinocytes",
        "target_category": "Melanoma cells",
        "target_program": "melanoma",
    },
    "melanoma_to_epithelial": {
        "source_category": "Melanoma cells",
        "target_category": "Epithelial/Keratinocytes",
        "target_program": "epithelial",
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
    body = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(body).hexdigest()


def stable_int_seed(seed: int, *parts: object) -> int:
    text = "\0".join((str(int(seed)), *(str(value) for value in parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (2**31)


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
        raise ValueError("CSV rows do not have a stable schema")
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


def write_npz(path: str | Path, **arrays: Any) -> None:
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, target)
