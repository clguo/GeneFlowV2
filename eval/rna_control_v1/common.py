"""Dependency-light helpers shared by the RNA-control pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import PROTOCOL_NAME, PROTOCOL_VERSION


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADATA = PROJECT_ROOT / "processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE/adata.h5ad"
DEFAULT_IMAGE_PATHS = PROJECT_ROOT / "processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE/cell_patch_256_aux/input/cell_image_paths.json"
DEFAULT_SPLIT = PROJECT_ROOT / "h100_results/splits/c1_spatial_80_20_seed42.json"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "eval/results/c1_guarded_5method_rna_control_v1"
DEFAULT_HE2RNA_CHECKPOINT = PROJECT_ROOT / "h100_results/he2rna_uni2h_last2_spatial_nested_v1_seed1701/best_he2rna_validator.pt"
DEFAULT_HE2RNA_SANITY = PROJECT_ROOT / "h100_results/he2rna_uni2h_last2_spatial_nested_v1_seed1701/evaluator_sanity/robust_evaluator_sanity.json"
REGISTERED_GENERATION_SEEDS = (1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000)


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(json_safe(payload), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_protocol_digest(
    payload: Mapping[str, Any],
    *,
    expected_stage: str | None = None,
) -> str:
    """Authenticate a protocol payload and return its canonical digest.

    Protocol JSON files store ``protocol_sha256`` as the canonical hash of all
    remaining fields.  Hashing the semantic JSON payload (rather than its
    indentation) keeps the check stable while still detecting any field edit.
    """

    if not isinstance(payload, Mapping):
        raise TypeError("protocol payload must be a mapping")
    if payload.get("protocol_name") != PROTOCOL_NAME:
        raise ValueError("protocol_name does not match RNA-control v1")
    if int(payload.get("protocol_version", -1)) != PROTOCOL_VERSION:
        raise ValueError("protocol_version does not match RNA-control v1")
    if expected_stage is not None and payload.get("stage") != expected_stage:
        raise ValueError(
            f"protocol stage differs: {payload.get('stage')!r} != {expected_stage!r}"
        )
    expected = str(payload.get("protocol_sha256", "")).lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError("protocol_sha256 is not a SHA256 digest")
    body = dict(payload)
    body.pop("protocol_sha256", None)
    observed = canonical_json_sha256(body)
    if observed != expected:
        raise ValueError("protocol payload differs from protocol_sha256")
    return observed


def file_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ndarray_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def stable_int_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}\0{key}".encode()).digest()
    # Keep this byte order exactly aligned with
    # src.generation_evaluation.stable_sample_seed.  This dependency-light
    # implementation is used when authenticating recorded latent identities.
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def stable_priority(seed: int, *parts: object) -> str:
    joined = "\0".join(str(part) for part in parts)
    return hashlib.sha256(f"{int(seed)}\0{joined}".encode()).hexdigest()


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "sample"
    suffix = hashlib.sha256(str(value).encode()).hexdigest()[:10]
    return f"{cleaned[:80]}__{suffix}"


def read_json(path: str | Path) -> Any:
    with Path(path).open() as handle:
        return json.load(handle)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    temporary.replace(destination)


def atomic_write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(str(key) for row in rows for key in row))
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        writer.writerows([{key: json_safe(value) for key, value in row.items()} for row in rows])
    temporary.replace(destination)


def require_files(paths: Iterable[str | Path]) -> None:
    missing = [str(Path(path)) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def protocol_header() -> dict[str, Any]:
    return {"protocol_name": PROTOCOL_NAME, "protocol_version": PROTOCOL_VERSION}


def validate_registered_seed(seed: int, allow_unregistered: bool = False) -> int:
    value = int(seed)
    if not allow_unregistered and value not in REGISTERED_GENERATION_SEEDS:
        raise ValueError(f"seed {value} is not preregistered: {REGISTERED_GENERATION_SEEDS}")
    return value
