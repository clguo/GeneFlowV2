#!/usr/bin/env python3
"""Compute matched-target distributional UNI2-h FID for C1/C2 newcf.

The existing newcf quality evaluation compares primary ROI-residual edits with
an independent target-category holdout.  This supplementary calculation uses
the nuisance-matched real target image attached to every counterfactual
direction.  FID remains a distribution statistic: pairing is used only to
select the real comparison set, not as a one-image FID definition.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "c1": {"categories": 5, "directions": 400},
    "c2": {"categories": 6, "directions": 720},
}
METADATA_KEYS = {"real", "real_category", "source", "source_category", "target_category"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def low_rank_fid(real_features: np.ndarray, generated_features: np.ndarray) -> float:
    """Exact empirical plug-in FID in sample space (same implementation as newcf)."""

    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape != generated.shape:
        raise ValueError(f"balanced FID needs equal [N,D] arrays, got {real.shape}, {generated.shape}")
    if len(real) < 2 or not np.isfinite(real).all() or not np.isfinite(generated).all():
        raise ValueError("FID inputs must contain at least two finite samples")
    real_mean = real.mean(axis=0)
    generated_mean = generated.mean(axis=0)
    real_centered = (real - real_mean) / math.sqrt(len(real) - 1)
    generated_centered = (generated - generated_mean) / math.sqrt(len(generated) - 1)
    covariance_cross_trace = float(
        np.linalg.svd(real_centered @ generated_centered.T, compute_uv=False).sum()
    )
    value = (
        float(np.sum((real_mean - generated_mean) ** 2))
        + float(np.sum(real_centered**2))
        + float(np.sum(generated_centered**2))
        - 2.0 * covariance_cross_trace
    )
    return max(value, 0.0)


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def direction_rows(suite_dir: Path, condition: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    shard_dirs = sorted((suite_dir / "results/runs" / condition).glob("shard_*"))
    if not shard_dirs:
        raise ValueError(f"no shards found for {suite_dir.name}/{condition}")
    for shard_dir in shard_dirs:
        path = shard_dir / "direction_manifest.csv"
        current = read_csv(path)
        rows.extend(row for row in current if row["pair_kind"] == "cross_category")
    rows.sort(key=lambda row: (row["pair_id"], row["direction"]))
    return rows


def compute_suite(name: str, spec: dict[str, int]) -> dict[str, Any]:
    suite_dir = ROOT / name / "newcf"
    quality_dir = suite_dir / "results/quality"
    feature_path = quality_dir / "uni2h_features.npz"
    completion = json.loads((quality_dir / "evaluation_complete.json").read_text())
    expected_hash = completion["outputs"][feature_path.name]
    actual_hash = sha256_file(feature_path)
    if actual_hash != expected_hash:
        raise ValueError(f"{name}: authenticated UNI2-h feature cache changed")

    quality_summary = read_csv(quality_dir / "quality_summary.csv")
    conditions = [row["condition"] for row in quality_summary]
    display_names = {row["condition"]: row["display_name"] for row in quality_summary}
    with np.load(feature_path, allow_pickle=False) as archive:
        if set(conditions) != set(archive.files) - METADATA_KEYS:
            raise ValueError(f"{name}: condition keys differ between feature cache and quality summary")
        source = np.asarray(archive["source"])
        source_category = np.asarray(archive["source_category"]).astype(str)
        target_category = np.asarray(archive["target_category"]).astype(str)
        generated = {condition: np.asarray(archive[condition]) for condition in conditions}

    base_rows = direction_rows(suite_dir, conditions[0])
    if len(base_rows) != spec["directions"] or len(source) != len(base_rows):
        raise ValueError(f"{name}: unexpected direction/feature count")
    for condition in conditions[1:]:
        rows = direction_rows(suite_dir, condition)
        identity = [(row["pair_id"], row["direction"], row["source_image_sha256"], row["target_image_sha256"]) for row in rows]
        base_identity = [(row["pair_id"], row["direction"], row["source_image_sha256"], row["target_image_sha256"]) for row in base_rows]
        if identity != base_identity:
            raise ValueError(f"{name}: {condition} does not use the same image pairs")

    index = {(row["pair_id"], row["direction"]): position for position, row in enumerate(base_rows)}
    target_indices: list[int] = []
    for position, row in enumerate(base_rows):
        opposite = "B_to_A" if row["direction"] == "A_to_B" else "A_to_B"
        target_position = index[(row["pair_id"], opposite)]
        target_row = base_rows[target_position]
        if row["target_image_sha256"] != target_row["source_image_sha256"]:
            raise ValueError(f"{name}: target/source counterpart hash mismatch at {row['pair_id']}")
        if source_category[position] != row["rna_a_cell_type"] or target_category[position] != row["rna_b_cell_type"]:
            raise ValueError(f"{name}: cached category order mismatch at {row['pair_id']}")
        if target_category[position] != source_category[target_position]:
            raise ValueError(f"{name}: counterpart target category mismatch at {row['pair_id']}")
        target_indices.append(target_position)
    target_features = source[np.asarray(target_indices, dtype=np.int64)]

    categories = sorted(set(target_category.tolist()))
    if len(categories) != spec["categories"]:
        raise ValueError(f"{name}: expected {spec['categories']} target categories")
    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for condition in conditions:
        category_fids: list[float] = []
        for category in categories:
            selected = target_category == category
            fid = low_rank_fid(target_features[selected], generated[condition][selected])
            category_fids.append(fid)
            detail.append(
                {
                    "condition": condition,
                    "display_name": display_names[condition],
                    "target_category": category,
                    "matched_real_count": int(selected.sum()),
                    "generated_count": int(selected.sum()),
                    "matched_target_conditional_uni2h_fid": fid,
                }
            )
        summary.append(
            {
                "condition": condition,
                "display_name": display_names[condition],
                "target_categories": len(categories),
                "directions": len(base_rows),
                "matched_target_conditional_uni2h_fid_macro": float(np.mean(category_fids)),
                "matched_target_pooled_uni2h_fid": low_rank_fid(target_features, generated[condition]),
            }
        )

    detail_path = quality_dir / "matched_target_fid_by_category.csv"
    summary_path = quality_dir / "matched_target_fid_summary.csv"
    protocol_path = quality_dir / "matched_target_fid_protocol.json"
    atomic_csv(detail_path, detail)
    atomic_csv(summary_path, summary)
    atomic_json(
        protocol_path,
        {
            "suite": completion["suite"],
            "stage": "matched_target_distributional_uni2h_fid",
            "output_variant": "roi_residual",
            "conditions": conditions,
            "directions": len(base_rows),
            "target_categories": categories,
            "comparison": "for each target category, all primary ROI-residual edit features versus the nuisance-matched real target-image features for the same directional panel",
            "aggregation": "equal-weight macro average of target-category FIDs; pooled FID is supplementary",
            "pairing_note": "FID is distribution-level and does not use one-to-one correspondence after the matched real target set is selected",
            "causal_note": "matched targets are nuisance-matched distributional references, not pixel-level counterfactual ground truth",
            "feature_source": str(feature_path),
            "feature_source_sha256": actual_hash,
            "feature_reuse": "generated ROI-residual and real endpoint features are reused from the authenticated FP32 UNI2-h cache; each target endpoint is the reverse direction's authenticated source endpoint",
            "precision": "float64 FID",
            "outputs": {
                detail_path.name: sha256_file(detail_path),
                summary_path.name: sha256_file(summary_path),
            },
        },
    )
    return {"suite": name, "detail": detail, "summary": summary}


def main() -> None:
    results = [compute_suite(name, spec) for name, spec in SUITES.items()]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
