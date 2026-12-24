#!/usr/bin/env python3
"""Audit spatial train/validation overlap in the official GeneFlow protocol.

This script deliberately separates two questions:

1. Checkpoint provenance: does the released checkpoint contain enough split
   metadata to prove which cells were used for training and validation?
2. Protocol leakage: when the public 80:20 random cell-level split is applied
   to cell-centred 256px crops, how much train/validation image area overlaps?

If exact split cell IDs are absent from the checkpoint, the script never calls
one reconstructed split "the official split".  Instead it reports a seeded
Monte-Carlo audit of the published random-split protocol and labels the exact
checkpoint membership as unverifiable.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import heapq
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rectified.training_utils import load_image_paths, set_seed
from src.spatial_split import load_spatial_coordinates, load_split_manifest
from src.utils import parse_adata


STATE_KEYS = {
    "model",
    "model_state_dict",
    "ema_model_state_dict",
    "optimizer",
    "optimizer_state_dict",
    "scheduler_state_dict",
}
TRAIN_ID_KEYS = ("train_cell_ids", "training_cell_ids", "train_ids")
VAL_ID_KEYS = ("val_cell_ids", "validation_cell_ids", "test_cell_ids", "val_ids")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit official GeneFlow checkpoint provenance and spatial split overlap."
    )
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
    parser.add_argument("--official_checkpoint", required=True)
    parser.add_argument("--v2_split_manifest", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--layer", default=None)
    parser.add_argument("--gene_symbols", default=None)
    parser.add_argument("--missing_gene_symbols", default=None)
    parser.add_argument("--concat_mask", action="store_true", default=False)
    parser.add_argument("--cell_type", nargs="*", default=None)
    parser.add_argument("--exclude_cell_type", nargs="*", default=None)
    parser.add_argument("--cell_type_label", default="cell_type")
    parser.add_argument("--min_total_counts", type=int, default=0)
    parser.add_argument("--max_total_counts", type=float, default=np.inf)
    parser.add_argument("--min_total_pct", type=float, default=0.0)
    parser.add_argument("--max_total_pct", type=float, default=1.0)
    parser.add_argument("--nsamples_test", type=int, default=-1)
    parser.add_argument("--normalize_aux", action="store_true", default=False)

    parser.add_argument("--spatial_key", default="spatial")
    parser.add_argument("--patch_size", type=float, default=256.0)
    parser.add_argument("--train_fraction", type=float, default=0.8)
    parser.add_argument("--public_seed", type=int, default=42)
    parser.add_argument("--monte_carlo_trials", type=int, default=20)
    parser.add_argument("--trial_seed_start", type=int, default=0)
    parser.add_argument("--max_pair_rows", type=int, default=2000)
    return parser.parse_args()


def strict_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): strict_json(current) for key, current in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json(current) for current in value]
    if isinstance(value, np.ndarray):
        return strict_json(value.tolist())
    if isinstance(value, np.generic):
        return strict_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w") as handle:
        json.dump(strict_json(payload), handle, indent=2, allow_nan=False)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_metadata(value: Any, depth: int = 0) -> Any:
    """Return checkpoint metadata without serialising tensor/state payloads."""
    if depth > 5:
        return "<max-depth>"
    if torch.is_tensor(value):
        return {"tensor_shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        result = {}
        for key, current in value.items():
            key = str(key)
            if key in STATE_KEYS:
                if isinstance(current, Mapping):
                    result[key] = {"state_entry_count": len(current)}
                else:
                    result[key] = f"<{type(current).__name__}>"
            else:
                result[key] = safe_metadata(current, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 50:
            return {"sequence_length": len(value), "preview": safe_metadata(value[:5], depth + 1)}
        return [safe_metadata(current, depth + 1) for current in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return f"<{type(value).__name__}>"


def find_key_paths(value: Any, predicate, prefix: str = "") -> list[str]:
    paths: list[str] = []
    if not isinstance(value, Mapping):
        return paths
    for key, current in value.items():
        key = str(key)
        path = f"{prefix}.{key}" if prefix else key
        if predicate(key):
            paths.append(path)
        if key not in STATE_KEYS and isinstance(current, Mapping):
            paths.extend(find_key_paths(current, predicate, path))
    return paths


def find_sequence_by_keys(value: Any, keys: Sequence[str]) -> tuple[list[str] | None, str | None]:
    if not isinstance(value, Mapping):
        return None, None
    for key, current in value.items():
        key_string = str(key)
        if key_string in keys and isinstance(current, (list, tuple, np.ndarray)):
            return [str(item) for item in current], key_string
        if key_string not in STATE_KEYS and isinstance(current, Mapping):
            found, path = find_sequence_by_keys(current, keys)
            if found is not None:
                return found, f"{key_string}.{path}"
    return None, None


def inspect_checkpoint(path: Path) -> tuple[dict[str, Any], list[str] | None, list[str] | None]:
    checkpoint_sha256 = file_sha256(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        result = {
            "path": str(path.resolve()),
            "file_size_bytes": path.stat().st_size,
            "sha256": checkpoint_sha256,
            "checkpoint_type": type(checkpoint).__name__,
            "top_level_keys": [],
            "exact_split_recoverable": False,
            "reason": "Checkpoint is not a metadata dictionary.",
        }
        del checkpoint
        gc.collect()
        return result, None, None

    train_ids, train_path = find_sequence_by_keys(checkpoint, TRAIN_ID_KEYS)
    val_ids, val_path = find_sequence_by_keys(checkpoint, VAL_ID_KEYS)
    split_paths = find_key_paths(
        checkpoint,
        lambda key: "split" in key.lower() or key.lower() in TRAIN_ID_KEYS + VAL_ID_KEYS,
    )
    seed_paths = find_key_paths(checkpoint, lambda key: key.lower() in {"seed", "random_seed"})
    result = {
        "path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "sha256": checkpoint_sha256,
        "checkpoint_type": type(checkpoint).__name__,
        "top_level_keys": [str(key) for key in checkpoint.keys()],
        "split_related_metadata_paths": split_paths,
        "seed_metadata_paths": seed_paths,
        "train_cell_ids_path": train_path,
        "validation_cell_ids_path": val_path,
        "train_cell_id_count": len(train_ids) if train_ids is not None else None,
        "validation_cell_id_count": len(val_ids) if val_ids is not None else None,
        "exact_split_recoverable": train_ids is not None and val_ids is not None,
        "metadata_without_state_payloads": safe_metadata(checkpoint),
    }
    del checkpoint
    gc.collect()
    return result, train_ids, val_ids


def overlap_for_split(
    cell_ids: Sequence[str],
    coordinates: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    patch_size: float,
    include_per_cell: bool = False,
    max_pair_rows: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError("Spatial overlap audit requires non-empty train and validation indices")
    train_coordinates = coordinates[train_indices]
    val_coordinates = coordinates[val_indices]
    radius = np.nextafter(float(patch_size), 0.0)
    train_tree = cKDTree(train_coordinates)
    nearest_distance, nearest_local_index = train_tree.query(val_coordinates, k=1, p=np.inf)
    nearest_train_coordinates = train_coordinates[np.asarray(nearest_local_index, dtype=np.int64)]
    nearest_offsets = np.abs(val_coordinates - nearest_train_coordinates)
    nearest_overlap = (
        np.maximum(0.0, patch_size - nearest_offsets[:, 0])
        * np.maximum(0.0, patch_size - nearest_offsets[:, 1])
        / (patch_size * patch_size)
    )

    # The Monte-Carlo runs only need aggregate counts.  Avoid constructing a
    # potentially huge Python list of all neighbours unless detailed per-cell
    # evidence has explicitly been requested.
    if include_per_cell:
        neighbors = train_tree.query_ball_point(val_coordinates, r=radius, p=np.inf)
        counts = np.asarray([len(current) for current in neighbors], dtype=np.int64)
    else:
        neighbors = None
        counts = np.asarray(
            train_tree.query_ball_point(
                val_coordinates, r=radius, p=np.inf, return_length=True
            ),
            dtype=np.int64,
        )

    maximum_overlap = np.asarray(nearest_overlap, dtype=np.float64).copy()
    per_cell_rows: list[dict[str, Any]] = []
    pair_heap: list[tuple[float, int, dict[str, Any]]] = []
    pair_sequence = 0
    if neighbors is not None:
        for local_val_index, local_train_indices in enumerate(neighbors):
            val_global_index = int(val_indices[local_val_index])
            val_xy = val_coordinates[local_val_index]
            best_fraction = 0.0
            for local_train_index in local_train_indices:
                train_global_index = int(train_indices[local_train_index])
                train_xy = train_coordinates[local_train_index]
                dx, dy = np.abs(val_xy - train_xy)
                overlap_width = max(0.0, patch_size - float(dx))
                overlap_height = max(0.0, patch_size - float(dy))
                overlap_fraction = overlap_width * overlap_height / (patch_size * patch_size)
                best_fraction = max(best_fraction, overlap_fraction)
                if max_pair_rows > 0:
                    row = {
                        "validation_cell_id": cell_ids[val_global_index],
                        "training_cell_id": cell_ids[train_global_index],
                        "abs_dx_pixels": float(dx),
                        "abs_dy_pixels": float(dy),
                        "overlap_area_fraction": overlap_fraction,
                    }
                    heap_item = (overlap_fraction, pair_sequence, row)
                    pair_sequence += 1
                    if len(pair_heap) < max_pair_rows:
                        heapq.heappush(pair_heap, heap_item)
                    elif overlap_fraction > pair_heap[0][0]:
                        heapq.heapreplace(pair_heap, heap_item)
            maximum_overlap[local_val_index] = best_fraction
            nearest_global_index = int(train_indices[int(nearest_local_index[local_val_index])])
            per_cell_rows.append(
                {
                    "validation_cell_id": cell_ids[val_global_index],
                    "overlapping_training_patch_count": int(counts[local_val_index]),
                    "maximum_overlap_area_fraction": best_fraction,
                    "nearest_training_cell_id": cell_ids[nearest_global_index],
                    "nearest_training_center_chebyshev_distance_pixels": float(nearest_distance[local_val_index]),
                    "nearest_training_patch_area_overlap_fraction": float(nearest_overlap[local_val_index]),
                }
            )

    summary = {
        "train_count": int(len(train_indices)),
        "validation_count": int(len(val_indices)),
        "validation_cells_with_any_training_overlap": int(np.count_nonzero(counts)),
        "validation_overlap_fraction": float(np.mean(counts > 0)),
        "overlapping_train_validation_patch_pairs": int(counts.sum()),
        "overlapping_training_patches_per_validation_patch_median": float(np.median(counts)),
        "overlapping_training_patches_per_validation_patch_p95": float(np.percentile(counts, 95)),
        "nearest_training_patch_area_overlap_fraction_median": float(np.median(nearest_overlap)),
        "validation_fraction_nearest_training_area_overlap_at_least_50pct": float(
            np.mean(nearest_overlap >= 0.50)
        ),
        "maximum_area_overlap_per_validation_patch_median": float(np.median(maximum_overlap)),
        "validation_fraction_with_area_overlap_at_least_25pct": float(np.mean(maximum_overlap >= 0.25)),
        "validation_fraction_with_area_overlap_at_least_50pct": float(np.mean(maximum_overlap >= 0.50)),
        "validation_fraction_with_area_overlap_at_least_75pct": float(np.mean(maximum_overlap >= 0.75)),
        "nearest_training_center_distance_median_pixels": float(np.median(nearest_distance)),
        "nearest_training_center_distance_p95_pixels": float(np.percentile(nearest_distance, 95)),
    }
    pair_rows = [item[2] for item in sorted(pair_heap, key=lambda item: item[0], reverse=True)]
    return summary, per_cell_rows, pair_rows


def random_split_indices(cell_count: int, train_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(cell_count, generator=generator).numpy()
    train_count = int(train_fraction * cell_count)
    return permutation[:train_count], permutation[train_count:]


def summarize_trials(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = [
        "validation_overlap_fraction",
        "overlapping_train_validation_patch_pairs",
        "nearest_training_patch_area_overlap_fraction_median",
        "validation_fraction_nearest_training_area_overlap_at_least_50pct",
        "nearest_training_center_distance_median_pixels",
    ]
    result = {"trial_count": len(rows)}
    for name in metric_names:
        values = np.asarray([float(row[name]) for row in rows])
        result[name] = {
            "minimum": float(values.min()),
            "median": float(np.median(values)),
            "maximum": float(values.max()),
        }
    return result


def indices_from_ids(cell_ids: Sequence[str], requested: Iterable[str]) -> np.ndarray:
    index_by_id = {cell_id: index for index, cell_id in enumerate(cell_ids)}
    missing = sorted(set(str(value) for value in requested).difference(index_by_id))
    if missing:
        raise ValueError(
            f"Checkpoint split contains {len(missing)} cells absent from the audited dataset; "
            f"examples={missing[:10]}"
        )
    return np.asarray([index_by_id[str(value)] for value in requested], dtype=np.int64)


def main() -> None:
    args = parse_args()
    if not 0.0 < args.train_fraction < 1.0:
        raise ValueError("--train_fraction must be in (0, 1)")
    if args.patch_size <= 0 or args.monte_carlo_trials < 1 or args.max_pair_rows < 0:
        raise ValueError("patch size/trial count must be positive and max-pair rows non-negative")
    set_seed(args.public_seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.official_checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    expr_df, _ = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    image_paths = load_image_paths(args.image_paths)
    cell_ids = sorted(set(expr_df.index).intersection(image_paths), key=str)
    if not cell_ids:
        raise RuntimeError("No cells have both expression and an existing image patch")
    coordinates_by_id, missing_coordinates = load_spatial_coordinates(
        args.adata, cell_ids, spatial_key=args.spatial_key
    )
    if missing_coordinates:
        missing_set = set(missing_coordinates)
        cell_ids = [cell_id for cell_id in cell_ids if cell_id not in missing_set]
    coordinates = np.asarray([coordinates_by_id[cell_id] for cell_id in cell_ids], dtype=np.float64)

    provenance, exact_train_ids, exact_val_ids = inspect_checkpoint(checkpoint_path)

    public_train, public_val = random_split_indices(
        len(cell_ids), args.train_fraction, args.public_seed
    )
    public_summary, per_cell_rows, pair_rows = overlap_for_split(
        cell_ids,
        coordinates,
        public_train,
        public_val,
        args.patch_size,
        include_per_cell=True,
        max_pair_rows=args.max_pair_rows,
    )
    public_summary["seed"] = args.public_seed
    public_summary["split_label"] = (
        "canonical-order reconstruction of the public random-split protocol; "
        "not asserted to equal checkpoint membership"
    )
    write_csv(output_dir / "public_seed42_per_validation_cell.csv", per_cell_rows)
    write_csv(
        output_dir / "public_seed42_top_overlap_pairs.csv",
        pair_rows,
    )

    trial_rows: list[dict[str, Any]] = []
    trial_seeds = list(range(args.trial_seed_start, args.trial_seed_start + args.monte_carlo_trials))
    if args.public_seed not in trial_seeds:
        trial_seeds.append(args.public_seed)
    for seed in trial_seeds:
        train_indices, val_indices = random_split_indices(
            len(cell_ids), args.train_fraction, seed
        )
        trial_summary, _, _ = overlap_for_split(
            cell_ids,
            coordinates,
            train_indices,
            val_indices,
            args.patch_size,
            include_per_cell=False,
        )
        trial_rows.append({"seed": seed, **trial_summary})
    write_csv(output_dir / "random_split_spatial_overlap_trials.csv", trial_rows)

    exact_summary = None
    if exact_train_ids is not None and exact_val_ids is not None:
        try:
            exact_train = indices_from_ids(cell_ids, exact_train_ids)
            exact_val = indices_from_ids(cell_ids, exact_val_ids)
            exact_summary, exact_per_cell, exact_pairs = overlap_for_split(
                cell_ids,
                coordinates,
                exact_train,
                exact_val,
                args.patch_size,
                include_per_cell=True,
                max_pair_rows=args.max_pair_rows,
            )
            write_csv(output_dir / "checkpoint_exact_per_validation_cell.csv", exact_per_cell)
            write_csv(
                output_dir / "checkpoint_exact_top_overlap_pairs.csv",
                exact_pairs,
            )
        except (TypeError, ValueError) as error:
            provenance["exact_split_recoverable"] = False
            provenance["split_id_validation_error"] = str(error)

    write_json(output_dir / "official_checkpoint_provenance.json", provenance)

    v2_manifest = load_split_manifest(args.v2_split_manifest, cell_ids)
    v2_train = indices_from_ids(cell_ids, v2_manifest["train_cell_ids"])
    v2_val = indices_from_ids(cell_ids, v2_manifest["val_cell_ids"])
    v2_summary, _, _ = overlap_for_split(
        cell_ids,
        coordinates,
        v2_train,
        v2_val,
        args.patch_size,
        include_per_cell=False,
    )
    v2_summary.update(
        {
            "manifest_path": str(Path(args.v2_split_manifest).resolve()),
            "manifest_sha256": v2_manifest["manifest_sha256"],
            "strategy": v2_manifest["strategy"],
            "buffer_dropped_count": v2_manifest["buffer_dropped_count"],
            "manifest_overlap_audit": v2_manifest[
                "overlap_audit_train_cells_with_val_overlap"
            ],
        }
    )

    exact_recoverable = exact_summary is not None
    report = {
        "audit_name": "official GeneFlow spatial patch-overlap audit",
        "dataset": {
            "adata": str(Path(args.adata).resolve()),
            "image_paths": str(Path(args.image_paths).resolve()),
            "audited_cell_count": len(cell_ids),
            "missing_spatial_coordinate_count": len(missing_coordinates),
            "spatial_key": args.spatial_key,
            "patch_size_pixels": args.patch_size,
        },
        "official_public_protocol": {
            "description": "cell-level torch random_split with an 80:20 ratio and default seed 42",
            "dataset_order_warning": (
                "The public dataset implementation builds cell IDs from a Python set. "
                "Without the original process hash state or saved IDs, exact checkpoint "
                "membership cannot be reconstructed from seed alone."
            ),
            "public_seed_reconstruction": public_summary,
            "monte_carlo": summarize_trials(trial_rows),
        },
        "official_checkpoint_provenance": provenance,
        "checkpoint_exact_overlap": exact_summary,
        "v2_guarded_spatial_split": v2_summary,
        "claim_status": {
            "exact_official_checkpoint_split_recoverable": exact_recoverable,
            "allowed_wording": (
                "The public GeneFlow cell-level random-split protocol permits spatially "
                "overlapping train/validation patches."
            ),
            "stronger_wording_only_if_exact_recoverable": (
                "The released checkpoint was trained with X% overlapping validation patches."
            ),
            "do_not_claim_without_exact_ids": (
                "The released checkpoint definitely trained on these specific evaluation cells."
            ),
        },
    }
    write_json(output_dir / "spatial_leakage_audit_summary.json", report)

    markdown = [
        "# Official GeneFlow spatial split audit",
        "",
        f"- Audited cells: {len(cell_ids)}",
        f"- Patch size: {args.patch_size:g}px",
        f"- Exact checkpoint split recoverable: {exact_recoverable}",
        (
            "- Public-seed reconstruction validation overlap: "
            f"{100 * public_summary['validation_overlap_fraction']:.2f}%"
        ),
        (
            "- Random-protocol median validation overlap: "
            f"{100 * report['official_public_protocol']['monte_carlo']['validation_overlap_fraction']['median']:.2f}%"
        ),
        (
            "- GeneFlowV2 guarded-split validation overlap: "
            f"{100 * v2_summary['validation_overlap_fraction']:.2f}%"
        ),
        "",
        "Use the wording in spatial_leakage_audit_summary.json; do not promote a protocol-level risk to an exact checkpoint claim unless exact IDs are present.",
    ]
    (output_dir / "AUDIT_REPORT.md").write_text("\n".join(markdown) + "\n")
    print(json.dumps(strict_json(report), indent=2, allow_nan=False))
    print(f"Saved audit to {output_dir}")


if __name__ == "__main__":
    main()
