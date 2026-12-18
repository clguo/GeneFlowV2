#!/usr/bin/env python3
"""Build a reproducible single-cell training view from a released Xenium sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.spatial_split import (  # noqa: E402
    cell_id_sha256,
    create_spatial_split_manifest,
    manifest_sha256,
    save_split_manifest,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    with path.open("w") as handle:
        json.dump(value, handle, indent=2)


def prepare_dataset(args: argparse.Namespace) -> Path:
    sample_dir = args.sample_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    adata_path = sample_dir / "adata.h5ad"
    input_dir = sample_dir / "cell_patch_256_aux" / "input"
    released_index_path = input_dir / "cell_image_paths.json"
    image_dir = input_dir / "cell_images"

    required = (adata_path, released_index_path, image_dir)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required sample inputs: {missing}")
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to replace existing derived dataset: {output_dir}"
        )

    with released_index_path.open() as handle:
        released_paths = json.load(handle)
    if not isinstance(released_paths, dict) or not released_paths:
        raise ValueError(f"Expected a non-empty image-path object: {released_index_path}")

    local_names = {
        entry.name
        for entry in os.scandir(image_dir)
        if entry.is_file() and entry.name.endswith(".tif")
    }

    dataset = ad.read_h5ad(adata_path, backed="r")
    try:
        obs_names = [str(cell_id) for cell_id in dataset.obs_names]
        gene_names = [str(gene) for gene in dataset.var_names]
        if args.spatial_key not in dataset.obsm:
            raise KeyError(
                f"AnnData has no obsm[{args.spatial_key!r}]; "
                f"available keys: {sorted(dataset.obsm.keys())}"
            )
        coordinates = np.asarray(dataset.obsm[args.spatial_key])
    finally:
        if getattr(dataset, "file", None) is not None:
            dataset.file.close()

    if coordinates.ndim != 2 or coordinates.shape[0] != len(obs_names) or coordinates.shape[1] < 2:
        raise ValueError(
            f"Invalid spatial coordinate shape {coordinates.shape} for {len(obs_names)} cells"
        )
    if len(set(obs_names)) != len(obs_names):
        raise ValueError("AnnData observation names must be unique")

    observation_set = set(obs_names)
    local_paths: dict[str, str] = {}
    for cell_id in sorted(observation_set.intersection(released_paths), key=str):
        released_basename = Path(str(released_paths[cell_id])).name
        candidates = (released_basename, f"{cell_id}_original.tif")
        selected = next((name for name in candidates if name in local_names), None)
        if selected is not None:
            local_paths[cell_id] = str((image_dir / selected).resolve())

    if len(local_paths) < 2:
        raise ValueError("Fewer than two AnnData cells have local released images")

    retained = set(local_paths)
    coordinates_by_id = {
        cell_id: coordinates[index, :2]
        for index, cell_id in enumerate(obs_names)
        if cell_id in retained
    }
    split = create_spatial_split_manifest(
        list(local_paths),
        coordinates_by_id,
        val_fraction=args.val_fraction,
        patch_size_pixels=args.patch_size,
        seed=args.seed,
        spatial_key=args.spatial_key,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    try:
        local_index_path = staging / "cell_image_paths.json"
        genes_path = staging / "gene_symbols.txt"
        split_path = staging / f"split_manifest_seed{args.seed}.json"
        manifest_path = staging / "dataset_manifest.json"

        write_json(local_index_path, local_paths)
        genes_path.write_text("\n".join(gene_names) + "\n")
        save_split_manifest(split, split_path)

        manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "method": (
                f"{args.source_sample}-only single-cell GeneFlow dataset with "
                "C1 guarded spatial split method"
            ),
            "source_data_modified": False,
            "source_sample": args.source_sample,
            "sample_dir": str(sample_dir),
            "adata_path": str(adata_path),
            "adata_bytes": adata_path.stat().st_size,
            "adata_cells": len(obs_names),
            "released_json_entries": len(released_paths),
            "retained_cells": len(local_paths),
            "missing_image_cells": len(obs_names) - len(local_paths),
            "gene_count": len(gene_names),
            "gene_order_sha256": file_sha256(genes_path),
            "cell_id_sha256": cell_id_sha256(local_paths),
            "artifacts": {
                "cell_image_paths": local_index_path.name,
                "gene_symbols": genes_path.name,
                "split": split_path.name,
            },
            "artifact_sha256": {
                "cell_image_paths": file_sha256(local_index_path),
                "gene_symbols": file_sha256(genes_path),
                "split": file_sha256(split_path),
            },
            "spatial_split": {
                "strategy": split["strategy"],
                "manifest_sha256": split["manifest_sha256"],
                "train_count": split["train_count"],
                "val_count": split["val_count"],
                "buffer_dropped_count": split["buffer_dropped_count"],
                "overlap_audit_train_cells_with_val_overlap": split[
                    "overlap_audit_train_cells_with_val_overlap"
                ],
            },
        }
        manifest["manifest_sha256"] = manifest_sha256(manifest)
        write_json(manifest_path, manifest)
        os.replace(staging, output_dir)
    except Exception:
        print(f"Preparation failed; staging retained at {staging}", file=sys.stderr)
        raise

    print(f"Prepared dataset: {output_dir}")
    print(
        json.dumps(
            {
                "adata_cells": len(obs_names),
                "retained_cells": len(local_paths),
                "genes": len(gene_names),
                "train": split["train_count"],
                "val": split["val_count"],
                "buffer_dropped": split["buffer_dropped_count"],
                "overlap_audit": split[
                    "overlap_audit_train_cells_with_val_overlap"
                ],
            },
            indent=2,
        )
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a local single-cell view and guarded spatial split."
    )
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-sample", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--patch-size", type=float, default=256.0)
    parser.add_argument("--spatial-key", default="spatial")
    return parser.parse_args()


if __name__ == "__main__":
    prepare_dataset(parse_args())
