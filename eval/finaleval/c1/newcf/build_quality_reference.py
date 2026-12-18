#!/usr/bin/env python3
"""Freeze real UNI2-h quality references disjoint from all CF endpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.newrnacontrol.build_panel import select_stratified  # noqa: E402
from eval.finaleval.c1.newrnacontrol.protocol import (  # noqa: E402
    ADATA,
    CATEGORIES,
    IMAGE_PATHS,
    OUTER_SPLIT,
    SPATIAL_GRID,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_file,
)
from eval.finaleval.c1.full_rna_category_control_v1.common import quantile_spatial_blocks  # noqa: E402

HERE = Path(__file__).resolve().parent
REFERENCE_PER_CATEGORY = 100
SELECTION_SEED = 260919


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--hash-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.panel_dir / "quality_reference_manifest.csv"
    protocol_path = args.panel_dir / "quality_reference_protocol.json"
    if not args.overwrite and (output_path.exists() or protocol_path.exists()):
        raise FileExistsError("refusing to alter the frozen CF quality reference")
    pairs = read_csv(args.panel_dir / "pair_manifest.csv")
    endpoints = {
        row[key] for row in pairs for key in ("rna_a_id", "rna_b_id")
    }
    import anndata as ad

    adata = ad.read_h5ad(ADATA, backed="r")
    split = read_json(OUTER_SPLIT)
    image_payload = read_json(IMAGE_PATHS)
    image_paths = {
        str(cell_id): str(Path(path).resolve())
        for cell_id, path in image_payload.items()
        if Path(path).is_file()
    }
    obs_ids = set(str(value) for value in adata.obs_names)
    val_ids = [
        str(value)
        for value in split["val_cell_ids"]
        if str(value) in obs_ids and str(value) in image_paths
    ]
    coordinates = np.asarray(adata[val_ids].obsm["spatial"], dtype=np.float64)[:, :2]
    blocks = dict(zip(val_ids, quantile_spatial_blocks(coordinates, SPATIAL_GRID)))
    labels = {cell_id: str(adata.obs.loc[cell_id, "cell_type"]) for cell_id in val_ids}
    rows = []
    for category in CATEGORIES:
        candidates = [
            cell_id
            for cell_id in val_ids
            if labels[cell_id] == category and cell_id not in endpoints
        ]
        chosen = select_stratified(
            candidates,
            blocks,
            REFERENCE_PER_CATEGORY,
            args.selection_seed,
            "cf_quality_reference",
            category,
        )
        for rank, cell_id in enumerate(chosen):
            path = image_paths[cell_id]
            rows.append(
                {
                    "rank_within_category": rank + 1,
                    "cell_id": cell_id,
                    "cell_type": category,
                    "spatial_block": blocks[cell_id],
                    "image_path": path,
                    "image_sha256": sha256_file(path) if args.hash_images else "",
                }
            )
    adata.file.close()
    atomic_csv(output_path, rows)
    atomic_json(
        protocol_path,
        {
            "suite": "c1_five_category_bidirectional_cf_v2",
            "stage": "model_independent_quality_reference_selection",
            "categories": list(CATEGORIES),
            "real_references_per_category": REFERENCE_PER_CATEGORY,
            "reference_count": len(rows),
            "selection_seed": args.selection_seed,
            "spatial_grid": SPATIAL_GRID,
            "selection": "per-category proportional allocation over 8x8 outer-holdout blocks after excluding every CF endpoint",
            "disjoint_from_all_cf_endpoints": True,
            "cf_endpoint_count": len(endpoints),
            "selection_used_generator_outputs": False,
            "selection_used_evaluator_outputs": False,
            "pair_manifest_sha256": sha256_file(args.panel_dir / "pair_manifest.csv"),
            "quality_reference_manifest_sha256": sha256_file(output_path),
        },
    )
    print(f"Frozen disjoint CF quality references: {len(rows)} rows")


if __name__ == "__main__":
    main()

