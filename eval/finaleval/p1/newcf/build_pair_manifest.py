#!/usr/bin/env python3
"""Freeze the balanced seven-category paired-image counterfactual panel."""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    ADATA,
    CATEGORIES,
    EVALUATOR_CHECKPOINT,
    EXPERIMENT_VARIANT,
    EXPECTED_GENE_COUNT,
    IMAGE_PATHS,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    OUTER_SPLIT_STRATEGY,
    OUTER_VALIDATION_COUNT,
    SPATIAL_GRID,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
    quantile_spatial_blocks,
)
from eval.finaleval.p1.newcf.allocation import (  # noqa: E402
    match_cross,
    match_within,
    robust_zscore,
)


HERE = Path(__file__).resolve().parent
CROSS_PER_CATEGORY_PAIR = 24
WITHIN_PER_CATEGORY = 12
SELECTION_SEED = 260915


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--cross-per-category-pair", type=int, default=CROSS_PER_CATEGORY_PAIR)
    parser.add_argument("--within-per-category", type=int, default=WITHIN_PER_CATEGORY)
    parser.add_argument("--hash-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.cross_per_category_pair, args.within_per_category) < 1:
        parser.error("pair counts must be positive")
    if args.cross_per_category_pair % 2:
        parser.error("cross count must be even for exact A/B role balance")
    return args


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def checkpoint_genes(path: Path) -> list[str]:
    import torch

    try:
        payload = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    genes = [str(value) for value in payload.get("gene_names", ())]
    if len(genes) != EXPECTED_GENE_COUNT or len(set(genes)) != len(genes):
        raise ValueError("seven-category evaluator does not expose the frozen 5006 genes")
    return genes


def pair_specs(cross: int, within: int) -> list[tuple[str, str, str, int]]:
    result = [
        ("cross_category", first, second, cross)
        for first, second in itertools.combinations(CATEGORIES, 2)
    ]
    result.extend(("within_category", category, category, within) for category in CATEGORIES)
    return result



def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    manifest_path = output / "pair_manifest.csv"
    protocol_path = output / "pair_protocol.json"
    if not args.overwrite and (manifest_path.exists() or protocol_path.exists()):
        raise FileExistsError(f"refusing to alter frozen CF panel: {output}")
    split = read_json(OUTER_SPLIT)
    if (
        split.get("manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256
        or split.get("strategy") != OUTER_SPLIT_STRATEGY
        or int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0
    ):
        raise ValueError("the frozen guarded P1 outer split is required")
    if len(split.get("val_cell_ids", ())) != OUTER_VALIDATION_COUNT:
        raise ValueError(
            f"expected {OUTER_VALIDATION_COUNT} P1 validation cells, "
            f"found {len(split.get('val_cell_ids', ()))}"
        )
    genes = checkpoint_genes(EVALUATOR_CHECKPOINT)

    import anndata as ad

    adata = ad.read_h5ad(ADATA, backed="r")
    image_payload = read_json(IMAGE_PATHS)
    image_paths = {
        str(cell_id): str(Path(path).resolve())
        for cell_id, path in image_payload.items()
        if Path(path).is_file()
    }
    obs_ids = set(str(value) for value in adata.obs_names)
    cell_ids = [
        str(value)
        for value in split["val_cell_ids"]
        if str(value) in obs_ids and str(value) in image_paths
    ]
    view = adata[cell_ids, genes].to_memory()
    raw_labels = np.asarray(view.obs["cell_type"].astype(str), dtype=object)
    keep = np.asarray([label in CATEGORIES for label in raw_labels], dtype=bool)
    cell_ids = [str(value) for value in np.asarray(view.obs_names)[keep]]
    labels = raw_labels[keep]
    if set(labels.tolist()) != set(CATEGORIES):
        raise ValueError("outer holdout does not contain all seven categories")
    expression = dense_float32(view.X)[keep]
    coordinates = np.asarray(view.obsm["spatial"], dtype=np.float64)[keep, :2]
    blocks = np.asarray(quantile_spatial_blocks(coordinates, SPATIAL_GRID), dtype=object)
    nuisance_columns = [
        np.log1p(np.maximum(expression.sum(axis=1), 0.0)),
        np.count_nonzero(expression > 0, axis=1).astype(np.float64),
    ]
    nuisance_names = ["log1p_total_expression", "detected_gene_count"]
    for key in ("cell_area", "nucleus_area"):
        if key in view.obs:
            values = np.asarray(view.obs[key], dtype=np.float64)[keep]
            if np.isfinite(values).all() and np.std(values) > 0:
                nuisance_columns.append(np.log1p(np.maximum(values, 0.0)))
                nuisance_names.append(f"log1p_{key}")
    nuisance_columns.extend((coordinates[:, 0], coordinates[:, 1]))
    nuisance_names.extend(("spatial_x", "spatial_y"))
    nuisance = robust_zscore(np.column_stack(nuisance_columns))
    available = {
        category: set(np.flatnonzero(labels == category).tolist())
        for category in CATEGORIES
    }
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    for spec_index, (kind, first_category, second_category, requested) in enumerate(
        pair_specs(args.cross_per_category_pair, args.within_per_category)
    ):
        if kind == "cross_category":
            current = match_cross(
                sorted(available[first_category]),
                sorted(available[second_category]),
                nuisance,
                requested,
                ids=cell_ids,
                selection_seed=args.selection_seed + spec_index,
            )
        else:
            current = match_within(
                sorted(available[first_category]),
                nuisance,
                requested,
                ids=cell_ids,
                selection_seed=args.selection_seed + spec_index,
            )
        matched: list[tuple[int, int]] = []
        for first, second in current:
            available[first_category].remove(first)
            available[second_category].remove(second)
            used.update((first, second))
            matched.append((first, second))
        if len(matched) != requested:
            raise RuntimeError(f"pair stratum {spec_index} returned {len(matched)} of {requested}")
        matched.sort(
            key=lambda item: stable_priority(
                args.selection_seed,
                "pair_order",
                kind,
                first_category,
                second_category,
                cell_ids[item[0]],
                cell_ids[item[1]],
            )
        )
        for local_index, (first, second) in enumerate(matched):
            if kind == "cross_category" and local_index % 2:
                first, second = second, first
            delta = np.abs(expression[first].astype(np.float64) - expression[second].astype(np.float64))
            pair_index = len(rows)
            first_path, second_path = image_paths[cell_ids[first]], image_paths[cell_ids[second]]
            rows.append(
                {
                    "pair_id": f"pair_{pair_index:05d}",
                    "pair_rank": pair_index + 1,
                    "pair_kind": kind,
                    "category_pair": " vs ".join(sorted((first_category, second_category))),
                    "spatial_block": " vs ".join(sorted((str(blocks[first]), str(blocks[second])))),
                    "spatial_block_a": str(blocks[first]),
                    "spatial_block_b": str(blocks[second]),
                    "spatial_distance_raw": float(np.linalg.norm(coordinates[first] - coordinates[second])),
                    "spatial_distance_robust_z": float(np.linalg.norm(nuisance[first, -2:] - nuisance[second, -2:])),
                    "rna_a_id": cell_ids[first],
                    "rna_b_id": cell_ids[second],
                    "rna_a_cell_type": labels[first],
                    "rna_b_cell_type": labels[second],
                    "rna_a_expression_sha256": sha256_array(expression[first]),
                    "rna_b_expression_sha256": sha256_array(expression[second]),
                    "source_a_image_path": first_path,
                    "source_b_image_path": second_path,
                    "source_a_image_sha256": sha256_file(first_path) if args.hash_images else "",
                    "source_b_image_sha256": sha256_file(second_path) if args.hash_images else "",
                    "nuisance_distance": float(np.linalg.norm(nuisance[first] - nuisance[second])),
                    "changed_gene_count_gt_1e_6": int(np.count_nonzero(delta > 1e-6)),
                    "changed_gene_fraction_gt_1e_6": float(np.mean(delta > 1e-6)),
                }
            )
    adata.file.close()
    if len(used) != 2 * len(rows):
        raise RuntimeError("CF endpoints were reused")
    cross_strata = math.comb(len(CATEGORIES), 2)
    expected_pairs = cross_strata * args.cross_per_category_pair + len(CATEGORIES) * args.within_per_category
    if len(rows) != expected_pairs:
        raise RuntimeError(f"expected {expected_pairs} pairs, got {len(rows)}")
    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(manifest_path, rows)
    protocol = {
        "suite": "p1_seven_category_bidirectional_cf_v2",
        "experiment_variant": EXPERIMENT_VARIANT,
        "stage": "model_independent_pair_selection",
        "categories": list(CATEGORIES),
        "unordered_cross_category_strata": cross_strata,
        "cross_pairs_per_category_pair": args.cross_per_category_pair,
        "within_pairs_per_category": args.within_per_category,
        "cross_pair_count": cross_strata * args.cross_per_category_pair,
        "within_pair_count": len(CATEGORIES) * args.within_per_category,
        "pair_count": len(rows),
        "direction_count": 2 * len(rows),
        "unique_endpoint_count": len(used),
        "endpoints_reused": False,
        "directions": ["A_to_B", "B_to_A"],
        "selection_seed": args.selection_seed,
        "selection_used_generator_outputs": False,
        "selection_used_evaluator_outputs": False,
        "same_spatial_block_matching": False,
        "spatial_grid": SPATIAL_GRID,
        "matching_design": "global endpoint-disjoint greedy matching over an expanding k-nearest-neighbor nuisance graph; robust nuisance cost includes spatial x and y",
        "p1_spatial_constraint_reason": "Epithelial and Melanoma cells have only 5 same-8x8-block candidate pairs, below the frozen 24-pair stratum size",
        "nuisance_covariates": nuisance_names,
        "rna_condition": "complete observed 5006-gene profile",
        "outer_split_path": str(OUTER_SPLIT.resolve()),
        "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
        "adata_path": str(ADATA.resolve()),
        "image_paths_manifest": str(IMAGE_PATHS.resolve()),
        "gene_names": genes,
        "gene_names_sha256": canonical_json_sha256(genes),
        "pair_manifest_sha256": sha256_file(manifest_path),
        "image_hashes_recorded": bool(args.hash_images),
        "target_real_image_status": "unpaired nuisance-matched distributional reference; not pixel-level causal ground truth",
    }
    atomic_json(protocol_path, protocol)
    print(f"Frozen seven-category CF panel: {output}")
    print(f"  pairs={len(rows)}, directions={2 * len(rows)}, unique endpoints={len(used)}")


if __name__ == "__main__":
    main()

