#!/usr/bin/env python3
"""Freeze the balanced five-category paired-image counterfactual panel."""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.newrnacontrol.protocol import (  # noqa: E402
    ADATA,
    CATEGORIES,
    EVALUATOR_CHECKPOINT,
    EXPECTED_GENE_COUNT,
    IMAGE_PATHS,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    SPATIAL_GRID,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
)
from eval.finaleval.c1.full_rna_category_control_v1.allocation import (  # noqa: E402
    match_cross,
    match_within,
    robust_zscore,
)
from eval.finaleval.c1.full_rna_category_control_v1.common import quantile_spatial_blocks  # noqa: E402


HERE = Path(__file__).resolve().parent
CROSS_PER_CATEGORY_PAIR = 20
WITHIN_PER_CATEGORY = 10
MAX_PER_BLOCK = 6
SELECTION_SEED = 260918


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--cross-per-category-pair", type=int, default=CROSS_PER_CATEGORY_PAIR)
    parser.add_argument("--within-per-category", type=int, default=WITHIN_PER_CATEGORY)
    parser.add_argument("--max-per-block", type=int, default=MAX_PER_BLOCK)
    parser.add_argument("--hash-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.cross_per_category_pair, args.within_per_category, args.max_per_block) < 1:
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
        raise ValueError("five-category evaluator does not expose the frozen 282 genes")
    return genes


def pair_specs(cross: int, within: int) -> list[tuple[str, str, str, int]]:
    result = [
        ("cross_category", first, second, cross)
        for first, second in itertools.combinations(CATEGORIES, 2)
    ]
    result.extend(("within_category", category, category, within) for category in CATEGORIES)
    return result


def stable_tie(seed: int, *parts: object) -> float:
    return int(stable_priority(seed, *parts)[:16], 16) / float(16**16)


def solve_quotas(
    labels: np.ndarray,
    blocks: np.ndarray,
    cross: int,
    within: int,
    max_per_block: int,
    seed: int,
) -> dict[tuple[int, str], int]:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    counts = Counter(zip(labels.tolist(), blocks.tolist()))
    unique_blocks = sorted(set(blocks.tolist()))
    specs = pair_specs(cross, within)
    variables: list[tuple[int, str]] = []
    upper: list[float] = []
    objective: list[float] = []
    for spec_index, (kind, first, second, _) in enumerate(specs):
        for block in unique_blocks:
            capacity = (
                min(counts[first, block], counts[second, block])
                if kind == "cross_category"
                else counts[first, block] // 2
            )
            capacity = min(int(capacity), max_per_block)
            if capacity:
                variables.append((spec_index, block))
                upper.append(float(capacity))
                objective.append(stable_tie(seed, "quota", spec_index, block))
    resources = [(category, block) for category in CATEGORIES for block in unique_blocks]
    rows = len(specs) + len(resources)
    matrix = lil_matrix((rows, len(variables)), dtype=float)
    lower = np.full(rows, -np.inf)
    upper_constraint = np.full(rows, np.inf)
    for index, (_, _, _, requested) in enumerate(specs):
        lower[index] = upper_constraint[index] = requested
    resource_row = {key: len(specs) + index for index, key in enumerate(resources)}
    for column, (spec_index, block) in enumerate(variables):
        kind, first, second, _ = specs[spec_index]
        matrix[spec_index, column] = 1.0
        matrix[resource_row[(first, block)], column] += 1.0
        matrix[resource_row[(second, block)], column] += 1.0
    for key, row in resource_row.items():
        upper_constraint[row] = counts[key]
    result = milp(
        c=np.asarray(objective),
        integrality=np.ones(len(variables), dtype=np.int8),
        bounds=Bounds(np.zeros(len(variables)), np.asarray(upper)),
        constraints=LinearConstraint(matrix.tocsr(), lower, upper_constraint),
        options={"time_limit": 120.0, "mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        raise ValueError(f"joint same-block pair allocation is infeasible: {result.message}")
    rounded = np.rint(result.x).astype(int)
    if not np.allclose(result.x, rounded, atol=1e-6):
        raise RuntimeError("MILP pair allocation was not integral")
    return {key: int(value) for key, value in zip(variables, rounded) if value > 0}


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
        or split.get("strategy") != "spatial_contiguous_holdout_with_guard_band"
        or int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0
    ):
        raise ValueError("the frozen guarded C1 outer split is required")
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
        raise ValueError("outer holdout does not contain all five categories")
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
    quotas = solve_quotas(
        labels,
        blocks,
        args.cross_per_category_pair,
        args.within_per_category,
        args.max_per_block,
        args.selection_seed,
    )
    unique_blocks = sorted(set(blocks.tolist()))
    available = {
        (category, block): set(
            np.flatnonzero((labels == category) & (blocks == block)).tolist()
        )
        for category in CATEGORIES
        for block in unique_blocks
    }
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    for spec_index, (kind, first_category, second_category, requested) in enumerate(
        pair_specs(args.cross_per_category_pair, args.within_per_category)
    ):
        matched: list[tuple[int, int, str]] = []
        for block in unique_blocks:
            count = quotas.get((spec_index, block), 0)
            if not count:
                continue
            if kind == "cross_category":
                current = match_cross(
                    sorted(available[first_category, block]),
                    sorted(available[second_category, block]),
                    nuisance,
                    count,
                    ids=cell_ids,
                    selection_seed=args.selection_seed,
                )
            else:
                current = match_within(
                    sorted(available[first_category, block]),
                    nuisance,
                    count,
                    ids=cell_ids,
                    selection_seed=args.selection_seed,
                )
            for first, second in current:
                available[first_category, block].remove(first)
                available[second_category, block].remove(second)
                used.update((first, second))
                matched.append((first, second, block))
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
        for local_index, (first, second, block) in enumerate(matched):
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
                    "spatial_block": block,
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
    cross_strata = len(CATEGORIES) * (len(CATEGORIES) - 1) // 2
    within_strata = len(CATEGORIES)
    expected_pairs = cross_strata * args.cross_per_category_pair + within_strata * args.within_per_category
    if len(rows) != expected_pairs:
        raise RuntimeError(f"expected {expected_pairs} pairs, got {len(rows)}")
    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(manifest_path, rows)
    protocol = {
        "suite": "c1_five_category_bidirectional_cf_v2",
        "stage": "model_independent_pair_selection",
        "categories": list(CATEGORIES),
        "unordered_cross_category_strata": cross_strata,
        "cross_pairs_per_category_pair": args.cross_per_category_pair,
        "within_pairs_per_category": args.within_per_category,
        "cross_pair_count": cross_strata * args.cross_per_category_pair,
        "within_pair_count": within_strata * args.within_per_category,
        "pair_count": len(rows),
        "direction_count": 2 * len(rows),
        "unique_endpoint_count": len(used),
        "endpoints_reused": False,
        "directions": ["A_to_B", "B_to_A"],
        "selection_seed": args.selection_seed,
        "selection_used_generator_outputs": False,
        "selection_used_evaluator_outputs": False,
        "same_spatial_block_matching": True,
        "spatial_grid": SPATIAL_GRID,
        "max_pairs_per_stratum_per_block": args.max_per_block,
        "nuisance_covariates": nuisance_names,
        "rna_condition": "complete observed 282-gene profile",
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
    print(f"Frozen five-category CF panel: {output}")
    print(f"  pairs={len(rows)}, directions={2 * len(rows)}, unique endpoints={len(used)}")


if __name__ == "__main__":
    main()

