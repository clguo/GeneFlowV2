#!/usr/bin/env python3
"""Freeze disjoint seven-category RNA, real-reference, and audit panels for P1."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    ADATA,
    CATEGORIES,
    EVALUATOR_AUDIT_PER_CATEGORY,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EXPERIMENT_VARIANT,
    EXPECTED_GENE_COUNT,
    GENERATION_SEEDS,
    IMAGE_PATHS,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    OUTER_SPLIT_STRATEGY,
    OUTER_VALIDATION_COUNT,
    REAL_REFERENCES_PER_CATEGORY,
    RNA_DONORS_PER_CATEGORY,
    SELECTION_SEED,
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


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument(
        "--hash-images", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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
        raise ValueError("the seven-category evaluator must expose 5006 unique genes")
    return genes


def proportional_quotas(counts: dict[str, int], requested: int, seed: int, *key: object) -> dict[str, int]:
    total = sum(counts.values())
    if total < requested:
        raise ValueError(f"requested {requested} rows from only {total} candidates")
    ideal = {block: requested * count / total for block, count in counts.items()}
    quota = {block: min(counts[block], int(math.floor(value))) for block, value in ideal.items()}
    remainder = requested - sum(quota.values())
    order = sorted(
        counts,
        key=lambda block: (
            -(ideal[block] - math.floor(ideal[block])),
            stable_priority(seed, *key, block),
        ),
    )
    while remainder:
        progressed = False
        for block in order:
            if quota[block] < counts[block]:
                quota[block] += 1
                remainder -= 1
                progressed = True
                if not remainder:
                    break
        if not progressed:
            raise RuntimeError("could not complete proportional spatial allocation")
    return quota


def select_stratified(
    candidates: Iterable[str],
    blocks: dict[str, str],
    requested: int,
    seed: int,
    purpose: str,
    category: str,
) -> list[str]:
    buckets: dict[str, list[str]] = {}
    for cell_id in candidates:
        buckets.setdefault(blocks[cell_id], []).append(cell_id)
    for block, values in buckets.items():
        values.sort(key=lambda cell_id: stable_priority(seed, purpose, category, block, cell_id))
    quotas = proportional_quotas(
        {block: len(values) for block, values in buckets.items()},
        requested,
        seed,
        purpose,
        category,
    )
    chosen = [
        cell_id
        for block in sorted(buckets)
        for cell_id in buckets[block][: quotas[block]]
    ]
    chosen.sort(key=lambda cell_id: stable_priority(seed, purpose, category, cell_id))
    if len(chosen) != requested or len(set(chosen)) != requested:
        raise RuntimeError("stratified selection returned the wrong number of unique cells")
    return chosen


def image_row(
    role: str,
    rank: int,
    cell_id: str,
    category: str,
    block: str,
    image_path: str,
    hash_images: bool,
) -> dict[str, Any]:
    return {
        "split_role": role,
        "rank_within_category": rank + 1,
        "cell_id": cell_id,
        "cell_type": category,
        "spatial_block": block,
        "image_path": str(Path(image_path).resolve()),
        "image_sha256": sha256_file(image_path) if hash_images else "",
    }


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    targets = (
        output / "rna_panel_manifest.csv",
        output / "real_reference_manifest.csv",
        output / "evaluator_audit_manifest.csv",
        output / "panel_protocol.json",
    )
    if not args.overwrite and any(path.exists() for path in targets):
        raise FileExistsError(f"refusing to alter an existing frozen panel: {output}")
    for required in (ADATA, IMAGE_PATHS, OUTER_SPLIT, EVALUATOR_CHECKPOINT):
        if not required.is_file():
            raise FileNotFoundError(required)

    split = read_json(OUTER_SPLIT)
    if split.get("manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("the P1 guarded outer split digest changed")
    if split.get("strategy") != OUTER_SPLIT_STRATEGY:
        raise ValueError("the guarded spatial P1 split is required")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("the P1 split does not certify zero train/validation overlap")
    if len(split.get("val_cell_ids", ())) != OUTER_VALIDATION_COUNT:
        raise ValueError(
            f"expected {OUTER_VALIDATION_COUNT} P1 validation cells, "
            f"found {len(split.get('val_cell_ids', ()))}"
        )
    if sha256_file(EVALUATOR_CHECKPOINT) != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("the frozen seven-category H&E-to-RNA checkpoint changed")
    genes = checkpoint_genes(EVALUATOR_CHECKPOINT)

    import anndata as ad

    adata = ad.read_h5ad(ADATA, backed="r")
    if "cell_type" not in adata.obs or "spatial" not in adata.obsm:
        raise KeyError("P1 AnnData lacks cell_type or spatial")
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
    val_obs = adata.obs.loc[val_ids]
    labels = {cell_id: str(val_obs.loc[cell_id, "cell_type"]) for cell_id in val_ids}
    unknown = sorted(set(labels.values()).difference(CATEGORIES))
    if unknown:
        raise ValueError(f"unexpected P1 labels in the outer holdout: {unknown}")
    coordinates = np.asarray(adata[val_ids].obsm["spatial"], dtype=np.float64)[:, :2]
    block_values = quantile_spatial_blocks(coordinates, SPATIAL_GRID)
    blocks = dict(zip(val_ids, block_values))

    selections: dict[str, dict[str, list[str]]] = {}
    for category in CATEGORIES:
        remaining = {cell_id for cell_id in val_ids if labels[cell_id] == category}
        selected: dict[str, list[str]] = {}
        for purpose, count in (
            ("real_reference", REAL_REFERENCES_PER_CATEGORY),
            ("rna_donor", RNA_DONORS_PER_CATEGORY),
            ("evaluator_audit", EVALUATOR_AUDIT_PER_CATEGORY),
        ):
            current = select_stratified(
                remaining, blocks, count, args.selection_seed, purpose, category
            )
            selected[purpose] = current
            remaining.difference_update(current)
        union = set().union(*map(set, selected.values()))
        if len(union) != sum(map(len, selected.values())):
            raise AssertionError(f"held-out roles overlap for {category}")
        selections[category] = selected

    train_ids = [
        str(value)
        for value in split["train_cell_ids"]
        if str(value) in obs_ids and str(value) in image_paths
    ]
    train_labels = {
        cell_id: str(adata.obs.loc[cell_id, "cell_type"]) for cell_id in train_ids
    }
    anchors: list[str] = []
    base, extra = divmod(RNA_DONORS_PER_CATEGORY, len(CATEGORIES))
    for category_index, category in enumerate(CATEGORIES):
        requested = base + int(category_index < extra)
        candidates = [cell_id for cell_id in train_ids if train_labels[cell_id] == category]
        candidates.sort(
            key=lambda cell_id: stable_priority(
                args.selection_seed, "independent_anchor", category, cell_id
            )
        )
        if len(candidates) < requested:
            raise ValueError(f"too few train anchors for {category}")
        anchors.extend(candidates[:requested])
    anchors.sort(key=lambda cell_id: stable_priority(args.selection_seed, "anchor_order", cell_id))
    if len(anchors) != RNA_DONORS_PER_CATEGORY:
        raise AssertionError("anchor allocation did not make one anchor per panel")

    donor_order = [
        selections[category]["rna_donor"][rank]
        for rank in range(RNA_DONORS_PER_CATEGORY)
        for category in CATEGORIES
    ]
    donor_view = adata[donor_order, genes].to_memory()
    donor_expression = dense_float32(donor_view.X)
    expression_by_id = {
        cell_id: donor_expression[index] for index, cell_id in enumerate(donor_order)
    }
    adata.file.close()

    panel_rows: list[dict[str, Any]] = []
    for panel_index in range(RNA_DONORS_PER_CATEGORY):
        panel_id = f"panel_{panel_index:03d}"
        anchor_id = anchors[panel_index]
        anchor_path = image_paths[anchor_id]
        anchor_hash = sha256_file(anchor_path) if args.hash_images else ""
        for category_index, category in enumerate(CATEGORIES):
            cell_id = selections[category]["rna_donor"][panel_index]
            panel_rows.append(
                {
                    "panel_id": panel_id,
                    "panel_rank": panel_index + 1,
                    "noise_key": f"seven_category_rna_{panel_index:03d}",
                    "category": category,
                    "category_index": category_index,
                    "rna_cell_id": cell_id,
                    "rna_spatial_block": blocks[cell_id],
                    "rna_expression_sha256": sha256_array(expression_by_id[cell_id]),
                    "anchor_mask_cell_id": anchor_id,
                    "anchor_mask_cell_type": train_labels[anchor_id],
                    "anchor_image_path": anchor_path,
                    "anchor_image_sha256": anchor_hash,
                }
            )

    reference_rows = [
        image_row(
            "real_reference",
            rank,
            cell_id,
            category,
            blocks[cell_id],
            image_paths[cell_id],
            args.hash_images,
        )
        for category in CATEGORIES
        for rank, cell_id in enumerate(selections[category]["real_reference"])
    ]
    audit_rows = [
        image_row(
            "evaluator_audit",
            rank,
            cell_id,
            category,
            blocks[cell_id],
            image_paths[cell_id],
            args.hash_images,
        )
        for category in CATEGORIES
        for rank, cell_id in enumerate(selections[category]["evaluator_audit"])
    ]

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(targets[0], panel_rows)
    atomic_csv(targets[1], reference_rows)
    atomic_csv(targets[2], audit_rows)
    protocol = {
        "suite": "p1_seven_category_rna_control_v2",
        "experiment_variant": EXPERIMENT_VARIANT,
        "stage": "model_independent_panel_selection",
        "selection_seed": args.selection_seed,
        "selection_used_generator_outputs": False,
        "selection_used_evaluator_outputs": False,
        "categories": list(CATEGORIES),
        "rna_condition": "complete observed 5006-gene held-out profile",
        "marker_only_edit": False,
        "category_centroid_condition": False,
        "outer_split_path": str(OUTER_SPLIT.resolve()),
        "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
        "adata_path": str(ADATA.resolve()),
        "image_paths_manifest": str(IMAGE_PATHS.resolve()),
        "gene_names": genes,
        "gene_names_sha256": canonical_json_sha256(genes),
        "gene_count": len(genes),
        "spatial_grid": SPATIAL_GRID,
        "spatial_selection": "per-category proportional allocation over outer-holdout 8x8 quantile blocks",
        "rna_donors_per_category": RNA_DONORS_PER_CATEGORY,
        "real_references_per_category": REAL_REFERENCES_PER_CATEGORY,
        "evaluator_audit_per_category": EVALUATOR_AUDIT_PER_CATEGORY,
        "heldout_role_sets_pairwise_disjoint": True,
        "panel_count": RNA_DONORS_PER_CATEGORY,
        "conditions_per_panel": len(CATEGORIES),
        "generation_seeds": list(GENERATION_SEEDS),
        "same_latent_contract": "within (panel_id, generation_seed), all seven categories receive one bitwise-identical float32 latent",
        "anchor_contract": "one independent outer-train ROI stencil per panel, shared across all seven categories, seeds, and methods",
        "anchor_count_by_category": dict(Counter(train_labels[value] for value in anchors)),
        "evaluator_checkpoint": str(EVALUATOR_CHECKPOINT.resolve()),
        "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
        "rna_panel_manifest_sha256": sha256_file(targets[0]),
        "real_reference_manifest_sha256": sha256_file(targets[1]),
        "evaluator_audit_manifest_sha256": sha256_file(targets[2]),
        "image_hashes_recorded": bool(args.hash_images),
    }
    atomic_json(targets[3], protocol)
    print(f"Frozen seven-category panel: {output}")
    print(f"  RNA conditions: {len(panel_rows)}")
    print(f"  real references: {len(reference_rows)}")
    print(f"  evaluator audit: {len(audit_rows)}")


if __name__ == "__main__":
    main()

