#!/usr/bin/env python3
"""Freeze full-cohort C1 within-type donor, audit, and quality panels."""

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

from eval.finaleval.c1.full_rna_category_control_v1.common import (  # noqa: E402
    quantile_spatial_blocks,
)
from eval.finaleval.c1.withintypecontrol.protocol import (  # noqa: E402
    ADATA,
    AUDIT_CELLS_PER_CATEGORY,
    CATEGORIES,
    ENDPOINTS_PER_CATEGORY,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EXPECTED_GENE_COUNT,
    GENERATION_SEEDS,
    IMAGE_PATHS,
    MAX_PAIRS_PER_BLOCK_PER_ROLE,
    MIN_BLOCKS_PER_ROLE,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    PAIRS_PER_CATEGORY,
    PAIRING_CALIPERS,
    PCA_COMPONENTS,
    QUALITY_REFERENCES_PER_CATEGORY,
    SELECTION_SEED,
    SPATIAL_GRID,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
)


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--hash-images", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def checkpoint_state(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    import torch

    try:
        payload = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    genes = [str(value) for value in payload.get("gene_names", ())]
    if len(genes) != EXPECTED_GENE_COUNT or len(set(genes)) != len(genes):
        raise ValueError("the frozen C1 evaluator must expose 282 unique genes")
    mean = payload["gene_mean"].float().cpu().numpy().astype(np.float32)
    std = payload["gene_std"].float().cpu().numpy().astype(np.float32)
    if mean.shape != (len(genes),) or std.shape != (len(genes),) or np.any(std <= 0):
        raise ValueError("invalid evaluator RNA normalization")
    return genes, mean, std


def proportional_quota(capacity: dict[str, int], requested: int, seed: int, key: str) -> dict[str, int]:
    total = sum(capacity.values())
    if total < requested:
        raise ValueError(f"cannot allocate {requested} from capacity {total}")
    ideal = {block: requested * value / total for block, value in capacity.items()}
    quota = {block: min(value, int(math.floor(ideal[block]))) for block, value in capacity.items()}
    remainder = requested - sum(quota.values())
    order = sorted(
        capacity,
        key=lambda block: (
            -(ideal[block] - math.floor(ideal[block])),
            stable_priority(seed, key, block),
        ),
    )
    while remainder:
        progressed = False
        for block in order:
            if quota[block] < capacity[block]:
                quota[block] += 1
                remainder -= 1
                progressed = True
                if remainder == 0:
                    break
        if not progressed:
            raise RuntimeError("quota allocation stalled")
    return quota


def select_references(
    candidates: dict[str, list[str]], requested: int, seed: int, category: str
) -> tuple[list[str], dict[str, list[str]]]:
    quota = proportional_quota(
        {block: len(values) for block, values in candidates.items()},
        requested,
        seed,
        f"quality:{category}",
    )
    selected: list[str] = []
    remaining: dict[str, list[str]] = {}
    for block, values in candidates.items():
        ordered = sorted(
            values,
            key=lambda cell: stable_priority(seed, "quality", category, block, cell),
        )
        selected.extend(ordered[: quota[block]])
        remaining[block] = ordered[quota[block] :]
    return selected, remaining


def block_matching(
    cell_ids: list[str],
    scores: dict[str, np.ndarray],
    nuisances: dict[str, np.ndarray],
    seed: int,
    category: str,
    role: str,
    block: str,
    scalar_caliper: float,
    position_caliper: float,
) -> list[tuple[str, str, float, float, float, float]]:
    import networkx as nx

    current = sorted(
        cell_ids,
        key=lambda cell: stable_priority(seed, "match-node", role, category, block, cell),
    )
    graph = nx.Graph()
    graph.add_nodes_from(current)
    edge_values: dict[frozenset[str], tuple[float, float, float, float]] = {}
    for first_index, first in enumerate(current):
        for second in current[first_index + 1 :]:
            nuisance_delta = np.abs(nuisances[first] - nuisances[second])
            scalar_max = float(nuisance_delta[:4].max())
            position_max = float(nuisance_delta[4:].max())
            if scalar_max > scalar_caliper or position_max > position_caliper:
                continue
            rna_distance = float(np.linalg.norm(scores[first] - scores[second]))
            nuisance_distance = float(np.linalg.norm(nuisance_delta))
            tie = int(
                stable_priority(seed, "match-edge", role, category, block, first, second)[:8],
                16,
            ) / 2**32
            # Cardinality is optimized first. Among equally large matchings, prefer
            # biologically separated RNA endpoints and only then tighter nuisance
            # matching. Hard calipers, not this weight, define admissibility.
            weight = rna_distance - 0.05 * nuisance_distance + 1e-9 * tie
            graph.add_edge(first, second, weight=weight)
            edge_values[frozenset((first, second))] = (
                rna_distance,
                nuisance_distance,
                scalar_max,
                position_max,
            )
    matching = nx.algorithms.matching.max_weight_matching(
        graph, maxcardinality=True, weight="weight"
    )
    result: list[tuple[str, str, float, float, float, float]] = []
    for first, second in matching:
        a, b = sorted(
            (first, second),
            key=lambda cell: stable_priority(seed, "orient", role, category, cell),
        )
        result.append((a, b, *edge_values[frozenset((first, second))]))
    result.sort(
        key=lambda pair: (
            -pair[2],
            stable_priority(seed, "pair-order", role, category, pair[0], pair[1]),
        )
    )
    return result


def select_role_pairs(
    candidates: dict[str, list[str]],
    scores: dict[str, np.ndarray],
    nuisances: dict[str, np.ndarray],
    seed: int,
    category: str,
    role: str,
    pair_count: int = PAIRS_PER_CATEGORY,
    minimum_blocks: int = MIN_BLOCKS_PER_ROLE,
    maximum_pairs_per_block: int = MAX_PAIRS_PER_BLOCK_PER_ROLE,
) -> tuple[list[tuple[str, str, float, float, float, float]], tuple[float, float]]:
    """Select 32 hard-caliper pairs without endpoint reuse.

    Matching is performed independently inside each spatial block. We retain at
    most eight pairs per block and force at least eight represented blocks. The
    relaxed caliper is used only when the prespecified strict caliper cannot
    supply a complete role panel.
    """

    for scalar_caliper, position_caliper in PAIRING_CALIPERS:
        by_block: dict[str, list[tuple[str, str, float, float, float, float]]] = {}
        for block, cells in sorted(candidates.items()):
            pairs = block_matching(
                cells,
                scores,
                nuisances,
                seed,
                category,
                role,
                block,
                scalar_caliper,
                position_caliper,
            )
            if pairs:
                by_block[block] = pairs[:maximum_pairs_per_block]
        capacity = sum(len(pairs) for pairs in by_block.values())
        if capacity < pair_count or len(by_block) < minimum_blocks:
            continue

        # First guarantee broad spatial coverage, then fill by RNA separation.
        block_order = sorted(
            by_block,
            key=lambda block: (
                -by_block[block][0][2],
                stable_priority(seed, "block-order", role, category, block),
            ),
        )
        selected: list[tuple[str, str, float, float, float, float]] = []
        selected_counts: Counter[str] = Counter()
        for block in block_order[: min(len(block_order), pair_count)]:
            selected.append(by_block[block][0])
            selected_counts[block] += 1
        remaining = [
            (pair, block)
            for block, pairs in by_block.items()
            for pair in pairs[selected_counts[block] :]
        ]
        remaining.sort(
            key=lambda item: (
                -item[0][2],
                stable_priority(seed, "fill-order", role, category, item[1], item[0][0], item[0][1]),
            )
        )
        for pair, block in remaining:
            if len(selected) == pair_count:
                break
            if selected_counts[block] >= maximum_pairs_per_block:
                continue
            selected.append(pair)
            selected_counts[block] += 1
        if len(selected) != pair_count:
            continue
        if len(selected_counts) < minimum_blocks or max(selected_counts.values()) > maximum_pairs_per_block:
            raise AssertionError("spatial-block constraints failed after pair selection")
        selected.sort(
            key=lambda pair: stable_priority(seed, "final-order", role, category, pair[0], pair[1])
        )
        return selected, (scalar_caliper, position_caliper)
    raise RuntimeError(
        f"cannot form {pair_count} hard-caliper {role} pairs for {category} "
        f"under prespecified calipers {PAIRING_CALIPERS}"
    )


def split_joint_pairs(
    pairs: list[tuple[str, str, float, float, float, float]],
    blocks: dict[str, str],
    seed: int,
    category: str,
) -> tuple[
    list[tuple[str, str, float, float, float, float]],
    list[tuple[str, str, float, float, float, float]],
]:
    """Split 64 jointly matched pairs into two spatially valid 32-pair roles."""

    by_block: dict[str, list[tuple[str, str, float, float, float, float]]] = {}
    for pair in pairs:
        by_block.setdefault(blocks[pair[0]], []).append(pair)
    for block in by_block:
        by_block[block].sort(
            key=lambda pair: stable_priority(seed, "joint-split", category, block, pair[0], pair[1])
        )

    # Dynamic programming over per-block allocations. State tracks generation
    # pair count and the number of represented blocks in both roles.
    states: dict[tuple[int, int, int], list[int]] = {(0, 0, 0): []}
    ordered_blocks = sorted(by_block)
    for block in ordered_blocks:
        count = len(by_block[block])
        options = range(max(0, count - MAX_PAIRS_PER_BLOCK_PER_ROLE), min(count, MAX_PAIRS_PER_BLOCK_PER_ROLE) + 1)
        next_states: dict[tuple[int, int, int], list[int]] = {}
        for (generation_total, generation_blocks, audit_blocks), allocation in states.items():
            for generation_count in options:
                audit_count = count - generation_count
                new_total = generation_total + generation_count
                if new_total > PAIRS_PER_CATEGORY:
                    continue
                key = (
                    new_total,
                    generation_blocks + int(generation_count > 0),
                    audit_blocks + int(audit_count > 0),
                )
                next_states.setdefault(key, allocation + [generation_count])
        states = next_states
    feasible = [
        (key, allocation)
        for key, allocation in states.items()
        if key[0] == PAIRS_PER_CATEGORY
        and key[1] >= MIN_BLOCKS_PER_ROLE
        and key[2] >= MIN_BLOCKS_PER_ROLE
    ]
    if not feasible:
        raise RuntimeError(f"cannot split joint hard-caliper pairs into valid roles for {category}")
    feasible.sort(
        key=lambda item: (
            -min(item[0][1], item[0][2]),
            stable_priority(seed, "joint-allocation", category, *item[1]),
        )
    )
    allocation = feasible[0][1]
    generation: list[tuple[str, str, float, float, float, float]] = []
    audit: list[tuple[str, str, float, float, float, float]] = []
    for block, generation_count in zip(ordered_blocks, allocation):
        generation.extend(by_block[block][:generation_count])
        audit.extend(by_block[block][generation_count:])
    if len(generation) != PAIRS_PER_CATEGORY or len(audit) != PAIRS_PER_CATEGORY:
        raise AssertionError("joint pair split produced wrong role counts")
    generation.sort(key=lambda pair: stable_priority(seed, "generation-order", category, pair[0], pair[1]))
    audit.sort(key=lambda pair: stable_priority(seed, "audit-order", category, pair[0], pair[1]))
    return generation, audit


def write_transform(
    path: Path,
    genes: list[str],
    gene_mean: np.ndarray,
    gene_std: np.ndarray,
    type_center: np.ndarray,
    type_scale: np.ndarray,
    components: np.ndarray,
    explained_variance_ratio: np.ndarray,
    nuisance_center: np.ndarray,
    nuisance_scale: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        genes=np.asarray(genes),
        categories=np.asarray(CATEGORIES),
        gene_mean=gene_mean.astype(np.float32),
        gene_std=gene_std.astype(np.float32),
        type_center_z=type_center.astype(np.float32),
        type_scale_z=type_scale.astype(np.float32),
        pca_components=components.astype(np.float32),
        pca_explained_variance_ratio=explained_variance_ratio.astype(np.float32),
        nuisance_names=np.asarray(
            ["log1p_total_counts", "detected_genes", "log1p_cell_area", "log1p_nucleus_area", "x", "y"]
        ),
        nuisance_center_train=nuisance_center.astype(np.float64),
        nuisance_scale_train=nuisance_scale.astype(np.float64),
        outer_split_manifest_sha256=np.asarray(OUTER_SPLIT_MANIFEST_SHA256),
        transform_name=np.asarray("train_only_within_type_center_scale_pca_v2"),
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    targets = [
        output / "donor_pair_manifest.csv",
        output / "evaluator_audit_manifest.csv",
        output / "quality_reference_manifest.csv",
        output / "rna_transform.npz",
        output / "panel_protocol.json",
    ]
    if not args.overwrite and any(path.exists() for path in targets):
        raise FileExistsError(f"refusing to alter frozen panel: {output}")
    for required in (ADATA, IMAGE_PATHS, OUTER_SPLIT, EVALUATOR_CHECKPOINT):
        if not required.is_file():
            raise FileNotFoundError(required)
    if sha256_file(EVALUATOR_CHECKPOINT) != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("frozen evaluator checkpoint changed")

    split = read_json(OUTER_SPLIT)
    if split.get("manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("outer split digest changed")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("outer split no longer certifies zero crop overlap")
    genes, gene_mean, gene_std = checkpoint_state(EVALUATOR_CHECKPOINT)

    import anndata as ad
    from sklearn.decomposition import PCA

    adata = ad.read_h5ad(ADATA, backed="r")
    if "cell_type" not in adata.obs or "spatial" not in adata.obsm:
        raise KeyError("C1 AnnData lacks cell_type or spatial")
    image_payload = read_json(IMAGE_PATHS)
    image_paths = {
        str(cell): str(Path(path).resolve())
        for cell, path in image_payload.items()
        if Path(path).is_file()
    }
    obs_ids = set(str(value) for value in adata.obs_names)
    train_ids = [str(value) for value in split["train_cell_ids"] if str(value) in obs_ids]
    val_ids = [
        str(value)
        for value in split["val_cell_ids"]
        if str(value) in obs_ids and str(value) in image_paths
    ]
    val_labels = {cell: str(adata.obs.loc[cell, "cell_type"]) for cell in val_ids}
    if set(val_labels.values()) != set(CATEGORIES):
        raise ValueError("unexpected C1 outer-test ontology")
    coordinates = np.asarray(adata[val_ids].obsm["spatial"], dtype=np.float64)[:, :2]
    block_values = quantile_spatial_blocks(coordinates, SPATIAL_GRID)
    blocks = dict(zip(val_ids, block_values))

    train_view = adata[train_ids, genes].to_memory()
    train_expression = dense_float32(train_view.X)
    train_z = (train_expression - gene_mean[None]) / gene_std[None]
    train_labels = np.asarray(train_view.obs["cell_type"].astype(str), dtype=object)
    train_detected = (train_expression > 0).sum(axis=1).astype(np.float64)
    train_coordinates = np.asarray(train_view.obsm["spatial"], dtype=np.float64)[:, :2]
    train_raw_nuisance = np.column_stack(
        (
            np.log1p(np.asarray(train_view.obs["total_counts"], dtype=np.float64)),
            train_detected,
            np.log1p(np.asarray(train_view.obs["cell_area"], dtype=np.float64)),
            np.log1p(np.asarray(train_view.obs["nucleus_area"], dtype=np.float64)),
            train_coordinates[:, 0],
            train_coordinates[:, 1],
        )
    )

    type_center = np.zeros((len(CATEGORIES), len(genes)), dtype=np.float32)
    type_scale = np.zeros_like(type_center)
    components = np.zeros((len(CATEGORIES), PCA_COMPONENTS, len(genes)), dtype=np.float32)
    explained = np.zeros((len(CATEGORIES), PCA_COMPONENTS), dtype=np.float32)
    nuisance_center_by_type = np.zeros((len(CATEGORIES), 6), dtype=np.float64)
    nuisance_scale_by_type = np.zeros((len(CATEGORIES), 6), dtype=np.float64)
    for category_index, category in enumerate(CATEGORIES):
        selected_train = train_labels == category
        current = train_z[selected_train]
        if len(current) < 10 * PCA_COMPONENTS:
            raise ValueError(f"too few outer-train cells for {category}")
        center = current.mean(axis=0, dtype=np.float64)
        scale = current.std(axis=0, dtype=np.float64)
        scale = np.where(scale > 1e-4, scale, 1.0)
        normalized = ((current - center[None]) / scale[None]).astype(np.float32)
        pca = PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=args.selection_seed)
        pca.fit(normalized)
        comp = pca.components_.astype(np.float32)
        for index in range(len(comp)):
            pivot = int(np.argmax(np.abs(comp[index])))
            if comp[index, pivot] < 0:
                comp[index] *= -1
        type_center[category_index] = center
        type_scale[category_index] = scale
        components[category_index] = comp
        explained[category_index] = pca.explained_variance_ratio_
        nuisance_current = train_raw_nuisance[selected_train]
        nuisance_center = np.nanmedian(nuisance_current, axis=0)
        nuisance_scale = (
            np.nanmedian(np.abs(nuisance_current - nuisance_center[None]), axis=0) * 1.4826
        )
        nuisance_scale = np.where(nuisance_scale > 1e-6, nuisance_scale, 1.0)
        nuisance_center_by_type[category_index] = nuisance_center
        nuisance_scale_by_type[category_index] = nuisance_scale
    del train_z, train_labels, train_expression, train_view, train_raw_nuisance

    val_view = adata[val_ids, genes].to_memory()
    val_expression = dense_float32(val_view.X)
    detected = (val_expression > 0).sum(axis=1).astype(np.float64)
    val_obs = val_view.obs.copy()
    val_index = {cell: index for index, cell in enumerate(val_ids)}
    score_by_id: dict[str, np.ndarray] = {}
    nuisance_by_id: dict[str, np.ndarray] = {}
    expression_by_id: dict[str, np.ndarray] = {}
    for category_index, category in enumerate(CATEGORIES):
        category_ids = [cell for cell in val_ids if val_labels[cell] == category]
        indices = np.asarray([val_index[cell] for cell in category_ids], dtype=np.int64)
        z = (val_expression[indices] - gene_mean[None]) / gene_std[None]
        normalized = (z - type_center[category_index][None]) / type_scale[category_index][None]
        scores = normalized @ components[category_index].T
        raw_nuisance = np.column_stack(
            (
                np.log1p(np.asarray(val_obs.loc[category_ids, "total_counts"], dtype=np.float64)),
                detected[indices],
                np.log1p(np.asarray(val_obs.loc[category_ids, "cell_area"], dtype=np.float64)),
                np.log1p(np.asarray(val_obs.loc[category_ids, "nucleus_area"], dtype=np.float64)),
                coordinates[indices, 0],
                coordinates[indices, 1],
            )
        )
        # Matching scalers are learned on outer-training cells only. Outer-test
        # data never determine a threshold, scale, RNA axis, or example choice.
        nuisances = (
            raw_nuisance - nuisance_center_by_type[category_index][None]
        ) / nuisance_scale_by_type[category_index][None]
        for local, cell in enumerate(category_ids):
            score_by_id[cell] = scores[local].astype(np.float32)
            nuisance_by_id[cell] = nuisances[local].astype(np.float32)
            expression_by_id[cell] = val_expression[indices[local]].astype(np.float32)
    adata.file.close()

    donor_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    design_stats: dict[str, Any] = {}
    for category_index, category in enumerate(CATEGORIES):
        buckets: dict[str, list[str]] = {}
        for cell in val_ids:
            if val_labels[cell] == category:
                buckets.setdefault(blocks[cell], []).append(cell)
        joint_pairs, joint_calipers = select_role_pairs(
            buckets,
            score_by_id,
            nuisance_by_id,
            args.selection_seed,
            category,
            "joint_generation_audit",
            pair_count=2 * PAIRS_PER_CATEGORY,
            minimum_blocks=MIN_BLOCKS_PER_ROLE,
            maximum_pairs_per_block=2 * MAX_PAIRS_PER_BLOCK_PER_ROLE,
        )
        generation_pairs, audit_pairs = split_joint_pairs(
            joint_pairs, blocks, args.selection_seed, category
        )
        generation_calipers = joint_calipers
        audit_calipers = joint_calipers
        generation_endpoints = {cell for pair in generation_pairs for cell in pair[:2]}
        audit_endpoints = {cell for pair in audit_pairs for cell in pair[:2]}
        reference_candidates = {
            block: [cell for cell in values if cell not in generation_endpoints | audit_endpoints]
            for block, values in buckets.items()
        }
        references, _ = select_references(
            reference_candidates,
            QUALITY_REFERENCES_PER_CATEGORY,
            args.selection_seed,
            category,
        )
        for role, current_pairs, realized_calipers, destination in (
            ("generation", generation_pairs, generation_calipers, donor_rows),
            ("evaluator_audit", audit_pairs, audit_calipers, audit_rows),
        ):
            for pair_rank, (
                first,
                second,
                rna_distance,
                nuisance_distance,
                scalar_max,
                position_max,
            ) in enumerate(current_pairs):
                pair_id = f"{role}_{category_index:02d}_{pair_rank:03d}"
                noise_key = f"within_type_{category_index:02d}_{pair_rank:03d}"
                for endpoint, cell in (("A", first), ("B", second)):
                    image_path = image_paths[cell]
                    destination.append(
                        {
                            "role": role,
                            "pair_id": pair_id,
                            "pair_rank_within_category": pair_rank + 1,
                            "noise_key": noise_key,
                            "endpoint": endpoint,
                            "cell_type": category,
                            "cell_type_index": category_index,
                            "spatial_block": blocks[cell],
                            "rna_cell_id": cell,
                            "rna_expression_sha256": sha256_array(expression_by_id[cell]),
                            "rna_score_sha256": sha256_array(score_by_id[cell]),
                            "pair_rna_distance": rna_distance,
                            "pair_nuisance_distance": nuisance_distance,
                            "pair_scalar_nuisance_max_abs_z": scalar_max,
                            "pair_position_max_abs_z": position_max,
                            "realized_scalar_caliper": realized_calipers[0],
                            "realized_position_caliper": realized_calipers[1],
                            "image_path": image_path,
                            "image_sha256": sha256_file(image_path) if args.hash_images else "",
                        }
                    )
        for rank, cell in enumerate(references):
            image_path = image_paths[cell]
            quality_rows.append(
                {
                    "role": "quality_reference",
                    "rank_within_category": rank + 1,
                    "cell_type": category,
                    "cell_type_index": category_index,
                    "spatial_block": blocks[cell],
                    "cell_id": cell,
                    "image_path": image_path,
                    "image_sha256": sha256_file(image_path) if args.hash_images else "",
                }
            )
        all_selected = {
            *(row["rna_cell_id"] for row in donor_rows if row["cell_type"] == category),
            *(row["rna_cell_id"] for row in audit_rows if row["cell_type"] == category),
            *references,
        }
        if len(all_selected) != 3 * ENDPOINTS_PER_CATEGORY:
            raise AssertionError(f"role overlap detected for {category}")
        design_stats[category] = {
            "outer_test_cells": sum(val_labels[cell] == category for cell in val_ids),
            "generation_pairs": len(generation_pairs),
            "audit_pairs": len(audit_pairs),
            "quality_references": len(references),
            "generation_blocks": len({blocks[pair[0]] for pair in generation_pairs}),
            "generation_max_pairs_per_block": max(
                Counter(blocks[pair[0]] for pair in generation_pairs).values()
            ),
            "generation_scalar_caliper": generation_calipers[0],
            "generation_position_caliper": generation_calipers[1],
            "audit_blocks": len({blocks[pair[0]] for pair in audit_pairs}),
            "audit_max_pairs_per_block": max(
                Counter(blocks[pair[0]] for pair in audit_pairs).values()
            ),
            "audit_scalar_caliper": audit_calipers[0],
            "audit_position_caliper": audit_calipers[1],
            "median_generation_rna_distance": float(np.median([pair[2] for pair in generation_pairs])),
            "median_generation_nuisance_distance": float(np.median([pair[3] for pair in generation_pairs])),
            "max_generation_scalar_nuisance_abs_z": float(max(pair[4] for pair in generation_pairs)),
            "max_generation_position_abs_z": float(max(pair[5] for pair in generation_pairs)),
        }

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(targets[0], donor_rows)
    atomic_csv(targets[1], audit_rows)
    atomic_csv(targets[2], quality_rows)
    write_transform(
        targets[3],
        genes,
        gene_mean,
        gene_std,
        type_center,
        type_scale,
        components,
        explained,
        nuisance_center_by_type,
        nuisance_scale_by_type,
    )
    protocol = {
        "suite": "c1_full_patch_within_type_rna_control_v2",
        "stage": "model_independent_panel_selection",
        "selection_seed": args.selection_seed,
        "selection_used_generator_outputs": False,
        "selection_used_evaluator_outputs": False,
        "categories": list(CATEGORIES),
        "outer_split_path": str(OUTER_SPLIT.resolve()),
        "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
        "adata_path": str(ADATA.resolve()),
        "image_paths_manifest": str(IMAGE_PATHS.resolve()),
        "gene_names": genes,
        "gene_count": len(genes),
        "pairs_per_category": PAIRS_PER_CATEGORY,
        "generation_seeds": list(GENERATION_SEEDS),
        "spatial_grid": SPATIAL_GRID,
        "same_spatial_block_required": True,
        "pair_matching": "same annotated type and same spatial block; hard train-scaled nuisance/position calipers; maximum-cardinality matching followed by RNA-distance prioritization",
        "pairing_calipers": [list(value) for value in PAIRING_CALIPERS],
        "minimum_blocks_per_role": MIN_BLOCKS_PER_ROLE,
        "maximum_pairs_per_block_per_role": MAX_PAIRS_PER_BLOCK_PER_ROLE,
        "nuisance_scaling": "outer-train-only cell-type-specific median/MAD; no outer-test-fitted threshold or scale",
        "rna_transform": "outer-train-only evaluator gene z-score followed by within-type centering/scaling and 20-component PCA; no donor metadata enters predicted RNA coordinates",
        "pca_components": PCA_COMPONENTS,
        "full_patch_only": True,
        "roi_used": False,
        "design_stats": design_stats,
        "donor_pair_manifest_sha256": sha256_file(targets[0]),
        "evaluator_audit_manifest_sha256": sha256_file(targets[1]),
        "quality_reference_manifest_sha256": sha256_file(targets[2]),
        "rna_transform_sha256": sha256_file(targets[3]),
        "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
        "image_hashes_recorded": bool(args.hash_images),
    }
    atomic_json(targets[4], protocol)
    print(f"Frozen C1 within-type panel: {output}")
    print(design_stats)


if __name__ == "__main__":
    main()
