#!/usr/bin/env python3
"""Freeze a small HEST-1K within-organ disease-state CF pilot panel."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
RNA_CONTROL = HERE.parent / "newrnacontrol"
if str(RNA_CONTROL) not in sys.path:
    sys.path.insert(0, str(RNA_CONTROL))

from protocol import (  # noqa: E402
    ADATA,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    VAL_ROWS,
    add_spatial_blocks,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    normalized_expression,
    read_csv,
    sha256_array,
    sha256_file,
    stable_priority,
    validate_new_split,
)


STATE_PAIRS = {
    "Kidney": ("Healthy", "Cancer"),
    "Liver": ("Healthy", "Cancer"),
}
STATE_SEMANTICS = {
    "Kidney": {"Healthy": "non-diseased kidney", "Cancer": "PRCC"},
    "Liver": {"Healthy": "non-diseased liver", "Cancer": "HCC"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=HERE / "results_within_organ_pilot_v1/panel",
    )
    parser.add_argument("--cross-state-pairs-per-organ", type=int, default=8)
    parser.add_argument("--within-state-pairs-per-state", type=int, default=4)
    parser.add_argument("--references-per-state", type=int, default=32)
    parser.add_argument("--selection-seed", type=int, default=261022)
    parser.add_argument("--exclude-panel-dir", type=Path, action="append", default=[])
    parser.add_argument("--evaluator-split", type=Path)
    parser.add_argument("--suite", default="hest1k_within_organ_disease_state_cf_pilot_v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(
        args.cross_state_pairs_per_organ,
        args.within_state_pairs_per_state,
        args.references_per_state,
    ) < 2:
        parser.error("pilot counts must all be at least two")
    return args


def exclusions() -> tuple[set[str], dict[str, str]]:
    paths: list[tuple[Path, tuple[str, ...]]] = [
        (RNA_CONTROL / "results/panel/rna_panel_manifest.csv", ("rna_cell_id",)),
        (RNA_CONTROL / "results/panel/real_reference_manifest.csv", ("pair_id",)),
        (RNA_CONTROL / "results/panel/evaluator_audit_manifest.csv", ("pair_id",)),
        (HERE / "results/panel/pair_manifest.csv", ("rna_a_id", "rna_b_id")),
        (
            HERE / "results_labelqualified_v1/panel/pair_manifest.csv",
            ("rna_a_id", "rna_b_id"),
        ),
    ]
    result: set[str] = set()
    digests: dict[str, str] = {}
    for path, fields in paths:
        if not path.is_file():
            continue
        rows = read_csv(path)
        for row in rows:
            result.update(str(row[field]) for field in fields)
        digests[str(path.resolve())] = sha256_file(path)
    return result, digests


def priority_order(frame: pd.DataFrame, seed: int, *label: object) -> list[int]:
    """Round-robin spatial blocks, then deterministic within-block ordering."""
    buckets: dict[str, list[int]] = {}
    for block, group in frame.groupby("spatial_block", sort=True):
        indices = group.index.tolist()
        indices.sort(
            key=lambda index: stable_priority(
                seed, *label, block, frame.at[index, "pair_id"]
            )
        )
        buckets[str(block)] = indices
    ordered: list[int] = []
    while any(buckets.values()):
        for block in sorted(
            buckets, key=lambda value: stable_priority(seed, *label, "block", value)
        ):
            if buckets[block]:
                ordered.append(buckets[block].pop(0))
    return ordered


def nuisance(frame: pd.DataFrame) -> np.ndarray:
    values = np.column_stack(
        (
            np.log1p(frame.core_counts.to_numpy(dtype=np.float64)),
            frame.core_genes.to_numpy(dtype=np.float64),
            frame.tissue_fraction.to_numpy(dtype=np.float64),
            frame.gray_std.to_numpy(dtype=np.float64),
        )
    )
    median = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - median), axis=0)
    return (values - median) / np.maximum(scale, 1e-6)


def cross_state_pairs(
    first: pd.DataFrame,
    second: pd.DataFrame,
    count: int,
    seed: int,
    organ: str,
) -> list[tuple[int, int]]:
    left = first.loc[priority_order(first, seed, organ, "left")[:256]]
    right = second.loc[priority_order(second, seed, organ, "right")[:256]]
    joined = pd.concat((left, right), axis=0)
    values = nuisance(joined)
    a, b = values[: len(left)], values[len(left):]
    cost = np.linalg.norm(a[:, None] - b[None, :], axis=2)
    rows, columns = linear_sum_assignment(cost)
    candidates = sorted(
        zip(rows.tolist(), columns.tolist()),
        key=lambda pair: (
            float(cost[pair]),
            stable_priority(
                seed, organ, left.iloc[pair[0]].pair_id, right.iloc[pair[1]].pair_id
            ),
        ),
    )
    if len(candidates) < count:
        raise ValueError(f"not enough cross-state candidates for {organ}")
    return [(int(left.index[i]), int(right.index[j])) for i, j in candidates[:count]]


def within_state_pairs(
    frame: pd.DataFrame,
    count: int,
    seed: int,
    organ: str,
    state: str,
) -> list[tuple[int, int]]:
    ordered = priority_order(frame, seed, organ, state, "within")[:256]
    pool = frame.loc[ordered]
    values = nuisance(pool)
    candidates: list[tuple[float, str, int, int]] = []
    for first, second in itertools.combinations(range(len(pool)), 2):
        left, right = int(pool.index[first]), int(pool.index[second])
        if frame.at[left, "spatial_block"] == frame.at[right, "spatial_block"]:
            continue
        candidates.append(
            (
                float(np.linalg.norm(values[first] - values[second])),
                stable_priority(seed, organ, state, frame.at[left, "pair_id"], frame.at[right, "pair_id"]),
                left,
                right,
            )
        )
    selected: list[tuple[int, int]] = []
    used: set[int] = set()
    for _, _, first, second in sorted(candidates):
        if first in used or second in used:
            continue
        selected.append((first, second))
        used.update((first, second))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"not enough within-state candidates for {organ}/{state}")
    return selected


def main() -> None:
    args = parse_args()
    validate_new_split()
    output = args.output_dir.resolve()
    manifest_path = output / "pair_manifest.csv"
    reference_path = output / "state_reference_manifest.csv"
    protocol_path = output / "pair_protocol.json"
    if not args.overwrite and any(
        path.exists() for path in (manifest_path, reference_path, protocol_path)
    ):
        raise FileExistsError(f"refusing to alter frozen pilot panel: {output}")

    excluded, exclusion_digests = exclusions()
    for directory in args.exclude_panel_dir:
        for filename, fields in (
            ("pair_manifest.csv", ("rna_a_id", "rna_b_id")),
            ("state_reference_manifest.csv", ("pair_id",)),
        ):
            path = directory / filename
            for row in read_csv(path):
                excluded.update(str(row[field]) for field in fields)
            exclusion_digests[str(path.resolve())] = sha256_file(path)
    if args.evaluator_split is not None:
        import json

        evaluator_split = json.loads(args.evaluator_split.read_text())
        for field in ("fit_cell_ids", "dev_cell_ids", "independent_outer_test_cell_ids"):
            excluded.update(evaluator_split[field])
        exclusion_digests[str(args.evaluator_split.resolve())] = sha256_file(args.evaluator_split)
    columns = [
        "pair_id", "sample_id", "organ", "disease_state", "rna_row",
        "image_shard", "shard_row", "image_sha256", "core_counts",
        "core_genes", "tissue_fraction", "gray_std", "he_x", "he_y",
    ]
    frame = pd.read_parquet(VAL_ROWS, columns=columns)
    frame = add_spatial_blocks(frame)
    frame = frame[
        frame.organ.isin(STATE_PAIRS) & ~frame.pair_id.isin(excluded)
    ].copy()
    frame = frame.reset_index(drop=True)

    pair_specs: list[tuple[str, str, int, int]] = []
    used: set[int] = set()
    for organ, states in STATE_PAIRS.items():
        first = frame[
            (frame.organ == organ)
            & (frame.disease_state == states[0])
            & ~frame.index.isin(used)
        ]
        second = frame[
            (frame.organ == organ)
            & (frame.disease_state == states[1])
            & ~frame.index.isin(used)
        ]
        selected = cross_state_pairs(
            first, second, args.cross_state_pairs_per_organ,
            args.selection_seed, organ,
        )
        for left, right in selected:
            pair_specs.append(("cross_state", organ, left, right))
            used.update((left, right))

    for organ, states in STATE_PAIRS.items():
        for state in states:
            available = frame[
                (frame.organ == organ)
                & (frame.disease_state == state)
                & ~frame.index.isin(used)
            ]
            selected = within_state_pairs(
                available, args.within_state_pairs_per_state,
                args.selection_seed, organ, state,
            )
            for left, right in selected:
                pair_specs.append(("within_state", organ, left, right))
                used.update((left, right))

    reference_rows: list[dict[str, Any]] = []
    reference_indices: set[int] = set()
    for organ, states in STATE_PAIRS.items():
        for state in states:
            available = frame[
                (frame.organ == organ)
                & (frame.disease_state == state)
                & ~frame.index.isin(used | reference_indices)
            ]
            order = priority_order(
                available, args.selection_seed, organ, state, "reference"
            )[: args.references_per_state]
            if len(order) != args.references_per_state:
                raise ValueError(f"not enough references for {organ}/{state}")
            reference_indices.update(order)
            for index in order:
                row = frame.loc[index]
                reference_rows.append(
                    {
                        "organ": organ,
                        "disease_state": state,
                        "state_semantics": STATE_SEMANTICS[organ][state],
                        "pair_id": str(row.pair_id),
                        "sample_id": str(row.sample_id),
                        "image_shard": str(row.image_shard),
                        "shard_row": int(row.shard_row),
                        "image_sha256": str(row.image_sha256),
                    }
                )

    selected = sorted(used)
    import anndata as ad

    adata = ad.read_h5ad(ADATA, backed="r")
    genes = [str(value) for value in adata.var_names]
    expression = normalized_expression(
        adata, frame.loc[selected].rna_row.astype(int).tolist()
    )
    adata.file.close()
    expression_by_id = {
        str(frame.loc[index].pair_id): expression[position]
        for position, index in enumerate(selected)
    }

    rows: list[dict[str, Any]] = []
    for pair_index, (kind, organ, first_index, second_index) in enumerate(pair_specs):
        first, second = frame.loc[first_index], frame.loc[second_index]
        first_expression = expression_by_id[str(first.pair_id)]
        second_expression = expression_by_id[str(second.pair_id)]
        rows.append(
            {
                "pair_id": f"pilot_pair_{pair_index:04d}",
                "pair_rank": pair_index + 1,
                "pair_kind": kind,
                "organ": organ,
                "category_pair": f"{organ}:{first.disease_state}_vs_{second.disease_state}",
                "rna_a_id": str(first.pair_id),
                "rna_b_id": str(second.pair_id),
                "rna_a_category": organ,
                "rna_b_category": organ,
                "rna_a_disease_state": str(first.disease_state),
                "rna_b_disease_state": str(second.disease_state),
                "rna_a_sample_id": str(first.sample_id),
                "rna_b_sample_id": str(second.sample_id),
                "rna_a_spatial_block": str(first.spatial_block),
                "rna_b_spatial_block": str(second.spatial_block),
                "rna_a_row": int(first.rna_row),
                "rna_b_row": int(second.rna_row),
                "rna_a_expression_sha256": sha256_array(first_expression),
                "rna_b_expression_sha256": sha256_array(second_expression),
                "source_a_image_shard": str(first.image_shard),
                "source_a_shard_row": int(first.shard_row),
                "source_a_image_sha256": str(first.image_sha256),
                "source_b_image_shard": str(second.image_shard),
                "source_b_shard_row": int(second.shard_row),
                "source_b_image_sha256": str(second.image_sha256),
                "changed_gene_count_gt_1e_6": int(
                    np.count_nonzero(np.abs(first_expression - second_expression) > 1e-6)
                ),
                "rna_l2_distance": float(np.linalg.norm(first_expression - second_expression)),
            }
        )

    expected_pairs = (
        len(STATE_PAIRS) * args.cross_state_pairs_per_organ
        + sum(len(states) for states in STATE_PAIRS.values())
        * args.within_state_pairs_per_state
    )
    if len(rows) != expected_pairs or len(used) != 2 * expected_pairs:
        raise RuntimeError("pilot pair count or endpoint uniqueness failed")
    if used & reference_indices:
        raise RuntimeError("pilot endpoints overlap state references")

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(manifest_path, rows)
    atomic_csv(reference_path, reference_rows)
    atomic_json(
        protocol_path,
        {
            "suite": args.suite,
            "stage": "model_independent_within_organ_state_pair_selection",
            "status": "complete",
            "selection_seed": args.selection_seed,
            "categories": list(STATE_PAIRS),
            "organs": list(STATE_PAIRS),
            "state_pairs": {key: list(value) for key, value in STATE_PAIRS.items()},
            "state_semantics": STATE_SEMANTICS,
            "category_semantics": "organ is fixed; disease_state is the CF target label",
            "outer_split_path": str(OUTER_SPLIT.resolve()),
            "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
            "validation_source": str(VAL_ROWS.resolve()),
            "validation_source_sha256": sha256_file(VAL_ROWS),
            "gene_names": genes,
            "gene_names_sha256": canonical_json_sha256(genes),
            "gene_count": len(genes),
            "rna_transform": "log1p(10000 * raw_Q20_common377_counts / per_cell_common377_total)",
            "cross_state_pairs_per_organ": args.cross_state_pairs_per_organ,
            "within_state_pairs_per_state": args.within_state_pairs_per_state,
            "references_per_state": args.references_per_state,
            "pair_count": len(rows),
            "direction_count": 2 * len(rows),
            "endpoint_count": len(used),
            "endpoint_ids_unique": True,
            "reference_count": len(reference_rows),
            "pair_reference_endpoints_disjoint": True,
            "prior_endpoint_exclusions": exclusion_digests,
            "matching": "within-organ robust matching on library size, detected genes, tissue fraction, and grayscale SD with spatial-block-balanced pools",
            "primary_comparison": "Healthy versus Cancer within Kidney and within Liver",
            "specificity_control": "within-organ and within-state exact-profile swaps",
            "claim_boundary": "observed slide-associated disease-state transfer; disease state is confounded with slide and is not a causal intervention",
            "pair_manifest_sha256": sha256_file(manifest_path),
            "state_reference_manifest_sha256": sha256_file(reference_path),
        },
    )
    print(
        f"Frozen within-organ pilot: {len(rows)} pairs, {2 * len(rows)} directions, "
        f"{len(reference_rows)} independent state references"
    )


if __name__ == "__main__":
    main()
