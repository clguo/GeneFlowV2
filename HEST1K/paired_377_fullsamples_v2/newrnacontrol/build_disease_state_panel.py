#!/usr/bin/env python3
"""Freeze the model-independent four-stratum fixed-latent RNA-control panel.

Strata: Kidney/Healthy, Kidney/Cancer (PRCC), Liver/Healthy, Liver/Cancer
(HCC) -- the same strata as the epoch-12 newcf disease-state experiment.

Per stratum, from the guarded outer validation split:
  * 64 observed RNA donor cells (one per four-way latent block);
  * 256 real reference images for conditional UNI2-h FID/KID;
  * 128 independent real audit cells = the evaluator's outer-test cells
    selected with the newcf audit seed (identical cells to the newcf audit).
Donors and references exclude every previous HEST control/CF panel and the
fine-tuned evaluator's fit, development and independent-test cells.  No
generator output or evaluator score is used for selection.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
for value in (PROJECT_ROOT, HERE):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from disease_state_protocol import (  # noqa: E402
    AUDIT_CELLS_PER_STRATUM,
    AUDIT_SEED,
    NESTED_SPLIT,
    NEWCF_RESULTS,
    REAL_REFERENCES_PER_STRATUM,
    RESULTS,
    RNA_DONORS_PER_STRATUM,
    SELECTION_SEED,
    SPATIAL_GRID,
    STATE_SEMANTICS,
    STRATA,
    STRATUM_NAMES,
    SUITE,
    cell_ids_in_csv,
)
from model_runtime import load_expression, reference_gene_names  # noqa: E402
from protocol import (  # noqa: E402
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    TRAIN_ROWS,
    VAL_ROWS,
    add_spatial_blocks,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
    validate_new_split,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "panel")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def proportional_quotas(counts: dict[str, int], requested: int, *key: object) -> dict[str, int]:
    """Largest-remainder proportional allocation over spatial blocks (P1 rule)."""
    total = sum(counts.values())
    if total < requested:
        raise ValueError(f"only {total} candidates for {requested} requested: {key}")
    ideal = {block: requested * count / total for block, count in counts.items()}
    quota = {block: min(counts[block], math.floor(value)) for block, value in ideal.items()}
    order = sorted(
        counts,
        key=lambda block: (
            -(ideal[block] - math.floor(ideal[block])),
            stable_priority(SELECTION_SEED, *key, block),
        ),
    )
    while sum(quota.values()) < requested:
        progressed = False
        for block in order:
            if sum(quota.values()) == requested:
                break
            if quota[block] < counts[block]:
                quota[block] += 1
                progressed = True
        if not progressed:
            raise RuntimeError("could not complete proportional spatial allocation")
    return quota


def select_stratified(frame: pd.DataFrame, count: int, purpose: str, stratum: str) -> list[str]:
    buckets: dict[str, list[str]] = {}
    for block, group in frame.groupby("spatial_block", sort=True):
        values = sorted(
            group.pair_id.tolist(),
            key=lambda cell: stable_priority(SELECTION_SEED, purpose, stratum, block, cell),
        )
        buckets[str(block)] = values
    quotas = proportional_quotas(
        {block: len(values) for block, values in buckets.items()}, count, purpose, stratum
    )
    chosen = [cell for block in sorted(buckets) for cell in buckets[block][: quotas[block]]]
    chosen.sort(key=lambda cell: stable_priority(SELECTION_SEED, purpose, "order", stratum, cell))
    if len(chosen) != count:
        raise AssertionError("stratified selection size mismatch")
    return chosen


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    protocol_path = output / "panel_protocol.json"
    if protocol_path.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to replace frozen panel: {protocol_path}")

    split = validate_new_split()
    if split["manifest_sha256"] != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("unexpected HEST outer split")
    genes = reference_gene_names()
    nested = read_json(NESTED_SPLIT)
    if nested["source_val_sha256"] != sha256_file(VAL_ROWS):
        raise ValueError("evaluator nested split used another validation table")
    if nested["source_train_sha256"] != sha256_file(TRAIN_ROWS):
        raise ValueError("evaluator nested split used another training table")
    evaluator_cells = (
        set(nested["fit_cell_ids"])
        | set(nested["dev_cell_ids"])
        | set(nested["independent_outer_test_cell_ids"])
    )

    newcf_panel = read_json(NEWCF_RESULTS / "panel/pair_protocol.json")
    exclusion_files = {
        str(path): digest
        for path, digest in newcf_panel["prior_endpoint_exclusions"].items()
        if not str(path).endswith(".json")
    }
    exclusion_files[str(NEWCF_RESULTS / "panel/pair_manifest.csv")] = newcf_panel["pair_manifest_sha256"]
    exclusion_files[str(NEWCF_RESULTS / "panel/state_reference_manifest.csv")] = newcf_panel[
        "state_reference_manifest_sha256"
    ]
    prior_cells: set[str] = set()
    for path, digest in exclusion_files.items():
        if sha256_file(path) != digest:
            raise ValueError(f"prior exclusion manifest changed: {path}")
        prior_cells |= cell_ids_in_csv(path)

    columns = [
        "pair_id", "sample_id", "organ", "disease_state", "rna_row", "he_x", "he_y",
        "image_shard", "shard_row", "image_sha256", "core_counts", "core_genes",
        "tissue_fraction", "gray_std",
    ]
    frame = add_spatial_blocks(pd.read_parquet(VAL_ROWS, columns=columns), grid=SPATIAL_GRID)
    excluded = evaluator_cells | prior_cells
    rows_by_kind: dict[str, list[dict[str, object]]] = {"donor": [], "reference": [], "audit": []}
    donors: dict[str, list[str]] = {}
    availability: dict[str, dict[str, int]] = {}
    for organ, state in STRATA:
        name = f"{organ}/{state}"
        stratum = frame[(frame.organ == organ) & (frame.disease_state == state)]
        if stratum.sample_id.nunique() != 1:
            raise ValueError(f"{name} is expected to be exactly one slide")
        eligible = stratum[~stratum.pair_id.isin(excluded)]
        availability[name] = {"validation": len(stratum), "eligible": len(eligible)}
        donor_ids = select_stratified(eligible, RNA_DONORS_PER_STRATUM, "rna_donor", name)
        remaining = eligible[~eligible.pair_id.isin(donor_ids)]
        reference_ids = select_stratified(remaining, REAL_REFERENCES_PER_STRATUM, "real_reference", name)
        audit_frame = stratum[stratum.pair_id.isin(nested["independent_outer_test_cell_ids"])]
        audit_ids = sorted(
            audit_frame.pair_id,
            key=lambda cell: stable_priority(AUDIT_SEED, "real_label_audit", cell),
        )[:AUDIT_CELLS_PER_STRATUM]
        if len(audit_ids) != AUDIT_CELLS_PER_STRATUM:
            raise ValueError(f"insufficient independent audit cells for {name}")
        donors[name] = donor_ids
        indexed = stratum.set_index("pair_id")
        for kind, ids in (("donor", donor_ids), ("reference", reference_ids), ("audit", audit_ids)):
            for cell in ids:
                row = indexed.loc[cell]
                rows_by_kind[kind].append(
                    {
                        "kind": kind, "stratum": name, "organ": organ, "disease_state": state,
                        "state_semantics": STATE_SEMANTICS[organ][state],
                        "pair_id": cell, "sample_id": row.sample_id,
                        "spatial_block": row.spatial_block, "rna_row": int(row.rna_row),
                        "image_shard": row.image_shard, "shard_row": int(row.shard_row),
                        "image_sha256": row.image_sha256,
                        "core_counts": float(row.core_counts), "core_genes": float(row.core_genes),
                        "tissue_fraction": float(row.tissue_fraction), "gray_std": float(row.gray_std),
                    }
                )

    donor_set = {row["pair_id"] for row in rows_by_kind["donor"]}
    reference_set = {row["pair_id"] for row in rows_by_kind["reference"]}
    audit_set = {row["pair_id"] for row in rows_by_kind["audit"]}
    if donor_set & reference_set or donor_set & audit_set or reference_set & audit_set:
        raise AssertionError("donor/reference/audit sets overlap")
    if (donor_set | reference_set) & excluded:
        raise AssertionError("donor/reference overlaps an excluded cell")
    train_ids = set(pd.read_parquet(TRAIN_ROWS, columns=["pair_id"]).pair_id)
    if (donor_set | reference_set | audit_set) & train_ids:
        raise AssertionError("panel cell found in outer train")

    donor_rows = rows_by_kind["donor"]
    expression, expression_genes = load_expression([int(row["rna_row"]) for row in donor_rows])
    if expression_genes != genes:
        raise ValueError("AnnData gene order differs from generator genes")
    donor_hash = {row["pair_id"]: sha256_array(expression[index]) for index, row in enumerate(donor_rows)}
    donor_lookup = {row["pair_id"]: row for row in donor_rows}

    panel_rows = []
    for panel_index in range(RNA_DONORS_PER_STRATUM):
        for category_index, name in enumerate(STRATUM_NAMES):
            cell = donors[name][panel_index]
            row = donor_lookup[cell]
            panel_rows.append(
                {
                    "panel_id": f"panel_{panel_index:03d}",
                    "panel_rank": panel_index + 1,
                    "noise_key": f"hest_disease_state_rna_{panel_index:03d}",
                    "category_index": category_index,
                    "category": name,
                    "organ": row["organ"],
                    "disease_state": row["disease_state"],
                    "rna_cell_id": cell,
                    "rna_sample_id": row["sample_id"],
                    "rna_spatial_block": row["spatial_block"],
                    "rna_row": row["rna_row"],
                    "rna_expression_sha256": donor_hash[cell],
                    "core_counts": row["core_counts"],
                    "core_genes": row["core_genes"],
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "rna_panel_manifest.csv", panel_rows)
    atomic_csv(output / "real_reference_manifest.csv", rows_by_kind["reference"])
    atomic_csv(output / "evaluator_audit_manifest.csv", rows_by_kind["audit"])

    nuisance = {}
    for name in STRATUM_NAMES:
        current = [row for row in donor_rows if row["stratum"] == name]
        nuisance[name] = {
            "median_core_counts": float(np.median([row["core_counts"] for row in current])),
            "median_core_genes": float(np.median([row["core_genes"] for row in current])),
            "spatial_blocks": len({row["spatial_block"] for row in current}),
        }
    atomic_json(
        protocol_path,
        {
            "suite": SUITE,
            "stage": "model_independent_four_stratum_fixed_latent_panel",
            "status": "complete",
            "categories": list(STRATUM_NAMES),
            "strata": [list(value) for value in STRATA],
            "state_semantics": STATE_SEMANTICS,
            "category_semantics": "organ x disease state; one slide per stratum, so state is confounded with slide",
            "gene_count": len(genes),
            "gene_names": genes,
            "gene_names_sha256": canonical_json_sha256(genes),
            "rna_transform": "log1p(10000 * raw_Q20_common377_counts / per_cell_common377_total)",
            "panel_count": RNA_DONORS_PER_STRATUM,
            "rna_donors_per_stratum": RNA_DONORS_PER_STRATUM,
            "real_references_per_stratum": REAL_REFERENCES_PER_STRATUM,
            "audit_cells_per_stratum": AUDIT_CELLS_PER_STRATUM,
            "selection_seed": SELECTION_SEED,
            "audit_seed": AUDIT_SEED,
            "spatial_grid": SPATIAL_GRID,
            "spatial_selection": "per-stratum largest-remainder proportional allocation over 4x4 within-slide quantile blocks of the outer validation holdout",
            "block_construction": "panel i takes the i-th donor (stable priority order) of each stratum; no cross-stratum nuisance matching, as in C1/C2/P1",
            "same_latent_contract": "all four strata in a panel share one bitwise-identical float32 noise tensor per generation seed",
            "audit_selection": "evaluator independent outer-test cells, stable_priority(261102, 'real_label_audit'); identical to the newcf audit cells",
            "outer_split_path": str(OUTER_SPLIT),
            "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
            "validation_source": str(VAL_ROWS),
            "validation_source_sha256": sha256_file(VAL_ROWS),
            "evaluator_nested_split": str(NESTED_SPLIT),
            "evaluator_nested_split_file_sha256": sha256_file(NESTED_SPLIT),
            "excluded_evaluator_cells": len(evaluator_cells),
            "prior_endpoint_exclusions": exclusion_files,
            "prior_excluded_cells": len(prior_cells),
            "availability": availability,
            "donor_nuisance_summary": nuisance,
            "donor_count_by_stratum": dict(Counter(row["stratum"] for row in donor_rows)),
            "rna_panel_manifest_sha256": sha256_file(output / "rna_panel_manifest.csv"),
            "real_reference_manifest_sha256": sha256_file(output / "real_reference_manifest.csv"),
            "evaluator_audit_manifest_sha256": sha256_file(output / "evaluator_audit_manifest.csv"),
        },
    )
    print({"status": "panel_frozen", "panels": RNA_DONORS_PER_STRATUM, "images_per_seed": len(panel_rows),
           "references": len(reference_set), "audit": len(audit_set), "availability": availability}, flush=True)


if __name__ == "__main__":
    main()
