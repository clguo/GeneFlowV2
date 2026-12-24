#!/usr/bin/env python3
"""Run the five C1 ablation RNA-cycle evaluations with the RGB full-patch readout."""

from __future__ import annotations

import argparse
import csv
import json

import evaluate_full_patch_rna3 as fullpatch


PATH_CORPORA = (
    fullpatch.PROJECT
    / "eval/results/c1_guarded_path_ablation_imgq_seed1000_v1/corpora"
)
TASKS = (
    {
        "dataset": "c1",
        "method": "spatial_only",
        "display_name": "GeneFlowV2-SpatialOnly",
        "family": "GeneFlowV2-PathAblation",
        "cfg": 2.0,
        "source": PATH_CORPORA / "spatial_only/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": "GeneFlowV2-SpatialOnly",
        "expected_v2_variant": "spatial_only",
    },
    {
        "dataset": "c1",
        "method": "global_only",
        "display_name": "GeneFlowV2-GlobalOnly",
        "family": "GeneFlowV2-PathAblation",
        "cfg": 2.0,
        "source": PATH_CORPORA / "global_only/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": "GeneFlowV2-GlobalOnly",
        "expected_v2_variant": "global_only",
    },
    {
        "dataset": "c1",
        "method": "no_cell_token",
        "display_name": "GeneFlowV2-NoCellToken",
        "family": "GeneFlowV2-PathAblation",
        "cfg": 2.0,
        "source": PATH_CORPORA / "no_cell_token/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": "GeneFlowV2-NoCellToken",
        "expected_v2_variant": "no_cell_token",
    },
    {
        "dataset": "c1",
        "method": "all_observed",
        "display_name": "GeneFlowV2-AllObserved",
        "family": "GeneFlowV2-RoutingAblation",
        "cfg": 2.0,
        "source": fullpatch.HERE / "c1/cfg2_generation/all_observed/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": "GeneFlowV2-AllObserved",
        "expected_v2_variant": "all_observed",
    },
    {
        "dataset": "c1",
        "method": "no_ranking",
        "display_name": "GeneFlowV2-NoRanking",
        "family": "GeneFlowV2-RoutingAblation",
        "cfg": 2.0,
        "source": fullpatch.HERE / "c1/cfg2_generation/no_ranking/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": "GeneFlowV2-NoRanking",
        "expected_v2_variant": "no_ranking",
    },
)


def write_summary(rows: list[dict]) -> None:
    fullpatch.RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "complete": True,
        "evaluation": "c1_ablation_uni2h_full_patch_image_to_rna_cycle_three_metrics_v1",
        "input_protocol": "generated RGB full patch only; no paired-real cell mask",
        "rows": rows,
    }
    fullpatch.core._write_json(
        fullpatch.RESULTS / "full_patch_ablation_rna3_summary.json", payload
    )
    csv_path = fullpatch.RESULTS / "full_patch_ablation_rna3_summary.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch size or worker count")
    rows = [
        fullpatch.run_task(task, args.batch_size, args.num_workers)
        for task in TASKS
    ]
    write_summary(rows)
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
