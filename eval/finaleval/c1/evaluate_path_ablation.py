#!/usr/bin/env python3
"""Compute the frozen C1 nine metrics for a GeneFlowV4 path ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

from finaleval_core import EvaluationSpec, add_common_arguments, run_final_evaluation


HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parents[1]
CORPORA_ROOT = (
    EVAL_ROOT / "results/c1_guarded_path_ablation_imgq_seed1000_v1/corpora"
)
REPORT_METHODS = {
    "global_only": "GeneFlowV4-GlobalOnly",
    "spatial_only": "GeneFlowV4-SpatialOnly",
    "no_cell_token": "GeneFlowV4-NoCellToken",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one C1 GeneFlowV4 path ablation with all 9 metrics."
    )
    parser.add_argument("--variant", choices=tuple(REPORT_METHODS), required=True)
    add_common_arguments(parser)
    args = parser.parse_args()

    variant = args.variant
    source = (
        Path(args.source_run).resolve()
        if args.source_run
        else (CORPORA_ROOT / variant / "seed_1000_dopri5_cfg2").resolve()
    )
    output = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (HERE / variant).resolve()
    )
    report_method = REPORT_METHODS[variant]
    spec = EvaluationSpec(
        key=f"geneflowv4_{variant}",
        display_name=report_method,
        family="GeneFlowV4-PathAblation",
        cfg=2.0,
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlowV4",
        expected_report_method=report_method,
        expected_v4_variant=variant,
    )
    run_final_evaluation(spec, args, Path(__file__))


if __name__ == "__main__":
    main()
