#!/usr/bin/env python3
"""Recompute the C1 final metrics for the fair GeneFlow baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

from finaleval_category_aware import configure_shared_core, core


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "eval/results/c1_guarded_official_arch_v4_hparams_imgq_seed1000_v1"
    / "corpora/official_arch_v4_hparams/seed_1000_dopri5_conditional"
)
DEFAULT_OUTPUT = HERE / "cfg1/geneflow_5class_smoothl1"


def main() -> None:
    configure_shared_core()
    parser = argparse.ArgumentParser(
        description=(
            "Offline final evaluation of the official GeneFlow architecture "
            "trained with the GeneFlowV4 hyperparameters."
        )
    )
    core.add_common_arguments(parser)
    args = parser.parse_args()
    source = Path(args.source_run).resolve() if args.source_run else DEFAULT_SOURCE.resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else DEFAULT_OUTPUT.resolve()
    spec = core.EvaluationSpec(
        key="geneflow",
        display_name="GeneFlow",
        family="GeneFlow-OfficialArch-V4Hparams",
        cfg=1.0,
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlow-OfficialArch-V4Hparams",
        expected_report_method=None,
        expected_v4_variant=None,
    )
    core.run_final_evaluation(spec, args, Path(__file__))


if __name__ == "__main__":
    main()

