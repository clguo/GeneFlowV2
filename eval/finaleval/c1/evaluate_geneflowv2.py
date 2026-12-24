#!/usr/bin/env python3
"""Recompute the C1 final metrics for GeneFlowV2 at any existing CFG."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from finaleval_category_aware import configure_shared_core, core


HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parents[1]


def parse_cfg(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("CFG must be numeric") from error
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("CFG must be finite and non-negative")
    return value


def default_source(cfg: float) -> Path:
    token = core.cfg_token(cfg)
    if float(cfg) == 1.0:
        return (
            EVAL_ROOT
            / "results/c1_guarded_5method_imgq_v1"
            / "corpora/full_v2/seed_1000_dopri5_cfg1"
        )
    display = str(int(cfg)) if float(cfg).is_integer() else format(float(cfg), ".12g")
    return EVAL_ROOT / f"CFG{display}" / "results" / f"seed_1000_dopri5_cfg{display}"


def main() -> None:
    configure_shared_core()
    parser = argparse.ArgumentParser(
        description=(
            "Offline final evaluation of GeneFlowV2. --cfg accepts any finite "
            "non-negative scale; use --source-run for a nonstandard corpus path."
        )
    )
    parser.add_argument("--cfg", required=True, type=parse_cfg)
    core.add_common_arguments(parser)
    args = parser.parse_args()
    token = core.cfg_token(args.cfg)
    source = Path(args.source_run).resolve() if args.source_run else default_source(args.cfg).resolve()
    output = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (HERE / f"cfg{token}" / "geneflowv2_5class_smoothl1").resolve()
    )
    spec = core.EvaluationSpec(
        key="geneflowv2",
        display_name=f"GeneFlowV2 (CFG={args.cfg:g})",
        family="GeneFlowV2",
        cfg=float(args.cfg),
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlowV2",
        expected_report_method="GeneFlowV2",
        expected_v2_variant="full_v2",
    )
    core.run_final_evaluation(spec, args, Path(__file__))


if __name__ == "__main__":
    main()

