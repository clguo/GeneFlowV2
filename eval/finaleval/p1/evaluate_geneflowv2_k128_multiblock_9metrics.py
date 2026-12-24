#!/usr/bin/env python3
"""Evaluate the completed latest-split P1 GeneFlowV2 corpus with nine metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.p1 import evaluate_geneflow_multiblock_9metrics as shared


HERE = PROJECT / "eval/finaleval/p1"
SOURCE = (
    HERE
    / "results/geneflowv2_k128_multiblock_best_epoch16_splitseed424242"
    / "seed_1000_dopri5_cfg2_bs8_parallel2"
)
OUTPUT = SOURCE.parent / "seed_1000_dopri5_cfg2_bs8_parallel2_9metrics_fullpatch"
EVALUATION_ID = "p1_multiblock_geneflowv2_k128_nine_metrics_v1_fullpatch_top5_at_32"


def main() -> None:
    shared.P1_EVALUATION_ID = EVALUATION_ID
    shared.configure_shared_core()
    shared.core.EXPECTED_GENERATION_BATCH_SIZES = (8,)

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the completed latest-split P1 GeneFlowV2 k=128 corpus "
            "with the frozen nine-metric protocol."
        )
    )
    shared.core.add_common_arguments(parser)
    parser.set_defaults(
        he2rna_checkpoint=str(shared.HE2RNA),
        evaluator_sanity=str(shared.HE2RNA_CERTIFICATION),
        adata=str(shared.ADATA),
        split_manifest=str(shared.SPLIT),
    )
    args = parser.parse_args()
    source = Path(args.source_run).resolve() if args.source_run else SOURCE.resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else OUTPUT.resolve()
    spec = shared.core.EvaluationSpec(
        key="geneflowv2_k128_p1_multiblock",
        display_name="GeneFlowV2 k=128 (P1 multiblock)",
        family="GeneFlowV2",
        cfg=2.0,
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlowV2",
        expected_report_method=None,
        expected_v2_variant=None,
    )
    shared.core.run_final_evaluation(spec, args, Path(__file__))


if __name__ == "__main__":
    main()
