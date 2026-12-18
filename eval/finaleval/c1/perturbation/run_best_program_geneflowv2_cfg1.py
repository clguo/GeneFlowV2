#!/usr/bin/env python3
"""Evaluate the complete matched GeneFlowV2 CFG=1 experiment."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    custom = importlib.import_module(
        "eval.finaleval.c1.perturbation.best_program_protocol"
    )
    experiment_root = HERE / "best_program_confirm_geneflowv2_cfg1"
    custom.EXPERIMENT_ROOT = experiment_root
    custom.RESULTS = experiment_root / "results"
    custom.DESIGN_DIR = HERE / "best_program_confirm" / "results" / "design"
    custom.GENERATION_DIR = custom.RESULTS / "generation"
    custom.EVALUATION_DIR = custom.RESULTS / "evaluation"
    custom.SUMMARY_DIR = custom.RESULTS / "summary"
    custom.PAPER_CONTENT_DIR = experiment_root / "paper_content"
    custom.DIRECTIONS = {
        "myeloid_to_epithelial": custom.DIRECTIONS["myeloid_to_epithelial"]
    }
    custom.SOURCE_COUNT_PER_DIRECTION = 16
    custom.GENERATION_SEEDS = (1101, 2202, 3303)
    custom.PRIMARY_CFG = 1.0
    custom.DIAGNOSTIC_CFG = 1.0
    custom.SUITE_NAME = "c1_myeloid_to_epithelial_geneflowv2_cfg1_matched_v1"
    sys.modules["eval.finaleval.c1.perturbation.protocol"] = custom

    runner = importlib.import_module(
        "eval.finaleval.c1.perturbation.run_experiment"
    )
    runner.make_paper_figure = lambda *args, **kwargs: None
    runner.main()


if __name__ == "__main__":
    main()
