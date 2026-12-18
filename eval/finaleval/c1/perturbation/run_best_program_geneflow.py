#!/usr/bin/env python3
"""Run GeneFlow on the frozen best-program confirmatory design."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    custom = importlib.import_module(
        "eval.finaleval.c1.perturbation.best_program_protocol"
    )
    experiment_root = Path(custom.__file__).resolve().parent / (
        "best_program_confirm_geneflow"
    )
    custom.EXPERIMENT_ROOT = experiment_root
    custom.RESULTS = experiment_root / "results"
    # Reuse the authenticated GeneFlowV2 design so RNA profiles, endpoints,
    # controls, source order, and hashes are exactly identical across methods.
    custom.DESIGN_DIR = (
        Path(custom.__file__).resolve().parent
        / "best_program_confirm"
        / "results"
        / "design"
    )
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
    custom.SUITE_NAME = "c1_myeloid_to_epithelial_program_geneflow_v1"
    custom.GENERATOR_CHECKPOINT = PROJECT_ROOT / (
        "h100_results/geneflow_official_arch_v4_hparams_spatial_80_20_seed42/"
        "checkpoints/best_checkpoint.pt"
    )
    sys.modules["eval.finaleval.c1.perturbation.geneflow_protocol"] = custom

    runner = importlib.import_module(
        "eval.finaleval.c1.perturbation.run_geneflow_experiment"
    )
    runner.make_paper_figure = lambda *args, **kwargs: None
    runner.main()


if __name__ == "__main__":
    main()
