#!/usr/bin/env python3
"""Generate GeneFlow seeds 2202 and 3303 in a second H100 shard."""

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
    here = Path(custom.__file__).resolve().parent
    experiment_root = here / "best_program_confirm_geneflow_shard23"
    custom.EXPERIMENT_ROOT = experiment_root
    custom.RESULTS = experiment_root / "results"
    custom.DESIGN_DIR = here / "best_program_confirm" / "results" / "design"
    custom.GENERATION_DIR = custom.RESULTS / "generation"
    custom.EVALUATION_DIR = custom.RESULTS / "evaluation"
    custom.SUMMARY_DIR = custom.RESULTS / "summary"
    custom.PAPER_CONTENT_DIR = experiment_root / "paper_content"
    custom.DIRECTIONS = {
        "myeloid_to_epithelial": custom.DIRECTIONS["myeloid_to_epithelial"]
    }
    custom.SOURCE_COUNT_PER_DIRECTION = 16
    custom.GENERATION_SEEDS = (2202, 3303)
    custom.PRIMARY_CFG = 1.0
    custom.DIAGNOSTIC_CFG = 1.0
    custom.SUITE_NAME = "c1_myeloid_to_epithelial_program_geneflow_shard23_v1"
    custom.GENERATOR_CHECKPOINT = PROJECT_ROOT / (
        "h100_results/geneflow_official_arch_v2_hparams_spatial_80_20_seed42/"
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
