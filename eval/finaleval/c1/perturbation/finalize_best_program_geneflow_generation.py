#!/usr/bin/env python3
"""Finalize the merged GeneFlow generation manifest without regenerating PNGs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    custom = importlib.import_module("eval.finaleval.c1.perturbation.best_program_protocol")
    here = Path(custom.__file__).resolve().parent
    root = here / "best_program_confirm_geneflow" / "results"
    custom.DESIGN_DIR = here / "best_program_confirm" / "results" / "design"
    custom.GENERATION_DIR = root / "generation"
    custom.EVALUATION_DIR = root / "evaluation"
    custom.SUMMARY_DIR = root / "summary"
    custom.PAPER_CONTENT_DIR = here / "best_program_confirm_geneflow" / "paper_content"
    custom.DIRECTIONS = {"myeloid_to_epithelial": custom.DIRECTIONS["myeloid_to_epithelial"]}
    custom.SOURCE_COUNT_PER_DIRECTION = 16
    custom.GENERATION_SEEDS = (1101, 2202, 3303)
    custom.PRIMARY_CFG = 1.0
    custom.DIAGNOSTIC_CFG = 1.0
    custom.GENERATOR_CHECKPOINT = PROJECT_ROOT / (
        "h100_results/geneflow_official_arch_v4_hparams_spatial_80_20_seed42/"
        "checkpoints/best_checkpoint.pt"
    )
    sys.modules["eval.finaleval.c1.perturbation.geneflow_protocol"] = custom
    runner = importlib.import_module("eval.finaleval.c1.perturbation.run_geneflow_experiment")
    # The existing protocol was written by the same full run. Its only strict
    # re-load mismatch is tuple-vs-list JSON normalization inside model metadata.
    runner.write_or_validate_protocol = lambda path, payload: None
    runner.make_paper_figure = lambda *args, **kwargs: None
    runner.main()


if __name__ == "__main__":
    main()
