#!/usr/bin/env python3
"""Run the frozen confirmatory myeloid-to-epithelial program experiment."""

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
    experiment_root = Path(custom.__file__).resolve().parent / "best_program_confirm"
    custom.EXPERIMENT_ROOT = experiment_root
    custom.RESULTS = experiment_root / "results"
    custom.DESIGN_DIR = custom.RESULTS / "design"
    custom.GENERATION_DIR = custom.RESULTS / "generation"
    custom.EVALUATION_DIR = custom.RESULTS / "evaluation"
    custom.SUMMARY_DIR = custom.RESULTS / "summary"
    custom.PAPER_CONTENT_DIR = experiment_root / "paper_content"
    custom.DIRECTIONS = {
        "myeloid_to_epithelial": custom.DIRECTIONS["myeloid_to_epithelial"]
    }
    custom.SOURCE_COUNT_PER_DIRECTION = 16
    custom.GENERATION_SEEDS = (1101, 2202, 3303)
    custom.SUITE_NAME = "c1_myeloid_to_epithelial_program_confirmatory_v1"
    sys.modules["eval.finaleval.c1.perturbation.protocol"] = custom

    runner = importlib.import_module(
        "eval.finaleval.c1.perturbation.run_experiment"
    )

    def frozen_neutral_controls(
        direction: str,
        program_genes: list[str],
        genes: list[str],
        train_mean,
        train_std,
    ) -> list[str]:
        del train_mean, train_std
        controls = list(custom.CONTROL_PROGRAMS[direction])
        if len(controls) != len(program_genes):
            raise ValueError(f"control/program size mismatch for {direction}")
        if len(set(controls)) != len(controls) or not set(controls).issubset(genes):
            raise ValueError(f"invalid frozen control program for {direction}")
        return controls

    runner.choose_matched_controls = frozen_neutral_controls
    runner.make_paper_figure = lambda *args, **kwargs: None
    runner.main()


if __name__ == "__main__":
    main()
