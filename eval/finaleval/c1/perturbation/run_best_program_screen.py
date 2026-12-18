#!/usr/bin/env python3
"""Run the frozen best-program screen through the audited perturbation runner."""

from __future__ import annotations

import importlib
import sys


CUSTOM_NAME = "eval.finaleval.c1.perturbation.best_program_protocol"
RUNNER_NAME = "eval.finaleval.c1.perturbation.run_experiment"


def main() -> None:
    custom = importlib.import_module(CUSTOM_NAME)
    # The audited runner imports a fixed protocol module. Install the frozen
    # screen protocol under that name before importing the runner.
    sys.modules["eval.finaleval.c1.perturbation.protocol"] = custom
    runner = importlib.import_module(RUNNER_NAME)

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
        all_markers = {gene for values in custom.PROGRAMS.values() for gene in values}
        if set(controls).intersection(all_markers):
            raise ValueError(f"control overlaps a marker program for {direction}")
        return controls

    runner.choose_matched_controls = frozen_neutral_controls

    # The inherited renderer contains labels for the historical melanoma pair.
    # Quantitative artifacts are still summarized, while the final screen figure
    # is rendered only after the winning direction is selected.
    runner.make_paper_figure = lambda *args, **kwargs: None
    runner.main()


if __name__ == "__main__":
    main()
