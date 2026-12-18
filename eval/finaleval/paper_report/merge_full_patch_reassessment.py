#!/usr/bin/env python3
"""Authenticate per-dataset reassessment parts and write the combined inputs."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.paper_report.full_patch_new_experiments import (  # noqa: E402
    combine_dataset_parts,
)


def main() -> None:
    frame = combine_dataset_parts()
    print(f"Authenticated and merged {len(frame)} C1/C2/P1 summary rows")


if __name__ == "__main__":
    main()
