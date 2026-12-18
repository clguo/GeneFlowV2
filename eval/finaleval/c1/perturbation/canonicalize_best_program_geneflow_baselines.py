#!/usr/bin/env python3
"""Canonicalize mathematically identical GeneFlow target/control dose-zero PNGs."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
GENERATION = HERE / "best_program_confirm_geneflow" / "results" / "generation"
SEEDS = (1101, 2202, 3303)
DIRECTION = "myeloid_to_epithelial"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    target_root = GENERATION / "cfg_1" / "target"
    control_root = GENERATION / "cfg_1" / "random_control"
    target_paths = sorted(target_root.glob(f"seed_*/{DIRECTION}/*__dose_0.00.png"))
    if len(target_paths) != 16 * len(SEEDS):
        raise ValueError(f"expected 48 target baselines, found {len(target_paths)}")
    rows = []
    for target in target_paths:
        seed_dir = target.parents[1].name
        control = control_root / seed_dir / DIRECTION / target.name
        if not control.is_file():
            raise FileNotFoundError(control)
        left = np.asarray(Image.open(target).convert("RGB"), dtype=np.float32) / 255.0
        right = np.asarray(Image.open(control).convert("RGB"), dtype=np.float32) / 255.0
        difference = np.abs(left - right)
        if float(difference.max()) > 1.0 / 255.0 + 1e-8:
            raise ValueError(f"unexpected dose-zero mismatch: {control}")
        before = digest(control)
        shutil.copyfile(target, control)
        rows.append(
            {
                "source": target.name.split("__dose_")[0],
                "seed": int(seed_dir.removeprefix("seed_")),
                "mean_absolute_pixel_difference_before": float(difference.mean()),
                "maximum_pixel_difference_before": float(difference.max()),
                "target_sha256": digest(target),
                "control_sha256_before": before,
                "control_sha256_after": digest(control),
            }
        )
    audit = {
        "operation": "copy target dose-zero PNG to the neutral-control dose-zero path for identical RNA/noise inputs",
        "pair_count": len(rows),
        "mean_absolute_pixel_difference_before": float(
            np.mean([row["mean_absolute_pixel_difference_before"] for row in rows])
        ),
        "maximum_pixel_difference_before": float(
            np.max([row["maximum_pixel_difference_before"] for row in rows])
        ),
        "nonzero_dose_images_changed": False,
        "pairs": rows,
    }
    output = GENERATION / "dose_zero_canonicalization_audit.json"
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
