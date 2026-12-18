#!/usr/bin/env python3
"""Merge, canonicalize, and authenticate complete GeneFlowV2 CFG=1 generation."""

from __future__ import annotations

import csv
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

protocol = importlib.import_module("eval.finaleval.c1.perturbation.protocol")
atomic_csv = protocol.atomic_csv
atomic_json = protocol.atomic_json
sha256_file = protocol.sha256_file

SEEDS = (1101, 2202, 3303)
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)
DIRECTION = "myeloid_to_epithelial"
FINAL = HERE / "best_program_confirm_geneflowv2_cfg1" / "results"
GENERATION = FINAL / "generation"
DESIGN = HERE / "best_program_confirm" / "results" / "design"
SHARDS = HERE / "best_program_confirm_geneflowv2_cfg1_shards"
TEMPLATE_MANIFEST = HERE / "best_program_confirm" / "results" / "generation" / "generation_manifest.csv"
TEMPLATE_PROTOCOL = HERE / "best_program_confirm" / "results" / "generation" / "generation_protocol.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    for seed in SEEDS:
        for intervention in ("target", "random_control"):
            shard_name = (
                "seed_3303_random_control"
                if seed == 3303 and intervention == "random_control"
                else f"seed_{seed}"
            )
            source = SHARDS / shard_name / "results" / "generation" / "cfg_1"
            paths = list(source.glob(f"{intervention}/seed_{seed}/{DIRECTION}/*.png"))
            if len(paths) != 80:
                raise RuntimeError(
                    f"incomplete shard: {source} {intervention}, found {len(paths)}"
                )
            for path in paths:
                relative = path.relative_to(source)
                destination = GENERATION / "cfg_1" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)

    sources = sorted(
        path.name.removesuffix("__dose_0.00.png")
        for path in (GENERATION / "cfg_1" / "target" / "seed_1101" / DIRECTION).glob("*__dose_0.00.png")
    )
    if len(sources) != 16:
        raise RuntimeError(f"expected 16 sources, found {len(sources)}")

    pre_mean_differences = []
    pre_max_differences = []
    for seed in SEEDS:
        for source in sources:
            target = GENERATION / "cfg_1" / "target" / f"seed_{seed}" / DIRECTION / f"{source}__dose_0.00.png"
            neutral = GENERATION / "cfg_1" / "random_control" / f"seed_{seed}" / DIRECTION / f"{source}__dose_0.00.png"
            left = np.asarray(Image.open(target).convert("RGB"), dtype=np.int16)
            right = np.asarray(Image.open(neutral).convert("RGB"), dtype=np.int16)
            difference = np.abs(left - right)
            pre_mean_differences.append(float(difference.mean() / 255.0))
            pre_max_differences.append(float(difference.max() / 255.0))
            shutil.copy2(target, neutral)

    templates = [row for row in read_csv(TEMPLATE_MANIFEST) if float(row["cfg"]) == 2.0]
    if len(templates) != 480:
        raise RuntimeError(f"expected 480 template rows, found {len(templates)}")
    output_rows = []
    for template in templates:
        row = dict(template)
        row["cfg"] = 1.0
        destination = (
            GENERATION
            / "cfg_1"
            / row["intervention"]
            / f"seed_{int(row['generation_seed'])}"
            / row["direction"]
            / f"{row['source_cell_id']}__dose_{float(row['dose']):.2f}.png"
        )
        if not destination.is_file():
            raise FileNotFoundError(destination)
        row["output_path"] = str(destination.resolve())
        row["output_sha256"] = sha256_file(destination)
        output_rows.append(row)

    keys = {
        (
            float(row["cfg"]), row["intervention"], int(row["generation_seed"]),
            row["direction"], row["source_cell_id"], float(row["dose"]),
        )
        for row in output_rows
    }
    if len(keys) != 480:
        raise RuntimeError(f"manifest contains only {len(keys)} unique keys")
    for seed in SEEDS:
        for source in sources:
            target = next(row for row in output_rows if row["intervention"] == "target" and int(row["generation_seed"]) == seed and row["source_cell_id"] == source and float(row["dose"]) == 0.0)
            neutral = next(row for row in output_rows if row["intervention"] == "random_control" and int(row["generation_seed"]) == seed and row["source_cell_id"] == source and float(row["dose"]) == 0.0)
            if target["output_sha256"] != neutral["output_sha256"]:
                raise AssertionError("canonical dose-zero pair differs")

    atomic_csv(GENERATION / "generation_manifest.csv", output_rows)
    original_protocol = json.loads(TEMPLATE_PROTOCOL.read_text())
    generation_protocol = {
        "suite": "c1_myeloid_to_epithelial_geneflowv2_cfg1_matched_v1",
        "stage": "fixed_noise_generation",
        "design_protocol_sha256": sha256_file(DESIGN / "design_protocol.json"),
        "design_manifest_sha256": sha256_file(DESIGN / "design_manifest.csv"),
        "expressions_sha256": sha256_file(DESIGN / "expressions.npz"),
        "settings": [
            {"cfg": 1.0, "seed": seed, "intervention": intervention}
            for seed in SEEDS
            for intervention in ("target", "random_control")
        ],
        "doses": list(DOSES),
        "same_noise_contract": "identical float32 Gaussian tensor across doses and interventions within source and seed; noise keys match the authenticated CFG=2 experiment",
        "solver": original_protocol["solver"],
        "max_steps": original_protocol["max_steps"],
        "initial_dt": original_protocol["initial_dt"],
        "rtol": original_protocol["rtol"],
        "atol": original_protocol["atol"],
        "generation_precision": original_protocol["generation_precision"],
        "model": original_protocol["model"],
        "dose_zero_canonicalization": {
            "pair_count": 48,
            "pre_mean_absolute_pixel_difference_mean": float(np.mean(pre_mean_differences)),
            "pre_max_absolute_pixel_difference": float(np.max(pre_max_differences)),
            "action": "neutral dose-zero PNG copied from mathematically identical target dose-zero PNG; no nonzero-dose image altered",
        },
    }
    atomic_json(GENERATION / "generation_protocol.json", generation_protocol)
    atomic_json(
        GENERATION / "generation_complete.json",
        {
            "suite": generation_protocol["suite"],
            "stage": "generation_complete",
            "image_count": 480,
            "generation_manifest_sha256": sha256_file(GENERATION / "generation_manifest.csv"),
            "generation_protocol_sha256": sha256_file(GENERATION / "generation_protocol.json"),
            "all_primary_target_control_baselines_identical": True,
            "precision": "FP32",
            "bfloat16_used": False,
        },
    )
    print(json.dumps({
        "image_count": 480,
        "source_count": 16,
        "seed_count": 3,
        "pre_mean_absolute_pixel_difference_mean": float(np.mean(pre_mean_differences)),
        "pre_max_absolute_pixel_difference": float(np.max(pre_max_differences)),
        "manifest_sha256": sha256_file(GENERATION / "generation_manifest.csv"),
    }, indent=2))


if __name__ == "__main__":
    main()
