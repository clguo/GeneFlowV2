#!/usr/bin/env python3
"""Compute balanced full-patch UNI2-h FID/KID for the C1 within-type study."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1 import finaleval_core as image_core  # noqa: E402
from eval.finaleval.c1.newrnacontrol.evaluate_quality import (  # noqa: E402
    extract,
    low_rank_fid,
)
from eval.finaleval.c1.withintypecontrol.protocol import (  # noqa: E402
    CATEGORIES,
    EXPERIMENT_CONDITIONS,
    GENERATION_SEEDS,
    QUALITY_REFERENCES_PER_CATEGORY,
    UNI2H_ROOT,
    UNI2H_WEIGHTS_SHA256,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_file,
    stable_priority,
)
from src.generation_evaluation import kid_from_features  # noqa: E402


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/quality")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fid-resamples", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument(
        "--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.fid_resamples, args.kid_subsets) < 1:
        parser.error("quality-evaluation counts must be positive")
    if args.num_workers < 0:
        parser.error("num-workers must be non-negative")
    return args


def balanced_generated_indices(
    records: list[dict[str, str]], category: str, repeat: int
) -> np.ndarray:
    """Select one of eight seeds per donor, matching the 64 real references."""

    by_donor: dict[str, list[int]] = {}
    for index, row in enumerate(records):
        if row["category"] == category:
            by_donor.setdefault(row["rna_cell_id"], []).append(index)
    if len(by_donor) != QUALITY_REFERENCES_PER_CATEGORY:
        raise ValueError(f"{category} does not contain 64 unique generated donors")
    if any(len(indices) != len(GENERATION_SEEDS) for indices in by_donor.values()):
        raise ValueError(f"{category} does not contain all eight seeds per donor")
    selected: list[int] = []
    for donor, indices in sorted(by_donor.items()):
        indices.sort(
            key=lambda index: stable_priority(
                42020 + repeat,
                "within_type_balanced_fid",
                category,
                donor,
                records[index]["generation_seed"],
            )
        )
        selected.append(indices[0])
    return np.asarray(selected, dtype=np.int64)


def main() -> None:
    args = parse_args()
    completion_path = args.output_dir / "evaluation_complete.json"
    if completion_path.is_file() and not args.overwrite:
        completion = read_json(completion_path)
        for filename, digest in completion["outputs"].items():
            if sha256_file(args.output_dir / filename) != digest:
                raise ValueError(f"completed quality output changed: {filename}")
        print(f"Authenticated completed quality evaluation: {args.output_dir}")
        return

    panel_protocol = read_json(args.panel_dir / "panel_protocol.json")
    reference_path = args.panel_dir / "quality_reference_manifest.csv"
    if panel_protocol["quality_reference_manifest_sha256"] != sha256_file(reference_path):
        raise ValueError("quality reference manifest changed")
    reference_rows = read_csv(reference_path)
    expected_real = len(CATEGORIES) * QUALITY_REFERENCES_PER_CATEGORY
    if len(reference_rows) != expected_real:
        raise ValueError(f"expected {expected_real} real references, got {len(reference_rows)}")
    real_records = [
        {
            "kind": "real",
            "category": row["cell_type"],
            "cell_id": row["cell_id"],
            "image_path": row["image_path"],
            "image_sha256": row["image_sha256"],
        }
        for row in reference_rows
    ]
    for category in CATEGORIES:
        count = sum(row["category"] == category for row in real_records)
        if count != QUALITY_REFERENCES_PER_CATEGORY:
            raise ValueError(f"wrong real-reference count for {category}: {count}")

    generated_records: dict[str, list[dict[str, str]]] = {}
    reference_noise: dict[tuple[int, str, str], str] = {}
    expected_generated = (
        len(CATEGORIES)
        * QUALITY_REFERENCES_PER_CATEGORY
        * len(GENERATION_SEEDS)
    )
    for condition in EXPERIMENT_CONDITIONS:
        records: list[dict[str, str]] = []
        for seed in GENERATION_SEEDS:
            run = args.run_root / condition / f"seed_{seed}"
            generation_complete = read_json(run / "generation_complete.json")
            manifest_path = run / "generation_manifest.csv"
            if generation_complete["generation_manifest_sha256"] != sha256_file(
                manifest_path
            ):
                raise ValueError(f"generation manifest changed: {condition} seed {seed}")
            for row in read_csv(manifest_path):
                key = (seed, row["pair_id"], row["endpoint"])
                if key in reference_noise and reference_noise[key] != row["noise_sha256"]:
                    raise ValueError("raw latent differs across method/CFG conditions")
                reference_noise.setdefault(key, row["noise_sha256"])
                records.append(
                    {
                        "kind": "generated",
                        "condition": condition,
                        "generation_seed": str(seed),
                        "pair_id": row["pair_id"],
                        "endpoint": row["endpoint"],
                        "category": row["cell_type"],
                        "rna_cell_id": row["rna_cell_id"],
                        "image_path": row["output_path"],
                        "image_sha256": row["output_sha256"],
                    }
                )
        if len(records) != expected_generated:
            raise ValueError(f"incomplete generated quality corpus for {condition}")
        generated_records[condition] = records

    if args.verify_image_hashes:
        for row in real_records:
            if row["image_sha256"] and sha256_file(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"real reference changed: {row['image_path']}")
        for condition, records in generated_records.items():
            for row in records:
                if sha256_file(row["image_path"]) != row["image_sha256"]:
                    raise ValueError(f"generated image changed: {condition} {row['image_path']}")

    weights_path = UNI2H_ROOT / "pytorch_model.bin"
    if sha256_file(weights_path) != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")

    import torch

    device = torch.device(args.device)
    extractor = image_core.image_quality.UNI2HFeatureExtractor(device, str(UNI2H_ROOT))
    real_features = extract(
        real_records, extractor, device, args.batch_size, args.num_workers
    )
    generated_features: dict[str, np.ndarray] = {}
    for condition, records in generated_records.items():
        generated_features[condition] = extract(
            records, extractor, device, args.batch_size, args.num_workers
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del extractor

    real_labels = np.asarray([row["category"] for row in real_records])
    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for condition, features in generated_features.items():
        records = generated_records[condition]
        generated_labels = np.asarray([row["category"] for row in records])
        fids: list[float] = []
        kids: list[float] = []
        for category_index, category in enumerate(CATEGORIES):
            real = real_features[real_labels == category]
            fid_values = [
                low_rank_fid(
                    real,
                    features[balanced_generated_indices(records, category, repeat)],
                )
                for repeat in range(args.fid_resamples)
            ]
            generated_category = features[generated_labels == category]
            kid = kid_from_features(
                real,
                generated_category,
                subset_size=QUALITY_REFERENCES_PER_CATEGORY,
                num_subsets=args.kid_subsets,
                seed=42100 + category_index,
            )
            fid_mean = float(np.mean(fid_values))
            kid_mean = float(kid["mean"])
            fids.append(fid_mean)
            kids.append(kid_mean)
            detail.append(
                {
                    "condition": condition,
                    "display_name": EXPERIMENT_CONDITIONS[condition]["display_name"],
                    "category": category,
                    "real_count": len(real),
                    "generated_count_all": len(generated_category),
                    "generated_count_per_fid_resample": len(real),
                    "balanced_uni2h_fid_mean": fid_mean,
                    "balanced_uni2h_fid_resample_std": float(
                        np.std(fid_values, ddof=1)
                    ),
                    "uni2h_kid": kid_mean,
                    "uni2h_kid_subset_std": float(kid["std"]),
                }
            )
        summary.append(
            {
                "condition": condition,
                "display_name": EXPERIMENT_CONDITIONS[condition]["display_name"],
                "conditional_uni2h_fid_macro": float(np.mean(fids)),
                "conditional_uni2h_kid_macro": float(np.mean(kids)),
                "category_count": len(CATEGORIES),
                "real_count_per_category": QUALITY_REFERENCES_PER_CATEGORY,
                "generated_count_per_category": QUALITY_REFERENCES_PER_CATEGORY
                * len(GENERATION_SEEDS),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "quality_by_cell_type.csv", detail)
    atomic_csv(args.output_dir / "quality_summary.csv", summary)
    np.savez_compressed(
        args.output_dir / "full_patch_uni2h_features.npz",
        real=real_features,
        real_cell_type=real_labels,
        **generated_features,
    )
    atomic_json(
        args.output_dir / "evaluation_protocol.json",
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "stage": "conditional_full_patch_uni2h_quality",
            "conditions": list(EXPERIMENT_CONDITIONS),
            "categories": list(CATEGORIES),
            "metric": "per-category balanced empirical UNI2-h FID and polynomial KID, then equal-weight macro average",
            "fid_balance": "64 real and 64 generated per category/repeat; one of eight seeds selected deterministically for each of 64 RNA donors",
            "fid_resamples": args.fid_resamples,
            "kid_subset_size": QUALITY_REFERENCES_PER_CATEGORY,
            "kid_subsets": args.kid_subsets,
            "input_protocol": "complete 256x256 RGB patch resized by UNI2-h to 224x224; no ROI crop, mask, or stencil",
            "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
            "feature_dim": int(real_features.shape[1]),
            "precision": "FP32 UNI2-h inference and float64 FID",
            "all_cross_method_latent_hashes_equal": True,
        },
    )
    outputs = (
        "quality_by_cell_type.csv",
        "quality_summary.csv",
        "full_patch_uni2h_features.npz",
        "evaluation_protocol.json",
    )
    atomic_json(
        completion_path,
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "complete": True,
            "outputs": {
                filename: sha256_file(args.output_dir / filename) for filename in outputs
            },
        },
    )
    print(f"Completed within-type full-patch UNI2-h quality evaluation: {args.output_dir}")


if __name__ == "__main__":
    main()
