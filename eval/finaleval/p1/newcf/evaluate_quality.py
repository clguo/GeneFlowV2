#!/usr/bin/env python3
"""Compute seven-category ROI UNI2-h realism and morphology-direction metrics for CF."""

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

from rectified import geneflowv4_evaluate_image_quality as image_quality
from tqdm import tqdm  # noqa: E402
from eval.finaleval.p1.newrnacontrol.evaluate_quality import extract, low_rank_fid  # noqa: E402
from eval.finaleval.p1.newcf.build_quality_reference import REFERENCE_PER_CATEGORY  # noqa: E402
from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    CONDITIONS,
    FULL_PATCH_EVALUATION,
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
    parser.add_argument("--shard-count", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fid-resamples", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def discover(root: Path, condition: str, shard_count: int, expected_cross_directions: int) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for shard_index in range(shard_count):
        shard = root / condition / f"shard_{shard_index:02d}"
        completion = read_json(shard / "generation_complete.json")
        directions = read_csv(shard / "direction_manifest.csv")
        images = read_csv(shard / "image_manifest.csv")
        if completion["direction_manifest_sha256"] != sha256_file(shard / "direction_manifest.csv"):
            raise ValueError(f"direction manifest changed: {shard}")
        if completion["image_manifest_sha256"] != sha256_file(shard / "image_manifest.csv"):
            raise ValueError(f"image manifest changed: {shard}")
        image_index = {
            (row["pair_id"], row["direction"], row["output_variant"]): row
            for row in images
        }
        for row in directions:
            if row["pair_kind"] != "cross_category":
                continue
            output_variant = "raw_target" if FULL_PATCH_EVALUATION else "roi_residual"
            image = image_index[(row["pair_id"], row["direction"], output_variant)]
            result.append(
                {
                    "kind": "generated",
                    "condition": condition,
                    "pair_id": row["pair_id"],
                    "direction": row["direction"],
                    "source_cell_id": row["rna_a_id"],
                    "target_cell_id": row["rna_b_id"],
                    "source_category": row["rna_a_cell_type"],
                    "target_category": row["rna_b_cell_type"],
                    "image_path": image["path"],
                    "image_sha256": image["sha256"],
                    "anchor_image_path": row["source_image_path"],
                    "anchor_image_sha256": row["source_image_sha256"],
                }
            )
    result.sort(key=lambda row: (row["pair_id"], row["direction"]))
    if len(result) != expected_cross_directions:
        raise ValueError(f"expected {expected_cross_directions} cross-category directions for {condition}")
    return result


def normalize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


def main() -> None:
    args = parse_args()
    complete_path = args.output_dir / "evaluation_complete.json"
    if complete_path.is_file() and not args.overwrite:
        completion = read_json(complete_path)
        for name, digest in completion["outputs"].items():
            if sha256_file(args.output_dir / name) != digest:
                raise ValueError(f"completed CF quality output changed: {name}")
        print(f"Authenticated completed CF quality evaluation: {args.output_dir}")
        return

    pair_protocol = read_json(args.panel_dir / "pair_protocol.json")
    expected_cross_directions = 2 * int(pair_protocol["cross_pair_count"])
    expected_target_directions = expected_cross_directions // len(CATEGORIES)
    records = {
        condition: discover(args.run_root, condition, args.shard_count, expected_cross_directions)
        for condition in CONDITIONS
    }
    identity_fields = (
        "pair_id",
        "direction",
        "source_cell_id",
        "target_cell_id",
        "source_category",
        "target_category",
        "anchor_image_sha256",
    )
    reference_identity = [tuple(row[key] for key in identity_fields) for row in records[next(iter(CONDITIONS))]]
    for condition in CONDITIONS:
        if [tuple(row[key] for key in identity_fields) for row in records[condition]] != reference_identity:
            raise ValueError("CF method/CFG conditions use different directional panels")

    reference_rows = read_csv(args.panel_dir / "quality_reference_manifest.csv")
    if len(reference_rows) != REFERENCE_PER_CATEGORY * len(CATEGORIES):
        raise ValueError("CF quality reference is not the frozen number of real cells per category")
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
    base_records = records[next(iter(CONDITIONS))]
    source_records = [
        {
            "kind": "real",
            "category": row["source_category"],
            "cell_id": row["source_cell_id"],
            "image_path": row["anchor_image_path"],
            "image_sha256": row["anchor_image_sha256"],
        }
        for row in base_records
    ]
    if args.verify_image_hashes:
        for row in real_records + source_records:
            if row["image_sha256"] and sha256_file(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"real quality image changed: {row['image_path']}")
        for condition in CONDITIONS:
            for row in records[condition]:
                if sha256_file(row["image_path"]) != row["image_sha256"]:
                    raise ValueError(f"generated CF image changed: {row['image_path']}")

    weights = UNI2H_ROOT / "pytorch_model.bin"
    if sha256_file(weights) != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")
    import torch

    device = torch.device(args.device)
    extractor = image_quality.UNI2HFeatureExtractor(device, str(UNI2H_ROOT))
    real_features = extract(real_records, extractor, device, args.batch_size, args.num_workers)
    source_features = extract(source_records, extractor, device, args.batch_size, args.num_workers)
    generated_features: dict[str, np.ndarray] = {}
    for condition in CONDITIONS:
        generated_features[condition] = extract(
            records[condition], extractor, device, args.batch_size, args.num_workers
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del extractor

    real_labels = np.asarray([row["category"] for row in real_records])
    source_labels = np.asarray([row["source_category"] for row in base_records])
    target_labels = np.asarray([row["target_category"] for row in base_records])
    real_normalized = normalize(real_features)
    centroids = {
        category: normalize(real_normalized[real_labels == category].mean(axis=0, keepdims=True))[0]
        for category in CATEGORIES
    }
    source_normalized = normalize(source_features)
    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        generated = generated_features[condition]
        generated_normalized = normalize(generated)
        fids, kids = [], []
        for category_index, category in enumerate(CATEGORIES):
            real = real_features[real_labels == category]
            current = generated[target_labels == category]
            if len(current) != expected_target_directions:
                raise ValueError(f"wrong generated target count for {category}")
            fid_values = []
            for repeat in range(args.fid_resamples):
                order = sorted(
                    range(len(real)),
                    key=lambda index: stable_priority(
                        42200 + repeat, "cf_balanced_fid", category, reference_rows[np.flatnonzero(real_labels == category)[index]]["cell_id"]
                    ),
                )
                fid_values.append(low_rank_fid(real[order[: len(current)]], current))
            kid = kid_from_features(
                real,
                current,
                subset_size=args.kid_subset_size,
                num_subsets=args.kid_subsets,
                seed=42300 + category_index,
            )
            fids.append(float(np.mean(fid_values)))
            kids.append(float(kid["mean"]))
            detail.append(
                {
                    "condition": condition,
                    "display_name": CONDITIONS[condition]["display_name"],
                    "target_category": category,
                    "real_count_all": len(real),
                    "balanced_count_per_fid": len(current),
                    "generated_count": len(current),
                    "conditional_uni2h_fid_mean": float(np.mean(fid_values)),
                    "conditional_uni2h_fid_resample_std": float(np.std(fid_values, ddof=1)),
                    "conditional_uni2h_kid": float(kid["mean"]),
                    "conditional_uni2h_kid_subset_std": float(kid["std"]),
                }
            )
        direction_cosines = []
        switch_gains = []
        for index in range(len(base_records)):
            direction = centroids[target_labels[index]] - centroids[source_labels[index]]
            change = generated_normalized[index] - source_normalized[index]
            denominator = np.linalg.norm(direction) * np.linalg.norm(change)
            direction_cosines.append(float(np.dot(direction, change) / denominator) if denominator else 0.0)
            source_to_target = float(np.dot(source_normalized[index], centroids[target_labels[index]]))
            source_to_source = float(np.dot(source_normalized[index], centroids[source_labels[index]]))
            edit_to_target = float(np.dot(generated_normalized[index], centroids[target_labels[index]]))
            edit_to_source = float(np.dot(generated_normalized[index], centroids[source_labels[index]]))
            switch_gains.append((edit_to_target - edit_to_source) - (source_to_target - source_to_source))
        summary.append(
            {
                "condition": condition,
                "display_name": CONDITIONS[condition]["display_name"],
                ("conditional_uni2h_fid_macro" if FULL_PATCH_EVALUATION else "conditional_roi_uni2h_fid_macro"): float(np.mean(fids)),
                ("conditional_uni2h_kid_macro" if FULL_PATCH_EVALUATION else "conditional_roi_uni2h_kid_macro"): float(np.mean(kids)),
                "uni2h_morphology_direction_cosine": float(np.mean(direction_cosines)),
                "uni2h_morphology_direction_positive_rate": float(np.mean(np.asarray(direction_cosines) > 0)),
                "uni2h_centroid_switch_gain": float(np.mean(switch_gains)),
                "uni2h_centroid_switch_positive_rate": float(np.mean(np.asarray(switch_gains) > 0)),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "quality_by_category.csv", detail)
    atomic_csv(args.output_dir / "quality_summary.csv", summary)
    np.savez_compressed(
        args.output_dir / "uni2h_features.npz",
        real=real_features,
        real_category=real_labels,
        source=source_features,
        source_category=source_labels,
        target_category=target_labels,
        **generated_features,
    )
    atomic_json(
        args.output_dir / "evaluation_protocol.json",
        {
            "suite": "p1_seven_category_bidirectional_cf_raw_target_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_bidirectional_cf_v2",
            "stage": "conditional_full_patch_uni2h_quality" if FULL_PATCH_EVALUATION else "conditional_roi_uni2h_quality",
            "conditions": list(CONDITIONS),
            "categories": list(CATEGORIES),
            "output_variant": "raw_target" if FULL_PATCH_EVALUATION else "roi_residual",
            "input_protocol": "complete RGB patches resized to 224x224 by UNI2-h; no ROI crop or mask" if FULL_PATCH_EVALUATION else "zero-context ROI crop",
            "directions": f"all {expected_cross_directions} cross-category A->B/B->A directions; no success filtering",
            "real_reference": f"{REFERENCE_PER_CATEGORY}/category, outer holdout and disjoint from all {pair_protocol['unique_endpoint_count']} CF endpoints",
            "balanced_fid": f"{expected_target_directions} generated and {expected_target_directions} deterministically subsampled real images per category/repeat",
            "fid_resamples": args.fid_resamples,
            "kid_subset_size": args.kid_subset_size,
            "kid_subsets": args.kid_subsets,
            "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
            "feature_dim": int(real_features.shape[1]),
            "precision": "FP32 UNI2-h inference and float64 FID",
        },
    )
    names = (
        "quality_by_category.csv",
        "quality_summary.csv",
        "uni2h_features.npz",
        "evaluation_protocol.json",
    )
    atomic_json(
        complete_path,
        {
            "suite": "p1_seven_category_bidirectional_cf_raw_target_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_bidirectional_cf_v2",
            "complete": True,
            "outputs": {name: sha256_file(args.output_dir / name) for name in names},
        },
    )
    print(f"Completed seven-category CF UNI2-h quality evaluation: {args.output_dir}")


if __name__ == "__main__":
    main()

