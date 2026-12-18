#!/usr/bin/env python3
"""Evaluate new-split CF edits with full-patch UNI2-h and preservation metrics."""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = Path(__file__).resolve().parent
RNA_CONTROL = HERE.parent / "newrnacontrol"
for value in (PROJECT_ROOT, RNA_CONTROL):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from eval.finaleval.c1 import finaleval_core as image_core  # noqa: E402
from model_runtime import load_sharded_rgb  # noqa: E402
from protocol import (  # noqa: E402
    CATEGORIES,
    CONDITIONS,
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
from src.manifold_counterfactual import global_ssim  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), default="geneflow_cfg1")
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument(
        "--real-reference-manifest",
        type=Path,
        default=RNA_CONTROL / "results/panel/real_reference_manifest.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/quality")
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fid-resamples", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.shard_count, args.batch_size, args.fid_resamples, args.kid_subsets) < 1:
        parser.error("evaluation settings must be positive")
    return args


def low_rank_fid(real_features: np.ndarray, generated_features: np.ndarray) -> float:
    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.shape != generated.shape or real.ndim != 2 or len(real) < 2:
        raise ValueError("balanced FID requires equal [N,D] arrays")
    real_mean, generated_mean = real.mean(0), generated.mean(0)
    real_centered = (real - real_mean) / math.sqrt(len(real) - 1)
    generated_centered = (generated - generated_mean) / math.sqrt(len(generated) - 1)
    cross_trace = float(
        np.linalg.svd(real_centered @ generated_centered.T, compute_uv=False).sum()
    )
    return max(
        float(np.sum((real_mean - generated_mean) ** 2))
        + float(np.sum(real_centered**2))
        + float(np.sum(generated_centered**2))
        - 2.0 * cross_trace,
        0.0,
    )


def normalize(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


def png_tensor(path: str | Path):
    import torch
    from PIL import Image

    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    if array.shape != (256, 256, 3):
        raise ValueError(f"wrong generated image geometry: {path}")
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)


def extract(
    records: list[dict[str, str]], extractor: Any, device: Any,
    batch_size: int, workers: int,
) -> np.ndarray:
    from torch.utils.data import DataLoader, Dataset

    class FullPatchDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> Mapping[str, Any]:
            row = records[index]
            if row["kind"] == "real":
                rgb = load_sharded_rgb(row["image_shard"], int(row["shard_row"]))
            else:
                rgb = png_tensor(row["image_path"])
            return {"index": index, "image": rgb}

    result: np.ndarray | None = None
    loader = DataLoader(
        FullPatchDataset(), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    for batch in image_core.tqdm(loader, desc=records[0]["kind"], unit="image"):
        indices = batch["index"].numpy()
        values = extractor(batch["image"].to(device, non_blocking=True))
        values = values.detach().float().cpu().numpy()
        if result is None:
            result = np.empty((len(records), values.shape[1]), dtype=np.float32)
        result[indices] = values
    if result is None or not np.isfinite(result).all():
        raise ValueError("UNI2-h extraction returned no finite features")
    return result


def pixel_metrics(source: Any, generated: Any, prefix: str) -> dict[str, float]:
    residual = generated[:3].float() - source[:3].float()
    horizontal = residual[:, :, 1:] - residual[:, :, :-1]
    vertical = residual[:, 1:, :] - residual[:, :-1, :]
    return {
        f"{prefix}_ssim_to_source": global_ssim(generated[:3], source[:3]),
        f"{prefix}_rgb_l1_to_source": float(residual.abs().mean()),
        f"{prefix}_high_frequency_residual_l1": float(
            0.5 * (horizontal.abs().mean() + vertical.abs().mean())
        ),
        f"{prefix}_residual_l2": float(np.sqrt(float(residual.square().mean()))),
    }


def main() -> None:
    args = parse_args()
    complete_path = args.output_dir / "evaluation_complete.json"
    if complete_path.is_file() and not args.overwrite:
        completion = read_json(complete_path)
        for name, digest in completion["outputs"].items():
            if sha256_file(args.output_dir / name) != digest:
                raise ValueError(f"completed output changed: {name}")
        print(f"Authenticated completed CF quality evaluation: {args.output_dir}")
        return

    panel_path = args.panel_dir / "pair_protocol.json"
    panel = read_json(panel_path)
    categories = tuple(str(value) for value in panel.get("categories", ()))
    if (
        len(categories) < 2
        or categories != tuple(category for category in CATEGORIES if category in categories)
    ):
        raise ValueError("CF panel categories are not an ordered subset of the frozen organs")
    expected_directions = int(panel["direction_count"])

    directions: list[dict[str, str]] = []
    image_index: dict[tuple[str, str, str], dict[str, str]] = {}
    for shard_index in range(args.shard_count):
        shard = args.run_root / args.condition / f"shard_{shard_index:02d}"
        completion = read_json(shard / "generation_complete.json")
        direction_path = shard / "direction_manifest.csv"
        image_path = shard / "image_manifest.csv"
        if completion["direction_manifest_sha256"] != sha256_file(direction_path):
            raise ValueError(f"direction manifest changed: {shard}")
        if completion["image_manifest_sha256"] != sha256_file(image_path):
            raise ValueError(f"image manifest changed: {shard}")
        directions.extend(read_csv(direction_path))
        for row in read_csv(image_path):
            key = (row["pair_id"], row["direction"], row["output_variant"])
            if key in image_index:
                raise ValueError(f"duplicate CF image key: {key}")
            image_index[key] = row
    directions.sort(key=lambda row: (int(row["pair_rank"]), row["direction"]))
    if len(directions) != expected_directions or len(image_index) != 2 * expected_directions:
        raise ValueError("incomplete new-split CF corpus")
    if args.verify_image_hashes:
        for row in image_index.values():
            if sha256_file(row["path"]) != row["sha256"]:
                raise ValueError(f"generated CF image changed: {row['path']}")

    reference_rows = read_csv(args.real_reference_manifest)
    real_records = [
        {
            "kind": "real", "category": row["category"],
            "pair_id": row["pair_id"], "image_shard": row["image_shard"],
            "shard_row": row["shard_row"], "image_sha256": row["image_sha256"],
        }
        for row in reference_rows
        if row["category"] in categories
    ]
    source_records = [
        {
            "kind": "real", "category": row["rna_a_category"],
            "pair_id": row["rna_a_id"], "image_shard": row["source_a_image_shard"],
            "shard_row": row["source_a_shard_row"],
            "image_sha256": row["source_a_image_sha256"],
        }
        for row in directions
    ]
    reconstruction_records = [
        {
            "kind": "reconstruction",
            "image_path": image_index[(row["pair_id"], row["direction"], "reconstruction")]["path"],
        }
        for row in directions
    ]
    edit_records = [
        {
            "kind": "raw_target",
            "image_path": image_index[(row["pair_id"], row["direction"], "raw_target")]["path"],
        }
        for row in directions
    ]

    weights = UNI2H_ROOT / "pytorch_model.bin"
    if sha256_file(weights) != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")
    import torch

    device = torch.device(args.device)
    extractor = image_core.image_quality.UNI2HFeatureExtractor(device, str(UNI2H_ROOT))
    real_features = extract(real_records, extractor, device, args.batch_size, args.num_workers)
    source_features = extract(source_records, extractor, device, args.batch_size, args.num_workers)
    reconstruction_features = extract(
        reconstruction_records, extractor, device, args.batch_size, args.num_workers
    )
    edit_features = extract(edit_records, extractor, device, args.batch_size, args.num_workers)
    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    real_labels = np.asarray([row["category"] for row in real_records])
    source_labels = np.asarray([row["rna_a_category"] for row in directions])
    target_labels = np.asarray([row["rna_b_category"] for row in directions])
    cross_mask = np.asarray([row["pair_kind"] == "cross_organ" for row in directions])
    real_normalized = normalize(real_features)
    source_normalized = normalize(source_features)
    reconstruction_normalized = normalize(reconstruction_features)
    edit_normalized = normalize(edit_features)
    centroids = {
        category: normalize(real_normalized[real_labels == category].mean(0, keepdims=True))[0]
        for category in categories
    }

    quality_rows: list[dict[str, Any]] = []
    fid_macro: list[float] = []
    kid_macro: list[float] = []
    expected_target_directions = int(panel["cross_pairs_per_unordered_organ_pair"]) * (
        len(categories) - 1
    )
    for category_index, category in enumerate(categories):
        real = real_features[real_labels == category]
        current = edit_features[cross_mask & (target_labels == category)]
        if len(current) != expected_target_directions:
            raise ValueError(
                f"expected {expected_target_directions} cross-organ directions "
                f"targeting {category}, found {len(current)}"
            )
        balanced_count = min(len(real), len(current))
        if balanced_count < 2:
            raise ValueError(f"insufficient balanced UNI2-h samples for {category}")
        fid_values = []
        real_ids = [row["pair_id"] for row in real_records if row["category"] == category]
        for repeat in range(args.fid_resamples):
            real_order = sorted(
                range(len(real)),
                key=lambda index: stable_priority(
                    42200 + repeat, "cf_fid", category, real_ids[index]
                ),
            )
            generated_order = sorted(
                range(len(current)),
                key=lambda index: stable_priority(
                    42200 + repeat, "cf_fid_generated", category, index
                ),
            )
            fid_values.append(
                low_rank_fid(
                    real[real_order[:balanced_count]],
                    current[generated_order[:balanced_count]],
                )
            )
        kid = kid_from_features(
            real, current, subset_size=balanced_count, num_subsets=args.kid_subsets,
            seed=42300 + category_index,
        )
        fid_macro.append(float(np.mean(fid_values)))
        kid_macro.append(float(kid["mean"]))
        quality_rows.append(
            {
                "condition": args.condition,
                "target_category": category,
                "real_count_all": len(real),
                "balanced_count_per_fid": balanced_count,
                "generated_count": len(current),
                "conditional_uni2h_fid_mean": float(np.mean(fid_values)),
                "conditional_uni2h_fid_resample_std": float(np.std(fid_values, ddof=1)),
                "conditional_uni2h_kid": float(kid["mean"]),
                "conditional_uni2h_kid_subset_std": float(kid["std"]),
            }
        )

    metric_rows: list[dict[str, Any]] = []
    for index, row in enumerate(directions):
        source_category = row["rna_a_category"]
        target_category = row["rna_b_category"]
        target_direction = centroids[target_category] - centroids[source_category]
        observed_direction = edit_normalized[index] - source_normalized[index]
        denominator = float(np.linalg.norm(target_direction) * np.linalg.norm(observed_direction))
        target_before = float(source_normalized[index] @ centroids[target_category])
        target_after = float(edit_normalized[index] @ centroids[target_category])
        source_before = float(source_normalized[index] @ centroids[source_category])
        source_after = float(edit_normalized[index] @ centroids[source_category])
        source_image = load_sharded_rgb(row["source_a_image_shard"], int(row["source_a_shard_row"]))
        reconstruction = png_tensor(
            image_index[(row["pair_id"], row["direction"], "reconstruction")]["path"]
        )
        edit = png_tensor(
            image_index[(row["pair_id"], row["direction"], "raw_target")]["path"]
        )
        metric_rows.append(
            {
                "condition": args.condition,
                "pair_id": row["pair_id"],
                "pair_kind": row["pair_kind"],
                "direction": row["direction"],
                "source_category": source_category,
                "target_category": target_category,
                "morphology_direction_cosine": (
                    float(np.dot(observed_direction, target_direction) / denominator)
                    if denominator else 0.0
                ),
                "target_centroid_cosine_gain": target_after - target_before,
                "target_vs_source_centroid_margin_after": target_after - source_after,
                "target_vs_source_centroid_margin_gain": (
                    target_after - source_after - target_before + source_before
                ),
                "edit_source_uni2h_distance": float(
                    np.linalg.norm(edit_normalized[index] - source_normalized[index])
                ),
                "reconstruction_source_uni2h_distance": float(
                    np.linalg.norm(reconstruction_normalized[index] - source_normalized[index])
                ),
                **pixel_metrics(source_image, reconstruction, "reconstruction"),
                **pixel_metrics(source_image, edit, "edit"),
            }
        )

    cross_rows = [row for row in metric_rows if row["pair_kind"] == "cross_organ"]
    within_rows = [row for row in metric_rows if row["pair_kind"] == "within_organ"]
    summary = {
        "condition": args.condition,
        "cross_direction_count": len(cross_rows),
        "within_direction_count": len(within_rows),
        "conditional_uni2h_fid_macro": float(np.mean(fid_macro)),
        "conditional_uni2h_kid_macro": float(np.mean(kid_macro)),
        "cross_morphology_direction_cosine": float(np.mean([row["morphology_direction_cosine"] for row in cross_rows])),
        "cross_target_centroid_cosine_gain": float(np.mean([row["target_centroid_cosine_gain"] for row in cross_rows])),
        "cross_target_vs_source_centroid_margin_gain": float(np.mean([row["target_vs_source_centroid_margin_gain"] for row in cross_rows])),
        "cross_edit_source_uni2h_distance": float(np.mean([row["edit_source_uni2h_distance"] for row in cross_rows])),
        "within_edit_source_uni2h_distance": float(np.mean([row["edit_source_uni2h_distance"] for row in within_rows])),
        "reconstruction_source_uni2h_distance": float(np.mean([row["reconstruction_source_uni2h_distance"] for row in metric_rows])),
        "reconstruction_rgb_l1_to_source": float(np.mean([row["reconstruction_rgb_l1_to_source"] for row in metric_rows])),
        "reconstruction_ssim_to_source": float(np.mean([row["reconstruction_ssim_to_source"] for row in metric_rows])),
        "cross_edit_rgb_l1_to_source": float(np.mean([row["edit_rgb_l1_to_source"] for row in cross_rows])),
        "cross_edit_ssim_to_source": float(np.mean([row["edit_ssim_to_source"] for row in cross_rows])),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "quality_by_target_organ.csv", quality_rows)
    atomic_csv(args.output_dir / "per_direction_metrics.csv", metric_rows)
    atomic_csv(args.output_dir / "quality_summary.csv", [summary])
    np.savez_compressed(
        args.output_dir / "uni2h_features.npz",
        real=real_features, source=source_features,
        reconstruction=reconstruction_features, edit=edit_features,
        source_category=source_labels, target_category=target_labels,
    )
    atomic_json(
        args.output_dir / "evaluation_protocol.json",
        {
            "suite": panel["suite"],
            "stage": "continuous_full_patch_uni2h_counterfactual_evaluation",
            "condition": args.condition,
            "categories": list(categories),
            "outer_split_manifest_sha256": panel["outer_split_manifest_sha256"],
            "pair_protocol_sha256": sha256_file(panel_path),
            "primary_endpoints": [
                "morphology direction cosine", "target centroid cosine gain",
                "target-versus-source centroid margin gain",
            ],
            "specificity_control": "within-organ exact-profile edits are reported separately",
            "preservation_endpoints": "reconstruction RGB L1/SSIM/full-patch residuals and UNI2-h distance",
            "quality_metric": "target-organ conditional balanced UNI2-h FID/KID",
            "target_real_image_status": "unpaired organ-conditional reference; no pixel-level paired target claim",
            "input_protocol": "complete 256x256 RGB patch resized by UNI2-h; no ROI crop, mask, or stencil",
            "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
            "feature_dim": int(real_features.shape[1]),
            "real_reference_manifest_sha256": sha256_file(args.real_reference_manifest),
        },
    )
    names = (
        "quality_by_target_organ.csv", "per_direction_metrics.csv",
        "quality_summary.csv", "uni2h_features.npz", "evaluation_protocol.json",
    )
    atomic_json(
        complete_path,
        {
            "suite": panel["suite"],
            "status": "complete",
            "condition": args.condition,
            "outputs": {name: sha256_file(args.output_dir / name) for name in names},
        },
    )
    print(f"Completed new-split CF UNI2-h evaluation: {summary}")


if __name__ == "__main__":
    main()
