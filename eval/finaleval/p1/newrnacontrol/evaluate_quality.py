#!/usr/bin/env python3
"""Compute balanced seven-category ROI UNI2-h FID/KID for all RNA-control runs."""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rectified import geneflowv4_evaluate_image_quality as image_quality
from tqdm import tqdm  # noqa: E402
from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    CONDITIONS,
    FULL_PATCH_EVALUATION,
    GENERATION_SEEDS,
    REAL_REFERENCES_PER_CATEGORY,
    RNA_DONORS_PER_CATEGORY,
    UNI2H_ROOT,
    UNI2H_WEIGHTS_SHA256,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_file,
    stable_priority,
)
from eval.evaluate_generated_he2rna_cycle import (  # noqa: E402
    load_generated_rgb,
    real_rgb_from_tiff,
)
from src.generation_evaluation import kid_from_features  # noqa: E402
from src.he2rna_validator import load_cell_mask, prepare_roi_crop_rgb  # noqa: E402


HERE = Path(__file__).resolve().parent
MASK_THRESHOLD = 0.5
MASK_DILATION = 7
CONTEXT_FRACTION = 0.0
CROP_PADDING = 4
OUTPUT_SIZE = (224, 224)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/quality")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fid-resamples", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(
        args.batch_size,
        args.fid_resamples,
        args.kid_subset_size,
        args.kid_subsets,
    ) < 1 or args.num_workers < 0:
        parser.error("invalid quality-evaluation settings")
    return args


def low_rank_fid(real_features: np.ndarray, generated_features: np.ndarray) -> float:
    """Exact empirical plug-in FID evaluated in sample space."""

    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1]:
        raise ValueError("FID arrays must have compatible [N,D] shapes")
    if len(real) != len(generated) or len(real) < 2:
        raise ValueError("balanced FID requires equal sample counts >=2")
    real_mean, generated_mean = real.mean(axis=0), generated.mean(axis=0)
    real_centered = (real - real_mean) / math.sqrt(len(real) - 1)
    generated_centered = (generated - generated_mean) / math.sqrt(len(generated) - 1)
    covariance_cross_trace = float(
        np.linalg.svd(real_centered @ generated_centered.T, compute_uv=False).sum()
    )
    value = (
        float(np.sum((real_mean - generated_mean) ** 2))
        + float(np.sum(real_centered**2))
        + float(np.sum(generated_centered**2))
        - 2.0 * covariance_cross_trace
    )
    return max(value, 0.0)


def crop(batch: Any) -> Any:
    result, _ = prepare_roi_crop_rgb(
        batch,
        mask_threshold=MASK_THRESHOLD,
        mask_dilation=MASK_DILATION,
        context_fraction=CONTEXT_FRACTION,
        crop_padding=CROP_PADDING,
        output_size=OUTPUT_SIZE,
    )
    return result


def extract(
    records: list[dict[str, str]],
    extractor: Any,
    device: Any,
    batch_size: int,
    workers: int,
) -> np.ndarray:
    import tifffile
    import torch
    from torch.utils.data import DataLoader, Dataset

    class ImageDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> Mapping[str, Any]:
            row = records[index]
            if row["kind"] == "real":
                array = tifffile.imread(row["image_path"])
                rgb = real_rgb_from_tiff(array, 256)
                if FULL_PATCH_EVALUATION:
                    return {"index": index, "image": rgb}
                mask = load_cell_mask(array, img_size=256, cell_mask_channel=-2)
            else:
                rgb = load_generated_rgb(Path(row["image_path"]), 256)
                if FULL_PATCH_EVALUATION:
                    return {"index": index, "image": rgb}
                mask = load_cell_mask(
                    row["anchor_image_path"], img_size=256, cell_mask_channel=-2
                )
            return {"index": index, "image": torch.cat((rgb, mask), dim=0)}

    result: np.ndarray | None = None
    loader = DataLoader(
        ImageDataset(),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    for batch in tqdm(loader, desc=records[0]["kind"], unit="image"):
        indices = batch["index"].numpy()
        images = batch["image"].to(device, non_blocking=True)
        values = extractor(images if FULL_PATCH_EVALUATION else crop(images))
        values = values.detach().float().cpu().numpy()
        if result is None:
            result = np.empty((len(records), values.shape[1]), dtype=np.float32)
        result[indices] = values
    if result is None or not np.isfinite(result).all():
        raise ValueError("UNI2-h feature extraction returned no finite features")
    return result


def generated_balanced_indices(
    records: list[dict[str, str]], category: str, repeat: int
) -> np.ndarray:
    """Select an equal seed subset per donor to match the frozen real-reference N."""

    if REAL_REFERENCES_PER_CATEGORY % RNA_DONORS_PER_CATEGORY:
        raise ValueError("real-reference count must be divisible by RNA donor count")
    seeds_per_donor = REAL_REFERENCES_PER_CATEGORY // RNA_DONORS_PER_CATEGORY
    if seeds_per_donor > len(GENERATION_SEEDS):
        raise ValueError("not enough generation seeds for balanced FID")
    by_donor: dict[str, list[int]] = {}
    for index, row in enumerate(records):
        if row["category"] == category:
            by_donor.setdefault(row["rna_cell_id"], []).append(index)
    if len(by_donor) != RNA_DONORS_PER_CATEGORY or any(len(values) != len(GENERATION_SEEDS) for values in by_donor.values()):
        raise ValueError(f"{category} does not have the frozen donors x seeds")
    selected: list[int] = []
    for donor, values in sorted(by_donor.items()):
        values.sort(
            key=lambda index: stable_priority(
                42020 + repeat,
                "balanced_fid",
                category,
                donor,
                records[index]["generation_seed"],
            )
        )
        selected.extend(values[:seeds_per_donor])
    if len(selected) != REAL_REFERENCES_PER_CATEGORY:
        raise AssertionError("balanced generated FID subset is not the real-reference count")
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
    panel_rows = read_csv(args.panel_dir / "rna_panel_manifest.csv")
    real_rows = read_csv(args.panel_dir / "real_reference_manifest.csv")
    panel_by_key = {(row["panel_id"], row["category"]): row for row in panel_rows}
    if len(real_rows) != REAL_REFERENCES_PER_CATEGORY * len(CATEGORIES):
        raise ValueError("real reference manifest is not the real-reference count images per category")

    real_records = [
        {
            "kind": "real",
            "category": row["cell_type"],
            "cell_id": row["cell_id"],
            "image_path": row["image_path"],
            "image_sha256": row["image_sha256"],
        }
        for row in real_rows
    ]
    generated_records: dict[str, list[dict[str, str]]] = {}
    reference_noise: dict[tuple[int, str, str], str] = {}
    for condition in CONDITIONS:
        records: list[dict[str, str]] = []
        for seed in GENERATION_SEEDS:
            run = args.run_root / condition / f"seed_{seed}"
            completion = read_json(run / "generation_complete.json")
            manifest_path = run / "generation_manifest.csv"
            if completion["generation_manifest_sha256"] != sha256_file(manifest_path):
                raise ValueError(f"generation manifest changed: {condition} seed {seed}")
            manifest = read_csv(manifest_path)
            for row in manifest:
                key = (seed, row["panel_id"], row["category"])
                if key in reference_noise and reference_noise[key] != row["noise_sha256"]:
                    raise ValueError("raw latent differs across compared method/CFG conditions")
                reference_noise.setdefault(key, row["noise_sha256"])
                panel = panel_by_key[(row["panel_id"], row["category"])]
                records.append(
                    {
                        "kind": "generated",
                        "condition": condition,
                        "generation_seed": str(seed),
                        "panel_id": row["panel_id"],
                        "category": row["category"],
                        "rna_cell_id": row["rna_cell_id"],
                        "image_path": row["output_path"],
                        "image_sha256": row["output_sha256"],
                        "anchor_image_path": panel["anchor_image_path"],
                        "anchor_image_sha256": panel["anchor_image_sha256"],
                    }
                )
        if len(records) != RNA_DONORS_PER_CATEGORY * len(CATEGORIES) * len(GENERATION_SEEDS):
            raise ValueError(f"incomplete generated quality corpus for {condition}")
        generated_records[condition] = records

    if args.verify_image_hashes:
        for row in real_records:
            if row["image_sha256"] and sha256_file(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"real reference changed: {row['image_path']}")
        checked_anchors: set[str] = set()
        for condition, records in generated_records.items():
            for row in records:
                if sha256_file(row["image_path"]) != row["image_sha256"]:
                    raise ValueError(f"generated image changed: {condition} {row['image_path']}")
                if row["anchor_image_path"] not in checked_anchors:
                    if row["anchor_image_sha256"] and sha256_file(row["anchor_image_path"]) != row["anchor_image_sha256"]:
                        raise ValueError(f"anchor image changed: {row['anchor_image_path']}")
                    checked_anchors.add(row["anchor_image_path"])

    weights_path = UNI2H_ROOT / "pytorch_model.bin"
    if sha256_file(weights_path) != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")
    import torch

    device = torch.device(args.device)
    extractor = image_quality.UNI2HFeatureExtractor(device, str(UNI2H_ROOT))
    real_features = extract(real_records, extractor, device, args.batch_size, args.num_workers)
    generated_features: dict[str, np.ndarray] = {}
    for condition, records in generated_records.items():
        generated_features[condition] = extract(
            records, extractor, device, args.batch_size, args.num_workers
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del extractor

    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    real_labels = np.asarray([row["category"] for row in real_records])
    for condition, features in generated_features.items():
        fids, kids = [], []
        records = generated_records[condition]
        for category_index, category in enumerate(CATEGORIES):
            real = real_features[real_labels == category]
            fid_values = [
                low_rank_fid(
                    real,
                    features[generated_balanced_indices(records, category, repeat)],
                )
                for repeat in range(args.fid_resamples)
            ]
            generated_category = features[
                np.asarray([row["category"] == category for row in records], dtype=bool)
            ]
            kid = kid_from_features(
                real,
                generated_category,
                subset_size=args.kid_subset_size,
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
                    "display_name": CONDITIONS[condition]["display_name"],
                    "category": category,
                    "real_count": len(real),
                    "generated_count_all": len(generated_category),
                    "generated_count_per_fid_resample": len(real),
                    "balanced_uni2h_fid_mean": fid_mean,
                    "balanced_uni2h_fid_resample_std": float(np.std(fid_values, ddof=1)),
                    "uni2h_kid": kid_mean,
                    "uni2h_kid_subset_std": float(kid["std"]),
                }
            )
        summary.append(
            {
                "condition": condition,
                "display_name": CONDITIONS[condition]["display_name"],
                "conditional_uni2h_fid_macro": float(np.mean(fids)),
                "conditional_uni2h_kid_macro": float(np.mean(kids)),
                "category_count": len(CATEGORIES),
                "real_count_per_category": REAL_REFERENCES_PER_CATEGORY,
                "generated_count_per_category": RNA_DONORS_PER_CATEGORY * len(GENERATION_SEEDS),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "quality_by_category.csv", detail)
    atomic_csv(args.output_dir / "quality_summary.csv", summary)
    np.savez_compressed(
        args.output_dir / "uni2h_features.npz",
        real=real_features,
        real_category=real_labels,
        **{condition: value for condition, value in generated_features.items()},
    )
    protocol = {
        "suite": "p1_seven_category_rna_control_full_patch_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_rna_control_v2",
        "stage": "conditional_full_patch_uni2h_quality" if FULL_PATCH_EVALUATION else "conditional_roi_uni2h_quality",
        "conditions": list(CONDITIONS),
        "categories": list(CATEGORIES),
        "metric": "per-category empirical UNI2-h FID and polynomial KID, then equal-weight macro average",
        "fid_balance": f"for every category/repeat, {REAL_REFERENCES_PER_CATEGORY} real and generated; generated subset contains {REAL_REFERENCES_PER_CATEGORY // RNA_DONORS_PER_CATEGORY} of {len(GENERATION_SEEDS)} seeds for each of {RNA_DONORS_PER_CATEGORY} RNA donors",
        "fid_resamples": args.fid_resamples,
        "kid_subset_size": args.kid_subset_size,
        "kid_subsets": args.kid_subsets,
        "input_protocol": "complete RGB patches resized to 224x224 by UNI2-h; no ROI crop or mask" if FULL_PATCH_EVALUATION else "zero-context ROI crop",
        "roi": None if FULL_PATCH_EVALUATION else {
            "generated_mask": "independent outer-train anchor shared within seven-way panel",
            "real_mask": "reference cell own appended mask channel -2",
            "mask_threshold": MASK_THRESHOLD,
            "mask_dilation": MASK_DILATION,
            "context_fraction": CONTEXT_FRACTION,
            "crop_padding": CROP_PADDING,
            "output_size": list(OUTPUT_SIZE),
        },
        "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
        "feature_dim": int(real_features.shape[1]),
        "precision": "FP32 UNI2-h inference and float64 FID",
        "all_cross_method_latent_hashes_equal": True,
    }
    atomic_json(args.output_dir / "evaluation_protocol.json", protocol)
    filenames = (
        "quality_by_category.csv",
        "quality_summary.csv",
        "uni2h_features.npz",
        "evaluation_protocol.json",
    )
    atomic_json(
        completion_path,
        {
            "suite": "p1_seven_category_rna_control_full_patch_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_rna_control_v2",
            "complete": True,
            "outputs": {name: sha256_file(args.output_dir / name) for name in filenames},
        },
    )
    print(f"Completed seven-category UNI2-h quality evaluation: {args.output_dir}")


if __name__ == "__main__":
    main()

