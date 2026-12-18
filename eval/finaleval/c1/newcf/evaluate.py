#!/usr/bin/env python3
"""Evaluate one generated five-category counterfactual shard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.cf.smoke_counterfactual import load_inputs  # noqa: E402
from eval.finaleval.c1.newrnacontrol.evaluate_rna import (  # noqa: E402
    category_centroids,
    cosine,
    smooth_l1,
)
from eval.finaleval.c1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    CONDITIONS,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_file,
)
from eval.rna_control_v1.evaluate_rna_control import load_target_z, tensor_from_png  # noqa: E402
from src.he2rna_validator import load_he2rna_validator  # noqa: E402
from src.manifold_counterfactual import global_ssim  # noqa: E402


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=12)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--checkpoint", type=Path, default=EVALUATOR_CHECKPOINT)
    parser.add_argument("--score-batch-size", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")
    if args.score_batch_size < 1:
        parser.error("score-batch-size must be positive")
    return args


def score_full_patch_images(model: Any, images: Any, device: Any, batch_size: int) -> np.ndarray:
    """Run the RGB-only full-patch evaluator without attaching an ROI channel."""
    import torch

    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            current = images[start : start + batch_size, :3].to(
                device, non_blocking=True
            )
            predictions.append(model(current).detach().float().cpu())
    result = torch.cat(predictions, dim=0).numpy()
    if len(result) != len(images) or not np.isfinite(result).all():
        raise ValueError("full-patch evaluator returned invalid predictions")
    return result


def full_patch_image_metrics(source: Any, generated: Any) -> dict[str, float]:
    """Measure preservation/artifacts over every RGB pixel of the complete patch."""
    import torch

    residual = generated[:3].float() - source[:3].float()
    horizontal = residual[:, :, 1:] - residual[:, :, :-1]
    vertical = residual[:, 1:, :] - residual[:, :-1, :]
    return {
        "ssim_to_real_source": global_ssim(generated[:3], source[:3]),
        "rgb_l1_to_real_source": float(residual.abs().mean()),
        "full_patch_high_frequency_residual_l1": float(0.5 * (horizontal.abs().mean() + vertical.abs().mean())),
        "full_patch_residual_total_variation": float(horizontal.square().mean() + vertical.square().mean()),
        "full_patch_residual_l2": float(torch.sqrt(residual.square().mean())),
    }


def main() -> None:
    args = parse_args()
    shard = (args.run_root / args.condition / f"shard_{args.shard_index:02d}").resolve()
    output = shard / "five_category_evaluation"
    completion_path = output / "evaluation_complete.json"
    if completion_path.is_file() and not args.overwrite:
        completion = read_json(completion_path)
        for field, filename in (
            ("per_direction_metrics_sha256", "per_direction_metrics.csv"),
            ("evaluation_protocol_sha256", "evaluation_protocol.json"),
        ):
            if completion.get(field) != sha256_file(output / filename):
                raise ValueError(f"completed CF evaluation changed: {filename}")
        print(f"Authenticated completed CF evaluation: {output}")
        return

    generation_complete_path = shard / "generation_complete.json"
    direction_path = shard / "direction_manifest.csv"
    image_path = shard / "image_manifest.csv"
    generation_protocol_path = shard / "generation_protocol.json"
    for path in (
        generation_complete_path,
        direction_path,
        image_path,
        generation_protocol_path,
        args.checkpoint,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    generation_complete = read_json(generation_complete_path)
    for field, path in (
        ("generation_protocol_sha256", generation_protocol_path),
        ("direction_manifest_sha256", direction_path),
        ("image_manifest_sha256", image_path),
    ):
        if generation_complete[field] != sha256_file(path):
            raise ValueError(f"generated CF shard changed: {path.name}")
    if sha256_file(args.checkpoint) != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("five-category evaluator checkpoint changed")

    directions = read_csv(direction_path)
    images = read_csv(image_path)
    image_index = {
        (row["pair_id"], row["direction"], row["output_variant"]): row
        for row in images
    }
    if len(image_index) != len(images):
        raise ValueError("duplicate CF output image identity")
    if args.verify_image_hashes:
        for row in images:
            if sha256_file(row["path"]) != row["sha256"]:
                raise ValueError(f"generated CF image changed: {row['path']}")
        for row in directions:
            for role in ("source", "target"):
                if sha256_file(row[f"{role}_image_path"]) != row[f"{role}_image_sha256"]:
                    raise ValueError(f"real {role} image changed for {row['pair_id']}")

    pair_protocol = read_json(args.panel_dir / "pair_protocol.json")
    genes = [str(value) for value in pair_protocol["gene_names"]]
    inputs = load_inputs(
        directions,
        genes,
        Path(pair_protocol["adata_path"]),
        Path(pair_protocol["image_paths_manifest"]),
        img_size=256,
        cell_mask_channel=-2,
    )

    import torch

    generated_tensors = {
        variant: torch.stack(
            [
                tensor_from_png(
                    Path(image_index[(row["pair_id"], row["direction"], variant)]["path"]),
                    256,
                )
                for row in directions
            ]
        )
        for variant in ("reconstruction", "raw_target")
    }
    device = torch.device(args.device)
    evaluator, checkpoint = load_he2rna_validator(str(args.checkpoint), device)
    config = dict(checkpoint["model_config"])
    if int(checkpoint.get("training", {}).get("img_channels", -1)) != 3:
        raise ValueError("full-patch CF evaluator must have been trained with RGB-only input")
    if config.get("preprocessing_mode") != "full_patch" or float(config.get("context_fraction", -1)) != 1.0:
        raise ValueError("CF evaluator must use complete RGB full patches")
    evaluator_genes = [str(value) for value in checkpoint["gene_names"]]
    if evaluator_genes != genes:
        raise ValueError("CF panel and evaluator gene orders differ")
    gene_mean = checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    centroids = category_centroids(genes, gene_mean, gene_std)
    target_by_id = load_target_z(
        Path(pair_protocol["adata_path"]),
        list(
            dict.fromkeys(
                cell_id
                for row in directions
                for cell_id in (row["rna_a_id"], row["rna_b_id"])
            )
        ),
        genes,
        gene_mean,
        gene_std,
    )
    source_prediction = score_full_patch_images(
        evaluator,
        inputs["source_images"],
        device,
        args.score_batch_size,
    )
    scored = {
        variant: score_full_patch_images(
            evaluator,
            generated_tensors[variant],
            device,
            args.score_batch_size,
        )
        for variant in ("raw_target",)
    }
    category_index = {category: index for index, category in enumerate(CATEGORIES)}
    rows: list[dict[str, Any]] = []
    for index, direction in enumerate(directions):
        source_rna = target_by_id[direction["rna_a_id"]]
        target_rna = target_by_id[direction["rna_b_id"]]
        source_category = category_index[direction["rna_a_cell_type"]]
        target_category = category_index[direction["rna_b_cell_type"]]
        source = source_prediction[index]
        source_distances = smooth_l1(source[None, None, :], centroids[None, :, :])[0]
        reconstruction_metrics = full_patch_image_metrics(
            inputs["source_images"][index],
            generated_tensors["reconstruction"][index],
        )
        for variant in ("raw_target",):
            current = scored[variant][index]
            current_distances = smooth_l1(current[None, None, :], centroids[None, :, :])[0]
            image_metrics = full_patch_image_metrics(
                inputs["source_images"][index],
                generated_tensors[variant][index],
            )
            rows.append(
                {
                    "condition": args.condition,
                    "pair_id": direction["pair_id"],
                    "pair_kind": direction["pair_kind"],
                    "category_pair": direction["category_pair"],
                    "spatial_block": direction["spatial_block"],
                    "direction": direction["direction"],
                    "source_cell_id": direction["rna_a_id"],
                    "target_cell_id": direction["rna_b_id"],
                    "source_cell_type": direction["rna_a_cell_type"],
                    "target_cell_type": direction["rna_b_cell_type"],
                    "output_variant": variant,
                    "category_switch_margin": float(
                        0.5
                        * (
                            source_distances[target_category]
                            + current_distances[source_category]
                            - source_distances[source_category]
                            - current_distances[target_category]
                        )
                    ),
                    "target_centroid_margin_after": float(
                        current_distances[source_category] - current_distances[target_category]
                    ),
                    "exact_profile_switch_margin": float(
                        0.5
                        * (
                            smooth_l1(source[None], target_rna[None])[0]
                            + smooth_l1(current[None], source_rna[None])[0]
                            - smooth_l1(source[None], source_rna[None])[0]
                            - smooth_l1(current[None], target_rna[None])[0]
                        )
                    ),
                    "target_profile_distance_gain": float(
                        smooth_l1(source[None], target_rna[None])[0]
                        - smooth_l1(current[None], target_rna[None])[0]
                    ),
                    "rna_direction_cosine": cosine(
                        current - source, target_rna - source_rna
                    ),
                    "target_category_top1": int(np.argmin(current_distances) == target_category),
                    "source_category_top1_before": int(np.argmin(source_distances) == source_category),
                    "reconstruction_rgb_l1": reconstruction_metrics["rgb_l1_to_real_source"],
                    "reconstruction_ssim": reconstruction_metrics["ssim_to_real_source"],
                    **image_metrics,
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "per_direction_metrics.csv", rows)
    protocol = {
        "suite": "c1_five_category_bidirectional_cf_v2",
        "stage": "counterfactual_evaluation",
        "condition": args.condition,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "categories": list(CATEGORIES),
        "primary_output_variant": "raw_target",
        "diagnostic_output_variants": [],
        "primary_target_endpoint": "category switch margin from real source to edit",
        "secondary_target_endpoints": [
            "exact profile switch margin",
            "target profile distance gain",
            "RNA direction cosine",
            "target category Top-1",
        ],
        "preservation_endpoints": [
            "reconstruction RGB L1 and SSIM",
            "edit full-patch RGB L1 and SSIM",
            "full-patch high-frequency residual L1",
            "full-patch residual total variation and L2",
        ],
        "evaluator_checkpoint": str(args.checkpoint.resolve()),
        "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
        "evaluator_precision": "FP32",
        "evaluator_input": "complete 256x256 RGB patch; no ROI crop, mask, or stencil",
        "evaluator_preprocessing_mode": "full_patch",
        "category_centroid_source": "outer-train true RNA only",
        "generation_protocol_sha256": sha256_file(generation_protocol_path),
        "direction_manifest_sha256": sha256_file(direction_path),
        "metric_row_count": len(rows),
    }
    atomic_json(output / "evaluation_protocol.json", protocol)
    completion = {
        "suite": "c1_five_category_bidirectional_cf_v2",
        "condition": args.condition,
        "shard_index": args.shard_index,
        "metric_row_count": len(rows),
        "per_direction_metrics_sha256": sha256_file(output / "per_direction_metrics.csv"),
        "evaluation_protocol_sha256": sha256_file(output / "evaluation_protocol.json"),
    }
    atomic_json(completion_path, completion)
    print(f"Completed CF evaluation {args.condition} shard {args.shard_index}: {output}")


if __name__ == "__main__":
    main()

