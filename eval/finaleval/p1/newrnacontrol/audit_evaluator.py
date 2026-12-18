#!/usr/bin/env python3
"""Audit the frozen seven-category H&E-to-RNA readout on a disjoint balanced set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluate_generated_he2rna_cycle import real_rgb_from_tiff  # noqa: E402
from eval.finaleval.p1.newrnacontrol.evaluate_rna import category_centroids  # noqa: E402
from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    EVALUATOR_AUDIT_PER_CATEGORY,
    EXPECTED_GENE_COUNT,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EVALUATOR_METRICS,
    FULL_PATCH_EVALUATION,
    OUTER_SPLIT_MANIFEST_SHA256,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_file,
)
from eval.rna_control_v1.evaluate_rna_control import infer  # noqa: E402
from src.he2rna_validator import load_cell_mask, load_he2rna_validator  # noqa: E402

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/evaluator_audit")
    parser.add_argument("--checkpoint", type=Path, default=EVALUATOR_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    completion_path = args.output_dir / "audit_complete.json"
    if completion_path.is_file() and not args.overwrite:
        completion = read_json(completion_path)
        for field, filename in (("audit_sha256", "audit.json"), ("per_category_sha256", "per_category.csv")):
            if completion[field] != sha256_file(args.output_dir / filename):
                raise ValueError(f"completed evaluator audit changed: {filename}")
        print(f"Authenticated completed evaluator audit: {args.output_dir}")
        return
    if sha256_file(args.checkpoint) != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("seven-category evaluator checkpoint changed")
    manifest_path = args.panel_dir / "evaluator_audit_manifest.csv"
    rows = read_csv(manifest_path)
    if len(rows) != EVALUATOR_AUDIT_PER_CATEGORY * len(CATEGORIES):
        raise ValueError("evaluator audit must contain the frozen number of real images per category")
    if args.verify_image_hashes:
        for row in rows:
            if row["image_sha256"] and sha256_file(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"audit image changed: {row['image_path']}")

    import tifffile
    import torch
    from torch.utils.data import Dataset

    class RealDataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> Mapping[str, Any]:
            array = tifffile.imread(rows[index]["image_path"])
            rgb = real_rgb_from_tiff(array, 256)
            if FULL_PATCH_EVALUATION:
                return {"index": index, "image": rgb}
            mask = load_cell_mask(array, img_size=256, cell_mask_channel=-2)
            return {"index": index, "image": torch.cat((rgb, mask), dim=0)}

    device = torch.device(args.device)
    model, checkpoint = load_he2rna_validator(str(args.checkpoint), device)
    config = dict(checkpoint["model_config"])
    training = dict(checkpoint.get("training", {}))
    if FULL_PATCH_EVALUATION:
        if (
            config.get("preprocessing_mode") != "full_patch"
            or float(config.get("context_fraction", -1)) != 1.0
            or training.get("preprocessing_mode") != "full_patch"
            or int(training.get("img_channels", -1)) != 3
            or bool(training.get("concat_mask", True))
            or checkpoint.get("split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256
        ):
            raise ValueError("multiblock evaluator must be the authenticated 3-channel full-patch checkpoint")
    elif config.get("preprocessing_mode") != "roi_crop" or float(config.get("context_fraction", -1)) != 0.0:
        raise ValueError("legacy evaluator audit requires zero-context ROI cropping")
    genes = [str(value) for value in checkpoint["gene_names"]]
    prediction = infer(model, RealDataset(), device, args.batch_size, args.num_workers, False, len(genes))
    gene_mean = checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    centroids = category_centroids(genes, gene_mean, gene_std)
    delta = np.abs(prediction[:, None, :] - centroids[None, :, :]).astype(np.float64)
    distances = np.mean(np.where(delta < 1.0, 0.5 * delta**2, delta - 0.5), axis=2)
    predicted = np.argmin(distances, axis=1)
    category_index = {category: index for index, category in enumerate(CATEGORIES)}
    target = np.asarray([category_index[row["cell_type"]] for row in rows], dtype=np.int64)
    confusion = np.zeros((len(CATEGORIES), len(CATEGORIES)), dtype=np.int64)
    np.add.at(confusion, (target, predicted), 1)
    recall = np.diag(confusion) / np.maximum(confusion.sum(axis=1), 1)
    balanced_accuracy = float(np.mean(recall))
    minimum_recall = float(np.min(recall))
    metrics = read_json(EVALUATOR_METRICS)
    if FULL_PATCH_EVALUATION:
        expected_programs = set(checkpoint.get("biological_programs", {}))
        continuous_gate = (
            "independent multiblock checkpoint mean gene Pearson >0.10, mean program "
            "Pearson >0.30, at least 5001/5006 finite gene correlations, all two "
            "prespecified biological programs present, and finite audit predictions"
        )
        continuous_eligible = bool(
            float(metrics.get("mean_gene_pearson", -1.0)) > 0.10
            and float(metrics.get("mean_program_pearson", -1.0)) > 0.30
            and int(metrics.get("finite_pearson_genes", 0)) >= 5001
            and set(metrics.get("programs", {})) == expected_programs
            and np.isfinite(prediction).all()
        )
    else:
        continuous_gate = (
            "independent checkpoint mean gene Pearson >0.10, mean program Pearson "
            ">0.30, at least 5005/5006 finite gene correlations, seven finite "
            "program definitions, and finite audit predictions"
        )
        continuous_eligible = bool(
            float(metrics.get("mean_gene_pearson", -1.0)) > 0.10
            and float(metrics.get("mean_program_pearson", -1.0)) > 0.30
            and int(metrics.get("finite_pearson_genes", 0)) >= EXPECTED_GENE_COUNT - 1
            and len(metrics.get("programs", {})) == len(CATEGORIES)
            and np.isfinite(prediction).all()
        )
    top1_primary_eligible = bool(balanced_accuracy > 0.50 and minimum_recall > 0.25)
    per_category = [
        {"category": category, "sample_count": int(confusion[index].sum()), "recall": float(recall[index])}
        for index, category in enumerate(CATEGORIES)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(args.output_dir / "per_category.csv", per_category)
    atomic_json(
        args.output_dir / "audit.json",
        {
            "suite": "p1_seven_category_rna_control_v2",
            "stage": "balanced_disjoint_real_image_full_patch_readout_audit" if FULL_PATCH_EVALUATION else "balanced_disjoint_real_image_readout_audit",
            "categories": list(CATEGORIES),
            "sample_count": len(rows),
            "sample_count_per_category": EVALUATOR_AUDIT_PER_CATEGORY,
            "accuracy": float(np.mean(predicted == target)),
            "balanced_accuracy": balanced_accuracy,
            "minimum_recall": minimum_recall,
            "recall_by_category": {category: float(recall[index]) for index, category in enumerate(CATEGORIES)},
            "confusion_matrix": confusion.tolist(),
            "continuous_readout_eligible": continuous_eligible,
            "continuous_gate": continuous_gate,
            "top1_primary_eligible": top1_primary_eligible,
            "top1_primary_gate": "balanced accuracy >0.50 and every category recall >0.25",
            "policy_if_top1_gate_fails": "report Top-1 and all recalls as secondary; retain paired continuous margin/direction endpoints as primary",
            "independent_checkpoint_mean_gene_pearson": metrics.get("mean_gene_pearson"),
            "independent_checkpoint_mean_program_pearson": metrics.get("mean_program_pearson"),
            "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
            "evaluator_preprocessing_mode": config.get("preprocessing_mode"),
            "input_protocol": "complete real RGB patch; no ROI crop or mask" if FULL_PATCH_EVALUATION else "zero-context ROI crop with appended mask channel",
            "audit_manifest_sha256": sha256_file(manifest_path),
            "evaluator_precision": "FP32",
        },
    )
    atomic_json(
        completion_path,
        {
            "suite": "p1_seven_category_rna_control_v2",
            "continuous_readout_eligible": continuous_eligible,
            "top1_primary_eligible": top1_primary_eligible,
            "audit_sha256": sha256_file(args.output_dir / "audit.json"),
            "per_category_sha256": sha256_file(args.output_dir / "per_category.csv"),
        },
    )
    print(f"Completed evaluator audit: {args.output_dir}")
    print(f"  balanced_accuracy={balanced_accuracy:.4f}, minimum_recall={minimum_recall:.4f}")
    print(f"  continuous_readout_eligible={continuous_eligible}, top1_primary_eligible={top1_primary_eligible}")


if __name__ == "__main__":
    main()

