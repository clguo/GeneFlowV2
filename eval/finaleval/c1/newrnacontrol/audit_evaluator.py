#!/usr/bin/env python3
"""Audit the frozen five-category H&E-to-RNA readout on a disjoint balanced set."""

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
from eval.finaleval.c1.newrnacontrol.evaluate_rna import category_centroids  # noqa: E402
from eval.finaleval.c1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EVALUATOR_METRICS,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_file,
)
from eval.rna_control_v1.evaluate_rna_control import infer  # noqa: E402
from src.he2rna_validator import load_he2rna_validator  # noqa: E402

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
        raise ValueError("five-category evaluator checkpoint changed")
    manifest_path = args.panel_dir / "evaluator_audit_manifest.csv"
    rows = read_csv(manifest_path)
    if len(rows) != 64 * len(CATEGORIES):
        raise ValueError("evaluator audit must contain 64 real images per category")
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
            return {"index": index, "image": rgb}

    device = torch.device(args.device)
    model, checkpoint = load_he2rna_validator(str(args.checkpoint), device)
    config = dict(checkpoint["model_config"])
    if config.get("preprocessing_mode") != "full_patch" or float(config.get("context_fraction", -1)) != 1.0:
        raise ValueError("evaluator audit requires complete RGB full patches")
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
    continuous_eligible = bool(
        float(metrics.get("mean_gene_pearson", -1.0)) > 0.20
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
            "suite": "c1_five_category_rna_control_v2",
            "stage": "balanced_disjoint_real_image_readout_audit",
            "categories": list(CATEGORIES),
            "sample_count": len(rows),
            "sample_count_per_category": 64,
            "accuracy": float(np.mean(predicted == target)),
            "balanced_accuracy": balanced_accuracy,
            "minimum_recall": minimum_recall,
            "recall_by_category": {category: float(recall[index]) for index, category in enumerate(CATEGORIES)},
            "confusion_matrix": confusion.tolist(),
            "continuous_readout_eligible": continuous_eligible,
            "continuous_gate": "independent checkpoint mean gene Pearson >0.20 and finite full-patch predictions",
            "top1_primary_eligible": top1_primary_eligible,
            "top1_primary_gate": "balanced accuracy >0.50 and every category recall >0.25",
            "policy_if_top1_gate_fails": "report Top-1 and all recalls as secondary; retain paired continuous margin/direction endpoints as primary",
            "independent_checkpoint_mean_gene_pearson": metrics.get("mean_gene_pearson"),
            "independent_checkpoint_mean_program_pearson": metrics.get("mean_program_pearson"),
            "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
            "audit_manifest_sha256": sha256_file(manifest_path),
            "evaluator_precision": "FP32",
        },
    )
    atomic_json(
        completion_path,
        {
            "suite": "c1_five_category_rna_control_v2",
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

