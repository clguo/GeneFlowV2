#!/usr/bin/env python3
"""Score one seven-way fixed-latent run with the frozen seven-category RNA readout."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    ADATA,
    CONDITIONS,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EXPECTED_GENE_COUNT,
    FULL_PATCH_EVALUATION,
    GENERATION_SEEDS,
    OUTER_SPLIT,
    OUTER_SPLIT_MANIFEST_SHA256,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
)
from eval.rna_control_v1.evaluate_rna_control import (  # noqa: E402
    infer,
    load_target_z,
    tensor_from_png,
)
from src.he2rna_validator import load_cell_mask, load_he2rna_validator  # noqa: E402


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--generation-seed", type=int, choices=GENERATION_SEEDS, required=True)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--checkpoint", type=Path, default=EVALUATOR_CHECKPOINT)
    parser.add_argument("--audit-path", type=Path, default=HERE / "results/evaluator_audit/audit.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("invalid evaluator batch settings")
    return args


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def smooth_l1(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    delta = np.abs(np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64))
    return np.mean(np.where(delta < 1.0, 0.5 * delta**2, delta - 0.5), axis=-1)


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 0 else 0.0


def paired_margin(pred_a: np.ndarray, pred_b: np.ndarray, target_a: np.ndarray, target_b: np.ndarray) -> float:
    own = smooth_l1(np.stack((pred_a, pred_b)), np.stack((target_a, target_b))).sum()
    swapped = smooth_l1(np.stack((pred_a, pred_b)), np.stack((target_b, target_a))).sum()
    return float(0.5 * (swapped - own))


def category_centroids(
    genes: list[str], gene_mean: np.ndarray, gene_std: np.ndarray
) -> np.ndarray:
    import anndata as ad

    split = read_json(OUTER_SPLIT)
    adata = ad.read_h5ad(ADATA, backed="r")
    obs_ids = set(str(value) for value in adata.obs_names)
    train_ids = [str(value) for value in split["train_cell_ids"] if str(value) in obs_ids]
    view = adata[train_ids, genes].to_memory()
    adata.file.close()
    labels = np.asarray(view.obs["cell_type"].astype(str), dtype=object)
    standardized = (dense_float32(view.X) - gene_mean[None]) / gene_std[None]
    result = []
    for category in CATEGORIES:
        selected = standardized[labels == category]
        if len(selected) < 100:
            raise ValueError(f"too few outer-train centroid rows for {category}")
        result.append(selected.mean(axis=0, dtype=np.float64))
    centroids = np.asarray(result, dtype=np.float32)
    if centroids.shape != (len(CATEGORIES), len(genes)):
        raise ValueError("invalid seven-category centroid array")
    return centroids


def write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    run_dir = (args.run_root / args.condition / f"seed_{args.generation_seed}").resolve()
    output = run_dir / "seven_category_rna_evaluation"
    completion_path = output / "evaluation_complete.json"
    if completion_path.is_file() and not args.overwrite:
        completion = read_json(completion_path)
        for field, filename in (
            ("predictions_sha256", "predictions.npz"),
            ("per_image_metrics_sha256", "per_image_metrics.csv"),
            ("per_pair_metrics_sha256", "per_pair_metrics.csv"),
            ("evaluation_protocol_sha256", "evaluation_protocol.json"),
        ):
            if completion.get(field) != sha256_file(output / filename):
                raise ValueError(f"completed evaluation changed: {filename}")
        print(f"Authenticated completed evaluation: {output}")
        return

    panel_path = args.panel_dir / "rna_panel_manifest.csv"
    panel_protocol_path = args.panel_dir / "panel_protocol.json"
    generation_path = run_dir / "generation_manifest.csv"
    generation_complete = run_dir / "generation_complete.json"
    for path in (panel_path, panel_protocol_path, generation_path, generation_complete, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    audit = read_json(args.audit_path)
    if audit.get("continuous_readout_eligible") is not True:
        raise ValueError("P1 evaluator continuous-readout audit did not pass")
    if audit.get("evaluator_checkpoint_sha256") != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("P1 evaluator audit belongs to another checkpoint")
    if sha256_file(args.checkpoint) != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("the seven-category evaluator checkpoint changed")
    panel_protocol = read_json(panel_protocol_path)
    payload_digest = panel_protocol.pop("protocol_sha256", None)
    if payload_digest != canonical_json_sha256(panel_protocol):
        raise ValueError("panel protocol digest changed")
    panel_protocol["protocol_sha256"] = payload_digest
    if panel_protocol["categories"] != list(CATEGORIES):
        raise ValueError("evaluation panel is not seven-category P1")
    if panel_protocol["rna_panel_manifest_sha256"] != sha256_file(panel_path):
        raise ValueError("RNA panel manifest changed")
    done = read_json(generation_complete)
    if done["generation_manifest_sha256"] != sha256_file(generation_path):
        raise ValueError("generation manifest changed")

    panel_rows = read_csv(panel_path)
    panel_by_key = {(row["panel_id"], row["category"]): row for row in panel_rows}
    generated = read_csv(generation_path)
    generated.sort(key=lambda row: (int(row["panel_id"].split("_")[-1]), int(row["category_index"])))
    expected_keys = [(row["panel_id"], row["category"]) for row in panel_rows]
    observed_keys = [(row["panel_id"], row["category"]) for row in generated]
    if observed_keys != expected_keys or len(set(observed_keys)) != len(observed_keys):
        raise ValueError("generation is not the complete ordered seven-way panel")
    if args.verify_image_hashes:
        for row in generated:
            if sha256_file(row["output_path"]) != row["output_sha256"]:
                raise ValueError(f"generated image changed: {row['output_path']}")
        for row in panel_rows:
            if row["anchor_image_sha256"] and sha256_file(row["anchor_image_path"]) != row["anchor_image_sha256"]:
                raise ValueError(f"anchor image changed: {row['anchor_image_path']}")

    import torch
    from torch.utils.data import Dataset

    class GeneratedDataset(Dataset):
        def __len__(self) -> int:
            return len(generated)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = generated[index]
            rgb = tensor_from_png(Path(row["output_path"]), 256)
            if FULL_PATCH_EVALUATION:
                return {"index": index, "image": rgb}
            panel = panel_by_key[(row["panel_id"], row["category"])]
            mask = load_cell_mask(panel["anchor_image_path"], img_size=256, cell_mask_channel=-2)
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
        raise ValueError("legacy evaluator must use shortcut-resistant zero-context ROI crops")
    genes = [str(value) for value in checkpoint["gene_names"]]
    if len(genes) != EXPECTED_GENE_COUNT or genes != panel_protocol["gene_names"]:
        raise ValueError("evaluator and panel gene orders differ")
    prediction = infer(
        model,
        GeneratedDataset(),
        device,
        args.batch_size,
        args.num_workers,
        False,
        len(genes),
    )
    gene_mean = checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    centroids = category_centroids(genes, gene_mean, gene_std)
    target_by_id = load_target_z(
        Path(panel_protocol["adata_path"]),
        [row["rna_cell_id"] for row in generated],
        genes,
        gene_mean,
        gene_std,
    )
    target = np.stack([target_by_id[row["rna_cell_id"]] for row in generated]).astype(np.float32)
    distances = smooth_l1(prediction[:, None, :], centroids[None, :, :])
    true_index = np.asarray([int(row["category_index"]) for row in generated], dtype=np.int64)
    predicted_index = np.argmin(distances, axis=1)

    per_image: list[dict[str, Any]] = []
    per_pair: list[dict[str, Any]] = []
    panel_count = int(panel_protocol["panel_count"])
    category_count = len(CATEGORIES)
    for panel_index in range(panel_count):
        start = panel_index * category_count
        stop = start + category_count
        panel_prediction = prediction[start:stop]
        panel_target = target[start:stop]
        candidate_distance = smooth_l1(
            panel_prediction[:, None, :], panel_target[None, :, :]
        )
        for local_index in range(category_count):
            index = start + local_index
            nontarget = np.delete(distances[index], local_index)
            retrieval_other = np.delete(candidate_distance[local_index], local_index)
            per_image.append(
                {
                    "condition": args.condition,
                    "generation_seed": args.generation_seed,
                    "panel_id": generated[index]["panel_id"],
                    "category": CATEGORIES[local_index],
                    "rna_cell_id": generated[index]["rna_cell_id"],
                    "rna_spatial_block": panel_rows[index]["rna_spatial_block"],
                    "target_centroid_margin": float(np.min(nontarget) - distances[index, local_index]),
                    "target_top1": int(predicted_index[index] == local_index),
                    "predicted_category": CATEGORIES[int(predicted_index[index])],
                    "exact_target_distance": float(candidate_distance[local_index, local_index]),
                    "category_candidate_retrieval_margin": float(np.min(retrieval_other) - candidate_distance[local_index, local_index]),
                    "category_candidate_retrieval_top1": int(np.argmin(candidate_distance[local_index]) == local_index),
                }
            )
        for first, second in itertools.combinations(range(category_count), 2):
            per_pair.append(
                {
                    "condition": args.condition,
                    "generation_seed": args.generation_seed,
                    "panel_id": generated[start]["panel_id"],
                    "category_a": CATEGORIES[first],
                    "category_b": CATEGORIES[second],
                    "category_pair": f"{CATEGORIES[first]} vs {CATEGORIES[second]}",
                    "category_centroid_swap_margin": paired_margin(
                        panel_prediction[first], panel_prediction[second], centroids[first], centroids[second]
                    ),
                    "exact_rna_swap_margin": paired_margin(
                        panel_prediction[first], panel_prediction[second], panel_target[first], panel_target[second]
                    ),
                    "exact_rna_direction_cosine": cosine(
                        panel_prediction[second] - panel_prediction[first],
                        panel_target[second] - panel_target[first],
                    ),
                    "category_direction_cosine": cosine(
                        panel_prediction[second] - panel_prediction[first],
                        centroids[second] - centroids[first],
                    ),
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "per_image_metrics.csv", per_image)
    atomic_csv(output / "per_pair_metrics.csv", per_pair)
    write_npz(
        output / "predictions.npz",
        condition=np.asarray([args.condition] * len(generated)),
        generation_seed=np.full(len(generated), args.generation_seed, dtype=np.int64),
        panel_id=np.asarray([row["panel_id"] for row in generated]),
        category=np.asarray([row["category"] for row in generated]),
        rna_cell_id=np.asarray([row["rna_cell_id"] for row in generated]),
        prediction_z=prediction.astype(np.float32),
        target_z=target,
        category_centroids_z=centroids,
        category_names=np.asarray(CATEGORIES),
    )
    protocol = {
        "suite": "p1_seven_category_rna_control_full_patch_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_rna_control_v2",
        "stage": "full_patch_rna_readout" if FULL_PATCH_EVALUATION else "seven_category_rna_readout",
        "condition": args.condition,
        "generation_seed": args.generation_seed,
        "categories": list(CATEGORIES),
        "primary_control_endpoints": [
            "macro target-centroid margin",
            "macro category-pair exact-RNA direction cosine",
        ],
        "secondary_control_endpoints": [
            "balanced target Top-1",
            "category-candidate exact-RNA retrieval margin and Top-1",
            "exact-RNA swap margin",
        ],
        "evaluator_checkpoint": str(args.checkpoint.resolve()),
        "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
        "evaluator_audit_sha256": sha256_file(args.audit_path),
        "evaluator_precision": "FP32",
        "evaluator_preprocessing_mode": config.get("preprocessing_mode"),
        "input_protocol": "complete generated RGB patch; no ROI crop or mask" if FULL_PATCH_EVALUATION else "zero-context ROI crop using an independent outer-train anchor stencil",
        "category_centroid_source": "outer-train true RNA only",
        "category_centroids_sha256": sha256_array(centroids),
        "rna_panel_manifest_sha256": panel_protocol["rna_panel_manifest_sha256"],
        "generation_manifest_sha256": sha256_file(generation_path),
        "prediction_count": len(prediction),
        "pairwise_direction_count": len(per_pair),
    }
    atomic_json(output / "evaluation_protocol.json", protocol)
    completion = {
        "suite": "p1_seven_category_rna_control_full_patch_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_rna_control_v2",
        "condition": args.condition,
        "generation_seed": args.generation_seed,
        "prediction_count": len(prediction),
        "predictions_sha256": sha256_file(output / "predictions.npz"),
        "per_image_metrics_sha256": sha256_file(output / "per_image_metrics.csv"),
        "per_pair_metrics_sha256": sha256_file(output / "per_pair_metrics.csv"),
        "evaluation_protocol_sha256": sha256_file(output / "evaluation_protocol.json"),
    }
    atomic_json(completion_path, completion)
    print(f"Completed seven-category RNA evaluation: {output}")


if __name__ == "__main__":
    main()

