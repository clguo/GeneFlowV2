#!/usr/bin/env python3
"""Full-patch RNA evaluation for real audit pairs or generated within-type pairs."""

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
from eval.finaleval.c1.withintypecontrol.protocol import (  # noqa: E402
    ADATA,
    CATEGORIES,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_CHECKPOINT_SHA256,
    EXPERIMENT_CONDITIONS,
    GENERATION_SEEDS,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
)
from eval.rna_control_v1.evaluate_rna_control import infer, tensor_from_png  # noqa: E402
from src.he2rna_validator import load_he2rna_validator  # noqa: E402


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "generated"), required=True)
    parser.add_argument("--condition", choices=tuple(EXPERIMENT_CONDITIONS))
    parser.add_argument("--generation-seed", type=int, choices=GENERATION_SEEDS)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--audit-output", type=Path, default=HERE / "results/evaluator_audit")
    parser.add_argument("--checkpoint", type=Path, default=EVALUATOR_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.mode == "generated" and (args.condition is None or args.generation_seed is None):
        parser.error("generated mode requires --condition and --generation-seed")
    if args.mode == "audit" and (args.condition is not None or args.generation_seed is not None):
        parser.error("audit mode does not accept condition or generation seed")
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


def load_panel(panel_dir: Path, mode: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    protocol_path = panel_dir / "panel_protocol.json"
    protocol = read_json(protocol_path)
    digest = protocol.pop("protocol_sha256", None)
    if digest != canonical_json_sha256(protocol):
        raise ValueError("panel protocol digest changed")
    protocol["protocol_sha256"] = digest
    filename = "evaluator_audit_manifest.csv" if mode == "audit" else "donor_pair_manifest.csv"
    hash_field = "evaluator_audit_manifest_sha256" if mode == "audit" else "donor_pair_manifest_sha256"
    manifest = panel_dir / filename
    if protocol[hash_field] != sha256_file(manifest):
        raise ValueError(f"panel manifest changed: {filename}")
    rows = read_csv(manifest)
    rows.sort(
        key=lambda row: (
            int(row["cell_type_index"]),
            int(row["pair_rank_within_category"]),
            row["endpoint"],
        )
    )
    return rows, protocol


def transform_scores(values_z: np.ndarray, type_indices: np.ndarray, transform: Mapping[str, np.ndarray]) -> np.ndarray:
    result = np.empty((len(values_z), transform["pca_components"].shape[1]), dtype=np.float32)
    for index in range(len(CATEGORIES)):
        selected = type_indices == index
        normalized = (
            values_z[selected] - transform["type_center_z"][index][None]
        ) / transform["type_scale_z"][index][None]
        result[selected] = normalized @ transform["pca_components"][index].T
    return result


def write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def within_type_block_permutation(rows: list[dict[str, str]]) -> np.ndarray:
    """Return a deterministic, no-fixed-point target permutation.

    Targets never cross annotated cell type or spatial block. Rotating all
    endpoints in a stratum also works when a block contains only one A/B pair.
    """

    result = np.arange(len(rows), dtype=np.int64)
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault((row["cell_type"], row["spatial_block"]), []).append(index)
    for (cell_type, block), indices in groups.items():
        if len(indices) < 2:
            raise ValueError(f"cannot permute singleton within-type/block stratum: {cell_type} {block}")
        ordered = sorted(
            indices,
            key=lambda index: stable_priority(
                260923,
                "target-permutation",
                cell_type,
                block,
                rows[index]["pair_id"],
                rows[index]["endpoint"],
                rows[index]["rna_cell_id"],
            ),
        )
        rotated = ordered[1:] + ordered[:1]
        for source, target in zip(ordered, rotated):
            result[source] = target
    if np.any(result == np.arange(len(rows))):
        raise AssertionError("target permutation contains a fixed point")
    return result


def main() -> None:
    args = parse_args()
    panel_rows, panel = load_panel(args.panel_dir.resolve(), args.mode)
    if args.mode == "audit":
        rows = panel_rows
        output = args.audit_output.resolve()
        label = "real_audit"
        source_manifest_hash = panel["evaluator_audit_manifest_sha256"]
    else:
        run_dir = (args.run_root / str(args.condition) / f"seed_{args.generation_seed}").resolve()
        generation_path = run_dir / "generation_manifest.csv"
        completion_path = run_dir / "generation_complete.json"
        if not generation_path.is_file() or not completion_path.is_file():
            raise FileNotFoundError(f"incomplete generation run: {run_dir}")
        completed = read_json(completion_path)
        if completed["generation_manifest_sha256"] != sha256_file(generation_path):
            raise ValueError("generation manifest changed")
        rows = read_csv(generation_path)
        rows.sort(
            key=lambda row: (
                int(row["cell_type_index"]),
                int(row["pair_id"].split("_")[-1]),
                row["endpoint"],
            )
        )
        expected = [(row["pair_id"], row["endpoint"], row["rna_cell_id"]) for row in panel_rows]
        observed = [(row["pair_id"], row["endpoint"], row["rna_cell_id"]) for row in rows]
        if observed != expected:
            raise ValueError("generated endpoints do not match frozen donor panel")
        output = run_dir / "full_patch_within_type_evaluation"
        label = str(args.condition)
        source_manifest_hash = completed["generation_manifest_sha256"]

    completion_file = output / "evaluation_complete.json"
    if completion_file.is_file() and not args.overwrite:
        completed = read_json(completion_file)
        for field, filename in (
            ("predictions_sha256", "predictions.npz"),
            ("per_endpoint_metrics_sha256", "per_endpoint_metrics.csv"),
            ("per_pair_metrics_sha256", "per_pair_metrics.csv"),
            ("evaluation_protocol_sha256", "evaluation_protocol.json"),
        ):
            if completed[field] != sha256_file(output / filename):
                raise ValueError(f"completed evaluation changed: {filename}")
        print(f"Authenticated completed evaluation: {output}")
        return

    if sha256_file(args.checkpoint) != EVALUATOR_CHECKPOINT_SHA256:
        raise ValueError("frozen evaluator checkpoint changed")
    transform_path = args.panel_dir / "rna_transform.npz"
    if panel["rna_transform_sha256"] != sha256_file(transform_path):
        raise ValueError("RNA transform changed")
    with np.load(transform_path) as payload:
        transform = {key: payload[key] for key in payload.files}
    genes = [str(value) for value in transform["genes"]]
    type_indices = np.asarray([int(row["cell_type_index"]) for row in rows], dtype=np.int64)

    if args.verify_image_hashes:
        for row in rows:
            path_field = "image_path" if args.mode == "audit" else "output_path"
            hash_field = "image_sha256" if args.mode == "audit" else "output_sha256"
            if row.get(hash_field) and sha256_file(row[path_field]) != row[hash_field]:
                raise ValueError(f"image changed: {row[path_field]}")

    import anndata as ad
    import tifffile
    import torch
    from torch.utils.data import Dataset

    class ImageDataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = rows[index]
            if args.mode == "audit":
                array = tifffile.imread(row["image_path"])
                rgb = real_rgb_from_tiff(array, 256)
            else:
                rgb = tensor_from_png(Path(row["output_path"]), 256)
            return {"index": index, "image": rgb}

    device = torch.device(args.device)
    model, checkpoint = load_he2rna_validator(str(args.checkpoint), device)
    config = dict(checkpoint["model_config"])
    if config.get("preprocessing_mode") != "full_patch" or float(config.get("context_fraction", -1)) != 1.0:
        raise ValueError("evaluator is not full-patch")
    if int(checkpoint.get("training", {}).get("img_channels", -1)) != 3:
        raise ValueError("evaluator is not RGB-only")
    checkpoint_genes = [str(value) for value in checkpoint["gene_names"]]
    if checkpoint_genes != genes:
        raise ValueError("evaluator and transform gene order differ")
    prediction_z = infer(
        model,
        ImageDataset(),
        device,
        args.batch_size,
        args.num_workers,
        False,
        len(genes),
    ).astype(np.float32)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cell_ids = [row["rna_cell_id"] for row in rows]
    adata = ad.read_h5ad(ADATA, backed="r")
    target_view = adata[cell_ids, genes].to_memory()
    observed_labels = [str(value) for value in target_view.obs["cell_type"].astype(str)]
    expected_labels = [row["cell_type"] for row in rows]
    if observed_labels != expected_labels:
        raise ValueError("manifest cell type disagrees with source AnnData annotation")
    target_expression = dense_float32(target_view.X)
    adata.file.close()
    gene_mean = transform["gene_mean"].astype(np.float32)
    gene_std = transform["gene_std"].astype(np.float32)
    target_z = (target_expression - gene_mean[None]) / gene_std[None]
    target_scores = transform_scores(target_z, type_indices, transform)
    prediction_scores = transform_scores(prediction_z, type_indices, transform)
    permutation_index = within_type_block_permutation(rows)
    permuted_target_scores = target_scores[permutation_index]
    type_centroids_z = transform["type_center_z"].astype(np.float32)
    centroid_distances = smooth_l1(prediction_z[:, None, :], type_centroids_z[None, :, :])
    predicted_type = np.argmin(centroid_distances, axis=1)

    endpoint_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        endpoint_rows.append(
            {
                "source": label,
                "generation_seed": "" if args.mode == "audit" else args.generation_seed,
                "pair_id": row["pair_id"],
                "endpoint": row["endpoint"],
                "cell_type": row["cell_type"],
                "cell_type_index": row["cell_type_index"],
                "spatial_block": row["spatial_block"],
                "rna_cell_id": row["rna_cell_id"],
                "own_target_distance": float(smooth_l1(prediction_scores[index], target_scores[index])),
                "permuted_target_distance": float(
                    smooth_l1(prediction_scores[index], permuted_target_scores[index])
                ),
                "coarse_type_retained": int(predicted_type[index] == type_indices[index]),
                "predicted_cell_type": CATEGORIES[int(predicted_type[index])],
            }
        )
    for offset in range(0, len(rows), 2):
        first, second = offset, offset + 1
        row_a, row_b = rows[first], rows[second]
        if row_a["pair_id"] != row_b["pair_id"] or row_a["endpoint"] != "A" or row_b["endpoint"] != "B":
            raise ValueError("evaluation rows are not complete ordered A/B pairs")
        own_a = float(smooth_l1(prediction_scores[first], target_scores[first]))
        own_b = float(smooth_l1(prediction_scores[second], target_scores[second]))
        swap_a = float(smooth_l1(prediction_scores[first], target_scores[second]))
        swap_b = float(smooth_l1(prediction_scores[second], target_scores[first]))
        perm_own_a = float(smooth_l1(prediction_scores[first], permuted_target_scores[first]))
        perm_own_b = float(smooth_l1(prediction_scores[second], permuted_target_scores[second]))
        perm_swap_a = float(smooth_l1(prediction_scores[first], permuted_target_scores[second]))
        perm_swap_b = float(smooth_l1(prediction_scores[second], permuted_target_scores[first]))
        swap_margin = 0.5 * ((swap_a - own_a) + (swap_b - own_b))
        permuted_swap_margin = 0.5 * (
            (perm_swap_a - perm_own_a) + (perm_swap_b - perm_own_b)
        )
        pair_rows.append(
            {
                "source": label,
                "generation_seed": "" if args.mode == "audit" else args.generation_seed,
                "pair_id": row_a["pair_id"],
                "cell_type": row_a["cell_type"],
                "cell_type_index": row_a["cell_type_index"],
                "spatial_block": row_a["spatial_block"],
                "rna_cell_id_a": row_a["rna_cell_id"],
                "rna_cell_id_b": row_b["rna_cell_id"],
                "exact_profile_swap_margin": swap_margin,
                "permuted_exact_profile_swap_margin": permuted_swap_margin,
                "target_permutation_margin_drop": swap_margin - permuted_swap_margin,
                "type_mean_swap_margin": 0.0,
                "zero_rna_change_identity": 0.0,
                "residual_direction_cosine": cosine(
                    prediction_scores[second] - prediction_scores[first],
                    target_scores[second] - target_scores[first],
                ),
                "two_candidate_accuracy": 0.5 * (float(own_a < swap_a) + float(own_b < swap_b)),
                "coarse_type_retention": 0.5
                * (
                    float(predicted_type[first] == type_indices[first])
                    + float(predicted_type[second] == type_indices[second])
                ),
                "predicted_rna_change_l2": float(
                    np.linalg.norm(prediction_scores[second] - prediction_scores[first])
                ),
                "target_rna_change_l2": float(
                    np.linalg.norm(target_scores[second] - target_scores[first])
                ),
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "per_endpoint_metrics.csv", endpoint_rows)
    atomic_csv(output / "per_pair_metrics.csv", pair_rows)
    write_npz(
        output / "predictions.npz",
        source=np.asarray([label] * len(rows)),
        generation_seed=np.full(len(rows), -1 if args.mode == "audit" else int(args.generation_seed)),
        pair_id=np.asarray([row["pair_id"] for row in rows]),
        endpoint=np.asarray([row["endpoint"] for row in rows]),
        cell_type=np.asarray([row["cell_type"] for row in rows]),
        cell_type_index=type_indices,
        rna_cell_id=np.asarray(cell_ids),
        prediction_z=prediction_z,
        target_z=target_z.astype(np.float32),
        prediction_residual_score=prediction_scores,
        target_residual_score=target_scores,
        target_permutation_index=permutation_index,
        permuted_target_residual_score=permuted_target_scores,
    )
    atomic_json(
        output / "evaluation_protocol.json",
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "stage": "real_evaluator_audit" if args.mode == "audit" else "generated_rna_evaluation",
            "source": label,
            "generation_seed": None if args.mode == "audit" else args.generation_seed,
            "full_patch_only": True,
            "roi_used": False,
            "evaluator_input": "complete 256x256 RGB patch resized internally; no ROI, mask, or stencil",
            "evaluator_checkpoint": str(args.checkpoint.resolve()),
            "evaluator_checkpoint_sha256": EVALUATOR_CHECKPOINT_SHA256,
            "rna_transform_sha256": panel["rna_transform_sha256"],
            "source_manifest_sha256": source_manifest_hash,
            "prediction_count": len(rows),
            "pair_count": len(pair_rows),
            "primary_endpoint": "exact_profile_swap_margin in train-only within-type residual PCA space",
            "target_permutation": "deterministic no-fixed-point rotation restricted to annotated cell type and spatial block",
            "target_metadata_enters_prediction_transform": False,
        },
    )
    atomic_json(
        completion_file,
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "source": label,
            "prediction_count": len(rows),
            "pair_count": len(pair_rows),
            "predictions_sha256": sha256_file(output / "predictions.npz"),
            "per_endpoint_metrics_sha256": sha256_file(output / "per_endpoint_metrics.csv"),
            "per_pair_metrics_sha256": sha256_file(output / "per_pair_metrics.csv"),
            "evaluation_protocol_sha256": sha256_file(output / "evaluation_protocol.json"),
        },
    )
    print(f"Completed {label} full-patch within-type evaluation: {output}")


if __name__ == "__main__":
    main()
