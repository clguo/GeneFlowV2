#!/usr/bin/env python3
"""Evaluate one method/seed fixed-latent run with the frozen H&E-to-RNA model."""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.rna_control_v1.common import (  # noqa: E402
    DEFAULT_HE2RNA_CHECKPOINT,
    DEFAULT_HE2RNA_SANITY,
    DEFAULT_RESULT_ROOT,
    atomic_write_csv,
    atomic_write_json,
    canonical_json_sha256,
    file_sha256,
    protocol_header,
    read_csv,
    read_json,
    require_files,
    safe_filename,
    stable_int_seed,
    validate_protocol_digest,
    validate_registered_seed,
)
from eval.rna_control_v1.methods import C1_SPLIT_SHA256, METHOD_ORDER, get_method  # noqa: E402
from eval.rna_control_v1.statistics import eight_way_retrieval  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_ORDER, required=True)
    parser.add_argument("--generation-seed", type=int, required=True)
    parser.add_argument("--panel-dir", type=Path, default=DEFAULT_RESULT_ROOT / "panel")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RESULT_ROOT / "runs")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HE2RNA_CHECKPOINT)
    parser.add_argument("--evaluator-sanity", type=Path, default=DEFAULT_HE2RNA_SANITY)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--cell-mask-channel", type=int, default=-2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--verify-real-image-hashes", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-unregistered-seed", action="store_true")
    args = parser.parse_args()
    validate_registered_seed(args.generation_seed, args.allow_unregistered_seed)
    if args.batch_size < 1 or args.num_workers < 0 or args.img_size < 1:
        parser.error("batch/img size must be positive and workers non-negative")
    return args


def resolve_device(requested: str) -> Any:
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def smooth_l1_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    absolute = np.abs(np.asarray(first, dtype=np.float32) - np.asarray(second, dtype=np.float32))
    return np.mean(np.where(absolute < 1.0, 0.5 * absolute**2, absolute - 0.5), axis=1)


def cosine_distance_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    numerator = np.sum(first * second, axis=1)
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    similarity = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return 1.0 - similarity


@lru_cache(maxsize=16)
def snapshot_file_sha256(path_text: str, size: int, mtime_ns: int) -> str:
    """Hash one immutable filesystem snapshot; stat fields make the cache safe."""

    del size, mtime_ns
    return file_sha256(path_text)


def authenticate_pair_sources(pair_protocol: Mapping[str, Any]) -> dict[str, str]:
    """Verify the current pair-selection source files against frozen SHA256s."""

    sources = {
        "adata": ("adata_path", "adata_sha256"),
        "image_paths": ("image_paths_path", "image_paths_sha256"),
        "split_manifest": ("split_manifest_path", "split_manifest_file_sha256"),
    }
    authenticated: dict[str, str] = {}
    for label, (path_field, hash_field) in sources.items():
        path = Path(str(pair_protocol.get(path_field, ""))).resolve()
        require_files((path,))
        stat = path.stat()
        observed = snapshot_file_sha256(str(path), stat.st_size, stat.st_mtime_ns)
        expected = str(pair_protocol.get(hash_field, ""))
        if observed != expected:
            raise ValueError(f"Pair-selection source changed for {label}: {path}")
        authenticated[label] = observed
    return authenticated


def load_target_z(
    adata_path: Path,
    cell_ids: Sequence[str],
    genes: Sequence[str],
    gene_mean: np.ndarray,
    gene_std: np.ndarray,
) -> dict[str, np.ndarray]:
    import anndata as ad

    adata = ad.read_h5ad(adata_path, backed="r")
    missing_cells = sorted(set(cell_ids).difference(str(value) for value in adata.obs_names))
    missing_genes = sorted(set(genes).difference(str(value) for value in adata.var_names))
    if missing_cells or missing_genes:
        raise ValueError(
            f"Target mismatch: missing_cells={missing_cells[:5]}, missing_genes={missing_genes[:5]}"
        )
    view = adata[list(cell_ids), :].to_memory()[:, list(genes)]
    values = dense_float32(view.X)
    standardized = (values - gene_mean[None]) / gene_std[None]
    if not np.isfinite(standardized).all():
        raise ValueError("Standardized target RNA contains NaN/Inf")
    return {str(cell_id): standardized[index] for index, cell_id in enumerate(cell_ids)}


def authenticate_generation(
    run_dir: Path,
    pair_manifest_path: Path,
    method: str,
    seed: int,
) -> list[dict[str, str]]:
    generation_manifest = run_dir / "generation_manifest.csv"
    generation_protocol = run_dir / "generation_protocol.json"
    completion_path = run_dir / "generation_complete.json"
    pair_protocol_path = pair_manifest_path.with_name("pair_selection_protocol.json")
    require_files(
        (
            generation_manifest,
            generation_protocol,
            completion_path,
            pair_manifest_path,
            pair_protocol_path,
        )
    )
    completion = read_json(completion_path)
    protocol = read_json(generation_protocol)
    protocol_digest = validate_protocol_digest(
        protocol, expected_stage="fixed_latent_generation"
    )
    pair_protocol = read_json(pair_protocol_path)
    pair_protocol_digest = validate_protocol_digest(
        pair_protocol, expected_stage="model_independent_pair_selection"
    )
    pair_protocol_file_sha256 = file_sha256(pair_protocol_path)
    pair_rows = read_csv(pair_manifest_path)
    pair_by_id = {row["pair_id"]: row for row in pair_rows}
    if not pair_rows or len(pair_by_id) != len(pair_rows):
        raise ValueError("Pair manifest is empty or has duplicate pair IDs")
    pair_manifest_sha256 = file_sha256(pair_manifest_path)
    if pair_protocol.get("pair_manifest_sha256") != pair_manifest_sha256:
        raise ValueError("Pair manifest differs from its frozen protocol")
    if int(pair_protocol.get("pair_count", -1)) != len(pair_rows):
        raise ValueError("Pair protocol and manifest disagree on pair count")
    panel_genes = [str(value) for value in pair_protocol.get("gene_names", [])]
    if not panel_genes or len(set(panel_genes)) != len(panel_genes):
        raise ValueError("Pair protocol gene order is empty or non-unique")
    if pair_protocol.get("gene_names_sha256") != canonical_json_sha256(panel_genes):
        raise ValueError("Pair protocol gene-order hash is invalid")
    for payload, label in (
        (protocol, "Generation protocol"),
        (completion, "Generation completion"),
    ):
        if (
            payload.get("pair_selection_protocol_payload_sha256")
            != pair_protocol_digest
        ):
            raise ValueError(f"{label} used another pair-selection protocol payload")
        if (
            payload.get("pair_selection_protocol_file_sha256")
            != pair_protocol_file_sha256
        ):
            raise ValueError(f"{label} used another pair-selection protocol file")
    if completion.get("method") != method or int(completion.get("generation_seed", -1)) != seed:
        raise ValueError("Generation completion belongs to another method or seed")
    if protocol.get("method") != method or int(protocol.get("generation_seed", -1)) != seed:
        raise ValueError("Generation protocol belongs to another method or seed")
    if completion.get("pair_manifest_sha256") != pair_manifest_sha256:
        raise ValueError("Generation used another RNA pair panel")
    if protocol.get("pair_manifest_sha256") != pair_manifest_sha256:
        raise ValueError("Generation protocol used another RNA pair panel")
    if completion.get("generation_protocol_payload_sha256") != protocol_digest:
        raise ValueError("Generation protocol payload hash differs from completion marker")
    if completion.get("generation_protocol_file_sha256") != file_sha256(generation_protocol):
        raise ValueError("Generation protocol file hash differs from completion marker")
    if completion.get("generation_manifest_sha256") != file_sha256(generation_manifest):
        raise ValueError("Generation manifest hash differs from completion marker")
    rows = read_csv(generation_manifest)
    if int(completion.get("pair_count", -1)) != len(pair_rows):
        raise ValueError("Generation completion has the wrong pair count")
    if int(completion.get("image_count", -1)) != 2 * len(pair_rows):
        raise ValueError("Generation completion has the wrong image count")
    if len(rows) != 2 * len(pair_rows):
        raise ValueError("Generation manifest does not have two rows per pair")
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row["method"] != method or int(row["generation_seed"]) != seed:
            raise ValueError("Mixed method/seed in generation manifest")
        pair = pair_by_id.get(row["pair_id"])
        if pair is None:
            raise ValueError(f"Unknown pair in generation manifest: {row['pair_id']}")
        condition = row["condition"]
        if condition not in {"A", "B"}:
            raise ValueError(f"Invalid RNA condition for {row['pair_id']}: {condition!r}")
        condition_key = condition.lower()
        if row["condition_cell_id"] != pair[f"rna_{condition_key}_id"]:
            raise ValueError(f"RNA condition cell changed for {row['pair_id']} {condition}")
        if row["expression_sha256"] != pair[f"rna_{condition_key}_expression_sha256"]:
            raise ValueError(f"RNA expression hash changed for {row['pair_id']} {condition}")
        if row["noise_key"] != pair["noise_key"]:
            raise ValueError(f"Noise key differs from pair panel for {row['pair_id']}")
        expected_noise_seed = stable_int_seed(seed, pair["noise_key"])
        if int(row["noise_seed"]) != expected_noise_seed:
            raise ValueError(f"Noise seed is not derived from pair key for {row['pair_id']}")
        if row["pair_manifest_sha256"] != pair_manifest_sha256:
            raise ValueError(f"Pair-panel lineage differs for {row['pair_id']}")
        if row["generation_protocol_payload_sha256"] != protocol_digest:
            raise ValueError(f"Generation-protocol lineage differs for {row['pair_id']}")
        expected_output = (
            run_dir
            / "images"
            / f"{safe_filename(row['pair_id'])}__rna_{condition_key}.png"
        ).resolve()
        if Path(row["output_path"]).resolve() != expected_output:
            raise ValueError(f"Unexpected generated PNG path for {row['pair_id']} {condition}")
        require_files((expected_output,))
        if file_sha256(row["output_path"]) != row["output_sha256"]:
            raise ValueError(f"Generated PNG changed: {row['output_path']}")
        grouped.setdefault(row["pair_id"], []).append(row)
    if set(grouped) != set(pair_by_id):
        raise ValueError("Generation manifest and pair panel contain different pair IDs")
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2 or {row["condition"] for row in pair_rows} != {"A", "B"}:
            raise ValueError(f"Pair {pair_id} does not contain exactly A and B")
        if len({(row["noise_seed"], row["noise_sha256"]) for row in pair_rows}) != 1:
            raise ValueError(f"Pair {pair_id} does not use an exactly shared latent")

    model_metadata = protocol.get("model")
    if not isinstance(model_metadata, Mapping):
        raise ValueError("Generation protocol has no model metadata")
    channels = int(model_metadata.get("img_channels", -1))
    image_size = int(model_metadata.get("img_size", -1))
    if int(model_metadata.get("gene_count", -1)) != len(panel_genes):
        raise ValueError("Generation model gene count differs from pair protocol")
    if model_metadata.get("method") != method:
        raise ValueError("Generation model metadata belongs to another method")
    if protocol.get("noise_shape") != [channels, image_size, image_size]:
        raise ValueError("Generation protocol noise_shape differs from model metadata")
    if channels != 4 or image_size != 256 or protocol.get("noise_dtype") != "float32":
        raise ValueError("Generation protocol has an unexpected latent shape or dtype")
    import torch
    from src.generation_evaluation import make_per_sample_noise

    ordered_pairs = [pair_by_id[pair_id] for pair_id in sorted(pair_by_id)]
    for start in range(0, len(ordered_pairs), 16):
        current = ordered_pairs[start : start + 16]
        _, expected_seeds, expected_hashes = make_per_sample_noise(
            [pair["noise_key"] for pair in current],
            channels,
            image_size,
            seed,
            dtype=torch.float32,
        )
        for pair, expected_seed, expected_hash in zip(
            current, expected_seeds, expected_hashes
        ):
            recorded = grouped[pair["pair_id"]][0]
            if int(recorded["noise_seed"]) != expected_seed:
                raise ValueError(f"Recomputed noise seed differs for {pair['pair_id']}")
            if recorded["noise_sha256"] != expected_hash:
                raise ValueError(f"Recomputed latent hash differs for {pair['pair_id']}")
    if completion.get("all_ab_noise_hashes_equal") is not True:
        raise ValueError("Generation completion did not certify paired latent equality")
    return rows


def authenticate_evaluation(
    output_dir: Path,
    pair_manifest_path: Path,
    generation_manifest_path: Path,
    method: str,
    seed: int,
    *,
    checkpoint_sha256: str | None = None,
    evaluator_sanity_sha256: str | None = None,
    expected_img_size: int | None = None,
    expected_cell_mask_channel: int | None = None,
    expected_use_amp: bool | None = None,
    expected_verify_real_image_hashes: bool | None = None,
) -> Mapping[str, Any]:
    """Authenticate every artifact referenced by an evaluation completion marker."""

    prediction_path = output_dir / "predictions.npz"
    per_image_path = output_dir / "per_image_metrics.csv"
    per_pair_path = output_dir / "per_pair_metrics.csv"
    protocol_path = output_dir / "evaluation_protocol.json"
    completion_path = output_dir / "evaluation_complete.json"
    pair_protocol_path = pair_manifest_path.with_name("pair_selection_protocol.json")
    generation_protocol_path = generation_manifest_path.with_name(
        "generation_protocol.json"
    )
    require_files(
        (
            prediction_path,
            per_image_path,
            per_pair_path,
            protocol_path,
            completion_path,
            pair_manifest_path,
            pair_protocol_path,
            generation_manifest_path,
            generation_protocol_path,
        )
    )
    protocol = read_json(protocol_path)
    protocol_digest = validate_protocol_digest(
        protocol, expected_stage="frozen_he2rna_evaluation"
    )
    completion = read_json(completion_path)
    pair_protocol = read_json(pair_protocol_path)
    pair_protocol_digest = validate_protocol_digest(
        pair_protocol, expected_stage="model_independent_pair_selection"
    )
    authenticate_pair_sources(pair_protocol)
    generation_protocol = read_json(generation_protocol_path)
    generation_protocol_digest = validate_protocol_digest(
        generation_protocol, expected_stage="fixed_latent_generation"
    )
    if completion.get("method") != method or int(completion.get("generation_seed", -1)) != seed:
        raise ValueError("Evaluation completion belongs to another method or seed")
    if protocol.get("method") != method or int(protocol.get("generation_seed", -1)) != seed:
        raise ValueError("Evaluation protocol belongs to another method or seed")
    if generation_protocol.get("method") != method or int(
        generation_protocol.get("generation_seed", -1)
    ) != seed:
        raise ValueError("Generation protocol belongs to another method or seed")
    pair_rows = read_csv(pair_manifest_path)
    pair_by_id = {row["pair_id"]: row for row in pair_rows}
    if not pair_rows or len(pair_by_id) != len(pair_rows):
        raise ValueError("Pair manifest is empty or has duplicate pair IDs")
    pair_sha = file_sha256(pair_manifest_path)
    if pair_protocol.get("pair_manifest_sha256") != pair_sha:
        raise ValueError("Pair manifest differs from its frozen protocol")
    if int(pair_protocol.get("pair_count", -1)) != len(pair_rows):
        raise ValueError("Pair protocol and manifest disagree on pair count")
    panel_genes = [str(value) for value in pair_protocol.get("gene_names", [])]
    if not panel_genes or len(set(panel_genes)) != len(panel_genes):
        raise ValueError("Pair protocol gene order is empty or non-unique")
    panel_gene_sha256 = canonical_json_sha256(panel_genes)
    if pair_protocol.get("gene_names_sha256") != panel_gene_sha256:
        raise ValueError("Pair protocol gene-order hash is invalid")
    if protocol.get("gene_names_sha256") != panel_gene_sha256:
        raise ValueError("Evaluation gene order differs from the pair protocol")
    if int(protocol.get("gene_count", -1)) != len(panel_genes):
        raise ValueError("Evaluation gene count differs from the pair protocol")
    generation_sha = file_sha256(generation_manifest_path)
    pair_protocol_lineage = {
        "pair_selection_protocol_payload_sha256": pair_protocol_digest,
        "pair_selection_protocol_file_sha256": file_sha256(pair_protocol_path),
    }
    for payload, label in (
        (generation_protocol, "Generation protocol"),
        (protocol, "Evaluation protocol"),
        (completion, "Evaluation completion"),
    ):
        for field, expected in pair_protocol_lineage.items():
            if payload.get(field) != expected:
                raise ValueError(f"{label} has another {field} lineage")
    generation_lineage = {
        "generation_protocol_payload_sha256": generation_protocol_digest,
        "generation_protocol_file_sha256": file_sha256(generation_protocol_path),
    }
    for payload, label in (
        (protocol, "Evaluation protocol"),
        (completion, "Evaluation completion"),
    ):
        for field, expected in generation_lineage.items():
            if payload.get(field) != expected:
                raise ValueError(f"{label} has another {field} lineage")
    if generation_protocol.get("pair_manifest_sha256") != pair_sha:
        raise ValueError("Generation protocol used another RNA pair panel")
    if protocol.get("pair_manifest_sha256") != pair_sha:
        raise ValueError("Evaluation used another RNA pair panel")
    if protocol.get("generation_manifest_sha256") != generation_sha:
        raise ValueError("Evaluation used another generation manifest")
    if completion.get("pair_manifest_sha256") != pair_sha:
        raise ValueError("Evaluation completion has another pair-panel lineage")
    if completion.get("generation_manifest_sha256") != generation_sha:
        raise ValueError("Evaluation completion has another generation lineage")
    expected_preprocessing = {
        "img_size": expected_img_size,
        "cell_mask_channel": expected_cell_mask_channel,
        "use_amp": expected_use_amp,
        "verify_real_image_hashes": expected_verify_real_image_hashes,
    }
    for field, expected in expected_preprocessing.items():
        if expected is not None and protocol.get(field) != expected:
            raise ValueError(f"Evaluation preprocessing differs for {field}")
    if checkpoint_sha256 is not None and protocol.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Evaluation used another H&E-to-RNA checkpoint")
    if (
        evaluator_sanity_sha256 is not None
        and protocol.get("evaluator_sanity_sha256") != evaluator_sanity_sha256
    ):
        raise ValueError("Evaluation used another evaluator sanity report")
    expected_hashes = {
        "prediction_sha256": prediction_path,
        "per_image_metrics_sha256": per_image_path,
        "per_pair_metrics_sha256": per_pair_path,
        "evaluation_protocol_file_sha256": protocol_path,
    }
    for field, path in expected_hashes.items():
        if completion.get(field) != file_sha256(path):
            raise ValueError(f"Evaluation artifact hash differs for {path.name}")
    if completion.get("evaluation_protocol_payload_sha256") != protocol_digest:
        raise ValueError("Evaluation protocol payload hash differs from completion marker")
    generation_rows = read_csv(generation_manifest_path)
    expected_grid = {
        (pair_id, condition)
        for pair_id in pair_by_id
        for condition in ("A", "B")
    }
    generation_keys = [
        (row.get("pair_id", ""), row.get("condition", ""))
        for row in generation_rows
    ]
    if len(generation_keys) != len(expected_grid) or set(generation_keys) != expected_grid:
        raise ValueError("Generation manifest has an incomplete pair/condition grid")
    for row in generation_rows:
        pair = pair_by_id[row["pair_id"]]
        condition_key = row["condition"].lower()
        if (
            row.get("method") != method
            or int(row.get("generation_seed", -1)) != seed
            or row.get("condition_cell_id") != pair[f"rna_{condition_key}_id"]
        ):
            raise ValueError("Generation manifest identity differs from the pair panel")
    per_image = read_csv(per_image_path)
    per_pair = read_csv(per_pair_path)
    if int(completion.get("image_count", -1)) != len(expected_grid):
        raise ValueError("Evaluation completion has the wrong image count")
    if int(completion.get("pair_count", -1)) != len(pair_rows):
        raise ValueError("Evaluation completion has the wrong pair count")
    image_keys = [
        (row.get("pair_id", ""), row.get("condition", ""))
        for row in per_image
    ]
    if image_keys != generation_keys:
        raise ValueError("Per-image metrics do not match generation row order and identity")
    for row in per_image:
        pair = pair_by_id[row["pair_id"]]
        condition_key = row["condition"].lower()
        if (
            row.get("method") != method
            or int(row.get("generation_seed", -1)) != seed
            or row.get("condition_cell_id") != pair[f"rna_{condition_key}_id"]
            or row.get("spatial_block") != pair["spatial_block"]
        ):
            raise ValueError("Per-image metrics identity differs from the pair panel")
    pair_metric_ids = [row.get("pair_id", "") for row in per_pair]
    if len(pair_metric_ids) != len(pair_rows) or set(pair_metric_ids) != set(pair_by_id):
        raise ValueError("Per-pair metrics do not cover the frozen pair panel exactly once")
    for row in per_pair:
        pair = pair_by_id[row["pair_id"]]
        if (
            row.get("method") != method
            or int(row.get("generation_seed", -1)) != seed
            or row.get("spatial_block") != pair["spatial_block"]
        ):
            raise ValueError("Per-pair metrics identity differs from the pair panel")
    with np.load(prediction_path, allow_pickle=False) as payload:
        required = {
            "method",
            "display_name",
            "generation_seed",
            "pair_id",
            "spatial_block",
            "condition",
            "prediction_z",
            "target_z",
            "candidate_target_z",
            "correct_candidate_index",
        }
        missing = sorted(required.difference(payload.files))
        if missing:
            raise ValueError(f"predictions.npz is missing arrays: {missing}")
        if any(len(payload[key]) != len(generation_rows) for key in required):
            raise ValueError("predictions.npz arrays have inconsistent row counts")
        if set(payload["method"].astype(str)) != {method}:
            raise ValueError("predictions.npz contains another method")
        if set(payload["generation_seed"].astype(int)) != {seed}:
            raise ValueError("predictions.npz contains another generation seed")
        npz_keys = list(
            zip(
                payload["pair_id"].astype(str),
                payload["condition"].astype(str),
            )
        )
        if npz_keys != generation_keys:
            raise ValueError("predictions.npz does not match generation row order and identity")
        expected_blocks = np.asarray(
            [pair_by_id[pair_id]["spatial_block"] for pair_id, _ in generation_keys]
        )
        if not np.array_equal(payload["spatial_block"].astype(str), expected_blocks):
            raise ValueError("predictions.npz spatial blocks differ from the pair panel")
        prediction_z = np.asarray(payload["prediction_z"])
        target_z = np.asarray(payload["target_z"])
        candidate_z = np.asarray(payload["candidate_target_z"])
        correct_index = np.asarray(payload["correct_candidate_index"])
        gene_count = int(protocol.get("gene_count", -1))
        if (
            gene_count < 1
            or prediction_z.shape != (len(generation_rows), gene_count)
            or target_z.shape != prediction_z.shape
            or candidate_z.shape != (len(generation_rows), 8, gene_count)
            or correct_index.shape != (len(generation_rows),)
        ):
            raise ValueError("predictions.npz has an invalid RNA/candidate shape")
        for values in (prediction_z, target_z, candidate_z):
            if not np.isfinite(values).all():
                raise ValueError("predictions.npz contains NaN/Inf")
        expected_correct = np.asarray(
            [0 if condition == "A" else 1 for _, condition in generation_keys],
            dtype=np.int64,
        )
        if not np.array_equal(correct_index.astype(np.int64), expected_correct):
            raise ValueError("Correct candidate indices do not match RNA-A/RNA-B")
        if not np.array_equal(
            target_z,
            candidate_z[np.arange(len(generation_rows)), expected_correct],
        ):
            raise ValueError("Target RNA does not equal the designated retrieval candidate")
    return completion


def tensor_from_png(path: Path, img_size: int) -> Any:
    import torch
    import torch.nn.functional as F
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Generated image is not RGB: {path}")
        array = np.asarray(image, dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)
    if tensor.shape[-2:] != (img_size, img_size):
        tensor = F.interpolate(
            tensor[None], size=(img_size, img_size), mode="bilinear", align_corners=False, antialias=True
        )[0]
    return tensor


def make_dataset_class() -> type:
    import torch
    from torch.utils.data import Dataset
    from src.he2rna_validator import load_cell_mask

    class GeneratedRNADataset(Dataset):
        def __init__(self, generation_rows: Sequence[Mapping[str, str]], pair_by_id: Mapping[str, Mapping[str, str]], img_size: int, mask_channel: int) -> None:
            self.rows = list(generation_rows)
            self.pair_by_id = pair_by_id
            self.img_size = int(img_size)
            self.mask_channel = int(mask_channel)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            pair = self.pair_by_id[row["pair_id"]]
            rgb = tensor_from_png(Path(row["output_path"]), self.img_size)
            mask = load_cell_mask(
                pair["anchor_image_path"],
                img_size=self.img_size,
                cell_mask_channel=self.mask_channel,
            )
            return {"index": index, "image": torch.cat((rgb, mask), dim=0)}

    return GeneratedRNADataset


def infer(model: Any, dataset: Any, device: Any, batch_size: int, workers: int, use_amp: bool, gene_count: int) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader

    result = np.empty((len(dataset), gene_count), dtype=np.float32)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            indices = batch["index"].numpy()
            images = batch["image"].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                enabled=bool(use_amp and device.type == "cuda"),
            ):
                output = model(images)
            values = output.float().cpu().numpy()
            if values.shape != (len(indices), gene_count) or not np.isfinite(values).all():
                raise ValueError("Frozen evaluator returned invalid predictions")
            result[indices] = values
    return result


def main() -> None:
    args = parse_args()
    method = get_method(args.method)
    pair_manifest_path = args.panel_dir / "pair_manifest.csv"
    pair_protocol_path = args.panel_dir / "pair_selection_protocol.json"
    run_dir = (args.run_root / method.key / f"seed_{args.generation_seed}").resolve()
    output_dir = run_dir / "rna_evaluation"
    completion_path = output_dir / "evaluation_complete.json"
    require_files((pair_manifest_path, pair_protocol_path, args.checkpoint, args.evaluator_sanity))
    generation_rows = authenticate_generation(
        run_dir, pair_manifest_path, method.key, args.generation_seed
    )
    pair_rows = read_csv(pair_manifest_path)
    pair_by_id = {row["pair_id"]: row for row in pair_rows}
    panel = read_json(pair_protocol_path)
    pair_protocol_digest = validate_protocol_digest(
        panel, expected_stage="model_independent_pair_selection"
    )
    authenticate_pair_sources(panel)
    pair_protocol_file_sha256 = file_sha256(pair_protocol_path)
    generation_protocol_path = run_dir / "generation_protocol.json"
    generation_protocol = read_json(generation_protocol_path)
    generation_protocol_digest = validate_protocol_digest(
        generation_protocol, expected_stage="fixed_latent_generation"
    )
    generation_protocol_file_sha256 = file_sha256(generation_protocol_path)
    if panel.get("pair_manifest_sha256") != file_sha256(pair_manifest_path):
        raise ValueError("Pair manifest differs from its frozen protocol")
    if int(panel.get("pair_count", -1)) != len(pair_rows):
        raise ValueError("Pair protocol and manifest disagree on pair count")
    if set(pair_by_id) != {row["pair_id"] for row in generation_rows}:
        raise ValueError("Generation and pair panel contain different pairs")
    if args.verify_real_image_hashes:
        for row in pair_rows:
            expected = row.get("anchor_image_sha256")
            if expected and file_sha256(row["anchor_image_path"]) != expected:
                raise ValueError(f"Anchor image changed for {row['pair_id']}")

    sanity = read_json(args.evaluator_sanity)
    checkpoint_sha = file_sha256(args.checkpoint)
    if sanity.get("all_quality_gates_pass") is not True:
        raise ValueError("Frozen evaluator sanity gates did not pass")
    if sanity.get("eval_model_sha256") != checkpoint_sha:
        raise ValueError("Sanity report belongs to another H&E-to-RNA evaluator")
    sanity_sha = file_sha256(args.evaluator_sanity)
    if completion_path.is_file() and not args.overwrite:
        authenticate_evaluation(
            output_dir,
            pair_manifest_path,
            run_dir / "generation_manifest.csv",
            method.key,
            args.generation_seed,
            checkpoint_sha256=checkpoint_sha,
            evaluator_sanity_sha256=sanity_sha,
            expected_img_size=args.img_size,
            expected_cell_mask_channel=args.cell_mask_channel,
            expected_use_amp=args.use_amp,
            expected_verify_real_image_hashes=args.verify_real_image_hashes,
        )
        print(f"Authenticated completed evaluation: {output_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    completion_path.unlink(missing_ok=True)

    import torch
    from src.he2rna_validator import HE2RNA_VALIDATOR_FORMAT, load_he2rna_validator

    device = resolve_device(args.device)
    model, checkpoint = load_he2rna_validator(str(args.checkpoint), device)
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unexpected H&E-to-RNA checkpoint format")
    config = dict(checkpoint["model_config"])
    if config != sanity.get("eval_model_config"):
        raise ValueError("Evaluator configuration differs from sanity report")
    if config.get("preprocessing_mode") != "roi_crop" or float(config.get("context_fraction", -1)) != 0.0:
        raise ValueError("Primary RNA-control evaluation requires shortcut-resistant ROI crop")
    if checkpoint.get("split_manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError("H&E-to-RNA evaluator does not use the frozen C1 split")
    genes = [str(value) for value in checkpoint["gene_names"]]
    panel_genes = [str(value) for value in panel.get("gene_names", [])]
    if genes != panel_genes:
        raise ValueError("H&E-to-RNA evaluator gene order differs from the generator panel")
    if panel.get("gene_names_sha256") != canonical_json_sha256(genes):
        raise ValueError("Pair protocol gene-order hash is invalid")
    gene_mean = checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    if gene_mean.shape != (len(genes),) or gene_std.shape != (len(genes),):
        raise ValueError("Evaluator normalization vectors disagree with its gene order")
    if not np.isfinite(gene_mean).all() or np.any(gene_std <= 0) or not np.isfinite(gene_std).all():
        raise ValueError("Evaluator gene standard deviations are invalid")

    candidate_ids_by_pair = {
        row["pair_id"]: [str(value) for value in json.loads(row["retrieval_candidate_ids_json"])]
        for row in pair_rows
    }
    if any(len(ids) != 8 or len(set(ids)) != 8 for ids in candidate_ids_by_pair.values()):
        raise ValueError("Every pair must have eight unique retrieval candidates")
    all_target_ids = list(dict.fromkeys(value for ids in candidate_ids_by_pair.values() for value in ids))
    target_by_id = load_target_z(Path(panel["adata_path"]), all_target_ids, genes, gene_mean, gene_std)

    DatasetClass = make_dataset_class()
    dataset = DatasetClass(generation_rows, pair_by_id, args.img_size, args.cell_mask_channel)
    predictions = infer(
        model,
        dataset,
        device,
        args.batch_size,
        args.num_workers,
        args.use_amp,
        len(genes),
    )
    target_z = np.stack([target_by_id[row["condition_cell_id"]] for row in generation_rows])
    candidate_target_z = np.stack(
        [np.stack([target_by_id[value] for value in candidate_ids_by_pair[row["pair_id"]]]) for row in generation_rows]
    ).astype(np.float32)
    correct_index = np.asarray(
        [candidate_ids_by_pair[row["pair_id"]].index(row["condition_cell_id"]) for row in generation_rows],
        dtype=np.int64,
    )
    if not np.all(np.isin(correct_index, (0, 1))):
        raise ValueError("RNA-A/RNA-B must occupy candidate indices 0/1")

    retrieval = eight_way_retrieval(
        predictions,
        candidate_target_z,
        correct_index,
        distance="smooth_l1",
    ).per_query
    correct_distance = retrieval["correct_distance"].to_numpy(dtype=np.float64)
    alternate_index = 1 - correct_index
    alternate_z = candidate_target_z[np.arange(len(candidate_target_z)), alternate_index]
    alternate_distance = smooth_l1_rows(predictions, alternate_z)
    margin = alternate_distance - correct_distance
    assignment = np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, 0.5))

    per_image_rows = []
    for index, row in enumerate(generation_rows):
        pair = pair_by_id[row["pair_id"]]
        per_image_rows.append(
            {
                "method": method.key,
                "display_name": method.display_name,
                "generation_seed": args.generation_seed,
                "pair_id": row["pair_id"],
                "condition": row["condition"],
                "condition_cell_id": row["condition_cell_id"],
                "spatial_block": pair["spatial_block"],
                "correct_smooth_l1": float(correct_distance[index]),
                "paired_alternative_smooth_l1": float(alternate_distance[index]),
                "assignment_margin": float(margin[index]),
                "assignment_correct": float(assignment[index]),
                "retrieval_better_count": int(retrieval.iloc[index]["better_count"]),
                "retrieval_tie_count": int(retrieval.iloc[index]["tie_count"]),
                "retrieval_rank_8way": float(retrieval.iloc[index]["rank"]),
                "retrieval_top1": float(retrieval.iloc[index]["top1"]),
                "retrieval_reciprocal_rank": float(
                    retrieval.iloc[index]["reciprocal_rank"]
                ),
            }
        )
    atomic_write_csv(output_dir / "per_image_metrics.csv", per_image_rows)

    lookup = {(row["pair_id"], row["condition"]): index for index, row in enumerate(generation_rows)}
    per_pair_rows = []
    for pair in pair_rows:
        first = lookup[(pair["pair_id"], "A")]
        second = lookup[(pair["pair_id"], "B")]
        per_pair_rows.append(
            {
                "method": method.key,
                "display_name": method.display_name,
                "generation_seed": args.generation_seed,
                "pair_id": pair["pair_id"],
                "spatial_block": pair["spatial_block"],
                "rna_effect_smooth_l1": float(smooth_l1_rows(predictions[first : first + 1], predictions[second : second + 1])[0]),
                "rna_effect_cosine": float(cosine_distance_rows(predictions[first : first + 1], predictions[second : second + 1])[0]),
                "assignment_accuracy": float(np.mean(assignment[[first, second]])),
                "retrieval_top1": float(
                    retrieval.iloc[[first, second]]["top1"].mean()
                ),
                "retrieval_mrr": float(
                    retrieval.iloc[[first, second]]["reciprocal_rank"].mean()
                ),
            }
        )
    atomic_write_csv(output_dir / "per_pair_metrics.csv", per_pair_rows)
    np.savez_compressed(
        output_dir / "predictions.npz",
        method=np.asarray([method.key] * len(generation_rows)),
        display_name=np.asarray([method.display_name] * len(generation_rows)),
        generation_seed=np.full(len(generation_rows), args.generation_seed, dtype=np.int64),
        pair_id=np.asarray([row["pair_id"] for row in generation_rows]),
        spatial_block=np.asarray([pair_by_id[row["pair_id"]]["spatial_block"] for row in generation_rows]),
        condition=np.asarray([row["condition"] for row in generation_rows]),
        prediction_z=predictions.astype(np.float32),
        target_z=target_z.astype(np.float32),
        candidate_target_z=candidate_target_z,
        correct_candidate_index=correct_index,
    )
    protocol = {
        **protocol_header(),
        "stage": "frozen_he2rna_evaluation",
        "method": method.key,
        "display_name": method.display_name,
        "generation_seed": args.generation_seed,
        "primary_distance": "mean-per-gene SmoothL1 in evaluator-standardized z space",
        "retrieval": (
            "within-cell-type fixed 8-way candidate set; primary SmoothL1; "
            "expected credit under uniform random tie-breaking"
        ),
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "evaluator_sanity_path": str(args.evaluator_sanity.resolve()),
        "evaluator_sanity_sha256": sanity_sha,
        "sanity_gates_pass": True,
        "shortcut_resistant_roi_crop": True,
        "pair_manifest_sha256": file_sha256(pair_manifest_path),
        "pair_selection_protocol_payload_sha256": pair_protocol_digest,
        "pair_selection_protocol_file_sha256": pair_protocol_file_sha256,
        "generation_manifest_sha256": file_sha256(run_dir / "generation_manifest.csv"),
        "generation_protocol_payload_sha256": generation_protocol_digest,
        "generation_protocol_file_sha256": generation_protocol_file_sha256,
        "gene_names_sha256": canonical_json_sha256(genes),
        "gene_count": len(genes),
        "img_size": args.img_size,
        "cell_mask_channel": args.cell_mask_channel,
        "use_amp": args.use_amp,
        "verify_real_image_hashes": args.verify_real_image_hashes,
    }
    protocol["protocol_sha256"] = canonical_json_sha256(protocol)
    protocol_path = output_dir / "evaluation_protocol.json"
    atomic_write_json(protocol_path, protocol)
    completion = {
        **protocol_header(),
        "method": method.key,
        "generation_seed": args.generation_seed,
        "image_count": len(generation_rows),
        "pair_count": len(pair_rows),
        "pair_manifest_sha256": file_sha256(pair_manifest_path),
        "pair_selection_protocol_payload_sha256": pair_protocol_digest,
        "pair_selection_protocol_file_sha256": pair_protocol_file_sha256,
        "generation_manifest_sha256": file_sha256(run_dir / "generation_manifest.csv"),
        "generation_protocol_payload_sha256": generation_protocol_digest,
        "generation_protocol_file_sha256": generation_protocol_file_sha256,
        "prediction_sha256": file_sha256(output_dir / "predictions.npz"),
        "per_image_metrics_sha256": file_sha256(output_dir / "per_image_metrics.csv"),
        "per_pair_metrics_sha256": file_sha256(output_dir / "per_pair_metrics.csv"),
        "evaluation_protocol_payload_sha256": protocol["protocol_sha256"],
        "evaluation_protocol_file_sha256": file_sha256(protocol_path),
    }
    atomic_write_json(completion_path, completion)
    authenticate_evaluation(
        output_dir,
        pair_manifest_path,
        run_dir / "generation_manifest.csv",
        method.key,
        args.generation_seed,
        checkpoint_sha256=checkpoint_sha,
        evaluator_sanity_sha256=sanity_sha,
        expected_img_size=args.img_size,
        expected_cell_mask_channel=args.cell_mask_channel,
        expected_use_amp=args.use_amp,
        expected_verify_real_image_hashes=args.verify_real_image_hashes,
    )
    print(f"Completed frozen RNA evaluation: {output_dir}")


if __name__ == "__main__":
    main()
