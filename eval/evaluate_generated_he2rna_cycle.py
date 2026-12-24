#!/usr/bin/env python3
"""Evaluate frozen RGB corpora with a frozen H&E-to-RNA predictor.


This is an offline, paired evaluation: it never regenerates images.  For every
held-out cell it combines each generated RGB PNG with the same target-cell
polygon mask recovered from the paired real TIFF, then predicts the 282-gene
RNA vector with a frozen ROI-aware evaluator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import anndata as ad
import numpy as np
import scipy
import scipy.sparse
import tifffile
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.five_model_suite import (  # noqa: E402
    C1_SPLIT_SHA256,
    METHODS,
    MethodSpec,
    authenticate_run,
    file_sha256,
    fixed_generation_fingerprint,
    read_csv_rows,
    run_directory,
    scientific_metric_fingerprint,
)
from src.he2rna_validator import (  # noqa: E402
    HE2RNA_VALIDATOR_FORMAT,
    load_cell_mask,
    load_he2rna_validator,
    program_indices,
)
from src.utils import normalize_rgb  # noqa: E402


OFFICIAL_ARCH_V2_HPARAMS = MethodSpec(
    report_method="GeneFlow-OfficialArch-V2Hparams",
    display_name="Official architecture + GeneFlowV2 hyperparameters",
    directory="official_arch_v2_hparams",
    source_method="GeneFlow-OfficialArch-V2Hparams",
    v2_variant=None,
    output_suffix="dopri5_conditional",
)


VIEW_ORDER = tuple(method.directory for method in METHODS) + (
    "real",
    "mask_only_null",
)
MODEL_VIEWS = tuple(method.directory for method in METHODS)
DISPLAY_NAMES = {method.directory: method.display_name for method in METHODS}
DISPLAY_NAMES["real"] = "Paired real H&E (ceiling)"
DISPLAY_NAMES["mask_only_null"] = "Constant RGB + paired real mask (null)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result_root",
        default="eval/results/c1_guarded_5method_imgq_v1",
    )
    parser.add_argument(
        "--official_arch_v2_hparams_run",
        default=None,
        help=(
            "Optional completed image-quality run for the official GeneFlow "
            "architecture trained with GeneFlowV2 hyperparameters. When set, "
            "it is authenticated and evaluated as a sixth paired corpus."
        ),
    )
    parser.add_argument(
        "--output_dir",
        default=(
            "eval/results/c1_guarded_5method_he2rna_cycle_v1/"
            "seed_1000_robust_resnet50"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "h100_results/geneflowv2_final_counterfactual_audit/"
            "robust_he2rna_eval_resnet50/best_he2rna_validator.pt"
        ),
    )
    parser.add_argument(
        "--evaluator_sanity",
        default=(
            "h100_results/geneflowv2_final_counterfactual_audit/"
            "evaluator_sanity/robust_evaluator_sanity.json"
        ),
    )
    parser.add_argument(
        "--adata",
        default=(
            "processed_data/processed_data/"
            "Xenium_V1_hSkin_Melanoma_Base_FFPE/adata.h5ad"
        ),
    )
    parser.add_argument(
        "--split_manifest",
        default="h100_results/splits/c1_spatial_80_20_seed42.json",
    )
    parser.add_argument("--generation_seed", type=int, default=1000)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--cell_mask_channel", type=int, default=-2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_cells", type=int, default=-1)
    parser.add_argument("--selection_seed", type=int, default=42)
    parser.add_argument("--retrieval_pool_size", type=int, default=32)
    parser.add_argument("--retrieval_seed", type=int, default=1701)
    parser.add_argument("--bootstrap_repeats", type=int, default=1000)
    parser.add_argument("--bootstrap_seed", type=int, default=2718)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--save_predictions", action="store_true")
    parser.add_argument(
        "--allow_non_robust_evaluator",
        action="store_true",
        help="Allow a predictor that is not strict roi_crop/context_fraction=0.",
    )
    args = parser.parse_args()
    if args.generation_seed not in (1000, 2000, 3000):
        raise ValueError("generation_seed must be one of 1000, 2000, 3000")
    if args.img_size < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("img_size/batch_size must be positive and workers non-negative")
    if args.retrieval_pool_size < 2:
        raise ValueError("retrieval_pool_size must be at least 2")
    if args.bootstrap_repeats < 0:
        raise ValueError("bootstrap_repeats must be non-negative")
    return args


def evaluation_methods(args: argparse.Namespace) -> tuple[MethodSpec, ...]:
    methods = tuple(METHODS)
    if args.official_arch_v2_hparams_run is not None:
        methods += (OFFICIAL_ARCH_V2_HPARAMS,)
    return methods


def configure_views(methods: Sequence[MethodSpec]) -> None:
    global MODEL_VIEWS, VIEW_ORDER, DISPLAY_NAMES
    directories = tuple(method.directory for method in methods)
    if len(directories) != len(set(directories)):
        raise ValueError("Evaluation method directories must be unique")
    MODEL_VIEWS = directories
    VIEW_ORDER = directories + ("real", "mask_only_null")
    DISPLAY_NAMES = {method.directory: method.display_name for method in methods}
    DISPLAY_NAMES["real"] = "Paired real H&E (ceiling)"
    DISPLAY_NAMES["mask_only_null"] = "Constant RGB + paired real mask (null)"


def read_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def tensor_from_uint8(rgb: np.ndarray, img_size: int) -> torch.Tensor:
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 HWC RGB, got {rgb.shape}/{rgb.dtype}")
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
    tensor = tensor.div_(255.0)
    if tensor.shape[-2:] != (img_size, img_size):
        tensor = F.interpolate(
            tensor[None],
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]
    return tensor


def load_generated_rgb(path: Path, img_size: int) -> torch.Tensor:
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Generated image is not RGB: {path} ({image.mode})")
        rgb = np.array(image, dtype=np.uint8, copy=True)
    if rgb.shape[:2] != (img_size, img_size):
        raise ValueError(f"Generated image has unexpected shape {rgb.shape}: {path}")
    return tensor_from_uint8(rgb, img_size)


def real_rgb_from_tiff(array: np.ndarray, img_size: int) -> torch.Tensor:
    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError(f"Expected HWC TIFF with >=3 channels, got {array.shape}")
    rgb = np.asarray(array[..., :3])
    if rgb.dtype != np.uint8:
        rgb = normalize_rgb(rgb)
    else:
        rgb = rgb.copy()
    return tensor_from_uint8(rgb, img_size)


class PairedCycleDataset(Dataset):
    def __init__(
        self,
        cell_ids: Sequence[str],
        generated_paths: Mapping[str, Sequence[Path]],
        real_paths: Sequence[Path],
        img_size: int,
        cell_mask_channel: int,
    ) -> None:
        self.cell_ids = list(cell_ids)
        self.generated_paths = {
            name: list(paths) for name, paths in generated_paths.items()
        }
        self.real_paths = list(real_paths)
        self.img_size = int(img_size)
        self.cell_mask_channel = int(cell_mask_channel)
        expected = len(self.cell_ids)
        if len(self.real_paths) != expected:
            raise ValueError("real path count does not match cell count")
        for name in MODEL_VIEWS:
            if len(self.generated_paths[name]) != expected:
                raise ValueError(f"generated path count mismatch for {name}")

    def __len__(self) -> int:
        return len(self.cell_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        real_path = self.real_paths[index]
        array = tifffile.imread(str(real_path))
        mask = load_cell_mask(
            array,
            img_size=self.img_size,
            cell_mask_channel=self.cell_mask_channel,
        )
        rgb_views = [
            load_generated_rgb(self.generated_paths[name][index], self.img_size)
            for name in MODEL_VIEWS
        ]
        rgb_views.append(real_rgb_from_tiff(array, self.img_size))
        # This control exposes only the target-cell mask geometry to the
        # evaluator. Pixels inside the ROI are a constant mid-gray and the
        # evaluator's normal preprocessing whites out pixels outside the ROI.
        rgb_views.append(torch.full_like(rgb_views[-1], 0.5))
        rgb = torch.stack(rgb_views)
        masks = mask.unsqueeze(0).expand(rgb.shape[0], -1, -1, -1)
        images = torch.cat((rgb, masks), dim=1)
        return {"index": index, "images": images}


@dataclass(frozen=True)
class InputBundle:
    cell_ids: list[str]
    generated_paths: dict[str, list[Path]]
    real_paths: list[Path]
    corpus_protocol: dict[str, Any]


def authenticate_inputs(args: argparse.Namespace) -> InputBundle:
    result_root = Path(args.result_root).resolve()
    runs = []
    rows_by_view: dict[str, dict[str, dict[str, str]]] = {}
    for method in evaluation_methods(args):
        if method == OFFICIAL_ARCH_V2_HPARAMS:
            root = Path(args.official_arch_v2_hparams_run).resolve()
        else:
            root = run_directory(result_root, method, args.generation_seed)
        run = authenticate_run(method, args.generation_seed, root)
        runs.append(run)
        rows = read_csv_rows(root / "pairs_manifest.csv")
        rows_by_view[method.directory] = {str(row["cell_id"]): row for row in rows}

    reference = runs[0]
    reference_generation_fingerprint = fixed_generation_fingerprint(
        reference.generation_protocol
    )
    reference_metric_fingerprint = scientific_metric_fingerprint(
        reference.metric_protocol
    )
    for run in runs[1:]:
        if run.cell_ids != reference.cell_ids:
            raise ValueError(f"Cell order differs between {reference.root} and {run.root}")
        if run.noise != reference.noise:
            raise ValueError(f"Noise pairing differs between {reference.root} and {run.root}")
        if run.real_images != reference.real_images:
            raise ValueError(f"Real-image pairing differs at {run.root}")
        if (
            fixed_generation_fingerprint(run.generation_protocol)
            != reference_generation_fingerprint
        ):
            raise ValueError(f"Generation fingerprint differs at {run.root}")
        if (
            scientific_metric_fingerprint(run.metric_protocol)
            != reference_metric_fingerprint
        ):
            raise ValueError(f"Metric fingerprint differs at {run.root}")

    cell_ids = list(reference.cell_ids)
    split = read_json(Path(args.split_manifest).resolve())
    if split.get("manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError("Unexpected guarded split manifest SHA")
    split_val_ids = [str(value) for value in split["val_cell_ids"]]
    if cell_ids != split_val_ids:
        raise ValueError("Corpus cell IDs are not the complete ordered validation split")

    selected = np.arange(len(cell_ids), dtype=np.int64)
    if 0 < args.max_cells < len(cell_ids):
        rng = np.random.default_rng(args.selection_seed)
        selected = np.sort(rng.choice(len(cell_ids), size=args.max_cells, replace=False))
        cell_ids = [cell_ids[int(index)] for index in selected]

    generated_paths: dict[str, list[Path]] = {}
    for name in MODEL_VIEWS:
        paths = [
            Path(rows_by_view[name][cell_id]["generated_rgb_path"]).resolve()
            for cell_id in cell_ids
        ]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing generated image(s), first={missing[0]}")
        generated_paths[name] = paths

    real_paths = [Path(reference.real_images[cell_id][0]).resolve() for cell_id in cell_ids]
    missing_real = [str(path) for path in real_paths if not path.is_file()]
    if missing_real:
        raise FileNotFoundError(f"Missing real TIFF(s), first={missing_real[0]}")

    protocol = {
        "result_root": str(result_root),
        "generation_seed": int(args.generation_seed),
        "model_views": list(MODEL_VIEWS),
        "view_order": list(VIEW_ORDER),
        "full_cell_count": len(reference.cell_ids),
        "evaluated_cell_count": len(cell_ids),
        "max_cells": int(args.max_cells),
        "selection_seed": int(args.selection_seed),
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "split_manifest_sha256": split["manifest_sha256"],
        "shared_generation_fingerprint": reference_generation_fingerprint,
        "shared_metric_fingerprint": reference_metric_fingerprint,
        "cross_run_fingerprints_authenticated": True,
        "runs": {
            run.method.directory: {
                "root": str(run.root.resolve()),
                "pairs_manifest_sha256": file_sha256(run.root / "pairs_manifest.csv"),
                "generation_protocol_sha256": file_sha256(
                    run.root / "generation_protocol.json"
                ),
                "noise_pairing_authenticated": True,
            }
            for run in runs
        },
    }
    return InputBundle(cell_ids, generated_paths, real_paths, protocol)


def dense_matrix(matrix: Any) -> np.ndarray:
    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def load_targets(
    adata_path: Path,
    cell_ids: Sequence[str],
    gene_names: Sequence[str],
    cell_type_key: str = "cell_type",
) -> tuple[np.ndarray, list[str]]:
    adata = ad.read_h5ad(adata_path)
    obs_names = adata.obs_names.astype(str)
    var_names = adata.var_names.astype(str)
    row_indices = obs_names.get_indexer(cell_ids)
    gene_indices = var_names.get_indexer(gene_names)
    if np.any(row_indices < 0):
        raise ValueError("Some evaluation cell IDs are absent from AnnData")
    if np.any(gene_indices < 0):
        missing = [gene_names[index] for index in np.flatnonzero(gene_indices < 0)]
        raise ValueError(f"Predictor genes absent from AnnData: {missing}")
    if scipy.sparse.issparse(adata.X):
        values = adata.X[row_indices, :][:, gene_indices]
    else:
        values = adata.X[np.ix_(row_indices, gene_indices)]
    targets = dense_matrix(values)
    if cell_type_key in adata.obs:
        raw_labels = adata.obs.iloc[row_indices][cell_type_key]
        labels = ["<missing>" if value is None else str(value) for value in raw_labels]
    else:
        labels = ["<unknown>" for _ in cell_ids]
    if targets.shape != (len(cell_ids), len(gene_names)):
        raise ValueError(f"Unexpected target matrix shape {targets.shape}")
    if not np.isfinite(targets).all():
        raise ValueError("RNA target matrix contains non-finite values")
    return targets, labels


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


@torch.inference_mode()
def infer_predictions(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    num_genes: int,
) -> dict[str, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    predictions = {
        name: np.empty((len(dataset), num_genes), dtype=np.float32)
        for name in VIEW_ORDER
    }
    amp_enabled = bool(use_amp and device.type == "cuda")
    for batch in tqdm(loader, desc="H&E->RNA", unit="cell"):
        indices = batch["index"].numpy()
        images = batch["images"]
        batch_cells, view_count = images.shape[:2]
        flattened = images.flatten(0, 1).to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            enabled=amp_enabled,
        ):
            output = model(flattened)
        output = output.float().cpu().numpy().reshape(batch_cells, view_count, num_genes)
        if not np.isfinite(output).all():
            raise ValueError("Predictor produced non-finite values")
        for view_index, name in enumerate(VIEW_ORDER):
            predictions[name][indices] = output[:, view_index]
    return predictions


def column_pearson(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    numerator = np.sum(x * y, axis=0)
    denominator = np.sqrt(np.sum(x * x, axis=0) * np.sum(y * y, axis=0))
    result = np.full(numerator.shape, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def row_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    numerator = np.sum(first * second, axis=1, dtype=np.float64)
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    result = np.full(len(first), np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def row_pearson(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = first - first.mean(axis=1, keepdims=True)
    y = second - second.mean(axis=1, keepdims=True)
    return row_cosine(x, y)


def residualize_by_group(values: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    residual = np.asarray(values, dtype=np.float32).copy()
    labels_array = np.asarray(labels, dtype=object)
    for label in sorted(set(labels)):
        indices = np.flatnonzero(labels_array == label)
        residual[indices] -= residual[indices].mean(axis=0, keepdims=True)
    return residual


def normalized_rows(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 0)


def make_derangement(indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shuffled = np.asarray(indices, dtype=np.int64).copy()
    rng.shuffle(shuffled)
    mapping = np.full(int(indices.max()) + 1, -1, dtype=np.int64)
    mapping[shuffled] = np.roll(shuffled, 1)
    return mapping


@dataclass(frozen=True)
class RetrievalPlan:
    global_blocks: tuple[np.ndarray, ...]
    within_type_blocks: tuple[np.ndarray, ...]
    global_shuffle: np.ndarray
    within_type_shuffle: np.ndarray


def make_retrieval_plan(
    labels: Sequence[str], pool_size: int, seed: int
) -> RetrievalPlan:
    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(labels), dtype=np.int64)
    global_order = all_indices.copy()
    rng.shuffle(global_order)
    global_blocks = tuple(
        global_order[start : start + pool_size]
        for start in range(0, len(global_order), pool_size)
        if len(global_order[start : start + pool_size]) >= 2
    )
    global_shuffle = make_derangement(all_indices, rng)

    labels_array = np.asarray(labels, dtype=object)
    within_blocks: list[np.ndarray] = []
    within_shuffle = np.full(len(labels), -1, dtype=np.int64)
    for label in sorted(set(labels)):
        indices = np.flatnonzero(labels_array == label).astype(np.int64)
        if len(indices) < 2:
            continue
        order = indices.copy()
        rng.shuffle(order)
        for start in range(0, len(order), pool_size):
            block = order[start : start + pool_size]
            if len(block) >= 2:
                within_blocks.append(block)
        mapping = make_derangement(indices, rng)
        within_shuffle[indices] = mapping[indices]
    return RetrievalPlan(
        global_blocks=global_blocks,
        within_type_blocks=tuple(within_blocks),
        global_shuffle=global_shuffle,
        within_type_shuffle=within_shuffle,
    )


def retrieval_metrics(
    prediction_z: np.ndarray,
    target_z: np.ndarray,
    blocks: Iterable[np.ndarray],
) -> dict[str, float | int]:
    prediction = normalized_rows(prediction_z)
    target = normalized_rows(target_z)
    ranks: list[np.ndarray] = []
    candidate_counts: list[np.ndarray] = []
    for indices in blocks:
        scores = prediction[indices] @ target[indices].T
        diagonal = np.diag(scores)
        rank = 1 + np.sum(scores > diagonal[:, None], axis=1)
        ranks.append(rank.astype(np.int64))
        candidate_counts.append(np.full(len(indices), len(indices), dtype=np.int64))
    if not ranks:
        return {
            "evaluated_count": 0,
            "top1": float("nan"),
            "top5": float("nan"),
            "mrr": float("nan"),
            "mean_candidate_count": float("nan"),
        }
    rank_values = np.concatenate(ranks)
    counts = np.concatenate(candidate_counts)
    return {
        "evaluated_count": int(len(rank_values)),
        "top1": float(np.mean(rank_values <= 1)),
        "top5": float(np.mean(rank_values <= 5)),
        "mrr": float(np.mean(1.0 / rank_values)),
        "mean_candidate_count": float(np.mean(counts)),
    }


def shuffled_margin(
    prediction_z: np.ndarray,
    target_z: np.ndarray,
    shuffle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = shuffle >= 0
    prediction = normalized_rows(prediction_z)
    target = normalized_rows(target_z)
    true_scores = np.sum(prediction * target, axis=1)
    shuffled_scores = np.full(len(target), np.nan, dtype=np.float64)
    shuffled_scores[valid] = np.sum(
        prediction[valid] * target[shuffle[valid]], axis=1
    )
    return true_scores, shuffled_scores, true_scores - shuffled_scores


def row_smooth_l1_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Mean gene-balanced SmoothL1 distance for each standardized RNA row."""
    absolute = np.abs(
        np.asarray(first, dtype=np.float32)
        - np.asarray(second, dtype=np.float32)
    )
    loss = np.where(absolute < 1.0, 0.5 * absolute**2, absolute - 0.5)
    return np.mean(loss, axis=1, dtype=np.float64)


def smooth_l1_shuffled_comparison(
    prediction_z: np.ndarray,
    target_z: np.ndarray,
    shuffle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compare true and shuffled targets with the predictor's training loss.

    The margin is ``negative_distance - true_distance``, hence larger is
    better. Pair accuracy is one for a positive margin, zero for a negative
    margin, and one half for an exact tie. Invalid within-group mappings stay
    NaN and are excluded from summaries.
    """
    valid = shuffle >= 0
    true_distance = row_smooth_l1_distance(prediction_z, target_z)
    shuffled_distance = np.full(len(target_z), np.nan, dtype=np.float64)
    shuffled_distance[valid] = row_smooth_l1_distance(
        prediction_z[valid], target_z[shuffle[valid]]
    )
    margin = shuffled_distance - true_distance
    pair_accuracy = np.full(len(target_z), np.nan, dtype=np.float64)
    pair_accuracy[valid] = np.where(
        margin[valid] > 0.0,
        1.0,
        np.where(margin[valid] < 0.0, 0.0, 0.5),
    )
    return true_distance, shuffled_distance, margin, pair_accuracy


def finite_summary(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"mean": float("nan"), "median": float("nan"), "count": 0}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "count": int(len(finite)),
    }


def program_pairwise_rank_accuracy(
    prediction: np.ndarray,
    target: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    target_delta = target[first] - target[second]
    prediction_delta = prediction[first] - prediction[second]
    valid = target_delta != 0
    if not np.any(valid):
        return float("nan")
    correct = np.sign(prediction_delta[valid]) == np.sign(target_delta[valid])
    tied = prediction_delta[valid] == 0
    return float(np.mean(correct.astype(np.float64) + 0.5 * tied))


def evaluate_view(
    name: str,
    prediction_z: np.ndarray,
    target_z: np.ndarray,
    target_expression: np.ndarray,
    gene_mean: np.ndarray,
    gene_std: np.ndarray,
    gene_names: Sequence[str],
    labels: Sequence[str],
    retrieval_plan: RetrievalPlan,
    program_pairs: tuple[np.ndarray, np.ndarray],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    prediction_expression = prediction_z * gene_std[None] + gene_mean[None]
    error_z = prediction_z - target_z
    error_expression = prediction_expression - target_expression
    per_cell_mae_z = np.mean(np.abs(error_z), axis=1)
    per_cell_cosine = row_cosine(prediction_z, target_z)
    per_cell_pearson = row_pearson(prediction_z, target_z)
    gene_pearson = column_pearson(prediction_z, target_z)
    shuffled_gene_pearson = column_pearson(
        prediction_z, target_z[retrieval_plan.global_shuffle]
    )
    residual_prediction = residualize_by_group(prediction_z, labels)
    residual_target = residualize_by_group(target_z, labels)
    residual_gene_pearson = column_pearson(residual_prediction, residual_target)
    global_true, global_shuffled, global_margin = shuffled_margin(
        prediction_z, target_z, retrieval_plan.global_shuffle
    )
    within_true, within_shuffled, within_margin = shuffled_margin(
        prediction_z, target_z, retrieval_plan.within_type_shuffle
    )
    (
        global_smooth_l1_true,
        global_smooth_l1_shuffled,
        global_smooth_l1_margin,
        global_smooth_l1_pair_accuracy,
    ) = smooth_l1_shuffled_comparison(
        prediction_z, target_z, retrieval_plan.global_shuffle
    )
    (
        within_smooth_l1_true,
        within_smooth_l1_shuffled,
        within_smooth_l1_margin,
        within_smooth_l1_pair_accuracy,
    ) = smooth_l1_shuffled_comparison(
        prediction_z, target_z, retrieval_plan.within_type_shuffle
    )
    global_retrieval = retrieval_metrics(
        prediction_z, target_z, retrieval_plan.global_blocks
    )
    within_retrieval = retrieval_metrics(
        prediction_z, target_z, retrieval_plan.within_type_blocks
    )

    gene_rows = []
    for index, gene in enumerate(gene_names):
        gene_rows.append(
            {
                "view": name,
                "display_name": DISPLAY_NAMES[name],
                "gene": gene,
                "gene_pearson": gene_pearson[index],
                "within_cell_type_gene_pearson": residual_gene_pearson[index],
                "shuffled_target_gene_pearson": shuffled_gene_pearson[index],
                "standardized_mae": float(np.mean(np.abs(error_z[:, index]))),
                "expression_mae": float(
                    np.mean(np.abs(error_expression[:, index]))
                ),
            }
        )

    program_rows = []
    first, second = program_pairs
    for program, indices in program_indices(gene_names).items():
        if not indices:
            continue
        predicted_program = prediction_expression[:, indices].mean(axis=1)
        target_program = target_expression[:, indices].mean(axis=1)
        pearson = column_pearson(
            predicted_program[:, None], target_program[:, None]
        )[0]
        spearman = column_pearson(
            rankdata(predicted_program)[:, None], rankdata(target_program)[:, None]
        )[0]
        program_rows.append(
            {
                "view": name,
                "display_name": DISPLAY_NAMES[name],
                "program": program,
                "genes": "|".join(gene_names[index] for index in indices),
                "gene_count": len(indices),
                "pearson": pearson,
                "spearman": spearman,
                "mae": float(np.mean(np.abs(predicted_program - target_program))),
                "pairwise_rank_accuracy": program_pairwise_rank_accuracy(
                    predicted_program, target_program, first, second
                ),
            }
        )

    summary = {
        "view": name,
        "display_name": DISPLAY_NAMES[name],
        "sample_count": len(target_z),
        "standardized_mae": float(np.mean(np.abs(error_z))),
        "standardized_smooth_l1": float(
            np.mean(np.where(np.abs(error_z) < 1, 0.5 * error_z**2, np.abs(error_z) - 0.5))
        ),
        "expression_mae": float(np.mean(np.abs(error_expression))),
        "mean_gene_pearson": finite_summary(gene_pearson)["mean"],
        "median_gene_pearson": finite_summary(gene_pearson)["median"],
        "finite_gene_pearson_count": finite_summary(gene_pearson)["count"],
        "within_cell_type_mean_gene_pearson": finite_summary(
            residual_gene_pearson
        )["mean"],
        "within_cell_type_median_gene_pearson": finite_summary(
            residual_gene_pearson
        )["median"],
        "shuffled_target_mean_gene_pearson": finite_summary(
            shuffled_gene_pearson
        )["mean"],
        "per_cell_cosine_mean": finite_summary(per_cell_cosine)["mean"],
        "per_cell_cosine_median": finite_summary(per_cell_cosine)["median"],
        "per_cell_pearson_mean": finite_summary(per_cell_pearson)["mean"],
        "global_true_vs_shuffled_margin_mean": finite_summary(global_margin)["mean"],
        "global_true_beats_shuffled_fraction": float(
            np.nanmean(global_true > global_shuffled)
        ),
        "within_type_true_vs_shuffled_margin_mean": finite_summary(within_margin)[
            "mean"
        ],
        "within_type_true_beats_shuffled_fraction": float(
            np.nanmean(within_true > within_shuffled)
        ),
        "global_smooth_l1_true_distance_mean": finite_summary(
            global_smooth_l1_true
        )["mean"],
        "global_smooth_l1_shuffled_distance_mean": finite_summary(
            global_smooth_l1_shuffled
        )["mean"],
        "global_smooth_l1_margin_mean": finite_summary(
            global_smooth_l1_margin
        )["mean"],
        "global_smooth_l1_pair_accuracy": finite_summary(
            global_smooth_l1_pair_accuracy
        )["mean"],
        "within_type_smooth_l1_true_distance_mean": finite_summary(
            within_smooth_l1_true
        )["mean"],
        "within_type_smooth_l1_shuffled_distance_mean": finite_summary(
            within_smooth_l1_shuffled
        )["mean"],
        "within_type_smooth_l1_margin_mean": finite_summary(
            within_smooth_l1_margin
        )["mean"],
        "within_type_smooth_l1_pair_accuracy": finite_summary(
            within_smooth_l1_pair_accuracy
        )["mean"],
        "global_retrieval_top1": global_retrieval["top1"],
        "global_retrieval_top5": global_retrieval["top5"],
        "global_retrieval_mrr": global_retrieval["mrr"],
        "global_retrieval_candidate_count_mean": global_retrieval[
            "mean_candidate_count"
        ],
        "within_type_retrieval_top1": within_retrieval["top1"],
        "within_type_retrieval_top5": within_retrieval["top5"],
        "within_type_retrieval_mrr": within_retrieval["mrr"],
        "within_type_retrieval_candidate_count_mean": within_retrieval[
            "mean_candidate_count"
        ],
    }
    per_cell = {
        "standardized_mae": per_cell_mae_z,
        "cosine": per_cell_cosine,
        "pearson": per_cell_pearson,
        "global_margin": global_margin,
        "within_type_margin": within_margin,
        "global_smooth_l1_margin": global_smooth_l1_margin,
        "global_smooth_l1_pair_accuracy": global_smooth_l1_pair_accuracy,
        "within_type_smooth_l1_margin": within_smooth_l1_margin,
        "within_type_smooth_l1_pair_accuracy": within_smooth_l1_pair_accuracy,
    }
    return summary, gene_rows, program_rows, per_cell


def normal_paired_comparison(
    first: np.ndarray, second: np.ndarray, higher_is_better: bool
) -> dict[str, float | int]:
    difference = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    if not higher_is_better:
        difference = -difference
    difference = difference[np.isfinite(difference)]
    if not len(difference):
        return {
            "paired_count": 0,
            "oriented_mean_difference": float("nan"),
            "normal_ci95_low": float("nan"),
            "normal_ci95_high": float("nan"),
            "first_win_fraction": float("nan"),
        }
    mean = float(np.mean(difference))
    standard_error = float(np.std(difference, ddof=1) / np.sqrt(len(difference)))
    return {
        "paired_count": int(len(difference)),
        "oriented_mean_difference": mean,
        "normal_ci95_low": mean - 1.96 * standard_error,
        "normal_ci95_high": mean + 1.96 * standard_error,
        "first_win_fraction": float(np.mean(difference > 0)),
    }


def bootstrap_mean_ci(
    difference: np.ndarray, repeats: int, seed: int
) -> tuple[float, float]:
    values = np.asarray(difference, dtype=np.float64)
    values = values[np.isfinite(values)]
    if repeats <= 0 or not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(repeats, dtype=np.float64)
    chunk = 25
    for start in range(0, repeats, chunk):
        current = min(chunk, repeats - start)
        indices = rng.integers(0, len(values), size=(current, len(values)))
        means[start : start + current] = values[indices].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(low), float(high)


def rankings(summary_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    methods = [row for row in summary_rows if row["view"] in MODEL_VIEWS]
    directions = {
        "mean_gene_pearson": True,
        "within_cell_type_mean_gene_pearson": True,
        "standardized_mae": False,
        "per_cell_cosine_mean": True,
        "within_type_true_vs_shuffled_margin_mean": True,
        "within_type_smooth_l1_margin_mean": True,
        "within_type_smooth_l1_pair_accuracy": True,
        "within_type_retrieval_mrr": True,
    }
    result = {}
    for metric, higher_is_better in directions.items():
        ordered = sorted(
            methods,
            key=lambda row: float(row[metric]),
            reverse=higher_is_better,
        )
        result[metric] = [str(row["view"]) for row in ordered]
    return result


def main() -> None:
    args = parse_args()
    configure_views(evaluation_methods(args))
    checkpoint_path = Path(args.checkpoint).resolve()
    sanity_path = Path(args.evaluator_sanity).resolve()
    adata_path = Path(args.adata).resolve()
    output_dir = Path(args.output_dir).resolve()
    for required in (checkpoint_path, sanity_path, adata_path, Path(args.split_manifest)):
        if not required.is_file():
            raise FileNotFoundError(required)
    if (output_dir / "evaluation_complete.json").exists():
        raise FileExistsError(f"Evaluation is already complete: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    model, checkpoint = load_he2rna_validator(str(checkpoint_path), device)
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unexpected evaluator checkpoint format")
    config = checkpoint["model_config"]
    robust = (
        config.get("preprocessing_mode", "masked_full_patch") == "roi_crop"
        and float(config.get("context_fraction", 0.15)) == 0.0
    )
    if not robust and not args.allow_non_robust_evaluator:
        raise ValueError(
            "Primary evaluation requires roi_crop/context_fraction=0; use the "
            "explicit override only for a sensitivity analysis"
        )
    sanity = read_json(sanity_path)
    if robust and sanity.get("all_quality_gates_pass") is not True:
        raise ValueError("Robust evaluator sanity quality gates did not pass")
    checkpoint_sha256 = file_sha256(checkpoint_path)
    if sanity.get("eval_model_sha256") != checkpoint_sha256:
        raise ValueError(
            "Evaluator sanity report belongs to a different H&E->RNA checkpoint"
        )
    if sanity.get("eval_model_config") != config:
        raise ValueError(
            "Evaluator sanity model configuration differs from the checkpoint"
        )
    if checkpoint.get("split_manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError("Evaluator was not trained with the authenticated C1 split")

    inputs = authenticate_inputs(args)
    gene_names = [str(value) for value in checkpoint["gene_names"]]
    gene_mean = checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    targets, labels = load_targets(adata_path, inputs.cell_ids, gene_names)
    target_z = (targets - gene_mean[None]) / gene_std[None]

    dataset = PairedCycleDataset(
        inputs.cell_ids,
        inputs.generated_paths,
        inputs.real_paths,
        img_size=args.img_size,
        cell_mask_channel=args.cell_mask_channel,
    )
    predictions = infer_predictions(
        model,
        dataset,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=args.use_amp,
        num_genes=len(gene_names),
    )

    retrieval_plan = make_retrieval_plan(
        labels, args.retrieval_pool_size, args.retrieval_seed
    )
    program_rng = np.random.default_rng(args.retrieval_seed + 1)
    program_first = program_rng.integers(0, len(inputs.cell_ids), size=20000)
    program_second = program_rng.integers(0, len(inputs.cell_ids), size=20000)

    summary_rows: list[dict[str, Any]] = []
    gene_rows: list[dict[str, Any]] = []
    program_rows: list[dict[str, Any]] = []
    per_cell_by_view: dict[str, dict[str, np.ndarray]] = {}
    for name in VIEW_ORDER:
        summary, current_genes, current_programs, per_cell = evaluate_view(
            name,
            predictions[name],
            target_z,
            targets,
            gene_mean,
            gene_std,
            gene_names,
            labels,
            retrieval_plan,
            (program_first, program_second),
        )
        summary_rows.append(summary)
        gene_rows.extend(current_genes)
        program_rows.extend(current_programs)
        per_cell_by_view[name] = per_cell

    per_cell_rows = []
    for index, cell_id in enumerate(inputs.cell_ids):
        row: dict[str, Any] = {"cell_id": cell_id, "cell_type": labels[index]}
        for name in VIEW_ORDER:
            for metric, values in per_cell_by_view[name].items():
                row[f"{name}__{metric}"] = values[index]
        per_cell_rows.append(row)

    comparison_rows = []
    metrics = {
        "standardized_mae": False,
        "cosine": True,
        "global_margin": True,
        "within_type_margin": True,
        "global_smooth_l1_margin": True,
        "global_smooth_l1_pair_accuracy": True,
        "within_type_smooth_l1_margin": True,
        "within_type_smooth_l1_pair_accuracy": True,
    }
    for first_index, first_name in enumerate(MODEL_VIEWS):
        for second_name in MODEL_VIEWS[first_index + 1 :]:
            for metric, higher_is_better in metrics.items():
                result = normal_paired_comparison(
                    per_cell_by_view[first_name][metric],
                    per_cell_by_view[second_name][metric],
                    higher_is_better=higher_is_better,
                )
                comparison_rows.append(
                    {
                        "first": first_name,
                        "second": second_name,
                        "metric": metric,
                        "positive_means_first_is_better": True,
                        **result,
                    }
                )

    bootstrap_rows = []
    reference = "matched" if "matched" in MODEL_VIEWS else MODEL_VIEWS[0]
    for other in MODEL_VIEWS:
        if other == reference:
            continue
        for metric, higher_is_better in metrics.items():
            difference = (
                per_cell_by_view[reference][metric]
                - per_cell_by_view[other][metric]
            )
            if not higher_is_better:
                difference = -difference
            low, high = bootstrap_mean_ci(
                difference,
                args.bootstrap_repeats,
                args.bootstrap_seed
                + 100 * MODEL_VIEWS.index(other)
                + list(metrics).index(metric),
            )
            bootstrap_rows.append(
                {
                    "reference": reference,
                    "other": other,
                    "metric": metric,
                    "positive_means_reference_is_better": True,
                    "oriented_mean_difference": finite_summary(difference)["mean"],
                    "bootstrap_repeats": args.bootstrap_repeats,
                    "bootstrap_ci95_low": low,
                    "bootstrap_ci95_high": high,
                }
            )

    write_csv(output_dir / "cycle_summary.csv", summary_rows)
    write_csv(output_dir / "per_gene_metrics.csv", gene_rows)
    write_csv(output_dir / "program_metrics.csv", program_rows)
    write_csv(output_dir / "per_cell_metrics.csv", per_cell_rows)
    if comparison_rows:
        write_csv(output_dir / "paired_comparisons.csv", comparison_rows)
    if bootstrap_rows:
        write_csv(output_dir / "matched_reference_bootstrap.csv", bootstrap_rows)

    if args.save_predictions:
        prediction_payload = {
            "cell_ids": np.asarray(inputs.cell_ids),
            "gene_names": np.asarray(gene_names),
            "target_expression": targets.astype(np.float32),
            "target_z": target_z.astype(np.float32),
            **{f"prediction_z__{name}": predictions[name] for name in VIEW_ORDER},
        }
        np.savez(output_dir / "predictions.npz", **prediction_payload)

    protocol = {
        "evaluation": "generated_rgb_to_rna_cycle_consistency_v1",
        "paired_offline_evaluation": True,
        "target_matrix": "AnnData.X (checkpoint training layer=None)",
        "model_views": list(MODEL_VIEWS),
        "view_order": list(VIEW_ORDER),
        "mask_policy": (
            "Every view uses the paired real TIFF appended target-cell polygon "
            "mask. Model RGB views come from generated PNGs; the real ceiling "
            "uses paired real RGB; mask_only_null uses constant RGB=0.5."
        ),
        "shuffle_controls": {
            "distance": "mean per-gene SmoothL1 in checkpoint z-space",
            "margin": "shuffled-target distance minus true-target distance",
            "pair_accuracy": "1 if margin>0, 0 if margin<0, 0.5 for a tie",
            "global_shuffle": "deterministic bijective derangement",
            "within_type_shuffle": (
                "deterministic bijective derangement inside each cell_type"
            ),
        },
        "input_authentication": inputs.corpus_protocol,
        "evaluator": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "format": checkpoint.get("format"),
            "implementation": str(Path(__file__).resolve()),
            "implementation_sha256": file_sha256(Path(__file__).resolve()),
            "model_config": config,
            "training_variant": checkpoint.get("training_variant"),
            "training_seed": checkpoint.get("training", {}).get("seed"),
            "best_epoch": checkpoint.get("best_epoch"),
            "split_manifest_sha256": checkpoint.get("split_manifest_sha256"),
            "checkpoint_schema_version": checkpoint.get("checkpoint_schema_version"),
            "selection_split_manifest_sha256": checkpoint.get(
                "selection_split_manifest_sha256"
            ),
            "selection_metrics": checkpoint.get("selection_metrics"),
            "independent_test_role": checkpoint.get("independent_test_role"),
            "independent_test_metrics": checkpoint.get("independent_test_metrics"),
            "validation_metrics": checkpoint.get("validation_metrics"),
            "robust_roi_only": robust,
            "sanity_report": str(sanity_path),
            "sanity_report_sha256": file_sha256(sanity_path),
            "sanity_quality_gates_pass": sanity.get("all_quality_gates_pass"),
        },
        "gene_count": len(gene_names),
        "gene_names_sha256": hashlib.sha256(
            "\n".join(gene_names).encode("utf-8")
        ).hexdigest(),
        "cell_count": len(inputs.cell_ids),
        "cell_type_count": len(set(labels)),
        "generation_seed": args.generation_seed,
        "retrieval_pool_size": args.retrieval_pool_size,
        "retrieval_seed": args.retrieval_seed,
        "bootstrap_repeats": args.bootstrap_repeats,
        "bootstrap_seed": args.bootstrap_seed,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "device": str(device),
        "use_amp": bool(args.use_amp and device.type == "cuda"),
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "anndata": ad.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "known_limitation": (
            "The evaluator used an inner spatial development split for model "
            "selection and evaluated the authenticated outer spatial holdout only "
            "after selection. It is still trained on the same patient cohort as "
            "the generators, so this is not external-cohort validation."
            if checkpoint.get("selection_split_role") == "inner_spatial_dev"
            and checkpoint.get("outer_test_evaluated_during_selection") is False
            else
            "The frozen predictor did not receive validation cells in gradient "
            "training, but its best epoch was selected on this spatial-validation "
            "split; treat this as a comparative diagnostic rather than a pristine "
            "third-party test."
        ),
    }
    write_json(output_dir / "evaluation_protocol.json", protocol)
    summary_payload = {
        "generation_seed": args.generation_seed,
        "cell_count": len(inputs.cell_ids),
        "evaluator": (
            "robust_" + str(config.get("backbone", "unknown"))
            if robust
            else "non_robust_"
            + str(config.get("backbone", "unknown"))
            + "_sensitivity"
        ),
        "summary": {row["view"]: row for row in summary_rows},
        "programs": program_rows,
        "rankings": rankings(summary_rows),
        "interpretation_guardrail": (
            "Higher RNA-cycle consistency supports RNA/morphology agreement, but "
            "does not alone identify which architecture component caused it."
        ),
    }
    write_json(output_dir / "evaluation_summary.json", summary_payload)

    output_files = [
        "cycle_summary.csv",
        "per_gene_metrics.csv",
        "program_metrics.csv",
        "per_cell_metrics.csv",
        "evaluation_protocol.json",
        "evaluation_summary.json",
    ]
    if comparison_rows:
        output_files.append("paired_comparisons.csv")
    if bootstrap_rows:
        output_files.append("matched_reference_bootstrap.csv")
    if args.save_predictions:
        output_files.append("predictions.npz")
    completion = {
        "complete": True,
        "generation_seed": args.generation_seed,
        "cell_count": len(inputs.cell_ids),
        "outputs": {
            name: {"sha256": file_sha256(output_dir / name), "bytes": (output_dir / name).stat().st_size}
            for name in output_files
        },
    }
    write_json(output_dir / "evaluation_complete.json", completion)
    print(json.dumps(json_safe(summary_payload["rankings"]), indent=2))
    print(f"Completed H&E->RNA cycle evaluation: {output_dir}")


if __name__ == "__main__":
    main()
