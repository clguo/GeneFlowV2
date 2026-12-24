#!/usr/bin/env python3
"""Use a model-independent visually distinct RNA pair to compare GeneFlow and GeneFlowV2.

The RNA pair is selected only from held-out real H&E patches: among different
annotated cell types (when labels are available), choose the pair with the
largest downsampled RGB L1 distance.  Neither generator participates in pair
selection.  Both selected RNAs are then generated from the exact same initial
noise tensor by original GeneFlow and GeneFlowV2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rectified.training_utils import load_image_paths, set_seed
from src.dataset import CellImageGeneDataset
from src.geneflowv2_model import GENEFLOWV2_ARCHITECTURE, GeneFlowV2Model, checkpoint_method
from src.single_model import RNAtoHnEModel
from src.spatial_split import dataset_view, load_split_manifest
from src.utils import parse_adata


KNOWLEDGE_PROGRAMS = {
    "melanocyte_melanoma": ("MITF", "MLANA", "PMEL", "TYR", "DCT"),
    "proliferation": ("MKI67", "TOP2A", "PCNA", "CDK1", "MCM2"),
    "immune_t_cell": ("PTPRC", "CD3D", "CD3E", "NKG7", "MS4A1"),
    "stromal_fibroblast": ("COL1A1", "COL1A2", "DCN", "LUM", "ACTA2"),
    "endothelial": ("PECAM1", "VWF", "KDR", "CLDN5"),
    "epithelial_keratin": ("KRT5", "KRT14", "KRT17", "KRT19", "EPCAM"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the maximum real-H&E visual-difference RNA pair independently "
            "of the models, then compare GeneFlow with GeneFlowV2 under one shared seed."
        )
    )
    parser.add_argument("--geneflow_model_path", required=True)
    parser.add_argument("--v2_model_path", required=True)
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--layer", default=None)
    parser.add_argument("--gene_symbols", default=None)
    parser.add_argument("--missing_gene_symbols", default=None)
    parser.add_argument("--concat_mask", action="store_true", default=False)
    parser.add_argument("--cell_type", nargs="*", default=None)
    parser.add_argument("--exclude_cell_type", nargs="*", default=None)
    parser.add_argument("--cell_type_label", default="cell_type")
    parser.add_argument("--min_total_counts", type=int, default=0)
    parser.add_argument("--max_total_counts", type=float, default=np.inf)
    parser.add_argument("--min_total_pct", type=float, default=0.0)
    parser.add_argument("--max_total_pct", type=float, default=1.0)
    parser.add_argument("--nsamples_test", type=int, default=-1)
    parser.add_argument("--normalize_aux", action="store_true", default=False)

    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--img_channels", type=int, default=4)
    parser.add_argument(
        "--num_candidates",
        type=int,
        default=64,
        help="Number of held-out RNAs searched exhaustively (all N choose 2 pairs).",
    )
    parser.add_argument(
        "--candidate_cell_ids",
        nargs="*",
        default=None,
        help=(
            "Optional explicit held-out cell IDs. This bypasses candidate search "
            "and is intended for rerunning a pair whose model-independent "
            "selection provenance is supplied with --pair_provenance_summary."
        ),
    )
    parser.add_argument(
        "--pair_provenance_summary",
        default=None,
        help=(
            "Summary JSON from a prior model-independent real-H&E selection. "
            "Required with --candidate_cell_ids; its rank-1 pair must match the "
            "explicit IDs exactly."
        ),
    )
    parser.add_argument(
        "--num_pairs",
        type=int,
        default=6,
        help="Number of visually distinct A/B RNA pairs to render.",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed_noise_seed", type=int, default=123)
    parser.add_argument("--gen_steps", type=int, default=50)
    parser.add_argument(
        "--v2_guidance_scale",
        type=float,
        default=1.0,
        help="Set to 1.0 for an unguided architecture-only comparison.",
    )
    parser.add_argument(
        "--search_resolution",
        type=int,
        default=64,
        help="RGB resolution used for exhaustive visual-distance search.",
    )
    parser.add_argument(
        "--pairwise_block_size",
        type=int,
        default=8,
        help="Block size for pairwise distance calculation.",
    )
    return parser.parse_args()


def strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state.items()
    }


def checkpoint_state(checkpoint: object, prefer_ema: bool = False) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary")
    if prefer_ema and isinstance(checkpoint.get("ema_model_state_dict"), dict):
        return strip_module_prefix(checkpoint["ema_model_state_dict"])
    for key in ("model_state_dict", "model"):
        if isinstance(checkpoint.get(key), dict):
            return strip_module_prefix(checkpoint[key])
    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return strip_module_prefix(checkpoint)
    raise ValueError("Could not find a model state_dict in checkpoint")


def infer_original_architecture(
    state: dict[str, torch.Tensor], rna_dim: int
) -> dict[str, object]:
    """Infer GeneFlow ablation switches stored implicitly in old checkpoints."""
    relation_key = "rna_encoder.gene_relation_factors_head.weight"
    use_gene_relations = relation_key in state
    relation_rank = 50
    if use_gene_relations:
        relation_out = int(state[relation_key].shape[0])
        denominator = 2 * rna_dim
        if relation_out % denominator:
            raise ValueError(
                f"Cannot infer relation rank: {relation_key} has shape "
                f"{tuple(state[relation_key].shape)} for {rna_dim} genes"
            )
        relation_rank = relation_out // denominator

    use_layer_norm = any(
        re.fullmatch(r"rna_encoder\.encoder\.\d+\.weight", key)
        and value.ndim == 1
        for key, value in state.items()
    )
    use_residual_blocks = any(".main_branch." in key for key in state)
    use_multi_head_attention = any(
        key.startswith("rna_encoder.feature_attention.") for key in state
    )
    use_feature_gating = any(
        key.startswith("rna_encoder.feature_gate.") for key in state
    )
    use_gene_attention = "rna_encoder.gene_attention" in state

    first_input_width = None
    candidate_keys = sorted(
        key
        for key, value in state.items()
        if key.startswith("rna_encoder.encoder.")
        and key.endswith("weight")
        and value.ndim == 2
    )
    for key in candidate_keys:
        width = int(state[key].shape[1])
        if width in {rna_dim, 2 * rna_dim}:
            first_input_width = width
            break
    concat_mask = first_input_width == 2 * rna_dim

    return {
        "concat_mask": concat_mask,
        "relation_rank": relation_rank,
        "use_gene_attention": use_gene_attention,
        "use_multi_head_attention": use_multi_head_attention,
        "use_feature_gating": use_feature_gating,
        "use_residual_blocks": use_residual_blocks,
        "use_layer_norm": use_layer_norm,
        "use_gene_relations": use_gene_relations,
    }


def load_original_geneflow(
    path: str,
    device: torch.device,
    rna_dim: int,
    img_size: int,
    img_channels: int,
) -> tuple[RNAtoHnEModel, dict[str, object]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint_state(checkpoint, prefer_ema=False)
    architecture = infer_original_architecture(state, rna_dim)
    model = RNAtoHnEModel(
        rna_dim=rna_dim,
        img_channels=img_channels,
        img_size=img_size,
        model_channels=128,
        num_res_blocks=2,
        attention_resolutions=(16,),
        dropout=0.1,
        channel_mult=(1, 2, 2, 2),
        use_checkpoint=False,
        num_heads=2,
        num_head_channels=16,
        use_scale_shift_norm=True,
        resblock_updown=True,
        use_new_attention_order=True,
        **architecture,
    )
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "Original GeneFlow checkpoint does not match the paper/default single-cell "
            "architecture inferred from its keys. Confirm that --geneflow_model_path "
            "points to the original single-cell checkpoint."
        ) from error
    del checkpoint, state
    return model.to(device).eval(), architecture


def load_v2(
    path: str, device: torch.device
) -> tuple[GeneFlowV2Model, dict[str, object], list[str], dict[str, object]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint_method(checkpoint) != "GeneFlowV2":
        raise ValueError("--v2_model_path is not a GeneFlowV2 checkpoint")
    if checkpoint.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError("GeneFlowV2 checkpoint architecture is incompatible")
    config = dict(checkpoint["model_config"])
    genes = [str(gene) for gene in checkpoint.get("gene_names", [])]
    if not genes:
        raise ValueError("GeneFlowV2 checkpoint is missing gene_names")
    model = GeneFlowV2Model(**config)
    model.load_state_dict(checkpoint_state(checkpoint, prefer_ema=True), strict=True)
    metadata = {
        "epoch": int(checkpoint.get("epoch", -1)) + 1,
        "split_manifest_sha256": checkpoint.get("split_manifest_sha256"),
        "weights": "ema_model_state_dict",
    }
    del checkpoint
    return model.to(device).eval(), config, genes, metadata


@torch.inference_mode()
def euler_generate(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor],
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    initial_noise: torch.Tensor,
    num_steps: int,
) -> torch.Tensor:
    x = initial_noise.clone()
    batch_size = expression.shape[0]
    dt = 1.0 / num_steps
    for step in range(num_steps):
        t = torch.full(
            (batch_size,), step * dt, dtype=x.dtype, device=x.device
        )
        x = x + velocity_fn(x, t, expression, gene_mask) * dt
    return x.clamp(0.0, 1.0)


@torch.inference_mode()
def generate_panel(
    model_name: str,
    model: torch.nn.Module,
    loader: DataLoader,
    shared_noise: torch.Tensor,
    device: torch.device,
    num_steps: int,
    v2_guidance_scale: float,
) -> tuple[torch.Tensor, list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs: list[torch.Tensor] = []
    expressions: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    real_images: list[torch.Tensor] = []
    cell_ids: list[str] = []

    if model_name == "GeneFlowV2":
        velocity_fn = lambda x, t, rna, mask: model.forward_with_cfg(
            x, t, rna, gene_mask=mask, guidance_scale=v2_guidance_scale
        )
    elif model_name == "GeneFlow":
        velocity_fn = lambda x, t, rna, mask: model(x, t, rna, mask)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    for batch in tqdm(loader, desc=f"{model_name}: one seed, RNA panel"):
        expression = batch["gene_expr"].to(device)
        gene_mask = batch.get("gene_mask")
        if gene_mask is not None:
            gene_mask = gene_mask.to(device)
        batch_noise = shared_noise.expand(expression.shape[0], -1, -1, -1)
        generated = euler_generate(
            velocity_fn,
            expression,
            gene_mask,
            batch_noise,
            num_steps=num_steps,
        )
        outputs.append(generated.cpu())
        expressions.append(expression.cpu())
        masks.append(
            gene_mask.cpu()
            if gene_mask is not None
            else torch.ones_like(expression, device="cpu")
        )
        real_images.append(batch["image"].cpu())
        cell_ids.extend(str(cell_id) for cell_id in batch["cell_id"])

    return (
        torch.cat(outputs),
        cell_ids,
        torch.cat(expressions),
        torch.cat(masks),
        torch.cat(real_images),
    )


def pairwise_rgb_l1(
    images: torch.Tensor, resolution: int, block_size: int
) -> torch.Tensor:
    rgb = images[:, :3].float().clamp(0, 1)
    rgb = F.adaptive_avg_pool2d(rgb, (resolution, resolution)).flatten(1)
    count = rgb.shape[0]
    distances = torch.empty(count, count, dtype=torch.float32)
    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        difference = torch.abs(rgb[start:stop, None] - rgb[None])
        distances[start:stop] = difference.mean(dim=-1)
    distances.fill_diagonal_(float("-inf"))
    return distances


def maximum_pair(
    distances: torch.Tensor, labels: list[str] | None = None
) -> tuple[int, int, float]:
    eligible_distances = distances.clone()
    if labels is not None and len(set(labels)) > 1:
        for first, first_label in enumerate(labels):
            for second, second_label in enumerate(labels):
                if first_label == second_label:
                    eligible_distances[first, second] = float("-inf")
    flat_index = int(torch.argmax(eligible_distances).item())
    count = distances.shape[0]
    first, second = divmod(flat_index, count)
    if first > second:
        first, second = second, first
    return first, second, float(distances[first, second].item())


def top_diverse_pairs(
    distances: torch.Tensor,
    count: int,
    labels: list[str] | None = None,
) -> list[tuple[int, int, float]]:
    """Return high-distance pairs while avoiding one outlier in every row."""
    candidates: list[tuple[int, int, float]] = []
    for first in range(distances.shape[0]):
        for second in range(first + 1, distances.shape[1]):
            if labels is not None and labels[first] == labels[second]:
                continue
            candidates.append(
                (first, second, float(distances[first, second].item()))
            )
    candidates.sort(key=lambda item: item[2], reverse=True)
    if not candidates:
        return [maximum_pair(distances, labels=labels)]

    selected: list[tuple[int, int, float]] = []
    selected_indices: set[tuple[int, int]] = set()
    used_cells: set[int] = set()
    used_type_pairs: set[tuple[str, str]] = set()

    def add_stage(require_new_cells: bool, require_new_type_pair: bool) -> None:
        for pair in candidates:
            if len(selected) >= count:
                return
            first, second, _ = pair
            pair_key = (first, second)
            if pair_key in selected_indices:
                continue
            if require_new_cells and (first in used_cells or second in used_cells):
                continue
            type_key = None
            if labels is not None:
                type_key = tuple(sorted((labels[first], labels[second])))
                if require_new_type_pair and type_key in used_type_pairs:
                    continue
            selected.append(pair)
            selected_indices.add(pair_key)
            used_cells.update((first, second))
            if type_key is not None:
                used_type_pairs.add(type_key)

    # First maximize biological/type diversity, then fill without repeatedly
    # using the same extreme cell, and only finally allow cell reuse.
    add_stage(require_new_cells=True, require_new_type_pair=True)
    add_stage(require_new_cells=True, require_new_type_pair=False)
    add_stage(require_new_cells=False, require_new_type_pair=False)
    return selected[:count]


def load_cell_type_labels(
    adata_path: str, obs_key: str, cell_ids: list[str]
) -> list[str] | None:
    """Return labels in candidate order, or None when the annotation is absent."""
    try:
        import anndata as ad

        adata = ad.read_h5ad(adata_path, backed="r")
        try:
            if obs_key not in adata.obs:
                print(
                    f"Warning: adata.obs[{obs_key!r}] is absent; selecting the "
                    "largest real-H&E pair without a cell-type constraint."
                )
                return None
            labels = adata.obs[obs_key].astype(str).reindex(cell_ids)
            if labels.isna().any():
                print(
                    f"Warning: {int(labels.isna().sum())} candidates lack {obs_key}; "
                    "selecting without a cell-type constraint."
                )
                return None
            return labels.tolist()
        finally:
            if getattr(adata, "file", None) is not None:
                adata.file.close()
    except Exception as error:
        print(
            f"Warning: could not load cell-type labels ({error}); selecting the "
            "largest real-H&E pair without a cell-type constraint."
        )
        return None


def choose_knowledge_enriched_candidates(
    validation_cell_ids: list[str],
    expr_df,
    cell_type_labels: list[str] | None,
    count: int,
    seed: int,
) -> tuple[list[int], list[dict[str, object]]]:
    """Seed the candidate pool with known programs and annotated cell types."""
    id_to_index = {
        str(cell_id): index for index, cell_id in enumerate(validation_cell_ids)
    }
    valid_expression = expr_df.loc[validation_cell_ids]
    selected_ids: list[str] = []
    selected_metadata: list[dict[str, object]] = []

    def add(cell_id: str, source: str, label: str, score: float) -> None:
        cell_id = str(cell_id)
        if cell_id in selected_ids or len(selected_ids) >= count:
            return
        selected_ids.append(cell_id)
        selected_metadata.append(
            {
                "cell_id": cell_id,
                "source": source,
                "label": label,
                "score": float(score),
            }
        )

    for program, requested_genes in KNOWLEDGE_PROGRAMS.items():
        present_genes = [
            gene for gene in requested_genes if gene in valid_expression.columns
        ]
        if not present_genes:
            continue
        scores = valid_expression[present_genes].mean(axis=1)
        cell_id = str(scores.idxmax())
        add(cell_id, "program_high", program, float(scores.loc[cell_id]))

    if cell_type_labels is not None:
        labels_by_id = dict(zip(validation_cell_ids, cell_type_labels))
        label_counts: dict[str, int] = {}
        for label in cell_type_labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        for label, _ in sorted(
            label_counts.items(), key=lambda item: (-item[1], item[0])
        ):
            group_ids = [
                cell_id
                for cell_id in validation_cell_ids
                if labels_by_id[cell_id] == label
            ]
            if not group_ids:
                continue
            total_expression = valid_expression.loc[group_ids].sum(axis=1)
            cell_id = str(total_expression.idxmax())
            add(
                cell_id,
                "cell_type_representative",
                label,
                float(total_expression.loc[cell_id]),
            )

    random_order = torch.randperm(
        len(validation_cell_ids), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    for index in random_order:
        if len(selected_ids) >= count:
            break
        cell_id = validation_cell_ids[index]
        add(cell_id, "random_fill", "", 0.0)

    return [id_to_index[cell_id] for cell_id in selected_ids], selected_metadata


def upper_triangle_values(distances: torch.Tensor) -> np.ndarray:
    indices = torch.triu_indices(distances.shape[0], distances.shape[1], offset=1)
    return distances[indices[0], indices[1]].numpy()


def pair_metrics(
    images: torch.Tensor, first: int, second: int, search_distance: float
) -> dict[str, float]:
    a = images[first].float().clamp(0, 1)
    b = images[second].float().clamp(0, 1)
    difference = a - b
    rgb_difference = difference[:3]
    result = {
        "search_rgb_l1": float(search_distance),
        "full_rgb_l1": float(rgb_difference.abs().mean().item()),
        "full_rgb_rmse": float(torch.sqrt(rgb_difference.square().mean()).item()),
    }
    if a.shape[0] > 3:
        result["aux_l1"] = float(difference[3:].abs().mean().item())
    return result


def distribution_summary(distances: torch.Tensor) -> dict[str, float]:
    values = upper_triangle_values(distances)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def tensor_to_rgb(image: torch.Tensor) -> np.ndarray:
    return image[:3].detach().float().clamp(0, 1).permute(1, 2, 0).numpy()


def save_rgb(path: Path, image: torch.Tensor) -> None:
    plt.imsave(path, tensor_to_rgb(image))


def normalized_delta(first: torch.Tensor, second: torch.Tensor) -> np.ndarray:
    delta = torch.abs(first[:3].float() - second[:3].float())
    maximum = float(delta.max().item())
    if maximum > 0:
        delta = delta / maximum
    return delta.clamp(0, 1).permute(1, 2, 0).numpy()


def knowledge_program_scores(
    expression_row: torch.Tensor, gene_names: list[str]
) -> dict[str, float]:
    gene_to_index = {gene: index for index, gene in enumerate(gene_names)}
    scores: dict[str, float] = {}
    for program, requested_genes in KNOWLEDGE_PROGRAMS.items():
        indices = [gene_to_index[gene] for gene in requested_genes if gene in gene_to_index]
        if indices:
            scores[program] = float(expression_row[indices].float().mean().item())
    return scores


def top_rna_differences(
    first: torch.Tensor,
    second: torch.Tensor,
    gene_names: list[str],
    count: int = 12,
) -> list[dict[str, float | str]]:
    difference = torch.abs(first.float() - second.float())
    top_count = min(count, difference.numel())
    indices = torch.topk(difference, k=top_count).indices.tolist()
    return [
        {
            "gene": gene_names[index],
            "rna_a": float(first[index].item()),
            "rna_b": float(second[index].item()),
            "absolute_difference": float(difference[index].item()),
        }
        for index in indices
    ]


def selected_pair_record(
    selector: str,
    pair: tuple[int, int, float],
    cell_ids: list[str],
    expression: torch.Tensor,
    real_images: torch.Tensor,
    geneflow_images: torch.Tensor,
    v2_images: torch.Tensor,
    real_distances: torch.Tensor,
    geneflow_distances: torch.Tensor,
    v2_distances: torch.Tensor,
    cell_type_labels: list[str] | None = None,
    gene_names: list[str] | None = None,
    candidate_metadata: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    first, second, _ = pair
    rna_delta = expression[first].float() - expression[second].float()
    cell_id_a, cell_id_b = cell_ids[first], cell_ids[second]
    type_a = cell_type_labels[first] if cell_type_labels is not None else None
    type_b = cell_type_labels[second] if cell_type_labels is not None else None
    metadata_a = (candidate_metadata or {}).get(cell_id_a, {})
    metadata_b = (candidate_metadata or {}).get(cell_id_b, {})
    gene_names = gene_names or [f"gene_{index}" for index in range(expression.shape[1])]
    return {
        "selector": selector,
        "index_a": first,
        "index_b": second,
        "cell_id_a": cell_id_a,
        "cell_id_b": cell_id_b,
        "cell_type_a": type_a,
        "cell_type_b": type_b,
        "rna_a": {
            "cell_id": cell_id_a,
            "cell_type": type_a,
            "candidate_source": metadata_a.get("source", ""),
            "candidate_label": metadata_a.get("label", ""),
            "knowledge_program_scores": knowledge_program_scores(
                expression[first], gene_names
            ),
        },
        "rna_b": {
            "cell_id": cell_id_b,
            "cell_type": type_b,
            "candidate_source": metadata_b.get("source", ""),
            "candidate_label": metadata_b.get("label", ""),
            "knowledge_program_scores": knowledge_program_scores(
                expression[second], gene_names
            ),
        },
        "rna_l1": float(rna_delta.abs().mean().item()),
        "rna_l2": float(torch.sqrt(rna_delta.square().mean()).item()),
        "top_rna_differences": top_rna_differences(
            expression[first], expression[second], gene_names
        ),
        "real_he": pair_metrics(
            real_images,
            first,
            second,
            float(real_distances[first, second].item()),
        ),
        "geneflow": pair_metrics(
            geneflow_images,
            first,
            second,
            float(geneflow_distances[first, second].item()),
        ),
        "v2": pair_metrics(
            v2_images,
            first,
            second,
            float(v2_distances[first, second].item()),
        ),
    }


def save_selected_images(
    output_dir: Path,
    record: dict[str, object],
    real_images: torch.Tensor,
    geneflow_images: torch.Tensor,
    v2_images: torch.Tensor,
) -> None:
    pair_dir = output_dir / "selected_pairs" / str(record["selector"])
    pair_dir.mkdir(parents=True, exist_ok=True)
    first, second = int(record["index_a"]), int(record["index_b"])
    for label, images in (
        ("real", real_images),
        ("geneflow", geneflow_images),
        ("v2", v2_images),
    ):
        save_rgb(pair_dir / f"{label}_rna_a.png", images[first])
        save_rgb(pair_dir / f"{label}_rna_b.png", images[second])
        plt.imsave(
            pair_dir / f"{label}_absolute_delta_normalized.png",
            normalized_delta(images[first], images[second]),
        )


def create_comparison_figure(
    path: Path,
    records: list[dict[str, object]],
    real_images: torch.Tensor,
    geneflow_images: torch.Tensor,
    v2_images: torch.Tensor,
) -> None:
    fig, axes = plt.subplots(len(records), 8, figsize=(25, 4.2 * len(records)))
    if len(records) == 1:
        axes = np.expand_dims(axes, axis=0)
    titles = [
        "Real target A",
        "Real target B",
        "GeneFlow: RNA A",
        "GeneFlow: RNA B",
        "GeneFlow |delta|",
        "GeneFlowV2: RNA A",
        "GeneFlowV2: RNA B",
        "GeneFlowV2 |delta|",
    ]
    for row_index, record in enumerate(records):
        first, second = int(record["index_a"]), int(record["index_b"])
        type_a = str(record.get("cell_type_a") or "unlabelled")
        type_b = str(record.get("cell_type_b") or "unlabelled")
        rna_a = record["rna_a"]
        rna_b = record["rna_b"]
        reason_a = str(rna_a.get("candidate_label") or rna_a.get("candidate_source") or "")
        reason_b = str(rna_b.get("candidate_label") or rna_b.get("candidate_source") or "")
        top_genes = ", ".join(
            str(item["gene"]) for item in record["top_rna_differences"][:4]
        )
        panels = [
            tensor_to_rgb(real_images[first]),
            tensor_to_rgb(real_images[second]),
            tensor_to_rgb(geneflow_images[first]),
            tensor_to_rgb(geneflow_images[second]),
            normalized_delta(geneflow_images[first], geneflow_images[second]),
            tensor_to_rgb(v2_images[first]),
            tensor_to_rgb(v2_images[second]),
            normalized_delta(v2_images[first], v2_images[second]),
        ]
        for column, (panel, title) in enumerate(zip(panels, titles)):
            axes[row_index, column].imshow(panel)
            if column == 0:
                title = (
                    f"Real RNA A\n{type_a}\n{reason_a}\n{record['cell_id_a']}"
                )
            elif column == 1:
                title = (
                    f"Real RNA B\n{type_b}\n{reason_b}\n{record['cell_id_b']}"
                )
            axes[row_index, column].set_title(title, fontsize=8)
            axes[row_index, column].axis("off")
        axes[row_index, 0].set_ylabel(
            f"{record['selector']}\n"
            f"Top RNA delta: {top_genes}\n"
            f"Real H&E L1={record['real_he']['full_rgb_l1']:.5f}\n"
            f"GF L1={record['geneflow']['full_rgb_l1']:.5f}\n"
            f"GeneFlowV2 L1={record['v2']['full_rgb_l1']:.5f}",
            fontsize=8,
        )
    fig.suptitle(
        "Same initial noise for every RNA and both models; deltas are normalized only for display",
        fontsize=13,
    )
    plt.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_selected_pairs_csv(path: Path, records: list[dict[str, object]]) -> None:
    fields = [
        "pair_rank",
        "rna_a_cell_id",
        "rna_a_cell_type",
        "rna_a_selection_source",
        "rna_a_selection_label",
        "rna_b_cell_id",
        "rna_b_cell_type",
        "rna_b_selection_source",
        "rna_b_selection_label",
        "top_differential_genes",
        "rna_l1",
        "real_he_rgb_l1",
        "geneflow_same_seed_rgb_l1",
        "v2_same_seed_rgb_l1",
        "v2_to_geneflow_ratio",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, record in enumerate(records, start=1):
            rna_a = record["rna_a"]
            rna_b = record["rna_b"]
            top_genes = ",".join(
                str(item["gene"]) for item in record["top_rna_differences"]
            )
            geneflow_l1 = float(record["geneflow"]["full_rgb_l1"])
            v2_l1 = float(record["v2"]["full_rgb_l1"])
            writer.writerow(
                {
                    "pair_rank": rank,
                    "rna_a_cell_id": rna_a["cell_id"],
                    "rna_a_cell_type": rna_a["cell_type"],
                    "rna_a_selection_source": rna_a["candidate_source"],
                    "rna_a_selection_label": rna_a["candidate_label"],
                    "rna_b_cell_id": rna_b["cell_id"],
                    "rna_b_cell_type": rna_b["cell_type"],
                    "rna_b_selection_source": rna_b["candidate_source"],
                    "rna_b_selection_label": rna_b["candidate_label"],
                    "top_differential_genes": top_genes,
                    "rna_l1": record["rna_l1"],
                    "real_he_rgb_l1": record["real_he"]["full_rgb_l1"],
                    "geneflow_same_seed_rgb_l1": geneflow_l1,
                    "v2_same_seed_rgb_l1": v2_l1,
                    "v2_to_geneflow_ratio": v2_l1 / (geneflow_l1 + 1e-12),
                }
            )


def write_all_pair_metrics(
    path: Path,
    cell_ids: list[str],
    expression: torch.Tensor,
    real_distances: torch.Tensor,
    geneflow_distances: torch.Tensor,
    v2_distances: torch.Tensor,
) -> None:
    with path.open("w", newline="") as handle:
        fieldnames = [
            "cell_id_a",
            "cell_id_b",
            "rna_l1",
            "rna_l2",
            "real_he_search_rgb_l1",
            "geneflow_search_rgb_l1",
            "v2_search_rgb_l1",
            "v2_minus_geneflow_search_rgb_l1",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for first in range(len(cell_ids)):
            for second in range(first + 1, len(cell_ids)):
                rna_delta = expression[first].float() - expression[second].float()
                geneflow_value = float(geneflow_distances[first, second].item())
                v2_value = float(v2_distances[first, second].item())
                writer.writerow(
                    {
                        "cell_id_a": cell_ids[first],
                        "cell_id_b": cell_ids[second],
                        "rna_l1": float(rna_delta.abs().mean().item()),
                        "rna_l2": float(torch.sqrt(rna_delta.square().mean()).item()),
                        "real_he_search_rgb_l1": float(
                            real_distances[first, second].item()
                        ),
                        "geneflow_search_rgb_l1": geneflow_value,
                        "v2_search_rgb_l1": v2_value,
                        "v2_minus_geneflow_search_rgb_l1": v2_value
                        - geneflow_value,
                    }
                )


def noise_sha256(noise: torch.Tensor) -> str:
    return hashlib.sha256(noise.detach().cpu().numpy().tobytes()).hexdigest()


def main() -> None:
    args = parse_args()
    if args.candidate_cell_ids is None and args.num_candidates < 2:
        raise ValueError("--num_candidates must be at least 2")
    if args.candidate_cell_ids is not None and len(args.candidate_cell_ids) < 2:
        raise ValueError("--candidate_cell_ids must contain at least two IDs")
    if args.candidate_cell_ids is not None and not args.pair_provenance_summary:
        raise ValueError(
            "--pair_provenance_summary is required with --candidate_cell_ids"
        )
    if args.candidate_cell_ids is None and args.pair_provenance_summary:
        raise ValueError(
            "--pair_provenance_summary is only valid with --candidate_cell_ids"
        )
    if args.num_pairs < 1:
        raise ValueError("--num_pairs must be positive")
    if args.batch_size < 1 or args.gen_steps < 1:
        raise ValueError("--batch_size and --gen_steps must be positive")
    if args.search_resolution < 1 or args.search_resolution > args.img_size:
        raise ValueError("--search_resolution must be in [1, img_size]")
    if args.pairwise_block_size < 1:
        raise ValueError("--pairwise_block_size must be positive")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {device}")

    # Read the lightweight GeneFlowV2 metadata before constructing the shared dataset.
    v2_checkpoint = torch.load(args.v2_model_path, map_location="cpu", weights_only=False)
    if checkpoint_method(v2_checkpoint) != "GeneFlowV2":
        raise ValueError("--v2_model_path is not a GeneFlowV2 checkpoint")
    v2_gene_names = [str(gene) for gene in v2_checkpoint.get("gene_names", [])]
    v2_config = dict(v2_checkpoint.get("model_config", {}))
    v2_split_hash = v2_checkpoint.get("split_manifest_sha256")
    del v2_checkpoint
    if not v2_gene_names:
        raise ValueError("GeneFlowV2 checkpoint is missing gene_names")
    if int(v2_config.get("img_size", args.img_size)) != args.img_size:
        raise ValueError("--img_size differs from the GeneFlowV2 checkpoint")
    if int(v2_config.get("img_channels", args.img_channels)) != args.img_channels:
        raise ValueError("--img_channels differs from the GeneFlowV2 checkpoint")

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    current_genes = [str(gene) for gene in expr_df.columns]
    if current_genes != v2_gene_names:
        if set(current_genes) != set(v2_gene_names):
            missing = sorted(set(v2_gene_names).difference(current_genes))
            extra = sorted(set(current_genes).difference(v2_gene_names))
            raise ValueError(
                f"AnnData genes differ from GeneFlowV2 checkpoint; missing={missing[:10]}, "
                f"extra={extra[:10]}"
            )
        expr_df = expr_df.loc[:, v2_gene_names]

    dataset = CellImageGeneDataset(
        expr_df,
        load_image_paths(args.image_paths),
        img_size=args.img_size,
        img_channels=args.img_channels,
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((args.img_size, args.img_size), antialias=True),
            ]
        ),
        missing_gene_symbols=missing_gene_symbols,
        normalize_aux=args.normalize_aux,
    )
    split_manifest = load_split_manifest(args.split_manifest, dataset.cell_ids)
    if v2_split_hash != split_manifest["manifest_sha256"]:
        raise ValueError("GeneFlowV2 checkpoint and --split_manifest checksums differ")
    validation_dataset = dataset_view(dataset, split_manifest["val_cell_ids"])
    candidate_count = min(args.num_candidates, len(validation_dataset))
    if candidate_count < 2:
        raise RuntimeError("Validation split contains fewer than two usable cells")
    validation_cell_ids = [str(cell_id) for cell_id in validation_dataset.cell_ids]
    validation_cell_type_labels = load_cell_type_labels(
        args.adata, args.cell_type_label, validation_cell_ids
    )
    candidate_indices, candidate_selection_metadata = (
        choose_knowledge_enriched_candidates(
            validation_cell_ids,
            expr_df,
            validation_cell_type_labels,
            count=candidate_count,
            seed=args.seed,
        )
    )
    if args.candidate_cell_ids is not None:
        requested_ids = [str(cell_id) for cell_id in args.candidate_cell_ids]
        if len(set(requested_ids)) != len(requested_ids):
            raise ValueError("--candidate_cell_ids contains duplicates")
        validation_index_by_id = {
            cell_id: index for index, cell_id in enumerate(validation_cell_ids)
        }
        unknown_ids = [
            cell_id for cell_id in requested_ids if cell_id not in validation_index_by_id
        ]
        if unknown_ids:
            raise ValueError(f"Explicit IDs are absent from held-out split: {unknown_ids}")
        with Path(args.pair_provenance_summary).open() as handle:
            pair_provenance = json.load(handle)
        provenance_pairs = pair_provenance.get("selected_pairs", [])
        if not isinstance(provenance_pairs, list) or not provenance_pairs:
            raise ValueError("Provenance summary has no selected_pairs")
        provenance_rank_one = provenance_pairs[0]
        provenance_ids = [
            str(provenance_rank_one.get("cell_id_a")),
            str(provenance_rank_one.get("cell_id_b")),
        ]
        if requested_ids != provenance_ids:
            raise ValueError(
                f"Explicit IDs do not match rank-1 provenance pair: {provenance_ids}"
            )
        provenance_controls = pair_provenance.get("fairness_controls", {})
        if not bool(provenance_controls.get("pair_selection_independent_of_both_models")) or not bool(provenance_controls.get("pair_selected_from_real_held_out_he")):
            raise ValueError("Provenance does not certify model-independent H&E selection")
        candidate_indices = [validation_index_by_id[cell_id] for cell_id in requested_ids]
        candidate_selection_metadata = [
            {"cell_id": cell_id, "source": "fixed_pair_from_provenance", "label": "real_he_rank_01", "score": float(provenance_rank_one["real_he"]["full_rgb_l1"])}
            for cell_id in requested_ids
        ]
        candidate_count = len(candidate_indices)
    loader = DataLoader(
        Subset(validation_dataset, candidate_indices),
        batch_size=min(args.batch_size, candidate_count),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    noise_generator = torch.Generator(device=device).manual_seed(args.fixed_noise_seed)
    shared_noise = torch.randn(
        1,
        args.img_channels,
        args.img_size,
        args.img_size,
        generator=noise_generator,
        device=device,
    )
    shared_noise_hash = noise_sha256(shared_noise)

    print("Loading original GeneFlow best checkpoint")
    geneflow, geneflow_architecture = load_original_geneflow(
        args.geneflow_model_path,
        device=device,
        rna_dim=expr_df.shape[1],
        img_size=args.img_size,
        img_channels=args.img_channels,
    )
    geneflow_images, cell_ids, expression, gene_mask, real_images = generate_panel(
        "GeneFlow",
        geneflow,
        loader,
        shared_noise,
        device,
        num_steps=args.gen_steps,
        v2_guidance_scale=args.v2_guidance_scale,
    )
    del geneflow
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Loading GeneFlowV2 EMA best checkpoint")
    v2, loaded_v2_config, loaded_v2_genes, v2_metadata = load_v2(
        args.v2_model_path, device
    )
    if loaded_v2_genes != v2_gene_names or loaded_v2_config != v2_config:
        raise AssertionError("GeneFlowV2 metadata changed between checkpoint reads")
    v2_images, v2_cell_ids, v2_expression, v2_mask, v2_real_images = generate_panel(
        "GeneFlowV2",
        v2,
        loader,
        shared_noise,
        device,
        num_steps=args.gen_steps,
        v2_guidance_scale=args.v2_guidance_scale,
    )
    del v2
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if cell_ids != v2_cell_ids:
        raise AssertionError("Models did not receive candidates in the same order")
    if not torch.equal(expression, v2_expression) or not torch.equal(gene_mask, v2_mask):
        raise AssertionError("Models did not receive exactly the same RNA tensors")
    if not torch.equal(real_images, v2_real_images):
        raise AssertionError("Models did not receive the same real-image references")

    real_distances = pairwise_rgb_l1(
        real_images, args.search_resolution, args.pairwise_block_size
    )
    geneflow_distances = pairwise_rgb_l1(
        geneflow_images, args.search_resolution, args.pairwise_block_size
    )
    v2_distances = pairwise_rgb_l1(
        v2_images, args.search_resolution, args.pairwise_block_size
    )
    if validation_cell_type_labels is None:
        cell_type_labels = None
    else:
        label_by_id = dict(zip(validation_cell_ids, validation_cell_type_labels))
        cell_type_labels = [label_by_id[cell_id] for cell_id in cell_ids]
    real_he_pairs = top_diverse_pairs(
        real_distances,
        count=min(args.num_pairs, math.comb(candidate_count, 2)),
        labels=cell_type_labels,
    )
    candidate_metadata_by_id = {
        str(item["cell_id"]): item for item in candidate_selection_metadata
    }
    records = [
        selected_pair_record(
            f"real_he_rank_{rank:02d}",
            pair,
            cell_ids,
            expression,
            real_images,
            geneflow_images,
            v2_images,
            real_distances,
            geneflow_distances,
            v2_distances,
            cell_type_labels,
            v2_gene_names,
            candidate_metadata_by_id,
        )
        for rank, pair in enumerate(real_he_pairs, start=1)
    ]

    for record in records:
        save_selected_images(
            output_dir, record, real_images, geneflow_images, v2_images
        )
    create_comparison_figure(
        output_dir / "same_seed_max_pair_comparison.png",
        records,
        real_images,
        geneflow_images,
        v2_images,
    )
    write_all_pair_metrics(
        output_dir / "all_pair_metrics.csv",
        cell_ids,
        expression,
        real_distances,
        geneflow_distances,
        v2_distances,
    )
    write_selected_pairs_csv(output_dir / "selected_pairs.csv", records)
    with (output_dir / "candidate_cell_ids.txt").open("w") as handle:
        handle.write("\n".join(cell_ids) + "\n")

    real_distribution = distribution_summary(real_distances)
    geneflow_distribution = distribution_summary(geneflow_distances)
    v2_distribution = distribution_summary(v2_distances)
    summary = {
        "experiment": "real_he_selected_same_seed_rna_pair_comparison",
        "interpretation": (
            "Within-model RNA sensitivity under identical initial noise. Do not "
            "compare pixels directly across the two independently trained models."
        ),
        "fairness_controls": {
            "same_candidate_cell_ids": True,
            "same_rna_tensors": True,
            "same_initial_noise_tensor": True,
            "same_euler_solver": True,
            "same_generation_steps": True,
            "pair_selection_independent_of_both_models": True,
            "pair_selected_from_real_held_out_he": True,
            "different_cell_types_required_when_labels_available": True,
            "validation_split_manifest_sha256": split_manifest["manifest_sha256"],
            "warning": (
                "The original GeneFlow comparison is leakage-free only if its "
                "checkpoint was also trained without the listed validation cells."
            ),
        },
        "config": {
            "geneflow_model_path": args.geneflow_model_path,
            "v2_model_path": args.v2_model_path,
            "v2_checkpoint_epoch": v2_metadata["epoch"],
            "v2_weights": v2_metadata["weights"],
            "num_candidates": candidate_count,
            "num_pairs": math.comb(candidate_count, 2),
            "num_selected_pairs": len(records),
            "candidate_seed": args.seed,
            "fixed_noise_seed": args.fixed_noise_seed,
            "fixed_noise_sha256": shared_noise_hash,
            "gen_steps": args.gen_steps,
            "solver": "fixed_step_euler",
            "v2_guidance_scale": args.v2_guidance_scale,
            "geneflow_guidance_scale": None,
            "search_metric": "mean_absolute_RGB_difference_after_area_downsample",
            "search_resolution": args.search_resolution,
            "candidate_selection": (
                "explicit rank-1 pair authenticated from model-independent real-H&E provenance"
                if args.candidate_cell_ids is not None
                else
                "program-high and cell-type representatives, then seeded random fill"
            ),
            "pair_provenance_summary": args.pair_provenance_summary,
            "knowledge_programs": {
                name: list(genes) for name, genes in KNOWLEDGE_PROGRAMS.items()
            },
            "knowledge_enriched_candidates": candidate_selection_metadata,
            "geneflow_architecture_inferred": geneflow_architecture,
        },
        "all_pair_distribution": {
            "real_he": real_distribution,
            "geneflow": geneflow_distribution,
            "v2": v2_distribution,
            "v2_to_geneflow_mean_ratio": v2_distribution["mean"]
            / (geneflow_distribution["mean"] + 1e-12),
            "v2_to_geneflow_max_ratio": v2_distribution["max"]
            / (geneflow_distribution["max"] + 1e-12),
        },
        "selected_pairs": records,
    }
    with (output_dir / "same_seed_max_pair_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved: {output_dir / 'same_seed_max_pair_comparison.png'}")
    print(f"Saved: {output_dir / 'same_seed_max_pair_summary.json'}")
    print(f"Saved: {output_dir / 'all_pair_metrics.csv'}")
    print(f"Saved: {output_dir / 'selected_pairs.csv'}")


if __name__ == "__main__":
    main()
