#!/usr/bin/env python3
"""Bidirectional real-image counterfactual evaluation for one fixed RNA A/B pair.

For each model and direction, the source real H&E is inverted from t=1 to t=0
under its observed RNA.  The inferred latent is then held fixed while the RNA is
interpolated from source to target.  This evaluates the exact use case:

    real image A --invert with RNA A--> z_A --generate with RNA B--> CF A->B

and symmetrically B->A.  Original GeneFlow and GeneFlowV2 use the same cells,
same fixed-step solver, same number of steps, and same RNA interpolation doses.

Both raw model outputs and reconstruction-corrected visualizations are saved.
The latter transfer only the modeled RNA edit onto the observed source image:

    residual_CF = clip(real_source + raw_CF - factual_reconstruction, 0, 1)

Raw outputs remain the primary diagnostic for model behavior; residual outputs
make it easier to see the edit without confusing it with inversion error.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rectified.compare_geneflow_v2_same_seed_max_pair import (
    load_cell_type_labels,
    load_original_geneflow,
    load_v2,
    knowledge_program_scores,
    normalized_delta,
    tensor_to_rgb,
    top_rna_differences,
)
from rectified.training_utils import load_image_paths, set_seed
from src.dataset import CellImageGeneDataset
from src.geneflowv2_model import checkpoint_method
from src.spatial_split import dataset_view, load_split_manifest
from src.utils import parse_adata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare GeneFlow and GeneFlowV2 on a fixed bidirectional RNA A/B edit."
    )
    parser.add_argument("--geneflow_model_path", required=True)
    parser.add_argument("--v2_model_path", required=True)
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cell_id_a", default="mfbcegap-1")
    parser.add_argument("--cell_id_b", default="mccghnod-1")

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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--solver", choices=("rk4", "euler"), default="rk4")
    parser.add_argument(
        "--doses",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
        help="RNA interpolation: (1-dose)*source_RNA + dose*target_RNA.",
    )
    parser.add_argument(
        "--v2_guidance_scale",
        type=float,
        default=1.0,
        help="Use 1.0 for strict comparison because original GeneFlow has no CFG.",
    )
    return parser.parse_args()


def validate_doses(doses: list[float]) -> list[float]:
    doses = sorted(set(float(dose) for dose in doses))
    if not doses or doses[0] != 0.0 or doses[-1] != 1.0:
        raise ValueError("--doses must include both 0 and 1")
    if any(dose < 0.0 or dose > 1.0 for dose in doses):
        raise ValueError("Every interpolation dose must be in [0, 1]")
    return doses


@torch.inference_mode()
def integrate_fixed(
    velocity_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor
    ],
    initial: torch.Tensor,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    start_time: float,
    end_time: float,
    num_steps: int,
    method: str,
) -> torch.Tensor:
    """Integrate dx/dt=v(x,t,RNA) forward or backward with fixed steps."""
    x = initial.clone()
    batch_size = x.shape[0]
    dt = (end_time - start_time) / num_steps

    def time_tensor(value: float) -> torch.Tensor:
        return torch.full((batch_size,), value, dtype=x.dtype, device=x.device)

    for step in range(num_steps):
        time = start_time + step * dt
        if method == "euler":
            x = x + dt * velocity_fn(
                x, time_tensor(time), expression, gene_mask
            )
            continue

        k1 = velocity_fn(x, time_tensor(time), expression, gene_mask)
        k2 = velocity_fn(
            x + 0.5 * dt * k1,
            time_tensor(time + 0.5 * dt),
            expression,
            gene_mask,
        )
        k3 = velocity_fn(
            x + 0.5 * dt * k2,
            time_tensor(time + 0.5 * dt),
            expression,
            gene_mask,
        )
        k4 = velocity_fn(
            x + dt * k3,
            time_tensor(time + dt),
            expression,
            gene_mask,
        )
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def make_velocity_fn(
    model_name: str, model: torch.nn.Module, v2_guidance_scale: float
):
    if model_name == "GeneFlow":
        return lambda x, t, expression, mask: model(x, t, expression, mask)
    if model_name == "GeneFlowV2":
        return lambda x, t, expression, mask: model.forward_with_cfg(
            x,
            t,
            expression,
            gene_mask=mask,
            guidance_scale=v2_guidance_scale,
        )
    raise ValueError(f"Unknown model: {model_name}")


def global_ssim(first: torch.Tensor, second: torch.Tensor) -> float:
    """Channel-wise global SSIM without an optional skimage dependency."""
    first = first.float().flatten(1)
    second = second.float().flatten(1)
    mean_first = first.mean(dim=1)
    mean_second = second.mean(dim=1)
    centered_first = first - mean_first[:, None]
    centered_second = second - mean_second[:, None]
    var_first = centered_first.square().mean(dim=1)
    var_second = centered_second.square().mean(dim=1)
    covariance = (centered_first * centered_second).mean(dim=1)
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_first * mean_second + c1) * (2 * covariance + c2)) / (
        (mean_first.square() + mean_second.square() + c1)
        * (var_first + var_second + c2)
    )
    return float(score.mean().item())


def grayscale_edges(image: torch.Tensor) -> torch.Tensor:
    rgb = image[:3].float().unsqueeze(0)
    gray = (
        0.299 * rgb[:, 0:1]
        + 0.587 * rgb[:, 1:2]
        + 0.114 * rgb[:, 2:3]
    )
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=image.device,
    ).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(-1, -2)
    edge_x = F.conv2d(gray, kernel_x, padding=1)
    edge_y = F.conv2d(gray, kernel_y, padding=1)
    return torch.sqrt(edge_x.square() + edge_y.square() + 1e-12)[0]


def image_change_metrics(
    reference: torch.Tensor,
    generated: torch.Tensor,
    source_real: torch.Tensor,
    target_real: torch.Tensor,
) -> dict[str, float]:
    reference = reference.float().clamp(0, 1)
    generated = generated.float().clamp(0, 1)
    source_real = source_real.float().clamp(0, 1)
    target_real = target_real.float().clamp(0, 1)
    rgb_delta = generated[:3] - reference[:3]
    residual_unclamped = source_real + (generated - reference)
    residual = residual_unclamped.clamp(0, 1)
    low_reference = F.adaptive_avg_pool2d(reference[:3], (32, 32))
    low_generated = F.adaptive_avg_pool2d(generated[:3], (32, 32))
    edge_reference = grayscale_edges(reference)
    edge_generated = grayscale_edges(generated)
    reference_to_target = torch.abs(reference[:3] - target_real[:3]).mean()
    generated_to_target = torch.abs(generated[:3] - target_real[:3]).mean()
    result = {
        "rgb_l1_from_reconstruction": float(rgb_delta.abs().mean().item()),
        "rgb_rmse_from_reconstruction": float(
            torch.sqrt(rgb_delta.square().mean()).item()
        ),
        "low_frequency_rgb_l1_from_reconstruction": float(
            torch.abs(low_generated - low_reference).mean().item()
        ),
        "edge_l1_from_reconstruction": float(
            torch.abs(edge_generated - edge_reference).mean().item()
        ),
        "ssim_to_reconstruction": global_ssim(generated[:3], reference[:3]),
        "raw_rgb_l1_to_real_source": float(
            torch.abs(generated[:3] - source_real[:3]).mean().item()
        ),
        "residual_rgb_l1_from_real_source": float(
            torch.abs(residual[:3] - source_real[:3]).mean().item()
        ),
        "residual_ssim_to_real_source": global_ssim(
            residual[:3], source_real[:3]
        ),
        "residual_clipped_fraction": float(
            ((residual_unclamped < 0) | (residual_unclamped > 1))
            .float()
            .mean()
            .item()
        ),
        # Exploratory only: target reference has a different spatial layout.
        "rgb_l1_to_unpaired_real_target": float(generated_to_target.item()),
        "target_proximity_gain_vs_reconstruction": float(
            (reference_to_target - generated_to_target).item()
        ),
    }
    if generated.shape[0] > 3:
        result["aux_l1_from_reconstruction"] = float(
            torch.abs(generated[3:] - reference[3:]).mean().item()
        )
    return result


def reconstruction_metrics(real: torch.Tensor, reconstruction: torch.Tensor) -> dict[str, float]:
    real = real.float().clamp(0, 1)
    reconstruction = reconstruction.float().clamp(0, 1)
    rgb_delta = reconstruction[:3] - real[:3]
    result = {
        "rgb_l1": float(rgb_delta.abs().mean().item()),
        "rgb_rmse": float(torch.sqrt(rgb_delta.square().mean()).item()),
        "rgb_ssim": global_ssim(reconstruction[:3], real[:3]),
    }
    if real.shape[0] > 3:
        result["aux_l1"] = float(
            torch.abs(reconstruction[3:] - real[3:]).mean().item()
        )
    return result


def dose_monotonicity(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return {"nondecreasing_fraction": 1.0, "dose_correlation": 1.0}
    differences = np.diff(array)
    dose_rank = np.arange(array.size, dtype=np.float64)
    correlation = (
        float(np.corrcoef(dose_rank, array)[0, 1])
        if float(array.std()) > 0
        else 0.0
    )
    return {
        "nondecreasing_fraction": float(np.mean(differences >= -1e-7)),
        "dose_correlation": correlation,
    }


@torch.inference_mode()
def run_direction(
    model_name: str,
    model: torch.nn.Module,
    direction_name: str,
    source_label: str,
    target_label: str,
    source_cell_id: str,
    target_cell_id: str,
    source_real: torch.Tensor,
    target_real: torch.Tensor,
    source_expression: torch.Tensor,
    target_expression: torch.Tensor,
    source_mask: torch.Tensor,
    target_mask: torch.Tensor,
    doses: list[float],
    steps: int,
    solver: str,
    v2_guidance_scale: float,
) -> dict[str, object]:
    device = next(model.parameters()).device
    velocity_fn = make_velocity_fn(model_name, model, v2_guidance_scale)
    source_real_device = source_real[None].to(device)
    source_expression_device = source_expression[None].to(device)
    source_mask_device = source_mask[None].to(device)

    latent = integrate_fixed(
        velocity_fn,
        source_real_device,
        source_expression_device,
        source_mask_device,
        start_time=1.0,
        end_time=0.0,
        num_steps=steps,
        method=solver,
    )

    dose_tensor = torch.tensor(doses, dtype=source_expression.dtype, device=device)
    expression_batch = (
        (1.0 - dose_tensor[:, None]) * source_expression[None].to(device)
        + dose_tensor[:, None] * target_expression[None].to(device)
    )
    # This experiment changes expression values, not feature availability.  A
    # cell-specific mask mismatch would make the intervention ambiguous and
    # would also stop dose=0 from being a true factual reconstruction.
    if not torch.equal(source_mask.bool(), target_mask.bool()):
        raise ValueError(
            "The two cells have different gene-observation masks; use two RNA "
            "profiles measured on the same feature panel."
        )
    mask_batch = source_mask[None].to(device).expand(len(doses), -1)
    latent_batch = latent.expand(len(doses), -1, -1, -1).clone()
    generated = integrate_fixed(
        velocity_fn,
        latent_batch,
        expression_batch,
        mask_batch,
        start_time=0.0,
        end_time=1.0,
        num_steps=steps,
        method=solver,
    ).clamp(0, 1).cpu()

    reconstruction = generated[0]
    residual_generated = (
        source_real[None].cpu() + (generated - reconstruction[None])
    ).clamp(0, 1)
    metric_rows = []
    for index, dose in enumerate(doses):
        metric_rows.append(
            {
                "model": model_name,
                "direction": direction_name,
                "source_cell_id": source_cell_id,
                "source_cell_type": source_label,
                "target_rna_cell_id": target_cell_id,
                "target_rna_cell_type": target_label,
                "dose": dose,
                **image_change_metrics(
                    reconstruction,
                    generated[index],
                    source_real,
                    target_real,
                ),
            }
        )

    return {
        "model": model_name,
        "direction": direction_name,
        "source_cell_id": source_cell_id,
        "source_cell_type": source_label,
        "target_rna_cell_id": target_cell_id,
        "target_rna_cell_type": target_label,
        "source_real": source_real.cpu(),
        "target_real": target_real.cpu(),
        "latent_mean": float(latent.float().mean().item()),
        "latent_std": float(latent.float().std().item()),
        "generated": generated,
        "residual_generated": residual_generated,
        "reconstruction": reconstruction,
        "reconstruction_metrics": reconstruction_metrics(
            source_real, reconstruction
        ),
        "dose_metrics": metric_rows,
        "full_swap_metrics": metric_rows[-1],
        "dose_monotonicity": dose_monotonicity(
            [row["rgb_l1_from_reconstruction"] for row in metric_rows]
        ),
    }


def save_result_images(
    output_dir: Path, result: dict[str, object], doses: list[float]
) -> None:
    result_dir = output_dir / "generated_images" / str(result["model"]) / str(
        result["direction"]
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    plt.imsave(result_dir / "real_source.png", tensor_to_rgb(result["source_real"]))
    plt.imsave(result_dir / "real_target_reference.png", tensor_to_rgb(result["target_real"]))
    plt.imsave(
        result_dir / "factual_reconstruction.png",
        tensor_to_rgb(result["reconstruction"]),
    )
    for dose, raw_image, residual_image in zip(
        doses, result["generated"], result["residual_generated"]
    ):
        plt.imsave(
            result_dir / f"raw_rna_interpolation_{dose:.2f}.png",
            tensor_to_rgb(raw_image),
        )
        plt.imsave(
            result_dir / f"residual_rna_interpolation_{dose:.2f}.png",
            tensor_to_rgb(residual_image),
        )
    plt.imsave(
        result_dir / "full_swap_absolute_delta_normalized.png",
        normalized_delta(result["reconstruction"], result["generated"][-1]),
    )
    plt.imsave(
        result_dir / "full_swap_residual_absolute_delta_normalized.png",
        normalized_delta(result["source_real"], result["residual_generated"][-1]),
    )


def create_comparison_figure(
    path: Path,
    results: list[dict[str, object]],
    doses: list[float],
    view: str,
) -> None:
    if view not in {"raw", "residual"}:
        raise ValueError(f"Unsupported comparison view: {view}")
    columns = 1 + len(doses) + 2
    fig, axes = plt.subplots(len(results), columns, figsize=(3.2 * columns, 4.0 * len(results)))
    if len(results) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index, result in enumerate(results):
        dose_images = (
            result["generated"]
            if view == "raw"
            else result["residual_generated"]
        )
        baseline = (
            result["reconstruction"]
            if view == "raw"
            else result["source_real"]
        )
        panels = [tensor_to_rgb(result["source_real"])]
        panels.extend(tensor_to_rgb(image) for image in dose_images)
        panels.append(
            normalized_delta(baseline, dose_images[-1])
        )
        panels.append(tensor_to_rgb(result["target_real"]))
        titles = ["Real source"]
        if view == "raw":
            titles.extend(
                "Recon (dose=0)" if dose == 0 else f"Raw RNA dose={dose:g}"
                for dose in doses
            )
        else:
            titles.extend(
                "Real baseline (dose=0)"
                if dose == 0
                else f"Residual RNA dose={dose:g}"
                for dose in doses
            )
        titles.extend(["|Full-swap delta|", "Unpaired real target"])

        for column, (panel, title) in enumerate(zip(panels, titles)):
            axes[row_index, column].imshow(panel)
            axes[row_index, column].set_title(title, fontsize=9)
            axes[row_index, column].axis("off")

        full_metrics = result["full_swap_metrics"]
        axes[row_index, 0].set_ylabel(
            f"{result['model']}  {result['direction']}\n"
            f"Source: {result['source_cell_type']}\n{result['source_cell_id']}\n"
            f"Target RNA: {result['target_rna_cell_type']}\n{result['target_rna_cell_id']}\n"
            f"Recon L1={result['reconstruction_metrics']['rgb_l1']:.4f}\n"
            f"CF L1={full_metrics['rgb_l1_from_reconstruction']:.4f}",
            fontsize=8,
        )

    title_suffix = (
        "raw model outputs"
        if view == "raw"
        else "RNA edit transferred onto the real source"
    )
    fig.suptitle(
        "Real-image RF inversion counterfactual: "
        f"fixed inverted latent, {title_suffix}",
        fontsize=14,
    )
    plt.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def serializable_result(result: dict[str, object]) -> dict[str, object]:
    excluded = {
        "source_real",
        "target_real",
        "generated",
        "residual_generated",
        "reconstruction",
    }
    return {key: value for key, value in result.items() if key not in excluded}


def write_metrics_csv(path: Path, results: list[dict[str, object]]) -> None:
    rows = [row for result in results for row in result["dose_metrics"]]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cross_model_comparison(results: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key = {
        (result["model"], result["direction"]): result for result in results
    }
    comparisons = []
    for direction in ("A_to_B", "B_to_A"):
        geneflow = by_key[("GeneFlow", direction)]
        v2 = by_key[("GeneFlowV2", direction)]
        geneflow_cf = float(
            geneflow["full_swap_metrics"]["rgb_l1_from_reconstruction"]
        )
        v2_cf = float(v2["full_swap_metrics"]["rgb_l1_from_reconstruction"])
        geneflow_reconstruction_error = float(
            geneflow["reconstruction_metrics"]["rgb_l1"]
        )
        v2_reconstruction_error = float(v2["reconstruction_metrics"]["rgb_l1"])
        comparisons.append(
            {
                "direction": direction,
                "geneflow_reconstruction_rgb_l1": geneflow_reconstruction_error,
                "v2_reconstruction_rgb_l1": v2_reconstruction_error,
                "geneflow_full_swap_rgb_l1": geneflow_cf,
                "v2_full_swap_rgb_l1": v2_cf,
                "v2_to_geneflow_counterfactual_strength_ratio": v2_cf
                / (geneflow_cf + 1e-12),
                "geneflow_edit_to_reconstruction_error_ratio": geneflow_cf
                / (geneflow_reconstruction_error + 1e-12),
                "v2_edit_to_reconstruction_error_ratio": v2_cf
                / (v2_reconstruction_error + 1e-12),
                "geneflow_target_proximity_gain": geneflow["full_swap_metrics"][
                    "target_proximity_gain_vs_reconstruction"
                ],
                "v2_target_proximity_gain": v2["full_swap_metrics"][
                    "target_proximity_gain_vs_reconstruction"
                ],
                "geneflow_dose_monotonicity": geneflow["dose_monotonicity"],
                "v2_dose_monotonicity": v2["dose_monotonicity"],
            }
        )
    return comparisons


def main() -> None:
    args = parse_args()
    doses = validate_doses(args.doses)
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    if args.cell_id_a == args.cell_id_b:
        raise ValueError("A and B must be different cells")

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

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
        raise ValueError("--img_size differs from GeneFlowV2 checkpoint")
    if int(v2_config.get("img_channels", args.img_channels)) != args.img_channels:
        raise ValueError("--img_channels differs from GeneFlowV2 checkpoint")

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    current_genes = [str(gene) for gene in expr_df.columns]
    if current_genes != v2_gene_names:
        if set(current_genes) != set(v2_gene_names):
            raise ValueError("AnnData genes differ from GeneFlowV2 checkpoint")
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
        raise ValueError("GeneFlowV2 checkpoint and split manifest checksums differ")
    validation_ids = set(str(cell_id) for cell_id in split_manifest["val_cell_ids"])
    requested_ids = [str(args.cell_id_a), str(args.cell_id_b)]
    missing_from_dataset = sorted(set(requested_ids).difference(dataset.cell_ids))
    if missing_from_dataset:
        raise ValueError(f"Requested cells are absent from dataset: {missing_from_dataset}")
    outside_validation = sorted(set(requested_ids).difference(validation_ids))
    if outside_validation:
        raise ValueError(
            f"Requested cells are not in the leakage-free validation split: {outside_validation}"
        )

    pair_dataset = dataset_view(dataset, requested_ids)
    items = [pair_dataset[index] for index in range(2)]
    real_images = torch.stack([item["image"] for item in items])
    expressions = torch.tensor(
        np.stack([item["gene_expr"] for item in items]), dtype=torch.float32
    )
    gene_masks = torch.tensor(
        np.stack([item["gene_mask"] for item in items]), dtype=torch.float32
    )
    labels = load_cell_type_labels(args.adata, args.cell_type_label, requested_ids)
    if labels is None:
        labels = ["unlabelled", "unlabelled"]
    print(
        f"RNA A: {requested_ids[0]} ({labels[0]}); "
        f"RNA B: {requested_ids[1]} ({labels[1]})"
    )

    direction_specs = [
        {
            "direction_name": "A_to_B",
            "source_index": 0,
            "target_index": 1,
        },
        {
            "direction_name": "B_to_A",
            "source_index": 1,
            "target_index": 0,
        },
    ]
    results: list[dict[str, object]] = []

    print("Loading original GeneFlow best checkpoint")
    geneflow, geneflow_architecture = load_original_geneflow(
        args.geneflow_model_path,
        device=device,
        rna_dim=expr_df.shape[1],
        img_size=args.img_size,
        img_channels=args.img_channels,
    )
    for spec in direction_specs:
        source, target = spec["source_index"], spec["target_index"]
        result = run_direction(
            "GeneFlow",
            geneflow,
            spec["direction_name"],
            labels[source],
            labels[target],
            requested_ids[source],
            requested_ids[target],
            real_images[source],
            real_images[target],
            expressions[source],
            expressions[target],
            gene_masks[source],
            gene_masks[target],
            doses,
            args.steps,
            args.solver,
            args.v2_guidance_scale,
        )
        results.append(result)
    del geneflow
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Loading GeneFlowV2 EMA best checkpoint")
    v2, loaded_v2_config, loaded_v2_genes, v2_metadata = load_v2(
        args.v2_model_path, device
    )
    if loaded_v2_config != v2_config or loaded_v2_genes != v2_gene_names:
        raise AssertionError("GeneFlowV2 checkpoint metadata changed between reads")
    for spec in direction_specs:
        source, target = spec["source_index"], spec["target_index"]
        result = run_direction(
            "GeneFlowV2",
            v2,
            spec["direction_name"],
            labels[source],
            labels[target],
            requested_ids[source],
            requested_ids[target],
            real_images[source],
            real_images[target],
            expressions[source],
            expressions[target],
            gene_masks[source],
            gene_masks[target],
            doses,
            args.steps,
            args.solver,
            args.v2_guidance_scale,
        )
        results.append(result)
    del v2
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for result in results:
        save_result_images(output_dir, result, doses)
    create_comparison_figure(
        output_dir / "two_rna_counterfactual_comparison.png",
        results,
        doses,
        view="residual",
    )
    create_comparison_figure(
        output_dir / "two_rna_counterfactual_raw_diagnostic.png",
        results,
        doses,
        view="raw",
    )
    write_metrics_csv(output_dir / "two_rna_counterfactual_metrics.csv", results)

    comparison = cross_model_comparison(results)
    summary = {
        "experiment": "fixed_two_rna_bidirectional_real_image_counterfactual",
        "rna_a": {
            "cell_id": requested_ids[0],
            "cell_type": labels[0],
            "knowledge_program_scores": knowledge_program_scores(
                expressions[0], v2_gene_names
            ),
        },
        "rna_b": {
            "cell_id": requested_ids[1],
            "cell_type": labels[1],
            "knowledge_program_scores": knowledge_program_scores(
                expressions[1], v2_gene_names
            ),
        },
        "rna_pair_top_differential_genes": top_rna_differences(
            expressions[0], expressions[1], v2_gene_names
        ),
        "rna_profile_difference": {
            "mean_absolute_difference": float(
                torch.abs(expressions[0] - expressions[1]).mean().item()
            ),
            "root_mean_square_difference": float(
                torch.sqrt((expressions[0] - expressions[1]).square().mean()).item()
            ),
            "number_of_changed_features": int(
                torch.count_nonzero(
                    torch.abs(expressions[0] - expressions[1]) > 1e-7
                ).item()
            ),
        },
        "procedure": {
            "A_to_B": "invert real A with RNA A; hold z_A; replace/interpolate toward RNA B",
            "B_to_A": "invert real B with RNA B; hold z_B; replace/interpolate toward RNA A",
        },
        "fairness_controls": {
            "same_cells_and_rna_tensors": True,
            "same_solver": args.solver,
            "same_steps": args.steps,
            "same_doses": doses,
            "v2_guidance_scale": args.v2_guidance_scale,
            "geneflow_guidance_scale": None,
            "v2_uses_ema_best_weights": True,
            "validation_split_manifest_sha256": split_manifest["manifest_sha256"],
            "warning": (
                "Original GeneFlow is leakage-free only if its checkpoint was trained "
                "without these validation cells."
            ),
        },
        "interpretation": {
            "counterfactual_strength": (
                "Full-swap RGB L1 measures how much changing RNA alters the image "
                "while holding the model-specific inverted latent fixed."
            ),
            "residual_view": (
                "The main comparison transfers raw_CF - reconstruction onto the real "
                "source image. It isolates the modeled edit visually, but is a "
                "reconstruction-corrected visualization rather than a raw model sample."
            ),
            "reconstruction": (
                "Reconstruction RGB L1 must be considered together with strength; "
                "a large edit from a poor reconstruction is not a successful counterfactual."
            ),
            "biological_limit": (
                "The real target image is unpaired and has a different layout; proximity "
                "to it is exploratory, not ground-truth causal validation."
            ),
            "rna_validation_limit": (
                "This experiment proves whether the generator responds to the supplied "
                "RNA intervention at the image level. It does not prove that the generated "
                "morphology expresses the target RNA; that requires an independent "
                "H&E-to-RNA predictor or paired perturbation data."
            ),
        },
        "geneflow_architecture_inferred": geneflow_architecture,
        "v2_checkpoint": {
            "epoch": v2_metadata["epoch"],
            "weights": v2_metadata["weights"],
        },
        "directions": [serializable_result(result) for result in results],
        "cross_model_comparison": comparison,
    }
    with (output_dir / "two_rna_counterfactual_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    with (output_dir / "cross_model_comparison.csv").open("w", newline="") as handle:
        flattened = []
        for row in comparison:
            flattened.append(
                {
                    key: json.dumps(value) if isinstance(value, dict) else value
                    for key, value in row.items()
                }
            )
        writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    print(json.dumps(comparison, indent=2))
    print(f"Saved: {output_dir / 'two_rna_counterfactual_comparison.png'}")
    print(f"Saved: {output_dir / 'two_rna_counterfactual_raw_diagnostic.png'}")
    print(f"Saved: {output_dir / 'two_rna_counterfactual_metrics.csv'}")
    print(f"Saved: {output_dir / 'two_rna_counterfactual_summary.json'}")


if __name__ == "__main__":
    main()
