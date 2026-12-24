#!/usr/bin/env python3
"""Run a deterministic paired-image counterfactual smoke test for C1."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.full_rna_category_control_v1.category_readout import (  # noqa: E402
    centroid_distance_matrix,
    direction_cosine,
    train_category_centroids,
)
from eval.finaleval.c1.full_rna_category_control_v1.common import (  # noqa: E402
    CATEGORIES,
    DEFAULT_ADATA,
    DEFAULT_HE2RNA_CHECKPOINT,
    DEFAULT_HE2RNA_SANITY,
    DEFAULT_IMAGE_PATHS,
    DEFAULT_SPLIT,
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
    read_csv,
    read_json,
    smooth_l1_rows,
)
from eval.rna_control_v1.evaluate_rna_control import load_target_z  # noqa: E402
from eval.rna_control_v1.model_runtime import load_generator  # noqa: E402
from rectified.compare_geneflow_v2_two_rna_counterfactual import (  # noqa: E402
    integrate_fixed,
)
from src.counterfactual_inference_ablation import (  # noqa: E402
    OutputSpecification,
    apply_output_specification,
)
from src.dataset import CellImageGeneDataset  # noqa: E402
from src.he2rna_validator import load_cell_mask, load_he2rna_validator  # noqa: E402
from src.manifold_counterfactual import image_change_metrics  # noqa: E402


DEFAULT_PANEL_DIR = (
    PROJECT_ROOT / "eval/finaleval/c1/full_rna_category_control_v1/results/panel"
)
METHODS = (
    ("official_arch_v2_hparams", 1.0, "geneflow_cfg1"),
    ("full_v2", 2.0, "geneflowv2_cfg2"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL_DIR)
    parser.add_argument("--adata", type=Path, default=DEFAULT_ADATA)
    parser.add_argument("--image-paths", type=Path, default=DEFAULT_IMAGE_PATHS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--eval-checkpoint", type=Path, default=DEFAULT_HE2RNA_CHECKPOINT)
    parser.add_argument("--eval-sanity", type=Path, default=DEFAULT_HE2RNA_SANITY)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "eval/finaleval/c1/cf/results/smoke",
    )
    parser.add_argument("--pairs-per-category-pair", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--score-batch-size", type=int, default=8)
    parser.add_argument("--solver", choices=("euler",), default="euler")
    parser.add_argument("--roi-dilation", type=int, default=15)
    parser.add_argument("--roi-feather", type=int, default=5)
    parser.add_argument("--cell-mask-channel", type=int, default=-2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(
        args.pairs_per_category_pair,
        args.steps,
        args.batch_size,
        args.score_batch_size,
    ) < 1:
        parser.error("pair count, steps, and batch sizes must be positive")
    if args.roi_dilation < 0 or (args.roi_dilation and args.roi_dilation % 2 == 0):
        parser.error("ROI dilation must be zero or a positive odd integer")
    if args.roi_feather < 0:
        parser.error("ROI feather must be non-negative")
    return args


def resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def select_smoke_pairs(rows: list[dict[str, str]], per_group: int) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["pair_kind"] == "cross_category":
            grouped[row["category_pair"]].append(row)
    expected_groups = math.comb(len(CATEGORIES), 2)
    if len(grouped) != expected_groups:
        raise ValueError(f"expected {expected_groups} cross-category groups, got {len(grouped)}")
    selected = []
    for category_pair in sorted(grouped):
        current = sorted(grouped[category_pair], key=lambda row: int(row["pair_rank"]))
        if len(current) < per_group:
            raise ValueError(f"too few pairs for {category_pair}")
        selected.extend(current[:per_group])
    return selected


def load_inputs(
    pairs: list[dict[str, str]],
    genes: list[str],
    adata_path: Path,
    image_paths_path: Path,
    img_size: int,
    cell_mask_channel: int,
) -> dict[str, Any]:
    import anndata as ad
    import torch

    with image_paths_path.open() as handle:
        all_image_paths = {str(key): str(value) for key, value in json.load(handle).items()}
    cell_ids = list(
        dict.fromkeys(
            value
            for row in pairs
            for value in (str(row["rna_a_id"]), str(row["rna_b_id"]))
        )
    )
    missing_images = sorted(set(cell_ids).difference(all_image_paths))
    if missing_images:
        raise ValueError(f"paired real images are missing: {missing_images[:5]}")

    adata = ad.read_h5ad(adata_path, backed="r")
    missing_cells = sorted(set(cell_ids).difference(str(value) for value in adata.obs_names))
    missing_genes = sorted(set(genes).difference(str(value) for value in adata.var_names))
    if missing_cells or missing_genes:
        raise ValueError(
            f"AnnData mismatch: missing_cells={missing_cells[:5]}, missing_genes={missing_genes[:5]}"
        )
    subset = adata[cell_ids, genes].to_memory()
    adata.file.close()
    expression = subset.to_df()
    expression.index = expression.index.astype(str)
    image_paths = {cell_id: all_image_paths[cell_id] for cell_id in cell_ids}
    dataset = CellImageGeneDataset(
        expression,
        image_paths,
        img_size=img_size,
        img_channels=4,
        strict_images=True,
    )
    items = {str(dataset[index]["cell_id"]): dataset[index] for index in range(len(dataset))}
    sources = [str(row["rna_a_id"]) for row in pairs]
    targets = [str(row["rna_b_id"]) for row in pairs]
    source_images = torch.stack([items[cell_id]["image"].float() for cell_id in sources])
    target_images = torch.stack([items[cell_id]["image"].float() for cell_id in targets])
    source_expression = torch.stack(
        [torch.as_tensor(items[cell_id]["gene_expr"], dtype=torch.float32) for cell_id in sources]
    )
    target_expression = torch.stack(
        [torch.as_tensor(items[cell_id]["gene_expr"], dtype=torch.float32) for cell_id in targets]
    )
    gene_masks = torch.stack(
        [torch.as_tensor(items[cell_id]["gene_mask"], dtype=torch.float32) for cell_id in sources]
    )
    rois = torch.stack(
        [
            load_cell_mask(
                image_paths[cell_id],
                img_size=img_size,
                cell_mask_channel=cell_mask_channel,
            )
            for cell_id in sources
        ]
    )
    return {
        "image_paths": image_paths,
        "source_ids": sources,
        "target_ids": targets,
        "source_images": source_images,
        "target_images": target_images,
        "source_expression": source_expression,
        "target_expression": target_expression,
        "gene_masks": gene_masks,
        "rois": rois,
    }


def velocity(model, guidance_scale: float):
    return lambda state, time, expression, gene_mask: model.forward_with_cfg(
        state,
        time,
        expression,
        gene_mask=gene_mask,
        guidance_scale=guidance_scale,
    )


def generate_condition(
    method: str,
    guidance_scale: float,
    inputs: dict[str, Any],
    args: argparse.Namespace,
    device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    model, genes, metadata = load_generator(
        method,
        device,
        split_manifest=args.split_manifest,
    )
    model.requires_grad_(False)
    field = velocity(model, guidance_scale)
    outputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    for start in range(0, len(inputs["source_ids"]), args.batch_size):
        stop = min(start + args.batch_size, len(inputs["source_ids"]))
        source = inputs["source_images"][start:stop].to(device)
        source_rna = inputs["source_expression"][start:stop].to(device)
        target_rna = inputs["target_expression"][start:stop].to(device)
        masks = inputs["gene_masks"][start:stop].to(device)
        rois = inputs["rois"][start:stop].to(device)
        latent = integrate_fixed(
            field,
            source,
            source_rna,
            masks,
            start_time=1.0,
            end_time=0.0,
            num_steps=args.steps,
            method=args.solver,
        )
        reconstruction = integrate_fixed(
            field,
            latent,
            source_rna,
            masks,
            start_time=0.0,
            end_time=1.0,
            num_steps=args.steps,
            method=args.solver,
        ).clamp(0.0, 1.0)
        raw_target = integrate_fixed(
            field,
            latent,
            target_rna,
            masks,
            start_time=0.0,
            end_time=1.0,
            num_steps=args.steps,
            method=args.solver,
        ).clamp(0.0, 1.0)
        global_residual = apply_output_specification(
            source,
            reconstruction,
            raw_target,
            rois,
            OutputSpecification("global_residual"),
            feather=0,
        )
        roi_residual = apply_output_specification(
            source,
            reconstruction,
            raw_target,
            rois,
            OutputSpecification("roi_residual", args.roi_dilation),
            feather=args.roi_feather,
        )
        for key, value in (
            ("latent", latent),
            ("reconstruction", reconstruction),
            ("raw_target", raw_target),
            ("global_residual", global_residual),
            ("roi_residual", roi_residual),
        ):
            outputs[key].append(value.detach().cpu())
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {key: torch.cat(value) for key, value in outputs.items()}, {
        **metadata,
        "guidance_scale": guidance_scale,
        "solver": args.solver,
        "steps": args.steps,
    }


def save_rgb(image, path: Path) -> None:
    from PIL import Image

    array = (
        image[:3]
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .numpy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def score_images(model, images, rois, device, batch_size: int) -> np.ndarray:
    import torch

    result = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            stop = min(start + batch_size, len(images))
            current = torch.cat([images[start:stop, :3], rois[start:stop]], dim=1).to(device)
            result.append(model(current).float().cpu().numpy())
    values = np.concatenate(result, axis=0).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("evaluator returned non-finite values")
    return values


def mean(rows: Iterable[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return float(np.mean(values))


def evaluate_condition(
    condition: str,
    outputs: dict[str, Any],
    inputs: dict[str, Any],
    pairs: list[dict[str, str]],
    evaluator,
    evaluator_checkpoint: dict[str, Any],
    centroids: np.ndarray,
    target_z: dict[str, np.ndarray],
    device,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    source_z = score_images(
        evaluator, inputs["source_images"], inputs["rois"], device, args.score_batch_size
    )
    scored = {
        variant: score_images(
            evaluator, outputs[variant], inputs["rois"], device, args.score_batch_size
        )
        for variant in ("global_residual", "roi_residual")
    }
    category_index = {value: index for index, value in enumerate(CATEGORIES)}
    rows = []
    for index, pair in enumerate(pairs):
        source_target = target_z[pair["rna_a_id"]]
        target_target = target_z[pair["rna_b_id"]]
        source_category = category_index[pair["rna_a_cell_type"]]
        target_category = category_index[pair["rna_b_cell_type"]]
        reconstruction_l1 = float(
            (outputs["reconstruction"][index, :3] - inputs["source_images"][index, :3])
            .abs()
            .mean()
        )
        reconstruction_ssim = image_change_metrics(
            inputs["source_images"][index],
            outputs["reconstruction"][index],
            inputs["rois"][index],
        )["ssim_to_real_source"]
        for variant, prediction in scored.items():
            current = prediction[index]
            source = source_z[index]
            source_distances = centroid_distance_matrix(source[None], centroids)[0]
            current_distances = centroid_distance_matrix(current[None], centroids)[0]
            image_metrics = image_change_metrics(
                inputs["source_images"][index],
                outputs[variant][index],
                inputs["rois"][index],
            )
            rows.append(
                {
                    "condition": condition,
                    "pair_id": pair["pair_id"],
                    "pair_kind": pair["pair_kind"],
                    "category_pair": pair["category_pair"],
                    "spatial_block": pair["spatial_block"],
                    "direction": pair.get("_direction", "A_to_B"),
                    "source_cell_id": pair["rna_a_id"],
                    "target_cell_id": pair["rna_b_id"],
                    "source_cell_type": pair["rna_a_cell_type"],
                    "target_cell_type": pair["rna_b_cell_type"],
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
                    "exact_profile_switch_margin": float(
                        0.5
                        * (
                            smooth_l1_rows(source[None], target_target[None])[0]
                            + smooth_l1_rows(current[None], source_target[None])[0]
                            - smooth_l1_rows(source[None], source_target[None])[0]
                            - smooth_l1_rows(current[None], target_target[None])[0]
                        )
                    ),
                    "target_profile_distance_gain": float(
                        smooth_l1_rows(source[None], target_target[None])[0]
                        - smooth_l1_rows(current[None], target_target[None])[0]
                    ),
                    "rna_direction_cosine": float(
                        direction_cosine(source, current, source_target, target_target)
                    ),
                    "target_category_top1": int(
                        int(np.argmin(current_distances)) == target_category
                    ),
                    "source_category_top1": int(
                        int(np.argmin(source_distances)) == source_category
                    ),
                    "reconstruction_rgb_l1": reconstruction_l1,
                    "reconstruction_ssim": reconstruction_ssim,
                    **image_metrics,
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["condition"]), str(row["output_variant"]))].append(row)
    result = []
    for (condition, variant), current in sorted(grouped.items()):
        result.append(
            {
                "condition": condition,
                "output_variant": variant,
                "pair_count": len(current),
                "category_switch_margin_mean": mean(current, "category_switch_margin"),
                "exact_profile_switch_margin_mean": mean(
                    current, "exact_profile_switch_margin"
                ),
                "target_profile_distance_gain_mean": mean(
                    current, "target_profile_distance_gain"
                ),
                "rna_direction_cosine_mean": mean(current, "rna_direction_cosine"),
                "target_category_top1_mean": mean(current, "target_category_top1"),
                "source_category_top1_mean": mean(current, "source_category_top1"),
                "reconstruction_rgb_l1_mean": mean(current, "reconstruction_rgb_l1"),
                "reconstruction_ssim_mean": mean(current, "reconstruction_ssim"),
                "ssim_to_real_source_mean": mean(current, "ssim_to_real_source"),
                "rgb_l1_to_real_source_mean": mean(current, "rgb_l1_to_real_source"),
                "roi_rgb_l1_to_real_source_mean": mean(
                    current, "roi_rgb_l1_to_real_source"
                ),
                "background_rgb_l1_to_real_source_mean": mean(
                    current, "background_rgb_l1_to_real_source"
                ),
            }
        )
    return result


def build_gate(rows: list[dict[str, Any]], summary: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = {
        (row["condition"], row["output_variant"]): row for row in summary
    }
    baseline = indexed[("geneflow_cfg1", "global_residual")]
    primary = indexed[("geneflowv2_cfg2", "global_residual")]
    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["output_variant"] == "global_residual":
            by_pair[(row["pair_id"], row["direction"])][row["condition"]] = row
    paired_deltas = [
        float(values["geneflowv2_cfg2"]["category_switch_margin"])
        - float(values["geneflow_cfg1"]["category_switch_margin"])
        for values in by_pair.values()
    ]
    checks = {
        "primary_category_switch_margin_positive": (
            float(primary["category_switch_margin_mean"]) > 0.0
        ),
        "primary_better_than_baseline": float(np.mean(paired_deltas)) > 0.0,
        "primary_target_distance_gain_positive": (
            float(primary["target_profile_distance_gain_mean"]) > 0.0
        ),
        "primary_rna_direction_cosine_positive": (
            float(primary["rna_direction_cosine_mean"]) > 0.0
        ),
        "primary_reconstruction_rgb_l1_below_0_025": (
            float(primary["reconstruction_rgb_l1_mean"]) < 0.025
        ),
        "primary_reconstruction_ssim_above_0_95": (
            float(primary["reconstruction_ssim_mean"]) > 0.95
        ),
        "all_metrics_finite": bool(
            all(
                np.isfinite(float(value))
                for row in summary
                for key, value in row.items()
                if key not in {"condition", "output_variant"}
            )
        ),
    }
    return {
        "purpose": "engineering smoke gate only; not a statistical claim",
        "primary_condition": "geneflowv2_cfg2",
        "baseline_condition": "geneflow_cfg1",
        "primary_output_variant": "global_residual",
        "pair_count": len(paired_deltas),
        "paired_category_margin_delta_mean": float(np.mean(paired_deltas)),
        "paired_category_margin_delta_positive_count": int(
            np.sum(np.asarray(paired_deltas) > 0)
        ),
        "checks": checks,
        "all_smoke_gates_pass": bool(all(checks.values())),
    }


def write_latex(path: Path, summary: list[dict[str, Any]], gate: dict[str, Any]) -> None:
    rows = {
        (row["condition"], row["output_variant"]): row for row in summary
    }
    lines = [
        r"\section{C1 paired-image counterfactual smoke test}",
        r"This engineering smoke test uses one frozen pair from each of the ten cross-category strata. It is not used for confirmatory inference.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Smoke-test RNA directionality for global reconstruction-corrected counterfactuals.}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Condition & Category margin & Exact margin & Target gain & Direction cosine \\",
        r"\midrule",
    ]
    for condition in ("geneflow_cfg1", "geneflowv2_cfg2"):
        row = rows[(condition, "global_residual")]
        display = "GeneFlow (GeneFlowV2 setup)" if condition == "geneflow_cfg1" else "GeneFlowV2, CFG=2"
        lines.append(
            f"{display} & {float(row['category_switch_margin_mean']):.5f} & "
            f"{float(row['exact_profile_switch_margin_mean']):.5f} & "
            f"{float(row['target_profile_distance_gain_mean']):.5f} & "
            f"{float(row['rna_direction_cosine_mean']):.4f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "Smoke gate: " + ("PASS" if gate["all_smoke_gates_pass"] else "FAIL") + ".",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def write_overview(
    path: Path,
    pairs: list[dict[str, str]],
    inputs: dict[str, Any],
    generated: dict[str, dict[str, Any]],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(pairs)
    figure, axes = plt.subplots(rows, 4, figsize=(12, 2.8 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, 0)
    columns = (
        ("Real source A", inputs["source_images"]),
        ("Matched real target B", inputs["target_images"]),
        ("GeneFlow CF", generated["geneflow_cfg1"]["global_residual"]),
        ("GeneFlowV2 CFG=2 CF", generated["geneflowv2_cfg2"]["global_residual"]),
    )
    for row_index, pair in enumerate(pairs):
        for column_index, (title, images) in enumerate(columns):
            image = images[row_index, :3].permute(1, 2, 0).float().clamp(0, 1).numpy()
            axes[row_index, column_index].imshow(image)
            axes[row_index, column_index].axis("off")
            if row_index == 0:
                axes[row_index, column_index].set_title(title, fontsize=9)
        axes[row_index, 0].set_ylabel(
            f"{pair['rna_a_cell_type']}\n→ {pair['rna_b_cell_type']}", fontsize=7
        )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    completion_path = output_dir / "smoke_complete.json"
    if completion_path.exists() and not args.overwrite:
        print(f"Smoke output already completed: {output_dir}")
        return
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to mix with incomplete smoke output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    panel_manifest = args.panel_dir / "pair_manifest.csv"
    panel_protocol = args.panel_dir / "pair_selection_protocol.json"
    for path in (
        panel_manifest,
        panel_protocol,
        args.adata,
        args.image_paths,
        args.split_manifest,
        args.eval_checkpoint,
        args.eval_sanity,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    panel = read_json(panel_protocol)
    if panel.get("pair_manifest_sha256") != file_sha256(panel_manifest):
        raise ValueError("frozen full-RNA pair manifest hash mismatch")
    sanity = read_json(args.eval_sanity)
    if sanity.get("all_quality_gates_pass") is not True:
        raise ValueError("frozen H&E-to-RNA evaluator sanity gate did not pass")
    if sanity.get("eval_model_sha256") != file_sha256(args.eval_checkpoint):
        raise ValueError("evaluator checkpoint differs from its sanity report")
    pairs = select_smoke_pairs(read_csv(panel_manifest), args.pairs_per_category_pair)
    genes = [str(value) for value in panel["gene_names"]]
    inputs = load_inputs(
        pairs,
        genes,
        args.adata,
        args.image_paths,
        img_size=256,
        cell_mask_channel=args.cell_mask_channel,
    )
    smoke_manifest = []
    for pair in pairs:
        row = dict(pair)
        row["source_image_path"] = inputs["image_paths"][pair["rna_a_id"]]
        row["source_image_sha256"] = file_sha256(row["source_image_path"])
        row["target_image_path"] = inputs["image_paths"][pair["rna_b_id"]]
        row["target_image_sha256"] = file_sha256(row["target_image_path"])
        smoke_manifest.append(row)
    atomic_write_csv(output_dir / "smoke_pair_manifest.csv", smoke_manifest)

    device = resolve_device(args.device)
    print(f"Device: {device}; selected {len(pairs)} frozen cross-category pairs")
    generated: dict[str, dict[str, Any]] = {}
    model_protocols = {}
    for method, guidance_scale, condition in METHODS:
        print(f"Generating {condition}")
        outputs, model_protocol = generate_condition(
            method, guidance_scale, inputs, args, device
        )
        generated[condition] = outputs
        model_protocols[condition] = model_protocol
        image_dir = output_dir / condition / "images"
        for index, pair in enumerate(pairs):
            prefix = f"{pair['pair_id']}__a_to_b"
            save_rgb(inputs["source_images"][index], image_dir / f"{prefix}__real_source.png")
            save_rgb(inputs["target_images"][index], image_dir / f"{prefix}__real_target.png")
            for variant in (
                "reconstruction",
                "raw_target",
                "global_residual",
                "roi_residual",
            ):
                save_rgb(outputs[variant][index], image_dir / f"{prefix}__{variant}.png")

    print("Scoring generated counterfactuals with the frozen five-category readout")
    evaluator, evaluator_checkpoint = load_he2rna_validator(
        str(args.eval_checkpoint), device
    )
    evaluator.requires_grad_(False)
    config = dict(evaluator_checkpoint["model_config"])
    if config.get("preprocessing_mode") != "roi_crop" or float(
        config.get("context_fraction", -1)
    ) != 0.0:
        raise ValueError("smoke evaluation requires the shortcut-resistant ROI readout")
    if [str(value) for value in evaluator_checkpoint["gene_names"]] != genes:
        raise ValueError("evaluator gene order differs from the frozen pair panel")
    gene_mean = evaluator_checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = evaluator_checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    centroids = train_category_centroids(panel, genes, gene_mean, gene_std)
    target_ids = list(dict.fromkeys(inputs["source_ids"] + inputs["target_ids"]))
    target_z = load_target_z(args.adata, target_ids, genes, gene_mean, gene_std)
    metric_rows = []
    for condition, outputs in generated.items():
        metric_rows.extend(
            evaluate_condition(
                condition,
                outputs,
                inputs,
                pairs,
                evaluator,
                evaluator_checkpoint,
                centroids,
                target_z,
                device,
                args,
            )
        )
    atomic_write_csv(output_dir / "per_pair_metrics.csv", metric_rows)
    summary = summarize(metric_rows)
    atomic_write_csv(output_dir / "summary.csv", summary)
    gate = build_gate(metric_rows, summary)
    atomic_write_json(output_dir / "smoke_gate.json", gate)
    write_latex(output_dir / "smoke_report.tex", summary, gate)
    write_overview(output_dir / "smoke_overview.png", pairs, inputs, generated)

    protocol = {
        "experiment": "c1_paired_image_counterfactual_smoke_v1",
        "purpose": "engineering validation before the frozen full run",
        "confirmatory_configuration": {
            "target": "GeneFlowV2 CFG=2",
            "baseline": "GeneFlow official architecture with GeneFlowV2 hyperparameters, CFG=1",
        },
        "appendix_configurations_for_full_run": [
            "GeneFlowV2 CFG=1",
            "GeneFlowV2 CFG=3",
            "GeneFlowV2 CFG=4",
        ],
        "pair_selection": (
            "lowest frozen pair_rank in each of the ten cross-category strata; "
            "generated outputs were not used for selection"
        ),
        "direction": "A_to_B",
        "latent_strategy": "deterministic real-image inversion under source RNA",
        "target_condition": "complete observed RNA_B profile, dose=1",
        "outputs": {
            "global_residual": "clip(real_source + raw_target - source_reconstruction)",
            "roi_residual": (
                "the same residual composed inside the source-cell ROI with "
                f"dilation={args.roi_dilation}, feather={args.roi_feather}"
            ),
        },
        "solver": args.solver,
        "steps": args.steps,
        "model_protocols": model_protocols,
        "panel_manifest": str(panel_manifest.resolve()),
        "panel_manifest_sha256": file_sha256(panel_manifest),
        "smoke_manifest_sha256": file_sha256(output_dir / "smoke_pair_manifest.csv"),
        "evaluator_checkpoint": str(args.eval_checkpoint.resolve()),
        "evaluator_checkpoint_sha256": file_sha256(args.eval_checkpoint),
        "evaluator_sanity": str(args.eval_sanity.resolve()),
        "evaluator_sanity_sha256": file_sha256(args.eval_sanity),
        "statistical_warning": "smoke results are not used for confirmatory inference",
    }
    atomic_write_json(output_dir / "smoke_protocol.json", protocol)
    completion = {
        "experiment": protocol["experiment"],
        "all_smoke_gates_pass": gate["all_smoke_gates_pass"],
        "pair_count": len(pairs),
        "conditions": [condition for _, _, condition in METHODS],
        "protocol_sha256": file_sha256(output_dir / "smoke_protocol.json"),
        "manifest_sha256": file_sha256(output_dir / "smoke_pair_manifest.csv"),
        "metrics_sha256": file_sha256(output_dir / "per_pair_metrics.csv"),
        "summary_sha256": file_sha256(output_dir / "summary.csv"),
        "gate_sha256": file_sha256(output_dir / "smoke_gate.json"),
        "latex_sha256": file_sha256(output_dir / "smoke_report.tex"),
        "overview_sha256": file_sha256(output_dir / "smoke_overview.png"),
    }
    atomic_write_json(completion_path, completion)
    print(json.dumps(gate, indent=2))
    print(f"Completed smoke test: {output_dir}")


if __name__ == "__main__":
    main()
