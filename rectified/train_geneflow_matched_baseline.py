#!/usr/bin/env python3
"""Train the original GeneFlow conditioning design under the GeneFlowV2 protocol.

The model keeps GeneFlow's global RNA encoder + additive UNet conditioning.
The data, guarded spatial split, common image-backbone configuration, flow path,
optimizer, EMA, condition dropout and low-t condition-ranking protocol are
matched to a reference GeneFlowV2 checkpoint.  This produces a strong, fair
architecture baseline rather than reusing a checkpoint with unknown split
membership.

Safety is intentional: outputs are accepted only below
<v2_output_root>/fair_baselines and the script refuses to resume any checkpoint
that is not explicitly marked as this baseline.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rectified.training_utils import (
    derangement_indices,
    load_image_paths,
    mse_per_sample,
    sample_rectified_path,
    sample_t,
    set_seed,
    update_ema,
)
from src.dataset import CellImageGeneDataset
from src.geneflowv2_model import checkpoint_method
from src.single_model import RNAtoHnEModel
from src.spatial_split import load_split_manifest, split_dataset_views
from src.utils import parse_adata


BASELINE_METHOD = "GeneFlowMatchedBaseline"
BASELINE_ARCHITECTURE = "original_geneflow_global_conditioning_v2_matched_protocol_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a leakage-free original-GeneFlow baseline matched to GeneFlowV2."
    )
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--reference_v2_checkpoint", required=True)
    parser.add_argument("--reference_v2_config", required=True)
    parser.add_argument("--v2_output_root", required=True)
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
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument("--amp_dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)

    parser.add_argument("--model_channels", type=int, default=128)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--attention_resolutions", type=int, nargs="+", default=[16])
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--channel_mult", type=int, nargs="+", default=[1, 2, 2, 2, 2])
    parser.add_argument("--num_heads", type=int, default=2)
    parser.add_argument("--num_head_channels", type=int, default=16)
    parser.add_argument("--use_checkpoint", action="store_true", default=False)

    parser.add_argument("--relation_rank", type=int, default=50)
    parser.add_argument("--use_gene_attention", action="store_true", default=True)
    parser.add_argument("--use_multi_head_attention", action="store_true", default=True)
    parser.add_argument("--use_feature_gating", action="store_true", default=True)
    parser.add_argument("--use_residual_blocks", action="store_true", default=True)
    parser.add_argument("--use_layer_norm", action="store_true", default=True)
    parser.add_argument("--use_gene_relations", action="store_true", default=True)

    parser.add_argument("--condition_dropout_prob", type=float, default=0.15)
    parser.add_argument("--condition_ranking_weight", type=float, default=0.50)
    parser.add_argument("--ranking_margin", type=float, default=0.001)
    parser.add_argument("--ranking_temperature", type=float, default=0.001)
    parser.add_argument("--ranking_time_max", type=float, default=0.25)
    parser.add_argument("--selection_ranking_weight", type=float, default=5.0)
    parser.add_argument("--shared_noise_prob", type=float, default=0.75)
    parser.add_argument("--time_sampling_power", type=float, default=1.0)
    parser.add_argument("--stochastic_path_noise", type=float, default=0.05)

    parser.add_argument("--resume_from", default=None)
    parser.add_argument("--auto_resume", action="store_true", default=False)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every_epochs", type=int, default=5)
    parser.add_argument("--abort_on_nonfinite", action="store_true", default=False)
    return parser.parse_args()


def normalize_config_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): normalize_config_value(current) for key, current in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_config_value(current) for current in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def ensure_isolated_output(output_dir: Path, v2_root: Path) -> Path:
    output = output_dir.resolve()
    root = v2_root.resolve()
    allowed_root = (root / "fair_baselines").resolve()
    if output in {root, (root / "checkpoints").resolve(), allowed_root}:
        raise ValueError("Baseline output must never equal the GeneFlowV2 run/checkpoint directory")
    try:
        output.relative_to(allowed_root)
    except ValueError as error:
        raise ValueError(
            f"Baseline output must be below {allowed_root}; got {output}"
        ) from error
    return output


def checkpoint_marker_payload(
    args: argparse.Namespace,
    split_sha256: str,
    reference_architecture: str | None,
) -> dict[str, Any]:
    return {
        "method": BASELINE_METHOD,
        "architecture": BASELINE_ARCHITECTURE,
        "purpose": "fair baseline for GeneFlowV2; never a GeneFlowV2 checkpoint",
        "reference_v2_checkpoint": str(Path(args.reference_v2_checkpoint).resolve()),
        "reference_v2_config": str(Path(args.reference_v2_config).resolve()),
        "reference_v2_architecture": reference_architecture,
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "split_manifest_sha256": split_sha256,
    }


def prepare_output_marker(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "BASELINE_RUN.json"
    existing_items = list(output_dir.iterdir())
    if existing_items and not marker.exists():
        raise RuntimeError(
            f"Refusing to write into non-empty unmarked directory: {output_dir}"
        )
    if marker.exists():
        with marker.open() as handle:
            existing = json.load(handle)
        for key in (
            "method",
            "architecture",
            "reference_v2_checkpoint",
            "reference_v2_config",
            "split_manifest_sha256",
        ):
            if existing.get(key) != payload.get(key):
                raise ValueError(f"Baseline marker mismatch for {key}: {existing.get(key)!r} != {payload.get(key)!r}")
    else:
        with marker.open("w") as handle:
            json.dump(dict(payload), handle, indent=2)


def load_reference_v2(path: Path, config_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint_method(checkpoint) != "GeneFlowV2":
        raise ValueError("--reference_v2_checkpoint is not a GeneFlowV2 checkpoint")
    required = ("model_config", "training_config", "split_manifest_sha256", "gene_names")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"Reference GeneFlowV2 checkpoint lacks metadata: {missing}")
    with config_path.open() as handle:
        run_config = json.load(handle)
    if not isinstance(run_config, dict) or not isinstance(run_config.get("args"), dict):
        raise ValueError("--reference_v2_config is not a GeneFlowV2 run configuration")
    if run_config.get("architecture") != checkpoint.get("architecture"):
        raise ValueError("Reference GeneFlowV2 checkpoint and run configuration architectures differ")
    checkpoint_model_config = dict(checkpoint["model_config"])
    run_model_config = dict(run_config.get("model_config", {}))
    checkpoint_model_config.setdefault("routing_mode", "hard")
    checkpoint_model_config.setdefault("soft_routing_temperature", 1.0)
    run_model_config.setdefault("routing_mode", "hard")
    run_model_config.setdefault("soft_routing_temperature", 1.0)
    if normalize_config_value(checkpoint_model_config) != normalize_config_value(run_model_config):
        raise ValueError("Reference GeneFlowV2 checkpoint and run configuration model settings differ")
    config_split = run_config.get("split_manifest", {})
    if config_split.get("sha256") != checkpoint["split_manifest_sha256"]:
        raise ValueError("Reference GeneFlowV2 checkpoint and run configuration split hashes differ")

    metadata = {
        "architecture": checkpoint.get("architecture"),
        "model_config": checkpoint_model_config,
        "training_config": dict(checkpoint["training_config"]),
        "run_args": dict(run_config["args"]),
        "run_config_path": str(config_path.resolve()),
        "split_manifest_sha256": checkpoint["split_manifest_sha256"],
        "gene_names": [str(gene) for gene in checkpoint["gene_names"]],
    }
    del checkpoint
    return metadata


def validate_match_to_v2(args: argparse.Namespace, reference: Mapping[str, Any]) -> None:
    training_keys = (
        "img_size",
        "img_channels",
        "batch_size",
        "epochs",
        "lr",
        "weight_decay",
        "ema_decay",
        "seed",
        "amp_dtype",
        "grad_clip",
        "patience",
        "num_workers",
        "use_amp",
        "condition_dropout_prob",
        "condition_ranking_weight",
        "ranking_margin",
        "ranking_temperature",
        "ranking_time_max",
        "selection_ranking_weight",
        "shared_noise_prob",
        "time_sampling_power",
        "stochastic_path_noise",
    )
    model_keys = (
        "model_channels",
        "num_res_blocks",
        "attention_resolutions",
        "dropout",
        "channel_mult",
        "num_heads",
        "num_head_channels",
        "use_checkpoint",
    )
    mismatches = {}
    for key in training_keys:
        if key not in reference["run_args"]:
            continue
        observed = normalize_config_value(getattr(args, key))
        expected = normalize_config_value(reference["run_args"][key])
        if observed != expected:
            mismatches[f"training_config.{key}"] = {"requested": observed, "v2": expected}

    preprocessing_keys = (
        "layer",
        "gene_symbols",
        "missing_gene_symbols",
        "concat_mask",
        "cell_type",
        "exclude_cell_type",
        "cell_type_label",
        "min_total_counts",
        "max_total_counts",
        "min_total_pct",
        "max_total_pct",
        "nsamples_test",
        "normalize_aux",
    )
    for key in preprocessing_keys:
        if key not in reference["run_args"]:
            continue
        observed = normalize_config_value(getattr(args, key))
        expected = normalize_config_value(reference["run_args"][key])
        if observed != expected:
            mismatches[f"preprocessing.{key}"] = {"requested": observed, "v2": expected}
    for key in model_keys:
        if key not in reference["model_config"]:
            continue
        observed = normalize_config_value(getattr(args, key))
        expected = normalize_config_value(reference["model_config"][key])
        if observed != expected:
            mismatches[f"model_config.{key}"] = {"requested": observed, "v2": expected}
    if mismatches:
        raise ValueError(
            "Baseline is not matched to the reference GeneFlowV2 configuration: "
            + json.dumps(mismatches, sort_keys=True)
        )


def model_config_from_args(args: argparse.Namespace, rna_dim: int) -> dict[str, Any]:
    return {
        "rna_dim": int(rna_dim),
        "img_channels": args.img_channels,
        "img_size": args.img_size,
        "model_channels": args.model_channels,
        "num_res_blocks": args.num_res_blocks,
        "attention_resolutions": tuple(args.attention_resolutions),
        "dropout": args.dropout,
        "channel_mult": tuple(args.channel_mult),
        "use_checkpoint": args.use_checkpoint,
        "num_heads": args.num_heads,
        "num_head_channels": args.num_head_channels,
        "use_scale_shift_norm": True,
        "resblock_updown": True,
        "use_new_attention_order": True,
        "concat_mask": args.concat_mask,
        "relation_rank": args.relation_rank,
        "use_gene_attention": args.use_gene_attention,
        "use_multi_head_attention": args.use_multi_head_attention,
        "use_feature_gating": args.use_feature_gating,
        "use_residual_blocks": args.use_residual_blocks,
        "use_layer_norm": args.use_layer_norm,
        "use_gene_relations": args.use_gene_relations,
    }


def amp_context(args: argparse.Namespace, device: torch.device):
    enabled = bool(args.use_amp and device.type == "cuda")
    dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    return torch.amp.autocast("cuda", enabled=enabled, dtype=dtype)


def batch_tensors(batch, device: torch.device):
    expression = batch["gene_expr"].to(device)
    images = batch["image"].to(device)
    gene_mask = batch.get("gene_mask")
    if gene_mask is not None:
        gene_mask = gene_mask.to(device)
    return expression, images, gene_mask


def conditioned_forward(
    model: RNAtoHnEModel,
    x_t: torch.Tensor,
    t: torch.Tensor,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    condition_present: torch.Tensor,
) -> torch.Tensor:
    present = condition_present.to(expression.dtype).unsqueeze(1)
    effective_expression = expression * present
    effective_mask = None
    if gene_mask is not None:
        effective_mask = gene_mask * present.to(gene_mask.dtype)
    return model(x_t, t, effective_expression, gene_mask=effective_mask)


def conditioning_parameters(model: RNAtoHnEModel) -> Iterator[torch.nn.Parameter]:
    seen: set[int] = set()
    for module in (model.rna_encoder, model.unet.rna_proj):
        for parameter in module.parameters():
            if parameter.requires_grad and id(parameter) not in seen:
                seen.add(id(parameter))
                yield parameter


def compute_main_flow_loss(
    model: RNAtoHnEModel,
    batch,
    args: argparse.Namespace,
    device: torch.device,
    train: bool,
):
    expression, images, gene_mask = batch_tensors(batch, device)
    batch_size = expression.shape[0]
    t = sample_t(batch_size, device, args.time_sampling_power)
    shared_noise = torch.rand((), device=device).item() < args.shared_noise_prob
    x_t, target_velocity = sample_rectified_path(
        images,
        t,
        shared_noise=shared_noise,
        stochastic_path_noise=args.stochastic_path_noise,
    )

    with amp_context(args, device):
        if train and args.condition_dropout_prob > 0:
            condition_present = torch.rand(batch_size, device=device) >= args.condition_dropout_prob
            prediction = conditioned_forward(
                model, x_t, t, expression, gene_mask, condition_present
            )
            per_sample = mse_per_sample(prediction, target_velocity)
            main_loss = per_sample.mean()
            correct_rows = condition_present
            correct_loss = per_sample[correct_rows].mean() if bool(correct_rows.any()) else main_loss.detach()
            null_rows = ~condition_present
            null_loss = per_sample[null_rows].mean() if bool(null_rows.any()) else torch.zeros((), device=device)
            null_fraction = null_rows.float().mean()
        else:
            present = torch.ones(batch_size, dtype=torch.bool, device=device)
            absent = torch.zeros(batch_size, dtype=torch.bool, device=device)
            correct_prediction = conditioned_forward(
                model, x_t, t, expression, gene_mask, present
            )
            null_prediction = conditioned_forward(
                model, x_t, t, expression, gene_mask, absent
            )
            correct_loss = mse_per_sample(correct_prediction, target_velocity).mean()
            null_loss = mse_per_sample(null_prediction, target_velocity).mean()
            main_loss = correct_loss
            null_fraction = torch.zeros((), device=device)

    observed = torch.ones_like(expression, dtype=torch.bool) if gene_mask is None else gene_mask > 0
    active_count = ((expression.abs() > 0) & observed).sum(dim=1).float().mean()
    return main_loss, {
        "main_loss": main_loss.detach(),
        "correct_loss": correct_loss.detach(),
        "null_loss": null_loss.detach(),
        "null_fraction": null_fraction.detach(),
        "active_gene_count": active_count.detach(),
    }


def compute_ranking_loss(
    model: RNAtoHnEModel,
    batch,
    args: argparse.Namespace,
    device: torch.device,
):
    expression, images, gene_mask = batch_tensors(batch, device)
    batch_size = expression.shape[0]
    if batch_size <= 1:
        zero = images.sum() * 0.0
        return zero, {name: zero.detach() for name in (
            "ranking_loss", "ranking_correct_loss", "ranking_shuffle_loss", "ranking_gap", "ranking_accuracy"
        )}
    permutation = derangement_indices(batch_size, device)
    shuffled_expression = expression[permutation]
    shuffled_mask = gene_mask[permutation] if gene_mask is not None else None
    t = torch.rand(batch_size, device=device) * args.ranking_time_max
    x_t, target_velocity = sample_rectified_path(
        images,
        t,
        shared_noise=True,
        stochastic_path_noise=args.stochastic_path_noise,
    )
    present = torch.ones(batch_size, dtype=torch.bool, device=device)
    with amp_context(args, device):
        correct_prediction = conditioned_forward(model, x_t, t, expression, gene_mask, present)
        shuffled_prediction = conditioned_forward(
            model, x_t, t, shuffled_expression, shuffled_mask, present
        )
        correct_per_sample = mse_per_sample(correct_prediction, target_velocity)
        shuffled_per_sample = mse_per_sample(shuffled_prediction, target_velocity)
        gap = shuffled_per_sample - correct_per_sample
        ranking_loss = (
            F.softplus((args.ranking_margin - gap) / args.ranking_temperature)
            * args.ranking_temperature
        ).mean()
    return ranking_loss, {
        "ranking_loss": ranking_loss.detach(),
        "ranking_correct_loss": correct_per_sample.mean().detach(),
        "ranking_shuffle_loss": shuffled_per_sample.mean().detach(),
        "ranking_gap": gap.mean().detach(),
        "ranking_accuracy": (gap > 0).float().mean().detach(),
    }


def all_finite(values: Iterable[torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in values)


def add_conditioning_gradients(
    model: RNAtoHnEModel,
    weighted_ranking_loss: torch.Tensor,
) -> int:
    parameters = list(conditioning_parameters(model))
    gradients = torch.autograd.grad(weighted_ranking_loss, parameters, allow_unused=True)
    applied = 0
    for parameter, gradient in zip(parameters, gradients):
        if gradient is None:
            continue
        parameter.grad = gradient if parameter.grad is None else parameter.grad + gradient
        applied += 1
    if applied == 0:
        raise RuntimeError("Ranking loss produced no GeneFlow conditioning gradients")
    return applied


def run_epoch(
    model: RNAtoHnEModel,
    loader: DataLoader,
    optimizer,
    scaler,
    args: argparse.Namespace,
    device: torch.device,
    train: bool,
    ema_model: RNAtoHnEModel | None = None,
) -> dict[str, float]:
    model.train(train)
    totals: dict[str, float] = {}
    batch_count = 0
    iterator = tqdm(loader, desc="train" if train else "val")
    for batch_index, batch in enumerate(iterator):
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            main_loss, main_metrics = compute_main_flow_loss(model, batch, args, device, train)
            if not all_finite([main_loss, *main_metrics.values()]):
                message = f"Non-finite baseline main loss at batch {batch_index}"
                if args.abort_on_nonfinite:
                    raise FloatingPointError(message)
                print(message + "; skipping")
                continue
            if train:
                if scaler is not None:
                    scaler.scale(main_loss).backward()
                else:
                    main_loss.backward()

            # As in GeneFlowV2, release the main-flow graph before building the two
            # ranking forwards.  This is important for 256px H100 memory use.
            ranking_loss, ranking_metrics = compute_ranking_loss(model, batch, args, device)
            if not all_finite([ranking_loss, *ranking_metrics.values()]):
                if train:
                    optimizer.zero_grad(set_to_none=True)
                message = f"Non-finite baseline ranking loss at batch {batch_index}"
                if args.abort_on_nonfinite:
                    raise FloatingPointError(message)
                print(message + "; skipping")
                continue
            if train:
                if args.condition_ranking_weight > 0:
                    weighted = args.condition_ranking_weight * ranking_loss
                    if scaler is not None:
                        weighted = scaler.scale(weighted)
                    add_conditioning_gradients(model, weighted)
                if scaler is not None:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite baseline gradient at batch {batch_index}")
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if ema_model is not None:
                    update_ema(ema_model, model, args.ema_decay)

        selection_score = main_loss.detach() + args.selection_ranking_weight * ranking_loss.detach()
        metrics = {
            "loss": main_loss.detach() + args.condition_ranking_weight * ranking_loss.detach(),
            "selection_score": selection_score,
            **main_metrics,
            **ranking_metrics,
        }
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value.cpu())
        batch_count += 1
        if train and (batch_index + 1) % args.log_every == 0:
            iterator.set_postfix(
                flow=f"{totals['main_loss'] / batch_count:.4f}",
                gap=f"{totals['ranking_gap'] / batch_count:.3e}",
                acc=f"{totals['ranking_accuracy'] / batch_count:.2f}",
            )
    if batch_count == 0:
        raise FloatingPointError("No finite batches were completed")
    return {name: value / batch_count for name, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: RNAtoHnEModel,
    ema_model: RNAtoHnEModel,
    optimizer,
    scheduler,
    epoch: int,
    metrics: Mapping[str, Any],
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    gene_names: list[str],
    split_manifest: Mapping[str, Any],
    reference: Mapping[str, Any],
    best_selection_score: float,
    best_flow_loss: float,
    patience_counter: int,
) -> None:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_model_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": dict(metrics),
        "best_selection_score": best_selection_score,
        "best_flow_loss": best_flow_loss,
        "patience_counter": patience_counter,
        "model_config": dict(model_config),
        "training_config": dict(training_config),
        "gene_names": gene_names,
        "method": BASELINE_METHOD,
        "architecture": BASELINE_ARCHITECTURE,
        "baseline_role": "original GeneFlow global conditioning under GeneFlowV2-matched protocol",
        "split_manifest_path": str(Path(training_config["split_manifest"]).resolve()),
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "split_strategy": split_manifest["strategy"],
        "reference_v2_checkpoint": training_config["reference_v2_checkpoint"],
        "reference_v2_config": training_config["reference_v2_config"],
        "reference_v2_architecture": reference["architecture"],
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def main() -> None:
    args = parse_args()
    if args.batch_size < 2:
        raise ValueError("Matched condition ranking requires --batch_size >= 2")
    if args.condition_ranking_weight < 0 or args.selection_ranking_weight < 0:
        raise ValueError("Ranking weights must be non-negative")
    if args.ranking_temperature <= 0 or not 0 < args.ranking_time_max <= 1:
        raise ValueError("Invalid ranking temperature/time range")
    set_seed(args.seed)

    v2_root = Path(args.v2_output_root)
    reference_path = Path(args.reference_v2_checkpoint)
    reference_config_path = Path(args.reference_v2_config)
    split_path = Path(args.split_manifest)
    for required in (
        reference_path,
        reference_config_path,
        split_path,
        Path(args.adata),
        Path(args.image_paths),
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    output_dir = ensure_isolated_output(Path(args.output_dir), v2_root)
    checkpoint_dir = output_dir / "checkpoints"

    reference = load_reference_v2(reference_path, reference_config_path)
    validate_match_to_v2(args, reference)

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    gene_names = [str(gene) for gene in expr_df.columns]
    if gene_names != reference["gene_names"]:
        raise ValueError("Baseline gene order differs from the reference GeneFlowV2 checkpoint")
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
    split_manifest = load_split_manifest(split_path, dataset.cell_ids)
    if split_manifest["manifest_sha256"] != reference["split_manifest_sha256"]:
        raise ValueError("Reference GeneFlowV2 checkpoint and requested split manifest differ")

    marker_payload = checkpoint_marker_payload(
        args, split_manifest["manifest_sha256"], reference["architecture"]
    )
    prepare_output_marker(output_dir, marker_payload)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset = split_dataset_views(dataset, split_manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using {device}; train={len(train_dataset)}, val={len(val_dataset)}, "
        f"guard-band dropped={split_manifest['buffer_dropped_count']}, "
        f"overlap audit={split_manifest['overlap_audit_train_cells_with_val_overlap']}"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) % args.batch_size == 1,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(val_dataset) % args.batch_size == 1,
    )

    model_config = model_config_from_args(args, expr_df.shape[1])
    model = RNAtoHnEModel(**model_config).to(device)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    conditioning_count = sum(parameter.numel() for parameter in conditioning_parameters(model))
    print(
        f"Architecture={BASELINE_ARCHITECTURE}; parameters={total_parameters / 1e6:.2f}M; "
        f"conditioning parameters={conditioning_count / 1e6:.2f}M"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )
    scaler = (
        torch.cuda.amp.GradScaler()
        if args.use_amp and args.amp_dtype == "float16" and device.type == "cuda"
        else None
    )

    start_epoch = 0
    best_selection = float("inf")
    best_flow = float("inf")
    patience_counter = 0
    resume_path = args.resume_from
    if resume_path is None and args.auto_resume:
        candidate = checkpoint_dir / "latest_checkpoint.pt"
        if candidate.exists():
            resume_path = str(candidate)
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint.get("method") != BASELINE_METHOD or checkpoint.get("architecture") != BASELINE_ARCHITECTURE:
            raise ValueError("Refusing to resume a non-baseline or incompatible checkpoint")
        if checkpoint.get("split_manifest_sha256") != split_manifest["manifest_sha256"]:
            raise ValueError("Resume checkpoint used a different split")
        if dict(checkpoint.get("model_config", {})) != model_config:
            raise ValueError("Resume checkpoint model configuration differs")
        if [str(gene) for gene in checkpoint.get("gene_names", [])] != gene_names:
            raise ValueError("Resume checkpoint gene order differs")
        model.load_state_dict(checkpoint["model_state_dict"])
        ema_model.load_state_dict(checkpoint["ema_model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_selection = float(checkpoint["best_selection_score"])
        best_flow = float(checkpoint["best_flow_loss"])
        patience_counter = int(checkpoint.get("patience_counter", 0))
        print(f"Resumed matched GeneFlow baseline at epoch {start_epoch}")

    training_config = vars(args).copy()
    training_config.update(
        {
            "output_dir": str(output_dir),
            "split_manifest": str(split_path.resolve()),
            "reference_v2_checkpoint": str(reference_path.resolve()),
            "reference_v2_config": str(reference_config_path.resolve()),
            "v2_output_root": str(v2_root.resolve()),
        }
    )
    with (output_dir / "baseline_config.json").open("w") as handle:
        json.dump(
            {
                "method": BASELINE_METHOD,
                "architecture": BASELINE_ARCHITECTURE,
                "baseline_role": "original GeneFlow global conditioning under GeneFlowV2-matched protocol",
                "args": training_config,
                "model_config": model_config,
                "split_manifest_sha256": split_manifest["manifest_sha256"],
                "reference_v2_architecture": reference["architecture"],
            },
            handle,
            indent=2,
        )
    with (output_dir / "gene_names.json").open("w") as handle:
        json.dump(gene_names, handle, indent=2)

    fieldnames = [
        "epoch", "split", "lr", "loss", "selection_score", "main_loss",
        "correct_loss", "null_loss", "null_fraction", "active_gene_count",
        "ranking_loss", "ranking_correct_loss", "ranking_shuffle_loss",
        "ranking_gap", "ranking_accuracy",
    ]
    history_path = output_dir / "training_history.csv"
    history_exists = history_path.exists() and history_path.stat().st_size > 0
    with history_path.open("a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not history_exists:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs):
            print(f"Epoch {epoch + 1}/{args.epochs}")
            train_metrics = run_epoch(
                model, train_loader, optimizer, scaler, args, device, train=True, ema_model=ema_model
            )
            val_metrics = run_epoch(
                ema_model, val_loader, None, None, args, device, train=False
            )
            scheduler.step()
            for split_name, metrics in (("train", train_metrics), ("val", val_metrics)):
                row = {"epoch": epoch + 1, "split": split_name, "lr": optimizer.param_groups[0]["lr"], **metrics}
                writer.writerow({key: row.get(key, "") for key in fieldnames})
            csv_file.flush()
            print(
                "train flow={:.5f} gap={:.3e} acc={:.3f}; val flow={:.5f} "
                "gap={:.3e} acc={:.3f} select={:.5f}".format(
                    train_metrics["main_loss"], train_metrics["ranking_gap"],
                    train_metrics["ranking_accuracy"], val_metrics["main_loss"],
                    val_metrics["ranking_gap"], val_metrics["ranking_accuracy"],
                    val_metrics["selection_score"],
                )
            )
            best_flow = min(best_flow, val_metrics["main_loss"])
            if val_metrics["selection_score"] < best_selection:
                best_selection = val_metrics["selection_score"]
                patience_counter = 0
                save_checkpoint(
                    checkpoint_dir / "best_checkpoint.pt", model, ema_model,
                    optimizer, scheduler, epoch, {"train": train_metrics, "val": val_metrics},
                    model_config, training_config, gene_names, split_manifest, reference,
                    best_selection, best_flow, patience_counter,
                )
            else:
                patience_counter += 1
            save_checkpoint(
                checkpoint_dir / "latest_checkpoint.pt", model, ema_model,
                optimizer, scheduler, epoch, {"train": train_metrics, "val": val_metrics},
                model_config, training_config, gene_names, split_manifest, reference,
                best_selection, best_flow, patience_counter,
            )
            if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
                save_checkpoint(
                    checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt", model, ema_model,
                    optimizer, scheduler, epoch, {"train": train_metrics, "val": val_metrics},
                    model_config, training_config, gene_names, split_manifest, reference,
                    best_selection, best_flow, patience_counter,
                )
            if patience_counter >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement")
                break
    print(f"Completed fair GeneFlow baseline; best weights: {checkpoint_dir / 'best_checkpoint.pt'}")


if __name__ == "__main__":
    main()
