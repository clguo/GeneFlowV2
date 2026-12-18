#!/usr/bin/env python3
"""Train the cross-attention GeneFlowV3 without touching V2 checkpoints.

V3 combines gene-token self-attention, multi-scale spatial gene cross-attention,
global RNA FiLM, a learned null condition, and the leakage-free spatial split.
Its architecture marker prevents V1/V2 and earlier V3-A checkpoints from being
resumed accidentally.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import CellImageGeneDataset
from src.geneflowv3_model import (
    GENEFLOWV3_ARCHITECTURE,
    GeneFlowV3Model,
    geneflowv3_config_from_args,
)
from src.spatial_split import (
    create_spatial_split_manifest,
    load_spatial_coordinates,
    load_split_manifest,
    save_split_manifest,
    split_dataset_views,
)
from src.utils import parse_adata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train GeneFlowV3 with gene-token Transformer, multi-scale spatial "
            "cross-attention, and global FiLM conditioning."
        )
    )
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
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
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.999,
        help="Exponential moving-average decay used for validation and evaluation.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument(
        "--amp_dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
        help="H100 defaults to numerically safer bfloat16 autocast.",
    )
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)

    parser.add_argument(
        "--split_manifest",
        default=None,
        help="Spatial split manifest to create/reuse; defaults to output_dir/split_manifest.json.",
    )
    parser.add_argument("--spatial_key", default="spatial")
    parser.add_argument("--spatial_patch_size", type=float, default=None)

    parser.add_argument("--model_channels", type=int, default=128)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--attention_resolutions", type=int, nargs="+", default=[16])
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--channel_mult", type=int, nargs="+", default=[1, 2, 2, 2, 2]
    )
    parser.add_argument("--num_heads", type=int, default=2)
    parser.add_argument("--num_head_channels", type=int, default=16)
    parser.add_argument("--rna_strength", type=float, default=1.0)
    parser.add_argument("--use_checkpoint", action="store_true", default=False)

    parser.add_argument("--gene_token_dim", type=int, default=256)
    parser.add_argument("--gene_transformer_layers", type=int, default=3)
    parser.add_argument("--gene_transformer_heads", type=int, default=8)
    parser.add_argument("--gene_transformer_ff_dim", type=int, default=1024)
    parser.add_argument("--gene_transformer_dropout", type=float, default=0.0)
    parser.add_argument(
        "--cross_attention_resolutions",
        type=int,
        nargs="+",
        default=[8, 16],
        help=(
            "UNet downsampling factors receiving spatial gene cross-attention. "
            "For 256px inputs, 8 and 16 correspond to 32x32 and 16x16."
        ),
    )
    parser.add_argument("--cross_attention_heads", type=int, default=8)
    parser.add_argument("--cross_attention_head_dim", type=int, default=32)
    parser.add_argument("--cross_attention_dropout", type=float, default=0.0)
    parser.add_argument("--cross_attention_gate_init", type=float, default=0.1)

    parser.add_argument(
        "--condition_dropout_prob",
        type=float,
        default=0.15,
        help="Fraction of training samples using the learned null RNA condition.",
    )
    parser.add_argument(
        "--shuffle_loss_weight",
        type=float,
        default=0.20,
        help="Weight for correct-vs-shuffled RNA reliance ranking.",
    )
    parser.add_argument(
        "--negative_margin",
        type=float,
        default=0.01,
        help="Desired velocity-MSE advantage of correct RNA over shuffled RNA.",
    )
    parser.add_argument("--shared_noise_prob", type=float, default=0.75)
    parser.add_argument(
        "--time_sampling_power",
        type=float,
        default=1.0,
        help=(
            "Sample t=U**power. The default 1.0 is uniform; values >1 emphasize "
            "the noise-dominated t near zero."
        ),
    )
    parser.add_argument(
        "--stochastic_path_noise",
        type=float,
        default=0.05,
        help="Scale of (1-t)*noise added to the RF path; its derivative is included in the target.",
    )

    parser.add_argument("--resume_from", default=None)
    parser.add_argument("--auto_resume", action="store_true", default=False)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every_epochs", type=int, default=1)
    parser.add_argument("--skip_nonfinite_batches", action="store_true", default=True)
    parser.add_argument(
        "--no_skip_nonfinite_batches",
        dest="skip_nonfinite_batches",
        action="store_false",
    )
    parser.add_argument("--abort_on_nonfinite", action="store_true", default=False)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_image_paths(path: str) -> Dict[str, str]:
    with open(path) as handle:
        image_paths = json.load(handle)
    return {str(key): value for key, value in image_paths.items() if os.path.exists(value)}


def sample_t(batch_size: int, device: torch.device, power: float) -> torch.Tensor:
    if power <= 0:
        raise ValueError(f"time_sampling_power must be positive, got {power}")
    u = torch.rand(batch_size, device=device)
    return u.pow(power).clamp(0.0, 1.0)


def sample_rectified_path(
    x_1: torch.Tensor,
    t: torch.Tensor,
    shared_noise: bool,
    stochastic_path_noise: float,
):
    """Sinusoidal RF path with a derivative-consistent stochastic term."""
    if shared_noise:
        start_noise = torch.randn_like(x_1[:1]).expand_as(x_1).contiguous()
        stochastic = torch.randn_like(x_1[:1]).expand_as(x_1).contiguous()
    else:
        start_noise = torch.randn_like(x_1)
        stochastic = torch.randn_like(x_1)

    t_expanded = t.view(-1, *([1] * (x_1.ndim - 1)))
    interp_coef = torch.sin(t_expanded * (math.pi / 2))
    x_t = interp_coef * x_1 + (1.0 - interp_coef) * start_noise
    x_t = x_t + stochastic * ((1.0 - t_expanded) * stochastic_path_noise)
    velocity = (x_1 - start_noise) * (math.pi / 2) * torch.cos(
        t_expanded * (math.pi / 2)
    )
    # d[(1-t)*sigma*z]/dt = -sigma*z
    velocity = velocity - stochastic * stochastic_path_noise
    return x_t, velocity


def mse_per_sample(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction - target).pow(2).flatten(1).mean(dim=1)


def derangement_indices(batch_size: int, device: torch.device) -> torch.Tensor:
    """Return a permutation with no fixed points."""
    indices = torch.arange(batch_size, device=device)
    if batch_size <= 1:
        return indices
    for _ in range(32):
        permutation = torch.randperm(batch_size, device=device)
        if not torch.any(permutation == indices):
            return permutation
    shift = int(torch.randint(1, batch_size, (), device=device).item())
    return (indices + shift) % batch_size


def compute_losses(
    model: GeneFlowV3Model,
    batch,
    args: argparse.Namespace,
    device: torch.device,
    train: bool,
    use_amp: bool,
):
    gene_expr = batch["gene_expr"].to(device)
    target_images = batch["image"].to(device)
    gene_mask = batch.get("gene_mask")
    if gene_mask is not None:
        gene_mask = gene_mask.to(device)

    batch_size = gene_expr.shape[0]
    t = sample_t(batch_size, device, args.time_sampling_power)
    shared_noise = torch.rand((), device=device).item() < args.shared_noise_prob
    x_t, target_velocity = sample_rectified_path(
        target_images,
        t,
        shared_noise=shared_noise,
        stochastic_path_noise=args.stochastic_path_noise,
    )
    amp_enabled = bool(use_amp and device.type == "cuda")

    amp_dtype = (
        torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    )
    with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
        all_present = torch.ones(batch_size, dtype=torch.bool, device=device)
        v_correct = model(
            x_t,
            t,
            gene_expr,
            gene_mask=gene_mask,
            condition_present=all_present,
        )
        correct_loss_per_sample = mse_per_sample(v_correct, target_velocity)
        correct_loss = correct_loss_per_sample.mean()

        if train and args.condition_dropout_prob > 0:
            condition_present = (
                torch.rand(batch_size, device=device) >= args.condition_dropout_prob
            )
            if bool(condition_present.all()):
                v_base = v_correct
            else:
                v_base = model(
                    x_t,
                    t,
                    gene_expr,
                    gene_mask=gene_mask,
                    condition_present=condition_present,
                )
            base_loss_per_sample = mse_per_sample(v_base, target_velocity)
            base_loss = base_loss_per_sample.mean()
            null_rows = ~condition_present
            null_loss = (
                base_loss_per_sample[null_rows].mean()
                if bool(null_rows.any())
                else torch.zeros((), device=device, dtype=base_loss.dtype)
            )
            null_fraction = null_rows.float().mean()
        else:
            base_loss = correct_loss
            null_condition = torch.zeros(batch_size, dtype=torch.bool, device=device)
            v_null = model(
                x_t,
                t,
                gene_expr,
                gene_mask=gene_mask,
                condition_present=null_condition,
            )
            null_loss = mse_per_sample(v_null, target_velocity).mean()
            null_fraction = torch.zeros((), device=device)

        if batch_size > 1 and args.shuffle_loss_weight > 0:
            permutation = derangement_indices(batch_size, device)
            shuffled_expr = gene_expr[permutation]
            shuffled_mask = gene_mask[permutation] if gene_mask is not None else None
            # The negative branch is a reference only.  Detaching it prevents
            # the model from satisfying the ranking objective by deliberately
            # making wrong RNA produce artifacts; gradients improve the
            # correct-condition prediction instead.
            with torch.no_grad():
                v_shuffle = model(
                    x_t,
                    t,
                    shuffled_expr,
                    gene_mask=shuffled_mask,
                    condition_present=all_present,
                )
                shuffle_loss_per_sample = mse_per_sample(v_shuffle, target_velocity)
            shuffle_gap = shuffle_loss_per_sample - correct_loss_per_sample
            reliance_loss = F.softplus(
                args.negative_margin + correct_loss_per_sample - shuffle_loss_per_sample
            ).mean()
            shuffle_loss = shuffle_loss_per_sample.mean()
        else:
            shuffle_loss = correct_loss.detach()
            shuffle_gap = torch.zeros_like(correct_loss_per_sample)
            reliance_loss = torch.zeros((), device=device, dtype=correct_loss.dtype)

        loss = base_loss + args.shuffle_loss_weight * reliance_loss

    metrics = {
        "loss": loss,
        "base_loss": base_loss.detach(),
        "correct_loss": correct_loss.detach(),
        "null_loss": null_loss.detach(),
        "shuffle_loss": shuffle_loss.detach(),
        "reliance_loss": reliance_loss.detach(),
        "shuffle_gap": shuffle_gap.mean().detach(),
        "null_fraction": null_fraction.detach(),
        "cross_attention_gate": model.cross_attention_gate_values().mean().detach(),
    }
    return loss, metrics


@torch.no_grad()
def update_ema(ema_model, model, decay: float) -> None:
    """Update floating weights with EMA and copy non-floating buffers exactly."""
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"ema_decay must be in [0, 1), got {decay}")
    model_state = model.state_dict()
    for name, ema_value in ema_model.state_dict().items():
        source = model_state[name].detach()
        if torch.is_floating_point(ema_value):
            ema_value.mul_(decay).add_(source, alpha=1.0 - decay)
        else:
            ema_value.copy_(source)


def run_epoch(
    model,
    loader,
    optimizer,
    scaler,
    args,
    device,
    train: bool,
    ema_model=None,
):
    model.train(train)
    totals = {}
    n_batches = 0
    skipped_nonfinite = 0
    iterator = tqdm(loader, desc="train" if train else "val")

    for batch_index, batch in enumerate(iterator):
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            loss, metrics = compute_losses(
                model, batch, args, device, train=train, use_amp=args.use_amp
            )
            bad_metrics = [
                name for name, value in metrics.items() if not torch.isfinite(value).all()
            ]
            if not torch.isfinite(loss).all() or bad_metrics:
                skipped_nonfinite += 1
                if train:
                    optimizer.zero_grad(set_to_none=True)
                message = (
                    f"Non-finite {'train' if train else 'val'} loss at batch "
                    f"{batch_index}; bad metrics={bad_metrics or ['loss']}"
                )
                if args.abort_on_nonfinite or not args.skip_nonfinite_batches:
                    raise FloatingPointError(message)
                continue

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    if scaler is not None:
                        scaler.update()
                    raise FloatingPointError(
                        f"Non-finite GeneFlowV3 gradient at batch {batch_index}"
                    )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if ema_model is not None:
                    update_ema(ema_model, model, args.ema_decay)

        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach().cpu())
        n_batches += 1
        if train and (batch_index + 1) % args.log_every == 0:
            iterator.set_postfix(
                loss=f"{totals['loss'] / n_batches:.4f}",
                gap=f"{totals['shuffle_gap'] / n_batches:.3e}",
                null=f"{totals['null_fraction'] / n_batches:.2f}",
                gate=f"{totals['cross_attention_gate'] / n_batches:.3f}",
            )

    if n_batches == 0:
        raise FloatingPointError(
            f"All {'train' if train else 'validation'} batches were non-finite"
        )
    results = {name: value / n_batches for name, value in totals.items()}
    results["skipped_nonfinite"] = skipped_nonfinite
    return results


def save_checkpoint(
    path: Path,
    model,
    ema_model,
    optimizer,
    scheduler,
    epoch: int,
    metrics,
    model_config,
    gene_names,
    split_metadata,
    best_val_loss: float,
    patience_counter: int,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_model_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "model_config": model_config,
            "gene_names": gene_names,
            "method": "GeneFlowV3",
            "architecture": GENEFLOWV3_ARCHITECTURE,
            "split_manifest_path": split_metadata["path"],
            "split_manifest_sha256": split_metadata["sha256"],
            "split_strategy": split_metadata["strategy"],
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if args.shuffle_loss_weight > 0 and args.batch_size < 2:
        raise ValueError("shuffle reliance training requires batch_size >= 2")
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    gene_names = [str(gene) for gene in expr_df.columns]
    image_paths = load_image_paths(args.image_paths)
    dataset = CellImageGeneDataset(
        expr_df,
        image_paths,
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
    if len(dataset) == 0:
        raise RuntimeError("No cells have both RNA and an existing image path")

    split_path = (
        Path(args.split_manifest)
        if args.split_manifest
        else output_dir / "split_manifest.json"
    )
    if split_path.exists():
        split_manifest = load_split_manifest(split_path, dataset.cell_ids)
        print(f"Reusing spatial split manifest: {split_path}")
    else:
        coordinates, missing_coordinate_ids = load_spatial_coordinates(
            args.adata, dataset.cell_ids, spatial_key=args.spatial_key
        )
        split_manifest = create_spatial_split_manifest(
            dataset.cell_ids,
            coordinates,
            val_fraction=args.val_fraction,
            patch_size_pixels=args.spatial_patch_size or args.img_size,
            seed=args.seed,
            spatial_key=args.spatial_key,
        )
        save_split_manifest(split_manifest, split_path)
        print(f"Created spatial split manifest: {split_path}")
        if missing_coordinate_ids:
            print(f"Dropped {len(missing_coordinate_ids)} cells without finite coordinates")

    train_dataset, val_dataset = split_dataset_views(dataset, split_manifest)
    split_metadata = {
        "path": str(split_path.resolve()),
        "sha256": split_manifest["manifest_sha256"],
        "strategy": split_manifest["strategy"],
    }
    print(
        f"Spatial split train={len(train_dataset)}, val={len(val_dataset)}, "
        f"buffer_dropped={split_manifest['buffer_dropped_count']}, "
        f"val_fraction={split_manifest['val_fraction_retained']:.4f}, "
        f"overlap_audit={split_manifest['overlap_audit_train_cells_with_val_overlap']}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        # A singleton cannot have a derangement. Other partial batches remain
        # valid and are retained.
        drop_last=len(train_dataset) % args.batch_size == 1,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model_config = geneflowv3_config_from_args(args, rna_dim=expr_df.shape[1])
    model = GeneFlowV3Model(**model_config).to(device)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"V3 architecture={GENEFLOWV3_ARCHITECTURE}, "
        f"parameters={parameter_count / 1e6:.2f}M, "
        f"cross_attention_blocks={model.unet.cross_attention_block_count}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )
    scaler = (
        torch.cuda.amp.GradScaler()
        if args.use_amp and args.amp_dtype == "float16" and device.type == "cuda"
        else None
    )

    start_epoch = 0
    best_val = float("inf")
    patience_counter = 0
    resume_checkpoint = args.resume_from
    if resume_checkpoint is None and args.auto_resume:
        candidate = checkpoint_dir / "latest_checkpoint.pt"
        if candidate.exists():
            resume_checkpoint = str(candidate)

    if resume_checkpoint:
        checkpoint = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        if checkpoint.get("method") != "GeneFlowV3":
            raise ValueError("GeneFlowV3 refuses to resume a non-V3 checkpoint")
        if checkpoint.get("architecture") != GENEFLOWV3_ARCHITECTURE:
            raise ValueError(
                "GeneFlowV3 refuses to resume an earlier or incompatible V3 architecture"
            )
        if checkpoint.get("model_config") != model_config:
            raise ValueError("V3 checkpoint model_config differs from the current configuration")
        if checkpoint.get("split_manifest_sha256") != split_metadata["sha256"]:
            raise ValueError("V3 checkpoint was trained with a different spatial split")
        if [str(gene) for gene in checkpoint.get("gene_names", [])] != gene_names:
            raise ValueError("V3 checkpoint gene order differs from the current AnnData")
        state = checkpoint["model_state_dict"]
        state = {key.replace("module.", ""): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        ema_state = checkpoint.get("ema_model_state_dict")
        if ema_state is None:
            raise ValueError("V3 cross-attention checkpoint is missing EMA weights")
        ema_state = {
            key.replace("module.", ""): value for key, value in ema_state.items()
        }
        ema_model.load_state_dict(ema_state, strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val = float(checkpoint.get("best_val_loss", float("inf")))
        patience_counter = int(checkpoint.get("patience_counter", 0))
        print(f"Resumed GeneFlowV3 from {resume_checkpoint} at epoch {start_epoch + 1}")

    with (output_dir / "geneflowv3_config.json").open("w") as handle:
        json.dump(
            {
                "architecture": GENEFLOWV3_ARCHITECTURE,
                "args": vars(args),
                "model_config": model_config,
                "split_manifest": split_metadata,
                "split_counts": {
                    key: split_manifest[key]
                    for key in (
                        "dataset_cell_count",
                        "retained_cell_count",
                        "train_count",
                        "val_count",
                        "buffer_dropped_count",
                        "missing_coordinate_count",
                        "val_fraction_retained",
                        "overlap_audit_train_cells_with_val_overlap",
                    )
                },
            },
            handle,
            indent=2,
        )
    with (output_dir / "gene_names.json").open("w") as handle:
        json.dump(gene_names, handle, indent=2)

    history_path = output_dir / "training_history.csv"
    fieldnames = [
        "epoch",
        "split",
        "loss",
        "base_loss",
        "correct_loss",
        "null_loss",
        "shuffle_loss",
        "reliance_loss",
        "shuffle_gap",
        "null_fraction",
        "cross_attention_gate",
        "skipped_nonfinite",
        "lr",
    ]
    append_history = start_epoch > 0 and history_path.exists()
    with history_path.open("a" if append_history else "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not append_history:
            writer.writeheader()

        for epoch in range(start_epoch, args.epochs):
            print(f"\nGeneFlowV3 epoch {epoch + 1}/{args.epochs}")
            train_metrics = run_epoch(
                model,
                train_loader,
                optimizer,
                scaler,
                args,
                device,
                train=True,
                ema_model=ema_model,
            )
            val_metrics = run_epoch(
                ema_model, val_loader, None, None, args, device, train=False
            )
            scheduler.step()

            for split_name, metrics in (("train", train_metrics), ("val", val_metrics)):
                row = {
                    "epoch": epoch + 1,
                    "split": split_name,
                    "lr": optimizer.param_groups[0]["lr"],
                    **metrics,
                }
                writer.writerow({key: row.get(key, "") for key in fieldnames})
            csv_file.flush()

            print(
                "train loss={:.5f} gap={:.3e}; val loss={:.5f} gap={:.3e}".format(
                    train_metrics["loss"],
                    train_metrics["shuffle_gap"],
                    val_metrics["loss"],
                    val_metrics["shuffle_gap"],
                )
            )

            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                patience_counter = 0
                save_checkpoint(
                    checkpoint_dir / "best_checkpoint.pt",
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                    epoch,
                    {"train": train_metrics, "val": val_metrics},
                    model_config,
                    gene_names,
                    split_metadata,
                    best_val,
                    patience_counter,
                )
            else:
                patience_counter += 1

            save_checkpoint(
                checkpoint_dir / "latest_checkpoint.pt",
                model,
                ema_model,
                optimizer,
                scheduler,
                epoch,
                {"train": train_metrics, "val": val_metrics},
                model_config,
                gene_names,
                split_metadata,
                best_val,
                patience_counter,
            )
            if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
                save_checkpoint(
                    checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt",
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                    epoch,
                    {"train": train_metrics, "val": val_metrics},
                    model_config,
                    gene_names,
                    split_metadata,
                    best_val,
                    patience_counter,
                )

            if patience_counter >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement")
                break


if __name__ == "__main__":
    main()
