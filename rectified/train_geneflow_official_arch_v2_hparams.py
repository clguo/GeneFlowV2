#!/usr/bin/env python3
"""Train official GeneFlow architecture/loss with GeneFlowV2 hyperparameters.

This is an intentionally narrow baseline.  It preserves the public GeneFlow
single-cell RNA encoder, four-level UNet, sinusoidal RectifiedFlow path, and
velocity-MSE plus encoder L1 objective.  It does not use condition dropout,
classifier-free guidance training, or condition-ranking.  Data provenance and
optimization hyperparameters are authenticated against a completed GeneFlowV2
run; EMA is retained because it is part of that GeneFlowV2 optimization protocol.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rectified.training_utils import load_image_paths, set_seed, update_ema
from rectified.rectified_flow import RectifiedFlow
from rectified.train_geneflow_matched_baseline import (
    load_reference_v2,
    normalize_config_value,
)
from src.dataset import CellImageGeneDataset
from src.single_model import RNAtoHnEModel
from src.spatial_split import load_split_manifest, split_dataset_views
from src.utils import parse_adata


METHOD = "GeneFlowOfficialArchV2Hparams"
ARCHITECTURE = "official_geneflow_single_global_conditioning_v1"
TRAINING_VARIANT = "official_architecture_loss_v2_hyperparameters_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--dataset_manifest")
    parser.add_argument("--reference_v2_checkpoint", required=True)
    parser.add_argument("--reference_v2_config", required=True)
    parser.add_argument(
        "--v2_reference_scope",
        choices=("full_run", "hyperparameters_only"),
        default="full_run",
        help=(
            "Use full_run for the original C1 matched baseline. Use "
            "hyperparameters_only for another dataset: optimization settings are "
            "authenticated against GeneFlowV2, while data, genes, and split remain "
            "specific to the requested dataset."
        ),
    )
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

    # These defaults are the frozen GeneFlowV2 optimization hyperparameters.
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--img_channels", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true", default=False)
    parser.add_argument("--amp_dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--save_every_epochs", type=int, default=5)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--resume_from", default=None)
    parser.add_argument("--auto_resume", action="store_true", default=False)
    parser.add_argument("--abort_on_nonfinite", action="store_true", default=False)
    return parser.parse_args()


def official_model_config(rna_dim: int, img_size: int = 256, img_channels: int = 4) -> dict[str, Any]:
    """Return the model constructor used by the official GeneFlow trainer."""
    return {
        "rna_dim": int(rna_dim),
        "img_channels": int(img_channels),
        "img_size": int(img_size),
        "model_channels": 128,
        "num_res_blocks": 2,
        "attention_resolutions": (16,),
        "dropout": 0.1,
        "channel_mult": (1, 2, 2, 2),
        "use_checkpoint": False,
        "num_heads": 2,
        "num_head_channels": 16,
        "use_scale_shift_norm": True,
        "resblock_updown": True,
        "use_new_attention_order": True,
        "concat_mask": False,
        "relation_rank": 50,
        "use_gene_attention": True,
        "use_multi_head_attention": True,
        "use_feature_gating": True,
        "use_residual_blocks": True,
        "use_layer_norm": True,
        "use_gene_relations": True,
    }


def _same_path(first: Any, second: Any) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return Path(str(first)).resolve() == Path(str(second)).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_v2_hyperparameters(
    args: argparse.Namespace,
    reference: Mapping[str, Any],
    *,
    match_preprocessing: bool = True,
) -> None:
    """Reject silent drift from the completed GeneFlowV2 run where matching is intended."""
    run_args = reference["run_args"]
    fields = (
        "img_size", "img_channels", "batch_size", "epochs", "lr",
        "weight_decay", "ema_decay", "num_workers", "seed", "use_amp",
        "amp_dtype", "grad_clip", "patience",
    )
    mismatches: dict[str, Any] = {}
    for field in fields:
        observed = normalize_config_value(getattr(args, field))
        expected = normalize_config_value(run_args.get(field))
        if observed != expected:
            mismatches[field] = {"requested": observed, "v2": expected}


    if not match_preprocessing:
        if mismatches:
            raise ValueError("Run is not GeneFlowV2-hyperparameter matched: " + json.dumps(mismatches, sort_keys=True))
        return

    for field in (
        "adata", "image_paths", "layer", "gene_symbols", "missing_gene_symbols",
        "concat_mask", "cell_type", "exclude_cell_type", "cell_type_label",
        "min_total_counts", "max_total_counts", "min_total_pct", "max_total_pct",
        "nsamples_test", "normalize_aux",
    ):
        observed = getattr(args, field)
        expected = run_args.get(field)
        if field in {"adata", "image_paths", "gene_symbols", "missing_gene_symbols"}:
            matches = _same_path(observed, expected)
        elif isinstance(observed, float) or isinstance(expected, float):
            try:
                matches = bool(np.isclose(float(observed), float(expected), equal_nan=True))
            except (TypeError, ValueError):
                matches = observed == expected
        else:
            matches = normalize_config_value(observed) == normalize_config_value(expected)
        if not matches:
            mismatches[f"preprocessing.{field}"] = {"requested": observed, "v2": expected}
    if mismatches:
        raise ValueError("Run is not GeneFlowV2-hyperparameter matched: " + json.dumps(mismatches, sort_keys=True))


def marker_payload(args: argparse.Namespace, split_sha256: str, reference: Mapping[str, Any]) -> dict[str, Any]:
    payload = {
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "training_variant": TRAINING_VARIANT,
        "purpose": "official GeneFlow architecture/loss with GeneFlowV2 hyperparameters",
        "reference_v2_checkpoint": str(Path(args.reference_v2_checkpoint).resolve()),
        "reference_v2_config": str(Path(args.reference_v2_config).resolve()),
        "reference_v2_architecture": reference.get("architecture"),
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "split_manifest_sha256": split_sha256,
    }
    if getattr(args, "dataset_manifest", None):
        manifest_path = Path(args.dataset_manifest).resolve()
        payload["dataset_manifest"] = str(manifest_path)
        payload["dataset_manifest_sha256"] = file_sha256(manifest_path)
    if args.v2_reference_scope != "full_run":
        payload["v2_reference_scope"] = args.v2_reference_scope
        payload["reference_role"] = "GeneFlowV2 optimization hyperparameter source only"
    return payload


def prepare_output(output_dir: Path, marker: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker_path = output_dir / "BASELINE_RUN.json"
    existing = list(output_dir.iterdir())
    if existing and not marker_path.is_file():
        raise RuntimeError(f"Refusing to use non-empty unmarked output: {output_dir}")
    if marker_path.is_file():
        saved = json.loads(marker_path.read_text())
        if normalize_config_value(saved) != normalize_config_value(marker):
            raise ValueError("Existing baseline marker differs from this run")
    else:
        marker_path.write_text(json.dumps(dict(marker), indent=2) + "\n")


def amp_context(args: argparse.Namespace, device: torch.device):
    enabled = bool(args.use_amp and device.type == "cuda")
    dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    return torch.amp.autocast("cuda", enabled=enabled, dtype=dtype)


def official_l1_penalty(model: RNAtoHnEModel) -> torch.Tensor:
    """Match rectified_train.py's original single-cell regularizer exactly."""
    first_encoder_module = model.rna_encoder.encoder[0]
    weight = getattr(first_encoder_module, "weight", None)
    if weight is None:
        raise RuntimeError("Official GeneFlow encoder[0] has no weight for its L1 objective")
    return weight.abs().sum() * 0.001


def compute_official_loss(
    model: RNAtoHnEModel,
    flow: RectifiedFlow,
    batch: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    expression = batch["gene_expr"].to(device)
    image = batch["image"].to(device)
    gene_mask = batch.get("gene_mask")
    if gene_mask is not None:
        gene_mask = gene_mask.to(device)
    time = torch.rand(expression.shape[0], device=device)
    path = flow.sample_path(x_1=image, t=time)
    with amp_context(args, device):
        prediction = model(path["x_t"], time, expression, gene_mask)
        velocity_mse = flow.loss_fn(prediction, path["velocity"])
        l1_penalty = official_l1_penalty(model)
        loss = velocity_mse + l1_penalty
    return loss, {
        "loss": loss.detach(),
        "velocity_mse": velocity_mse.detach(),
        "l1_penalty": l1_penalty.detach(),
    }


def run_epoch(
    model: RNAtoHnEModel,
    loader: DataLoader,
    flow: RectifiedFlow,
    args: argparse.Namespace,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    ema_model: RNAtoHnEModel | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "velocity_mse": 0.0, "l1_penalty": 0.0}
    count = 0
    skipped = 0
    iterator = tqdm(loader, desc="train" if training else "val")
    for batch_index, batch in enumerate(iterator):
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, metrics = compute_official_loss(model, flow, batch, args, device)
            finite = torch.isfinite(loss).all() and all(torch.isfinite(value).all() for value in metrics.values())
            if not finite:
                skipped += 1
                if training:
                    optimizer.zero_grad(set_to_none=True)
                if args.abort_on_nonfinite:
                    raise FloatingPointError(f"Non-finite loss at batch {batch_index}")
                continue
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient at batch {batch_index}")
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                if ema_model is not None:
                    update_ema(ema_model, model, args.ema_decay)
        for name in totals:
            totals[name] += float(metrics[name].cpu())
        count += 1
        if training and (batch_index + 1) % args.log_every == 0:
            iterator.set_postfix(loss=f"{totals['loss'] / count:.5f}")
    if count == 0:
        raise FloatingPointError("No finite batches were available")
    result = {name: value / count for name, value in totals.items()}
    result["skipped_nonfinite"] = skipped
    return result


def save_checkpoint(
    path: Path,
    model: RNAtoHnEModel,
    ema_model: RNAtoHnEModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    metrics: Mapping[str, Any],
    best_val_loss: float,
    patience_counter: int,
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    gene_names: list[str],
    split: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> None:
    payload = {
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "training_variant": TRAINING_VARIANT,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_model_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": dict(metrics),
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "model_config": dict(model_config),
        "training_config": dict(training_config),
        "gene_names": list(gene_names),
        "split_manifest_path": str(Path(split["manifest_path"]).resolve()),
        "split_manifest_sha256": split["manifest_sha256"],
        "split_strategy": split["strategy"],
        "split_overlap_audit": split["overlap_audit_train_cells_with_val_overlap"],
        "reference_v2_checkpoint": str(Path(reference["checkpoint_path"]).resolve()),
        "reference_v2_config": reference["run_config_path"],
        "objective": {
            "flow_path": "rectified.rectified_flow.RectifiedFlow.sample_path",
            "loss": "mean velocity MSE + 0.001 * abs(rna_encoder.encoder[0].weight).sum()",
            "condition_dropout": False,
            "condition_ranking": False,
        },
        "weights_for_validation_and_evaluation": "ema_model_state_dict",
    }
    temporary_path = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    required_paths = [args.adata, args.image_paths, args.split_manifest, args.reference_v2_checkpoint, args.reference_v2_config]
    if args.dataset_manifest:
        required_paths.append(args.dataset_manifest)
    for path in required_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    reference = load_reference_v2(Path(args.reference_v2_checkpoint), Path(args.reference_v2_config))
    reference = dict(reference)
    reference["checkpoint_path"] = str(Path(args.reference_v2_checkpoint).resolve())
    match_full_run = args.v2_reference_scope == "full_run"
    if not match_full_run and not args.dataset_manifest:
        raise ValueError("hyperparameters_only requires --dataset_manifest")
    validate_v2_hyperparameters(args, reference, match_preprocessing=match_full_run)

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    gene_names = [str(name) for name in expr_df.columns]
    if match_full_run and gene_names != reference["gene_names"]:
        raise ValueError("Gene order differs from the reference GeneFlowV2 run")
    model_config = official_model_config(len(gene_names), args.img_size, args.img_channels)
    if bool(args.concat_mask) != bool(model_config["concat_mask"]):
        raise ValueError("Official architecture requires concat_mask=False")

    dataset = CellImageGeneDataset(
        expr_df,
        load_image_paths(args.image_paths),
        img_size=args.img_size,
        img_channels=args.img_channels,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((args.img_size, args.img_size), antialias=True),
        ]),
        missing_gene_symbols=missing_gene_symbols,
        normalize_aux=args.normalize_aux,
        strict_images=True,
    )
    split = load_split_manifest(Path(args.split_manifest), dataset.cell_ids)
    if match_full_run and split["manifest_sha256"] != reference["split_manifest_sha256"]:
        raise ValueError("Split differs from the reference GeneFlowV2 run")
    if split["strategy"] not in {"spatial_contiguous_holdout_with_guard_band", "label_stratified_multiblock_spatial_holdout_with_real_coordinate_guard_band"}:
        raise ValueError("A guarded spatial split is required")
    if int(split["overlap_audit_train_cells_with_val_overlap"]) != 0:
        raise ValueError("Spatial overlap audit is not zero")
    split = dict(split)
    split["manifest_path"] = str(Path(args.split_manifest).resolve())

    output_dir = Path(args.output_dir).resolve()
    marker = marker_payload(args, split["manifest_sha256"], reference)
    prepare_output(output_dir, marker)
    if args.dataset_manifest:
        manifest_source = Path(args.dataset_manifest).resolve()
        manifest_snapshot = output_dir / "input_dataset_manifest.json"
        if manifest_snapshot.is_file() and file_sha256(manifest_snapshot) != file_sha256(manifest_source):
            raise ValueError("Saved dataset manifest differs from the requested input")
        if not manifest_snapshot.is_file():
            shutil.copy2(manifest_source, manifest_snapshot)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train_data, val_data = split_dataset_views(dataset, split)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        drop_last=len(train_data) % args.batch_size == 1,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        drop_last=len(val_data) % args.batch_size == 1,
    )

    model = RNAtoHnEModel(**model_config).to(device)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )
    scaler = (
        torch.cuda.amp.GradScaler()
        if args.use_amp and args.amp_dtype == "float16" and device.type == "cuda"
        else None
    )
    flow = RectifiedFlow()
    print(
        f"device={device}; train={len(train_data)}; val={len(val_data)}; "
        f"parameters={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
    )

    training_config = vars(args).copy()
    if match_full_run:
        training_config.pop("dataset_manifest", None)
        training_config.pop("v2_reference_scope", None)
    for field in ("adata", "image_paths", "split_manifest", "reference_v2_checkpoint", "reference_v2_config", "output_dir", "dataset_manifest"):
        if training_config.get(field) is not None:
            training_config[field] = str(Path(training_config[field]).resolve())
    run_config = {
        "method": METHOD,
        "architecture": ARCHITECTURE,
        "training_variant": TRAINING_VARIANT,
        "args": training_config,
        "model_config": model_config,
        "split_manifest_sha256": split["manifest_sha256"],
        "reference_v2_architecture": reference["architecture"],
        "controlled_design": {
            "official": ["RNA encoder", "four-level UNet", "RectifiedFlow path", "velocity MSE + L1"],
            "v2": ["guarded split", "optimization hyperparameters", "EMA", "early stopping settings"],
            "disabled": ["condition dropout", "condition ranking", "CFG training"],
        },
    }
    (output_dir / "training_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    (output_dir / "gene_names.json").write_text(json.dumps(gene_names, indent=2) + "\n")

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    resume_path = args.resume_from
    if resume_path is None and args.auto_resume and (checkpoint_dir / "latest_checkpoint.pt").is_file():
        resume_path = str(checkpoint_dir / "latest_checkpoint.pt")
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint.get("method") != METHOD or checkpoint.get("architecture") != ARCHITECTURE:
            raise ValueError("Refusing to resume an incompatible checkpoint")
        if checkpoint.get("split_manifest_sha256") != split["manifest_sha256"]:
            raise ValueError("Resume checkpoint used a different split")
        if normalize_config_value(checkpoint.get("model_config")) != normalize_config_value(model_config):
            raise ValueError("Resume checkpoint used a different model configuration")
        if checkpoint.get("gene_names") != gene_names:
            raise ValueError("Resume checkpoint used a different gene order")
        model.load_state_dict(checkpoint["model_state_dict"])
        ema_model.load_state_dict(checkpoint["ema_model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(checkpoint["best_val_loss"])
        patience_counter = int(checkpoint.get("patience_counter", 0))
        print(f"resumed at epoch {start_epoch + 1}")

    history_path = output_dir / "training_history.csv"
    history_exists = history_path.is_file() and history_path.stat().st_size > 0
    fields = ["epoch", "split", "lr", "loss", "velocity_mse", "l1_penalty", "skipped_nonfinite"]
    with history_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not history_exists:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs):
            train_metrics = run_epoch(
                model, train_loader, flow, args, device,
                optimizer=optimizer, scaler=scaler, ema_model=ema_model,
            )
            val_metrics = run_epoch(ema_model, val_loader, flow, args, device)
            scheduler.step()
            for split_name, metrics in (("train", train_metrics), ("val", val_metrics)):
                row = {"epoch": epoch + 1, "split": split_name, "lr": optimizer.param_groups[0]["lr"], **metrics}
                writer.writerow(row)
            handle.flush()
            print(
                f"epoch={epoch + 1}; train={train_metrics['loss']:.6f}; "
                f"val_ema={val_metrics['loss']:.6f}"
            )
            improved = val_metrics["loss"] < best_val_loss
            if improved:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
            else:
                patience_counter += 1
            metrics = {"train": train_metrics, "val": val_metrics}
            if improved:
                save_checkpoint(
                    checkpoint_dir / "best_checkpoint.pt", model, ema_model,
                    optimizer, scheduler, epoch, metrics, best_val_loss,
                    patience_counter, model_config, training_config, gene_names,
                    split, reference,
                )
            save_checkpoint(
                checkpoint_dir / "latest_checkpoint.pt", model, ema_model,
                optimizer, scheduler, epoch, metrics, best_val_loss,
                patience_counter, model_config, training_config, gene_names,
                split, reference,
            )
            if args.save_every_epochs > 0 and (epoch + 1) % args.save_every_epochs == 0:
                save_checkpoint(
                    checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt", model,
                    ema_model, optimizer, scheduler, epoch, metrics,
                    best_val_loss, patience_counter, model_config,
                    training_config, gene_names, split, reference,
                )
            if patience_counter >= args.patience:
                print(f"early stopping after {args.patience} epochs without improvement")
                break
    print(f"best checkpoint: {checkpoint_dir / 'best_checkpoint.pt'}")


if __name__ == "__main__":
    main()
