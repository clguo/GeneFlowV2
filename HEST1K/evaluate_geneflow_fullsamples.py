#!/usr/bin/env python3
"""Generate a deterministic held-out HEST preview for the trained GeneFlow baseline.

One validation cell is selected per source slide.  For every selected RNA profile,
the script generates (1) the correctly conditioned image, (2) a shuffled-RNA
control from the identical latent, and (3) a second-latent sample.  The resulting
panel checks both visual plausibility and whether RNA changes the generated image.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.generation_evaluation import (  # noqa: E402
    file_sha256,
    make_per_sample_noise,
    safe_sample_filename,
)
from src.hest_dataset import HestShardedPairDataset  # noqa: E402
from src.single_model import RNAtoHnEModel  # noqa: E402
from src.spatial_split import load_split_manifest  # noqa: E402


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def stable_key(seed: int, value: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{int(seed)}\0{value}".encode()).hexdigest()
    return digest, value


def select_one_validation_cell_per_slide(
    hest_root: Path,
    val_cell_ids: list[str],
    seed: int,
) -> list[dict[str, Any]]:
    val_ids = set(str(value) for value in val_cell_ids)
    manifest = pd.read_parquet(
        hest_root / "manifest.parquet",
        columns=["pair_id", "sample_id", "organ", "organ_id"],
    )
    best: dict[str, tuple[tuple[str, str], dict[str, Any]]] = {}
    for row in manifest.itertuples(index=False):
        pair_id = str(row.pair_id)
        if pair_id not in val_ids:
            continue
        record = {
            "cell_id": pair_id,
            "sample_id": str(row.sample_id),
            "organ": str(row.organ),
            "organ_id": int(row.organ_id),
        }
        key = stable_key(seed, pair_id)
        current = best.get(record["sample_id"])
        if current is None or key < current[0]:
            best[record["sample_id"]] = (key, record)
    selected = [value[1] for _, value in sorted(best.items())]
    if not selected:
        raise ValueError("No held-out validation cells were selected")
    expected_slides = sorted(
        str(value) for value in manifest["sample_id"].drop_duplicates().tolist()
    )
    observed_slides = [record["sample_id"] for record in selected]
    if observed_slides != expected_slides:
        missing = sorted(set(expected_slides).difference(observed_slides))
        raise ValueError(f"Validation selection does not cover every slide: {missing}")
    return selected


def load_best_model(
    checkpoint_path: Path,
    training_config_path: Path,
    completed_path: Path,
    device: torch.device,
) -> tuple[RNAtoHnEModel, dict[str, Any]]:
    contract = json.loads(training_config_path.read_text())
    completed = json.loads(completed_path.read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("contract") != contract:
        raise ValueError("Best checkpoint contract differs from training_config.json")
    if contract.get("method") != "GeneFlow":
        raise ValueError("Checkpoint is not the GeneFlow baseline")
    if contract.get("architecture") != "original_RNAtoHnEModel":
        raise ValueError("Checkpoint does not use the original GeneFlow architecture")
    if not math.isclose(
        float(checkpoint.get("best_val_loss", math.nan)),
        float(completed.get("best_val_loss", math.nan)),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("Best-checkpoint loss differs from completed training metadata")
    model = RNAtoHnEModel(**contract["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device).eval()
    metadata = {
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_global_step": int(checkpoint["global_step"]),
        "best_val_loss": float(checkpoint["best_val_loss"]),
        "training_completed_epochs": int(completed["epochs"]),
        "training_global_step": int(completed["global_step"]),
        "training_early_stopped": bool(completed["early_stopped"]),
        "model_config": contract["model_config"],
        "data_provenance": contract["data_provenance"],
    }
    del checkpoint
    return model, metadata


@torch.inference_mode()
def euler_generate(
    model: RNAtoHnEModel,
    expression: torch.Tensor,
    gene_mask: torch.Tensor,
    initial_noise: torch.Tensor,
    steps: int,
) -> tuple[torch.Tensor, dict[str, list[float]]]:
    state = initial_noise.clone()
    dt = 1.0 / steps
    for step in range(steps):
        time = torch.full(
            (state.shape[0],),
            step * dt,
            device=state.device,
            dtype=state.dtype,
        )
        velocity = model(state, time, expression, gene_mask)
        if not torch.isfinite(velocity).all():
            raise FloatingPointError(f"Non-finite velocity at Euler step {step}")
        state.add_(velocity, alpha=dt)
    if not torch.isfinite(state).all():
        raise FloatingPointError("Generated images contain NaN or Inf")
    flattened = state.flatten(1)
    diagnostics = {
        "preclip_below_zero_fraction": (flattened < 0).float().mean(1).cpu().tolist(),
        "preclip_above_one_fraction": (flattened > 1).float().mean(1).cpu().tolist(),
    }
    generated = state.clamp(0, 1)
    diagnostics["postclip_boundary_fraction"] = (
        ((generated == 0) | (generated == 1)).flatten(1).float().mean(1).cpu().tolist()
    )
    return generated, diagnostics


def to_uint8(image: torch.Tensor) -> np.ndarray:
    return (
        image.detach()
        .float()
        .clamp(0, 1)
        .mul(255)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


def save_png(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    Image.fromarray(to_uint8(image)).save(
        temporary, format="PNG", compress_level=4
    )
    os.replace(temporary, path)


def image_statistics(prefix: str, image: torch.Tensor) -> dict[str, float]:
    image = image.detach().float().cpu()
    gray = image.mean(0)
    dx = (gray[:, 1:] - gray[:, :-1]).abs().mean()
    dy = (gray[1:, :] - gray[:-1, :]).abs().mean()
    return {
        f"{prefix}_mean": float(image.mean()),
        f"{prefix}_std": float(image.std()),
        f"{prefix}_edge_energy": float((dx + dy) / 2),
    }


def l1(first: torch.Tensor, second: torch.Tensor) -> float:
    return float((first.detach().float().cpu() - second.detach().float().cpu()).abs().mean())


def make_preview(
    records: list[dict[str, Any]],
    images: dict[str, dict[str, torch.Tensor]],
    output_path: Path,
) -> None:
    thumb = 160
    label_width = 230
    header_height = 42
    row_height = thumb + 26
    columns = ("Real held-out", "Correct RNA", "Shuffled RNA", "RNA-effect |delta|")
    canvas = Image.new(
        "RGB",
        (label_width + len(columns) * thumb, header_height + len(records) * row_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(columns):
        draw.text((label_width + column * thumb + 6, 14), title, fill="black")
    for row_index, record in enumerate(records):
        cell_id = record["cell_id"]
        top = header_height + row_index * row_height
        short_cell = cell_id.split("::", 1)[-1]
        draw.text(
            (8, top + 56),
            f"{record['sample_id']} | {record['organ']}\n{short_cell[:24]}",
            fill="black",
        )
        real = images[cell_id]["real"]
        correct = images[cell_id]["correct"]
        shuffled = images[cell_id]["shuffled"]
        delta = (correct - shuffled).abs()
        scale = max(float(torch.quantile(delta, 0.99)), 1e-6)
        delta_rgb = (delta / scale).clamp(0, 1)
        for column, tensor in enumerate((real, correct, shuffled, delta_rgb)):
            tile = Image.fromarray(to_uint8(tensor))
            tile = tile.resize((thumb, thumb), Image.Resampling.LANCZOS)
            canvas.paste(tile, (label_width + column * thumb, top))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    canvas.save(temporary, format="PNG", compress_level=4)
    os.replace(temporary, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hest-root", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--generation-seed", type=int, default=1000)
    parser.add_argument("--alternate-generation-seed", type=int, default=1001)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    if args.generation_seed == args.alternate_generation_seed:
        raise ValueError("The alternate generation seed must differ from the main seed")
    if not torch.cuda.is_available():
        raise RuntimeError("This evaluation requires a CUDA GPU")

    hest_root = args.hest_root.resolve()
    training_root = args.training_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = training_root / "checkpoints" / "best_checkpoint.pt"
    training_config_path = training_root / "training_config.json"
    completed_path = training_root / "completed.json"
    for required in (checkpoint_path, training_config_path, completed_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    dataset = HestShardedPairDataset(hest_root)
    split_path = hest_root / "split_manifest_seed42.json"
    split = load_split_manifest(split_path, dataset.cell_ids)
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("HEST split does not certify zero train/validation overlap")
    selected = select_one_validation_cell_per_slide(
        hest_root,
        [str(value) for value in split["val_cell_ids"]],
        args.selection_seed,
    )
    selected_ids = [record["cell_id"] for record in selected]
    selected_indices = [dataset._row_by_id[cell_id] for cell_id in selected_ids]
    items = [dataset[index] for index in selected_indices]
    real_all = torch.stack([item["image"] for item in items]).float()
    expression_all = torch.stack(
        [torch.as_tensor(item["gene_expr"]) for item in items]
    ).float()
    mask_all = torch.stack([torch.as_tensor(item["gene_mask"]) for item in items]).float()
    if len(selected) < 2:
        raise ValueError("Shuffled-RNA validation requires at least two selected cells")
    permutation = torch.roll(torch.arange(len(selected)), shifts=1)

    device = torch.device("cuda")
    model, model_metadata = load_best_model(
        checkpoint_path, training_config_path, completed_path, device
    )
    if int(model_metadata["model_config"]["rna_dim"]) != expression_all.shape[1]:
        raise ValueError("Selected HEST RNA dimension differs from the trained model")
    if model_metadata["data_provenance"] != dataset.data_provenance:
        raise ValueError("Current HEST data provenance differs from checkpoint provenance")

    protocol = {
        "evaluation": "held-out HEST GeneFlow visual and RNA-conditioning validation",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        **model_metadata,
        "split_manifest_path": str(split_path),
        "split_manifest_sha256": split["manifest_sha256"],
        "split_strategy": split["strategy"],
        "split_scope": split["split_scope"],
        "split_overlap_audit_train_cells_with_val_overlap": int(
            split["overlap_audit_train_cells_with_val_overlap"]
        ),
        "full_validation_cell_count": len(split["val_cell_ids"]),
        "selected_cell_count": len(selected),
        "selection": "one deterministic held-out cell per source slide",
        "selection_seed": args.selection_seed,
        "generation_seed": args.generation_seed,
        "alternate_generation_seed": args.alternate_generation_seed,
        "solver": "fixed-step Euler",
        "generation_steps": args.steps,
        "generation_dtype": "float32",
        "conditioning_control": "shuffled RNA with the identical per-cell initial latent",
        "noise_control": "correct RNA with an independently seeded initial latent",
        "device": torch.cuda.get_device_name(device),
    }
    protocol_path = output_dir / "protocol.json"
    if protocol_path.is_file():
        prior = json.loads(protocol_path.read_text())
        if prior != protocol:
            raise ValueError("Output directory already contains a different protocol")
    atomic_json(protocol_path, protocol)
    atomic_json(output_dir / "selected_cells.json", selected)

    outputs: dict[str, dict[str, torch.Tensor]] = {}
    diagnostic_rows: list[dict[str, Any]] = []
    for start in range(0, len(selected), args.batch_size):
        stop = min(start + args.batch_size, len(selected))
        cell_ids = selected_ids[start:stop]
        expression = expression_all[start:stop].to(device)
        gene_mask = mask_all[start:stop].to(device)
        shuffled_expression = expression_all[permutation[start:stop]].to(device)
        shuffled_mask = mask_all[permutation[start:stop]].to(device)
        primary_noise, _, _ = make_per_sample_noise(
            cell_ids, 3, 256, args.generation_seed, dtype=torch.float32
        )
        alternate_noise, _, _ = make_per_sample_noise(
            cell_ids, 3, 256, args.alternate_generation_seed, dtype=torch.float32
        )
        combined_expression = torch.cat(
            (expression, shuffled_expression, expression), dim=0
        )
        combined_mask = torch.cat((gene_mask, shuffled_mask, gene_mask), dim=0)
        combined_noise = torch.cat(
            (primary_noise, primary_noise, alternate_noise), dim=0
        ).to(device)
        generated, diagnostics = euler_generate(
            model,
            combined_expression,
            combined_mask,
            combined_noise,
            args.steps,
        )
        generated = generated.cpu()
        count = stop - start
        for local_index, cell_id in enumerate(cell_ids):
            outputs[cell_id] = {
                "real": real_all[start + local_index],
                "correct": generated[local_index],
                "shuffled": generated[count + local_index],
                "alternate": generated[2 * count + local_index],
            }
            for condition, offset in (
                ("correct", 0), ("shuffled", count), ("alternate_seed", 2 * count)
            ):
                index = offset + local_index
                diagnostic_rows.append(
                    {
                        "cell_id": cell_id,
                        "condition": condition,
                        "preclip_below_zero_fraction": diagnostics[
                            "preclip_below_zero_fraction"
                        ][index],
                        "preclip_above_one_fraction": diagnostics[
                            "preclip_above_one_fraction"
                        ][index],
                        "postclip_boundary_fraction": diagnostics[
                            "postclip_boundary_fraction"
                        ][index],
                    }
                )
        print(f"generated {stop}/{len(selected)} held-out cells", flush=True)

    metric_rows: list[dict[str, Any]] = []
    for index, record in enumerate(selected):
        cell_id = record["cell_id"]
        shuffled_index = int(permutation[index])
        shuffled_source = selected[shuffled_index]["cell_id"]
        image_set = outputs[cell_id]
        filename = safe_sample_filename(cell_id)
        paths: dict[str, str] = {}
        for condition in ("real", "correct", "shuffled", "alternate"):
            path = output_dir / condition / f"{filename}.png"
            save_png(image_set[condition], path)
            paths[f"{condition}_path"] = str(path)
            paths[f"{condition}_sha256"] = file_sha256(path)
        conditioning_l1 = l1(image_set["correct"], image_set["shuffled"])
        noise_l1 = l1(image_set["correct"], image_set["alternate"])
        row: dict[str, Any] = {
            **record,
            "shuffled_rna_cell_id": shuffled_source,
            "rna_l1_to_shuffled": float(
                (expression_all[index] - expression_all[shuffled_index]).abs().mean()
            ),
            "real_correct_l1": l1(image_set["real"], image_set["correct"]),
            "real_shuffled_l1": l1(image_set["real"], image_set["shuffled"]),
            "correct_shuffled_l1_same_noise": conditioning_l1,
            "correct_alternate_l1_different_noise": noise_l1,
            "conditioning_to_noise_l1_ratio": conditioning_l1 / max(noise_l1, 1e-12),
            **paths,
        }
        for condition in ("real", "correct", "shuffled", "alternate"):
            row.update(image_statistics(condition, image_set[condition]))
        metric_rows.append(row)
    write_csv(output_dir / "per_cell_metrics.csv", metric_rows)
    write_csv(output_dir / "generation_diagnostics.csv", diagnostic_rows)
    make_preview(selected, outputs, output_dir / "preview.png")

    def aggregate(field: str) -> dict[str, float]:
        values = np.asarray([float(row[field]) for row in metric_rows], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }

    summary = {
        "status": "complete",
        "selected_cells": len(selected),
        "selected_slides": len({record["sample_id"] for record in selected}),
        "selected_organs": sorted({record["organ"] for record in selected}),
        "best_checkpoint_epoch": model_metadata["checkpoint_epoch"],
        "training_stopped_epoch": model_metadata["training_completed_epochs"],
        "best_validation_loss": model_metadata["best_val_loss"],
        "metrics": {
            field: aggregate(field)
            for field in (
                "real_correct_l1",
                "real_shuffled_l1",
                "correct_shuffled_l1_same_noise",
                "correct_alternate_l1_different_noise",
                "conditioning_to_noise_l1_ratio",
                "real_std",
                "correct_std",
                "real_edge_energy",
                "correct_edge_energy",
            )
        },
        "artifacts": {
            "preview": str(output_dir / "preview.png"),
            "preview_sha256": file_sha256(output_dir / "preview.png"),
            "per_cell_metrics": str(output_dir / "per_cell_metrics.csv"),
            "generation_diagnostics": str(output_dir / "generation_diagnostics.csv"),
            "selected_cells": str(output_dir / "selected_cells.json"),
            "protocol": str(protocol_path),
        },
        "interpretation": (
            "This small slide-stratified run is a qualitative/sanity validation. "
            "Pixel L1 to a held-out real crop is descriptive, not a paired reconstruction "
            "score. The same-noise correct-versus-shuffled comparison probes RNA reliance."
        ),
    }
    atomic_json(output_dir / "validation_summary.json", summary)
    atomic_json(
        output_dir / "validation_complete.json",
        {
            "status": "complete",
            "protocol_sha256": file_sha256(protocol_path),
            "summary_sha256": file_sha256(output_dir / "validation_summary.json"),
            "preview_sha256": file_sha256(output_dir / "preview.png"),
        },
    )
    dataset.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
