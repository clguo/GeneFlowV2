#!/usr/bin/env python3
"""Generate one authenticated shard of the guarded HEST-1k validation set."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from HEST1K.evaluate_geneflow_fullsamples import atomic_json, save_png  # noqa: E402
from rectified import geneflowv2_evaluate_image_quality as v2  # noqa: E402
from src.geneflowv2_model import checkpoint_method  # noqa: E402
from src.generation_evaluation import (  # noqa: E402
    canonical_payload_sha256,
    file_sha256,
    make_per_sample_noise,
    safe_sample_filename,
)
from src.hest_dataset import HestShardedPairDataset, ShardGroupedBatchSampler  # noqa: E402
from src.spatial_split import cell_id_sha256, dataset_view, load_split_manifest  # noqa: E402


EXPECTED_VALIDATION_COUNT = 207_072
EXPECTED_EPOCH = 12
TIME_SLICE_EXIT_STATUS = 75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hest-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=20)
    parser.add_argument("--generation-seed", type=int, default=1000)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-hours", type=float, default=23.5)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")
    if args.steps < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("steps and batch-size must be positive; workers must be non-negative")
    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        parser.error("guidance-scale must be finite and non-negative")
    if args.max_hours < 0:
        parser.error("max-hours must be non-negative")
    return args


def shard_output_dir(output_root: Path, shard_index: int) -> Path:
    return output_root / f"shard_{shard_index:02d}"


def generated_path(output_dir: Path, seed: int, cell_id: str) -> Path:
    return (
        output_dir
        / "generated_rgb"
        / f"seed_{seed}"
        / f"{safe_sample_filename(cell_id)}.png"
    )


def existing_generated_names(output_dir: Path, seed: int) -> set[str]:
    image_dir = output_dir / "generated_rgb" / f"seed_{seed}"
    if not image_dir.is_dir():
        return set()
    return {path.name for path in image_dir.iterdir() if path.is_file()}


def load_checkpoint_metadata(
    checkpoint_path: Path,
    dataset: HestShardedPairDataset,
    split: dict[str, Any],
) -> dict[str, Any]:
    try:
        checkpoint = torch.load(
            str(checkpoint_path), map_location="cpu", weights_only=False, mmap=True
        )
    except TypeError:
        checkpoint = torch.load(
            str(checkpoint_path), map_location="cpu", weights_only=False
        )
    config, genes = v2.validate_v2_checkpoint(checkpoint)
    epoch = int(checkpoint.get("epoch", -1)) + 1
    if epoch != EXPECTED_EPOCH or checkpoint.get("epoch_complete") is not True:
        raise ValueError(
            f"Expected a complete epoch-{EXPECTED_EPOCH} checkpoint, found epoch {epoch}"
        )
    if checkpoint.get("split_manifest_sha256") != split["manifest_sha256"]:
        raise ValueError("Checkpoint and HEST validation split differ")
    if genes != dataset.gene_list:
        raise ValueError("Checkpoint and HEST gene order differ")
    if int(config.get("rna_dim", -1)) != len(dataset.gene_list):
        raise ValueError("Checkpoint RNA dimension differs from HEST data")
    if int(config.get("img_channels", -1)) != 3 or int(config.get("img_size", -1)) != 256:
        raise ValueError("Checkpoint geometry is not 256x256 RGB")
    metadata = {
        "method": str(checkpoint_method(checkpoint)),
        "architecture": str(checkpoint.get("architecture")),
        "epoch": epoch,
        "epoch_complete": True,
        "global_step": int(checkpoint.get("global_step", -1)),
        "weights": "ema_model_state_dict",
        "model_config": dict(config),
        "gene_count": len(genes),
    }
    del checkpoint
    return metadata


def validate_inputs(
    hest_root: Path,
    checkpoint_path: Path,
    shard_index: int,
    shard_count: int,
) -> tuple[HestShardedPairDataset, dict[str, Any], list[str], list[str], dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    dataset = HestShardedPairDataset(hest_root)
    split = load_split_manifest(hest_root / "split_manifest_seed42.json", dataset.cell_ids)
    validation_ids = [str(value) for value in split["val_cell_ids"]]
    if len(validation_ids) != EXPECTED_VALIDATION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_COUNT} validation IDs, found {len(validation_ids)}"
        )
    if len(validation_ids) != len(set(validation_ids)):
        raise ValueError("Validation split contains duplicate IDs")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("HEST validation overlap audit is not zero")
    shard_ids = validation_ids[shard_index::shard_count]
    expected_size = len(validation_ids) // shard_count + (
        1 if shard_index < len(validation_ids) % shard_count else 0
    )
    if len(shard_ids) != expected_size:
        raise AssertionError("Unexpected validation shard size")
    metadata = load_checkpoint_metadata(checkpoint_path, dataset, split)
    return dataset, split, validation_ids, shard_ids, metadata


def build_request(
    args: argparse.Namespace,
    hest_root: Path,
    checkpoint_path: Path,
    split: dict[str, Any],
    validation_ids: Sequence[str],
    shard_ids: Sequence[str],
    checkpoint_metadata: dict[str, Any],
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "version": 1,
        "evaluation": "GeneFlowV2 epoch-12 full guarded HEST-1k validation generation",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_metadata": checkpoint_metadata,
        "hest_root": str(hest_root),
        "data_provenance": {
            "dataset_pairs": int(split["dataset_cell_count"]),
            "split_manifest_sha256": split["manifest_sha256"],
            "split_strategy": split["strategy"],
            "split_scope": split["split_scope"],
            "split_overlap_audit_train_cells_with_val_overlap": int(
                split["overlap_audit_train_cells_with_val_overlap"]
            ),
        },
        "full_validation_cell_count": len(validation_ids),
        "validation_cell_id_sha256": cell_id_sha256(validation_ids),
        "shard_index": int(args.shard_index),
        "shard_count": int(args.shard_count),
        "shard_cell_count": len(shard_ids),
        "shard_cell_id_sha256": cell_id_sha256(shard_ids),
        "sharding_rule": "validation_ids[shard_index::shard_count]",
        "generation_seed": int(args.generation_seed),
        "noise_rule": "independent CPU torch.Generator seed = sha256(base_seed, cell_id)",
        "solver": "fixed-step Euler",
        "generation_steps": int(args.steps),
        "generation_dtype": "float32",
        "generation_batch_size": int(args.batch_size),
        "guidance_scale": float(args.guidance_scale),
        "cfg_implementation": "GeneFlowV2Model.forward_with_cfg",
        "image_storage": "lossless RGB uint8 PNG after clipping to [0,1]",
        "resume_rule": "atomically saved existing PNGs are never regenerated",
        "implementation_sha256": {
            "generator": file_sha256(Path(__file__).resolve()),
            "model": file_sha256(PROJECT / "src" / "geneflowv2_model.py"),
            "dataset": file_sha256(PROJECT / "src" / "hest_dataset.py"),
            "noise": file_sha256(PROJECT / "src" / "generation_evaluation.py"),
        },
    }
    request["generation_request_sha256"] = canonical_payload_sha256(request)
    return request


def ensure_protocol(output_dir: Path, request: dict[str, Any]) -> None:
    path = output_dir / "generation_protocol.json"
    if path.is_file():
        existing = json.loads(path.read_text())
        if existing != request:
            raise ValueError("Existing shard protocol differs; use a new output root")
        return
    if any(output_dir.rglob("*.png")):
        raise RuntimeError("Refusing PNG output without an authenticated protocol")
    atomic_json(path, request)


def record_runtime_session(output_dir: Path, device: torch.device) -> None:
    sessions = output_dir / "runtime_sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    session = {
        "time_unix": time.time(),
        "hostname": os.uname().nodename,
        "lsb_jobid": os.environ.get("LSB_JOBID"),
        "lsb_queue": os.environ.get("LSB_QUEUE"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device),
    }
    name = f"{int(session['time_unix'] * 1_000_000)}_pid{os.getpid()}.json"
    atomic_json(sessions / name, session)


@torch.inference_mode()
def generate_batch(
    model: torch.nn.Module,
    expression: torch.Tensor,
    gene_mask: torch.Tensor,
    initial_noise: torch.Tensor,
    steps: int,
    guidance_scale: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    state = initial_noise.to(device=expression.device, dtype=torch.float32).clone()
    dt = 1.0 / steps
    for step in range(steps):
        times = torch.full(
            (state.shape[0],), step * dt, device=state.device, dtype=state.dtype
        )
        velocity = model.forward_with_cfg(
            state,
            times,
            expression,
            gene_mask=gene_mask,
            guidance_scale=guidance_scale,
        )
        if not torch.isfinite(velocity).all():
            raise FloatingPointError(f"Non-finite velocity at Euler step {step}")
        state.add_(velocity, alpha=dt)
    if not torch.isfinite(state).all():
        raise FloatingPointError("Generated images contain NaN or Inf")
    diagnostics = {
        "preclip_below_zero_fraction": float((state < 0).float().mean().cpu()),
        "preclip_above_one_fraction": float((state > 1).float().mean().cpu()),
    }
    return state.clamp(0, 1).cpu(), diagnostics


def write_manifest(
    path: Path,
    output_dir: Path,
    validation_ids: Sequence[str],
    shard_ids: Sequence[str],
    shard_index: int,
    shard_count: int,
    generation_seed: int,
) -> None:
    global_position = {cell_id: index for index, cell_id in enumerate(validation_ids)}
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "validation_position",
                "shard_position",
                "shard_index",
                "shard_count",
                "cell_id",
                "generation_seed",
                "output_path",
            ),
        )
        writer.writeheader()
        for shard_position, cell_id in enumerate(shard_ids):
            writer.writerow(
                {
                    "validation_position": global_position[cell_id],
                    "shard_position": shard_position,
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                    "cell_id": cell_id,
                    "generation_seed": generation_seed,
                    "output_path": str(generated_path(output_dir, generation_seed, cell_id)),
                }
            )
    os.replace(temporary, path)


def finalize(
    output_dir: Path,
    request: dict[str, Any],
    validation_ids: Sequence[str],
    shard_ids: Sequence[str],
    args: argparse.Namespace,
) -> None:
    observed = existing_generated_names(output_dir, args.generation_seed)
    expected = {safe_sample_filename(cell_id) + ".png" for cell_id in shard_ids}
    missing = expected.difference(observed)
    extra = observed.difference(expected)
    if missing or extra:
        raise RuntimeError(
            f"Shard cannot finalize: missing={len(missing)}, extra={len(extra)}"
        )
    manifest = output_dir / "pairs_manifest.csv"
    write_manifest(
        manifest,
        output_dir,
        validation_ids,
        shard_ids,
        args.shard_index,
        args.shard_count,
        args.generation_seed,
    )
    atomic_json(
        output_dir / "generation_complete.json",
        {
            "status": "complete",
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "generated_cell_count": len(shard_ids),
            "shard_cell_id_sha256": cell_id_sha256(shard_ids),
            "generation_request_sha256": request["generation_request_sha256"],
            "generation_protocol_sha256": file_sha256(
                output_dir / "generation_protocol.json"
            ),
            "pairs_manifest_sha256": file_sha256(manifest),
        },
    )


def main() -> int:
    args = parse_args()
    hest_root = args.hest_root.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output_root = args.output_root.resolve()
    output_dir = shard_output_dir(output_root, args.shard_index)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset, split, validation_ids, shard_ids, metadata = validate_inputs(
        hest_root, checkpoint_path, args.shard_index, args.shard_count
    )
    request = build_request(
        args,
        hest_root,
        checkpoint_path,
        split,
        validation_ids,
        shard_ids,
        metadata,
    )
    existing_names = existing_generated_names(output_dir, args.generation_seed)
    expected_names = {safe_sample_filename(cell_id) + ".png" for cell_id in shard_ids}
    extra_names = existing_names.difference(expected_names)
    if extra_names:
        raise RuntimeError(
            f"Shard output has {len(extra_names)} unexpected PNGs; examples={sorted(extra_names)[:5]}"
        )
    existing_ids = [
        cell_id
        for cell_id in shard_ids
        if safe_sample_filename(cell_id) + ".png" in existing_names
    ]
    pending_ids = [
        cell_id
        for cell_id in shard_ids
        if safe_sample_filename(cell_id) + ".png" not in existing_names
    ]
    print(
        json.dumps(
            {
                "validation_count": len(validation_ids),
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "shard_cell_count": len(shard_ids),
                "existing_png_count": len(existing_ids),
                "pending_png_count": len(pending_ids),
                "checkpoint_epoch": metadata["epoch"],
                "guidance_scale": args.guidance_scale,
                "generation_seed": args.generation_seed,
                "steps": args.steps,
                "output_dir": str(output_dir),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.plan_only:
        dataset.close()
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("Validation generation requires a CUDA GPU")

    ensure_protocol(output_dir, request)
    if not pending_ids:
        finalize(output_dir, request, validation_ids, shard_ids, args)
        print(f"Shard {args.shard_index:02d} is already complete", flush=True)
        dataset.close()
        return 0

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = v2.load_v2_model(checkpoint_path, device)
    model.requires_grad_(False)
    record_runtime_session(output_dir, device)

    pending_view = dataset_view(dataset, pending_ids)
    sampler = ShardGroupedBatchSampler(
        pending_view, args.batch_size, shuffle=False, seed=42
    )
    loader = DataLoader(
        pending_view,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    started = time.monotonic()
    deadline = started + args.max_hours * 3600 if args.max_hours > 0 else float("inf")
    session_generated = 0
    completed = len(existing_ids)
    print(
        f"Starting shard {args.shard_index:02d}/{args.shard_count} on "
        f"{torch.cuda.get_device_name(device)}: pending={len(pending_ids)} "
        f"CFG={args.guidance_scale:g} batch={args.batch_size}",
        flush=True,
    )
    for batch_index, batch in enumerate(loader, start=1):
        cell_ids = [str(value) for value in batch["cell_id"]]
        expression = batch["gene_expr"].to(device, non_blocking=True).float()
        gene_mask = batch["gene_mask"].to(device, non_blocking=True).float()
        noise, _, _ = make_per_sample_noise(
            cell_ids, 3, 256, args.generation_seed, dtype=torch.float32
        )
        generated, diagnostics = generate_batch(
            model,
            expression,
            gene_mask,
            noise,
            args.steps,
            args.guidance_scale,
        )
        for local_index, cell_id in enumerate(cell_ids):
            save_png(
                generated[local_index],
                generated_path(output_dir, args.generation_seed, cell_id),
            )
        session_generated += len(cell_ids)
        completed += len(cell_ids)
        elapsed = time.monotonic() - started
        rate = session_generated / max(elapsed, 1e-9)
        remaining = len(shard_ids) - completed
        progress = {
            "status": "running",
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "shard_cell_count": len(shard_ids),
            "completed_png_count": completed,
            "remaining_png_count": remaining,
            "completion_fraction": completed / len(shard_ids),
            "session_generated": session_generated,
            "session_elapsed_seconds": elapsed,
            "session_images_per_second": rate,
            "estimated_remaining_seconds_at_session_rate": remaining / max(rate, 1e-9),
            "last_batch_index": batch_index,
            "last_batch_cell_ids": cell_ids,
            **diagnostics,
        }
        atomic_json(output_dir / "generation_progress.json", progress)
        if batch_index == 1 or batch_index % 25 == 0 or remaining == 0:
            print(
                f"shard={args.shard_index:02d} generated={completed}/{len(shard_ids)} "
                f"({100 * completed / len(shard_ids):.2f}%) rate={rate:.4f} image/s",
                flush=True,
            )
        del expression, gene_mask, noise, generated
        if time.monotonic() >= deadline:
            atomic_json(
                output_dir / "generation_progress.json",
                {**progress, "status": "time_slice_complete"},
            )
            print("Time slice complete; shard is resumable", flush=True)
            dataset.close()
            return TIME_SLICE_EXIT_STATUS

    finalize(output_dir, request, validation_ids, shard_ids, args)
    atomic_json(
        output_dir / "generation_progress.json",
        {
            "status": "complete",
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "shard_cell_count": len(shard_ids),
            "completed_png_count": len(shard_ids),
            "remaining_png_count": 0,
            "completion_fraction": 1.0,
        },
    )
    dataset.close()
    print(f"Completed validation shard {args.shard_index:02d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
