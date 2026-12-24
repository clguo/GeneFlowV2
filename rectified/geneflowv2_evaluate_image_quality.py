#!/usr/bin/env python3
"""Generate a guarded GeneFlowV2 validation corpus and evaluate image quality.

This entry point deliberately separates generation from metric extraction:

* ``--stage generate`` writes one lossless RGB PNG per validation cell and
  generation seed, together with cell/noise/checkpoint/split provenance.
* ``--stage metrics`` reads those immutable PNGs and calculates paired and
  distributional metrics without keeping GeneFlowV2 in GPU memory.
* ``--stage all`` runs both stages in sequence.

The primary one-seed protocol mirrors the image-pair evaluation used by the
GeneFlow paper.  Supplying two or more ``--generation_seeds`` additionally
calculates same-RNA, different-noise LPIPS diversity without best-of-N
selection or pooling repeated conditions into a single FID.
"""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
import os
import sys
from collections import defaultdict
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import CellImageGeneDataset
from src.geneflowv2_model import GENEFLOWV2_ARCHITECTURE, GeneFlowV2Model, checkpoint_method
from src.generation_evaluation import (
    EVALUATION_UTILS_VERSION,
    adaptive_dopri5_integrate,
    canonical_payload_sha256,
    deterministic_subset,
    file_sha256,
    finite_summary,
    fixed_step_integrate,
    frechet_distance_from_features,
    kid_from_features,
    make_per_sample_noise,
    paired_feature_cosine,
    paired_feature_l2,
    paired_image_metrics,
    quantize_unit_images,
    safe_sample_filename,
    validate_protocol_payload,
)
from src.spatial_split import cell_id_sha256, dataset_view, load_split_manifest
from src.utils import parse_adata


PROTOCOL_VERSION = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate spatially guarded GeneFlowV2 validation images and compute "
            "FID, SSIM, PSNR, FeatDist, UNI2-h metrics, and LPIPS."
        )
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--adata", required=True)
    parser.add_argument("--image_paths", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--stage", choices=("generate", "metrics", "all"), default="all"
    )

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

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--metric_batch_size",
        type=int,
        default=None,
        help="Metric-only batch size; defaults to --batch_size and does not alter generation.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=-1,
        help="Evaluate all guarded validation cells by default; set a positive fixed subset size.",
    )
    parser.add_argument("--selection_seed", type=int, default=42)
    parser.add_argument(
        "--generation_seeds",
        type=int,
        nargs="+",
        default=[1000],
        help=(
            "Base latent seeds. One seed gives the paper-style paired corpus; "
            "two or more also enable same-RNA diversity LPIPS."
        ),
    )
    parser.add_argument(
        "--solver", choices=("dopri5", "rk4", "euler"), default="dopri5"
    )
    parser.add_argument("--gen_steps", type=int, default=50)
    parser.add_argument("--dopri5_initial_dt", type=float, default=0.01)
    parser.add_argument("--dopri5_rtol", type=float, default=1e-3)
    parser.add_argument("--dopri5_atol", type=float, default=1e-4)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument(
        "--device", default=None, help="Defaults to cuda when available, otherwise cpu."
    )
    parser.add_argument(
        "--overwrite_images",
        action="store_true",
        help="Regenerate PNGs even when the matching protocol already produced them.",
    )
    parser.add_argument(
        "--save_aux",
        action="store_true",
        help=(
            "Also store generated channels after RGB as grayscale PNGs. "
            "They are never used for RGB image-quality metrics."
        ),
    )

    parser.add_argument("--skip_inception", action="store_true")
    parser.add_argument("--skip_lpips", action="store_true")
    parser.add_argument("--skip_uni2h", action="store_true")
    parser.add_argument(
        "--uni2h_model_path",
        default=None,
        help="Directory containing UNI2-h pytorch_model.bin; required unless --skip_uni2h.",
    )
    parser.add_argument(
        "--lpips_net", choices=("alex", "vgg", "squeeze"), default="alex"
    )
    parser.add_argument("--kid_subset_size", type=int, default=1000)
    parser.add_argument("--kid_num_subsets", type=int, default=50)
    parser.add_argument("--kid_seed", type=int, default=42)
    parser.add_argument("--save_embeddings", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.generation_seeds = list(dict.fromkeys(int(seed) for seed in args.generation_seeds))
    if args.metric_batch_size is None:
        args.metric_batch_size = args.batch_size
    if args.batch_size < 1 or args.metric_batch_size < 1 or args.num_workers < 0:
        raise ValueError(
            "generation/metric batch sizes must be positive and workers non-negative"
        )
    if args.max_samples == 0 or args.max_samples < -1:
        raise ValueError("max_samples must be positive or -1 for all validation cells")
    if args.gen_steps < 1:
        raise ValueError("gen_steps must be positive")
    if args.guidance_scale < 0 or not np.isfinite(args.guidance_scale):
        raise ValueError("guidance_scale must be finite and non-negative")
    if args.dopri5_initial_dt <= 0 or args.dopri5_rtol <= 0 or args.dopri5_atol <= 0:
        raise ValueError("DOPRI5 step size and tolerances must be positive")
    if args.kid_subset_size < 2 or args.kid_num_subsets < 1:
        raise ValueError("KID requires subset_size >=2 and num_subsets >=1")
    if args.max_samples == 1 and (not args.skip_inception or not args.skip_uni2h):
        raise ValueError(
            "FID/KID require at least two samples; use --max_samples >=2 or skip "
            "both Inception and UNI2-h distribution metrics"
        )
    if (
        args.stage in {"metrics", "all"}
        and not args.skip_uni2h
        and not args.uni2h_model_path
    ):
        raise ValueError("Pass --uni2h_model_path or explicitly use --skip_uni2h")


def resolve_device(args: argparse.Namespace) -> torch.device:
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def load_image_paths(path: str | Path) -> dict[str, str]:
    with Path(path).open() as handle:
        payload = json.load(handle)
    result = {str(key): str(value) for key, value in payload.items() if os.path.exists(value)}
    if not result:
        raise ValueError(f"No valid image paths were found in {path}")
    return result


def validate_v2_checkpoint(checkpoint: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    if checkpoint_method(checkpoint) != "GeneFlowV2":
        raise ValueError("--model_path is not a GeneFlowV2 checkpoint")
    if checkpoint.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError("GeneFlowV2 checkpoint architecture is incompatible")
    if "ema_model_state_dict" not in checkpoint:
        raise ValueError("GeneFlowV2 checkpoint is missing ema_model_state_dict")
    config = dict(checkpoint.get("model_config", {}))
    genes = [str(gene) for gene in checkpoint.get("gene_names", [])]
    if not config or not genes:
        raise ValueError("GeneFlowV2 checkpoint is missing model_config or gene_names")
    return config, genes


def checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config, genes = validate_v2_checkpoint(checkpoint)
    metadata = {
        "config": config,
        "genes": genes,
        "epoch": int(checkpoint.get("epoch", -1)) + 1,
        "split_manifest_sha256": checkpoint.get("split_manifest_sha256"),
        "weights": "ema_model_state_dict",
    }
    del checkpoint
    return metadata


def load_v2_model(path: str | Path, device: torch.device) -> GeneFlowV2Model:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config, _ = validate_v2_checkpoint(checkpoint)
    state = {
        key.replace("module.", ""): value
        for key, value in checkpoint["ema_model_state_dict"].items()
    }
    model = GeneFlowV2Model(**config)
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    return model.to(device).eval()


def align_expression(expr_df, expected_genes: Sequence[str]):
    current = [str(gene) for gene in expr_df.columns]
    expected = [str(gene) for gene in expected_genes]
    if current == expected:
        return expr_df
    if set(current) != set(expected):
        missing = sorted(set(expected).difference(current))
        extra = sorted(set(current).difference(expected))
        raise ValueError(
            f"Evaluation genes differ from the checkpoint; missing={missing[:10]}, "
            f"extra={extra[:10]}"
        )
    return expr_df.loc[:, expected]


def prepare_dataset_and_protocol(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[CellImageGeneDataset, dict[str, Any], dict[str, Any]]:
    metadata = checkpoint_metadata(args.model_path)
    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    expr_df = align_expression(expr_df, metadata["genes"])
    config = metadata["config"]
    dataset = CellImageGeneDataset(
        expr_df,
        load_image_paths(args.image_paths),
        img_size=int(config["img_size"]),
        img_channels=int(config["img_channels"]),
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(
                    (int(config["img_size"]), int(config["img_size"])), antialias=True
                ),
            ]
        ),
        missing_gene_symbols=missing_gene_symbols,
        normalize_aux=args.normalize_aux,
        strict_images=True,
    )
    split = load_split_manifest(args.split_manifest, dataset.cell_ids)
    if metadata["split_manifest_sha256"] != split["manifest_sha256"]:
        raise ValueError("Checkpoint and guarded split manifest SHA256 values differ")
    guarded_split_strategies = {
        "spatial_contiguous_holdout_with_guard_band",
        "label_stratified_multiblock_spatial_holdout_with_real_coordinate_guard_band",
    }
    if split.get("strategy") not in guarded_split_strategies:
        raise ValueError(
            "Image-quality evaluation requires a guarded spatial split manifest; "
            f"got strategy={split.get('strategy')!r}"
        )
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("Guarded split audit is not zero; refusing leakage-prone evaluation")
    if float(split.get("patch_size_pixels", 0.0)) < float(config["img_size"]):
        raise ValueError(
            "The split guard width is smaller than the evaluated crop width: "
            f"{split.get('patch_size_pixels')} < {config['img_size']} pixels"
        )
    evaluation_ids = deterministic_subset(
        split["val_cell_ids"], args.max_samples, args.selection_seed
    )
    if (
        args.stage in {"metrics", "all"}
        and len(evaluation_ids) < 2
        and (not args.skip_inception or not args.skip_uni2h)
    ):
        raise ValueError("The selected cell set is too small for FID/KID")
    dataset = dataset_view(dataset, evaluation_ids)
    project_root = Path(__file__).resolve().parents[1]
    implementation_files = {
        "evaluator": Path(__file__).resolve(),
        "evaluation_utils": project_root / "src" / "generation_evaluation.py",
        "geneflowv2_model": project_root / "src" / "geneflowv2_model.py",
        "dataset": project_root / "src" / "dataset.py",
        "spatial_split": project_root / "src" / "spatial_split.py",
        "adata_parser": project_root / "src" / "utils.py",
    }
    implementation_sha256 = {
        name: file_sha256(path) for name, path in implementation_files.items()
    }
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device)
    )

    protocol: dict[str, Any] = {
        "version": PROTOCOL_VERSION,
        "evaluation_utils_version": EVALUATION_UTILS_VERSION,
        "method": "GeneFlowV2",
        "checkpoint_path": str(Path(args.model_path).resolve()),
        "checkpoint_sha256": file_sha256(args.model_path),
        "checkpoint_epoch": metadata["epoch"],
        "weights": metadata["weights"],
        "implementation_sha256": implementation_sha256,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "device_type": device.type,
            "device_name": device_name,
            "cuda_runtime": torch.version.cuda,
            "generation_dtype": "float32",
        },
        "adata_path": str(Path(args.adata).resolve()),
        "adata_sha256": file_sha256(args.adata),
        "image_paths_manifest_path": str(Path(args.image_paths).resolve()),
        "image_paths_manifest_sha256": file_sha256(args.image_paths),
        "split_manifest_path": str(Path(args.split_manifest).resolve()),
        "split_manifest_sha256": split["manifest_sha256"],
        "split_strategy": split["strategy"],
        "split_overlap_audit": split["overlap_audit_train_cells_with_val_overlap"],
        "full_validation_cell_count": len(split["val_cell_ids"]),
        "evaluation_cell_count": len(evaluation_ids),
        "evaluation_cell_id_sha256": cell_id_sha256(evaluation_ids),
        "subset_selection": {
            "max_samples": int(args.max_samples),
            "selection_seed": int(args.selection_seed),
            "rule": "sha256(seed, cell_id), then canonical cell-ID order",
        },
        "gene_count": len(metadata["genes"]),
        "gene_names_sha256": canonical_payload_sha256({"genes": metadata["genes"]}),
        "image_size": int(config["img_size"]),
        "image_channels": int(config["img_channels"]),
        "metric_image_channels": "RGB channels 0:3 only",
        "image_storage": "lossless 8-bit PNG; metrics use the stored quantized RGB values",
        "stain_normalization": False,
        "save_aux": bool(args.save_aux),
        "data_preprocessing": {
            "layer": args.layer,
            "gene_symbols": (
                None
                if not args.gene_symbols
                else {
                    "path": str(Path(args.gene_symbols).resolve()),
                    "sha256": file_sha256(args.gene_symbols),
                }
            ),
            "missing_gene_symbols": (
                None
                if not args.missing_gene_symbols
                else {
                    "path": str(Path(args.missing_gene_symbols).resolve()),
                    "sha256": file_sha256(args.missing_gene_symbols),
                }
            ),
            "cell_type": args.cell_type,
            "exclude_cell_type": args.exclude_cell_type,
            "cell_type_label": args.cell_type_label,
            "min_total_counts": int(args.min_total_counts),
            "max_total_counts": (
                None
                if not np.isfinite(args.max_total_counts)
                else float(args.max_total_counts)
            ),
            "min_total_pct": float(args.min_total_pct),
            "max_total_pct": float(args.max_total_pct),
            "nsamples_test": int(args.nsamples_test),
            "normalize_aux": bool(args.normalize_aux),
        },
        "generation_seeds": args.generation_seeds,
        "noise_rule": "independent CPU torch.Generator seed = sha256(base_seed, cell_id)",
        "solver": args.solver,
        "generation_steps": int(args.gen_steps),
        "generation_batch_size": int(args.batch_size),
        "guidance_scale": float(args.guidance_scale),
        "dopri5": {
            "implementation": (
                "validated per-sample Dormand-Prince 5(4): embedded error, "
                "adaptive accept/reject, and mandatory final_time=1"
            ),
            "batch_note": (
                "error norm, step size, and accept/reject are independent per sample"
            ),
            "initial_dt": float(args.dopri5_initial_dt),
            "rtol": float(args.dopri5_rtol),
            "atol": float(args.dopri5_atol),
        },
    }
    validate_protocol_payload(protocol)
    request_payload = {
        key: value
        for key, value in protocol.items()
        if key not in {"implementation_sha256", "runtime"}
    }
    protocol["generation_request_sha256"] = canonical_payload_sha256(
        request_payload
    )
    protocol["protocol_sha256"] = canonical_payload_sha256(protocol)
    return dataset, split, protocol


def ensure_protocol(
    output_dir: Path,
    protocol: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = output_dir / "generation_protocol.json"
    if protocol_path.exists():
        with protocol_path.open() as handle:
            existing = json.load(handle)
        comparison_key = (
            "generation_request_sha256" if stage == "metrics" else "protocol_sha256"
        )
        if existing.get(comparison_key) != protocol.get(comparison_key):
            raise ValueError(
                "Output directory contains a different generation protocol. "
                "Use a new output directory rather than mixing evaluation corpora."
            )
        return existing
    if stage == "metrics":
        raise FileNotFoundError(
            f"Missing {protocol_path}; run --stage generate before metrics"
        )
    atomic_write_json(protocol_path, protocol)
    return dict(protocol)


def atomic_write_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    """Write JSON through a same-directory temporary file before replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
    temporary.replace(path)


def generated_rgb_path(output_dir: Path, generation_seed: int, cell_id: str) -> Path:
    return (
        output_dir
        / "generated_rgb"
        / f"seed_{int(generation_seed)}"
        / f"{safe_sample_filename(cell_id)}.png"
    )


def generated_aux_path(
    output_dir: Path, generation_seed: int, cell_id: str, channel_index: int
) -> Path:
    return (
        output_dir
        / "generated_aux"
        / f"seed_{int(generation_seed)}"
        / f"channel_{int(channel_index)}"
        / f"{safe_sample_filename(cell_id)}.png"
    )


def save_rgb_png(image: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = (
        quantize_unit_images(image[:3])
        .mul(255)
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    temporary = path.with_name(f".{path.name}.tmp")
    Image.fromarray(array, mode="RGB").save(
        temporary, format="PNG", compress_level=4
    )
    temporary.replace(path)


def save_aux_png(channel: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = quantize_unit_images(channel).mul(255).to(torch.uint8).squeeze().cpu().numpy()
    temporary = path.with_name(f".{path.name}.tmp")
    Image.fromarray(array, mode="L").save(
        temporary, format="PNG", compress_level=4
    )
    temporary.replace(path)


def _v2_velocity(
    model: GeneFlowV2Model,
    state: torch.Tensor,
    time: float | torch.Tensor,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    guidance_scale: float,
) -> torch.Tensor:
    if torch.is_tensor(time):
        time_tensor = time.to(device=state.device, dtype=state.dtype)
        if time_tensor.shape != (state.shape[0],):
            raise ValueError(
                f"time tensor must have shape {(state.shape[0],)}, "
                f"got {tuple(time_tensor.shape)}"
            )
    else:
        time_tensor = torch.full(
            (state.shape[0],), float(time), device=state.device, dtype=state.dtype
        )
    return model.forward_with_cfg(
        state,
        time_tensor,
        expression,
        gene_mask=gene_mask,
        guidance_scale=guidance_scale,
    )


@torch.inference_mode()
def generate_v2_batch(
    model: GeneFlowV2Model,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    initial_noise: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    state = initial_noise.to(device=expression.device, dtype=expression.dtype).clone()
    if args.solver in {"euler", "rk4"}:
        velocity_fn = lambda current, time: _v2_velocity(
            model,
            current,
            time,
            expression,
            gene_mask,
            args.guidance_scale,
        )
        state, nfe = fixed_step_integrate(
            velocity_fn, state, args.gen_steps, args.solver
        )
        diagnostics: dict[str, float | int] = {
            "nfe": nfe,
            "accepted_steps_min": args.gen_steps,
            "accepted_steps_max": args.gen_steps,
            "rejected_steps_total": 0,
            "attempts_max": args.gen_steps,
            "final_time_min": 1.0,
        }
    else:
        def adaptive_velocity(
            current: torch.Tensor,
            times: torch.Tensor,
            active_indices: torch.Tensor,
        ) -> torch.Tensor:
            active_expression = expression.index_select(0, active_indices)
            active_gene_mask = (
                None
                if gene_mask is None
                else gene_mask.index_select(0, active_indices)
            )
            return _v2_velocity(
                model,
                current,
                times,
                active_expression,
                active_gene_mask,
                args.guidance_scale,
            )

        state, diagnostics = adaptive_dopri5_integrate(
            adaptive_velocity,
            state,
            max_steps=args.gen_steps,
            initial_dt=args.dopri5_initial_dt,
            rtol=args.dopri5_rtol,
            atol=args.dopri5_atol,
        )

    if not torch.isfinite(state).all():
        nonfinite_count = int((~torch.isfinite(state)).sum().detach().cpu())
        raise FloatingPointError(
            f"Generated batch contains {nonfinite_count} NaN/Inf values before clipping"
        )
    diagnostics = dict(diagnostics)
    diagnostics["preclip_below_zero_fraction"] = float(
        (state < 0.0).float().mean().detach().cpu()
    )
    diagnostics["preclip_above_one_fraction"] = float(
        (state > 1.0).float().mean().detach().cpu()
    )
    generated = state.clamp(0.0, 1.0)
    diagnostics["postclip_boundary_fraction"] = float(
        ((generated == 0.0) | (generated == 1.0))
        .float()
        .mean()
        .detach()
        .cpu()
    )
    return generated, diagnostics


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def generated_outputs_exist(
    args: argparse.Namespace,
    dataset: CellImageGeneDataset,
    output_dir: Path,
    image_channels: int,
) -> bool:
    for generation_seed in args.generation_seeds:
        for cell_id in dataset.cell_ids:
            if not generated_rgb_path(output_dir, generation_seed, cell_id).is_file():
                return False
            if args.save_aux:
                for channel_index in range(3, image_channels):
                    if not generated_aux_path(
                        output_dir, generation_seed, cell_id, channel_index
                    ).is_file():
                        return False
    return True


def generation_completion_payload(
    args: argparse.Namespace,
    dataset: CellImageGeneDataset,
    protocol: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    seed_count = len(args.generation_seeds)
    image_channels = int(protocol["image_channels"])
    return {
        "protocol_sha256": protocol["protocol_sha256"],
        "cell_count": len(dataset),
        "generation_seed_count": seed_count,
        "generated_rgb_count": len(dataset) * seed_count,
        "generated_aux_count": (
            len(dataset) * seed_count * max(0, image_channels - 3)
            if args.save_aux
            else 0
        ),
        "pairs_manifest_sha256": file_sha256(output_dir / "pairs_manifest.csv"),
        "generation_batches_sha256": file_sha256(
            output_dir / "generation_batches.csv"
        ),
        "complete": True,
    }


def generation_is_complete(
    args: argparse.Namespace,
    dataset: CellImageGeneDataset,
    protocol: Mapping[str, Any],
    output_dir: Path,
    verify_contents: bool = True,
) -> bool:
    completion_path = output_dir / "generation_complete.json"
    required_manifests = (
        output_dir / "pairs_manifest.csv",
        output_dir / "generation_batches.csv",
    )
    if not completion_path.is_file() or not all(
        path.is_file() for path in required_manifests
    ):
        return False
    with completion_path.open() as handle:
        completion = json.load(handle)
    if completion != generation_completion_payload(
        args, dataset, protocol, output_dir
    ):
        return False
    if not generated_outputs_exist(
        args, dataset, output_dir, int(protocol["image_channels"])
    ):
        return False
    if not verify_contents:
        return True
    try:
        with (output_dir / "pairs_manifest.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        expected_rows = len(dataset) * len(args.generation_seeds)
        if len(rows) != expected_rows:
            return False
        checked_real: set[str] = set()
        for row in rows:
            generated_path = Path(row["generated_rgb_path"])
            if file_sha256(generated_path) != row.get("generated_rgb_sha256"):
                return False
            cell_id = str(row["cell_id"])
            if cell_id not in checked_real:
                if file_sha256(row["real_image_path"]) != row.get(
                    "real_image_sha256"
                ):
                    return False
                checked_real.add(cell_id)
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def generate_validation_corpus(
    args: argparse.Namespace,
    dataset: CellImageGeneDataset,
    protocol: Mapping[str, Any],
    output_dir: Path,
    device: torch.device,
) -> None:
    completion_marker_was_present = (
        output_dir / "generation_complete.json"
    ).is_file()
    if not args.overwrite_images and generation_is_complete(
        args, dataset, protocol, output_dir
    ):
        print("Generation corpus is already complete; reusing immutable PNGs.")
        return
    force_regenerate = args.overwrite_images or completion_marker_was_present
    # A previous completion marker must never survive a partial overwrite or
    # repair run; metrics-only jobs are allowed only after the new pass ends.
    (output_dir / "generation_complete.json").unlink(missing_ok=True)
    model = load_v2_model(args.model_path, device)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    pair_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(tqdm(loader, desc="Generating guarded validation")):
        cell_ids = [str(cell_id) for cell_id in batch["cell_id"]]
        real_sources = {
            cell_id: Path(dataset.image_paths[cell_id]).resolve()
            for cell_id in cell_ids
        }
        real_hashes = {
            cell_id: file_sha256(real_sources[cell_id]) for cell_id in cell_ids
        }
        expression = batch["gene_expr"].to(device)
        gene_mask = batch.get("gene_mask")
        if gene_mask is not None:
            gene_mask = gene_mask.to(device)
        for generation_seed in args.generation_seeds:
            noise, noise_seeds, noise_hashes = make_per_sample_noise(
                cell_ids,
                model.img_channels,
                model.img_size,
                generation_seed,
                dtype=expression.dtype,
            )
            paths = [
                generated_rgb_path(output_dir, generation_seed, cell_id)
                for cell_id in cell_ids
            ]
            expected_paths = list(paths)
            if args.save_aux:
                expected_paths.extend(
                    generated_aux_path(
                        output_dir, generation_seed, cell_id, channel_index
                    )
                    for cell_id in cell_ids
                    for channel_index in range(3, model.img_channels)
                )
            must_generate = force_regenerate or not all(
                path.is_file() for path in expected_paths
            )
            diagnostics: dict[str, float | int] = {
                "nfe": 0,
                "accepted_steps_min": 0,
                "accepted_steps_max": 0,
                "rejected_steps_total": 0,
                "attempts_max": 0,
                "final_time_min": 1.0,
            }
            status = "reused"
            if must_generate:
                generated, diagnostics = generate_v2_batch(
                    model, expression, gene_mask, noise.to(device), args
                )
                generated = generated.cpu()
                for index, path in enumerate(paths):
                    if force_regenerate or not path.exists():
                        save_rgb_png(generated[index], path)
                    if args.save_aux:
                        for channel in range(3, model.img_channels):
                            aux_path = generated_aux_path(
                                output_dir,
                                generation_seed,
                                cell_ids[index],
                                channel,
                            )
                            if force_regenerate or not aux_path.exists():
                                save_aux_png(
                                    generated[index, channel : channel + 1],
                                    aux_path,
                                )
                status = "generated"
            batch_rows.append(
                {
                    "batch_index": batch_index,
                    "generation_seed": generation_seed,
                    "cell_count": len(cell_ids),
                    "status": status,
                    **diagnostics,
                }
            )
            for index, cell_id in enumerate(cell_ids):
                pair_rows.append(
                    {
                        "cell_id": cell_id,
                        "generation_seed": generation_seed,
                        "noise_seed": noise_seeds[index],
                        "noise_sha256": noise_hashes[index],
                        "real_image_path": str(real_sources[cell_id]),
                        "real_image_sha256": real_hashes[cell_id],
                        "generated_rgb_path": str(paths[index].resolve()),
                        "generated_rgb_sha256": file_sha256(paths[index]),
                        "generated_aux_root": str(
                            (output_dir / "generated_aux" / f"seed_{generation_seed}").resolve()
                        )
                        if args.save_aux
                        else "",
                    }
                )
    write_csv(output_dir / "pairs_manifest.csv", pair_rows)
    write_csv(output_dir / "generation_batches.csv", batch_rows)
    if not generated_outputs_exist(args, dataset, output_dir, model.img_channels):
        raise RuntimeError("Generation finished but one or more expected PNGs are missing")
    atomic_write_json(
        output_dir / "generation_complete.json",
        generation_completion_payload(args, dataset, protocol, output_dir),
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class InceptionFeatureExtractor(torch.nn.Module):
    """The repository's legacy Inception-v3 FC-2048 feature convention."""

    def __init__(self, device: torch.device):
        super().__init__()
        model = inception_v3(
            weights=Inception_V3_Weights.IMAGENET1K_V1,
            transform_input=False,
        )
        model.fc = torch.nn.Identity()
        self.model = model.to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rgb = images[:, :3].float().clamp(0, 1)
        rgb = F.interpolate(
            rgb, size=(299, 299), mode="bilinear", align_corners=False
        )
        return self.model(rgb * 2.0 - 1.0)


class LPIPSEvaluator:
    def __init__(self, device: torch.device, network: str):
        try:
            import lpips
        except ImportError as error:
            raise RuntimeError(
                "LPIPS evaluation requires the 'lpips' package. Install requirements.txt "
                "or rerun explicitly with --skip_lpips."
            ) from error
        self.model = lpips.LPIPS(net=network, verbose=False).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, first: torch.Tensor, second: torch.Tensor) -> np.ndarray:
        if first.shape != second.shape:
            raise ValueError("LPIPS inputs must have identical shapes")
        values = self.model(
            first[:, :3].float().clamp(0, 1),
            second[:, :3].float().clamp(0, 1),
            normalize=True,
        )
        values = values.reshape(values.shape[0], -1).mean(dim=1)
        return values.detach().cpu().numpy().astype(np.float64)


class UNI2HFeatureExtractor:
    def __init__(self, device: torch.device, model_path: str):
        # Imported lazily so generation-only runs do not require timm/UNI2-h.
        from rectified.utils_uni2h import load_uni2_h_model

        model, _, _ = load_uni2_h_model(device, model_path=model_path)
        self.model = model
        self.device = device
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        rgb = images[:, :3].float().clamp(0, 1)
        rgb = F.interpolate(
            rgb, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
        )
        output = self.model((rgb - self.mean) / self.std)
        if isinstance(output, (tuple, list)):
            output = output[0]
        return output.flatten(1)


def load_rgb_batch(
    paths: Sequence[Path],
    expected_hashes: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    if len(paths) != len(expected_hashes):
        raise ValueError("Generated path/hash lists must have the same length")
    images = []
    for path, expected_hash in zip(paths, expected_hashes):
        if not path.exists():
            raise FileNotFoundError(f"Generated evaluation image is missing: {path}")
        actual_hash = file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Generated PNG checksum mismatch: {path}; expected "
                f"{expected_hash}, got {actual_hash}"
            )
        with Image.open(path) as image:
            array = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
        images.append(torch.from_numpy(array).permute(2, 0, 1))
    return torch.stack(images).to(device)


def load_pairs_manifest(output_dir: Path) -> list[dict[str, str]]:
    path = output_dir / "pairs_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}; run --stage generate with the same protocol first"
        )
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Pairs manifest is empty: {path}")
    return rows


def validate_pairs_manifest(
    rows: Sequence[Mapping[str, str]],
    dataset: CellImageGeneDataset,
    generation_seeds: Sequence[int],
    output_dir: Path,
) -> tuple[
    dict[int, dict[str, Path]],
    dict[int, dict[str, str]],
    dict[str, Path],
    dict[str, str],
]:
    expected_cells = set(str(cell_id) for cell_id in dataset.cell_ids)
    expected_seeds = set(int(seed) for seed in generation_seeds)
    expected_row_count = len(expected_cells) * len(expected_seeds)
    if len(rows) != expected_row_count:
        raise ValueError(
            f"Pairs manifest has {len(rows)} rows; expected exactly {expected_row_count}"
        )
    paths: dict[int, dict[str, Path]] = {int(seed): {} for seed in generation_seeds}
    generated_hashes: dict[int, dict[str, str]] = {
        int(seed): {} for seed in generation_seeds
    }
    real_paths: dict[str, Path] = {}
    real_hashes: dict[str, str] = {}
    for row in rows:
        seed = int(row["generation_seed"])
        cell_id = str(row["cell_id"])
        if seed not in expected_seeds or cell_id not in expected_cells:
            raise ValueError(
                f"Unexpected pairs-manifest row for cell={cell_id!r}, seed={seed}"
            )
        if cell_id in paths[seed]:
            raise ValueError(f"Duplicate pair row for cell={cell_id}, seed={seed}")
        expected_generated_path = generated_rgb_path(
            output_dir, seed, cell_id
        ).resolve()
        recorded_generated_path = Path(row["generated_rgb_path"]).resolve()
        if recorded_generated_path != expected_generated_path:
            raise ValueError(
                f"Non-canonical generated path for cell={cell_id}, seed={seed}: "
                f"{recorded_generated_path}"
            )
        generated_hash = str(row.get("generated_rgb_sha256", ""))
        if len(generated_hash) != 64:
            raise ValueError(
                f"Missing generated PNG SHA256 for cell={cell_id}, seed={seed}"
            )
        paths[seed][cell_id] = recorded_generated_path
        generated_hashes[seed][cell_id] = generated_hash

        expected_real_path = Path(dataset.image_paths[cell_id]).resolve()
        recorded_real_path = Path(row["real_image_path"]).resolve()
        if recorded_real_path != expected_real_path:
            raise ValueError(f"Real-image path mismatch for cell={cell_id}")
        real_hash = str(row.get("real_image_sha256", ""))
        if len(real_hash) != 64:
            raise ValueError(f"Missing real-image SHA256 for cell={cell_id}")
        if cell_id in real_paths and (
            real_paths[cell_id] != recorded_real_path
            or real_hashes[cell_id] != real_hash
        ):
            raise ValueError(f"Inconsistent real-image provenance for cell={cell_id}")
        real_paths[cell_id] = recorded_real_path
        real_hashes[cell_id] = real_hash
    for seed in generation_seeds:
        missing = expected_cells.difference(paths[int(seed)])
        extra = set(paths[int(seed)]).difference(expected_cells)
        if missing or extra:
            raise ValueError(
                f"Pairs manifest mismatch for seed {seed}: missing={len(missing)}, "
                f"extra={len(extra)}"
            )
    if set(real_paths) != expected_cells:
        raise ValueError("Pairs manifest is missing real-image provenance")
    return paths, generated_hashes, real_paths, real_hashes


def metric_models(
    args: argparse.Namespace, device: torch.device
) -> tuple[
    InceptionFeatureExtractor | None,
    LPIPSEvaluator | None,
    UNI2HFeatureExtractor | None,
]:
    inception = None if args.skip_inception else InceptionFeatureExtractor(device)
    lpips_metric = None if args.skip_lpips else LPIPSEvaluator(device, args.lpips_net)
    uni2h = (
        None
        if args.skip_uni2h
        else UNI2HFeatureExtractor(device, args.uni2h_model_path)
    )
    return inception, lpips_metric, uni2h


def installed_version(distribution: str) -> str | None:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return None


def hashed_file_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
    }


def cached_torchvision_weight_metadata(url: str) -> dict[str, Any]:
    cache_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name
    result: dict[str, Any] = {"url": url, "cache_path": str(cache_path.resolve())}
    result["sha256"] = file_sha256(cache_path) if cache_path.is_file() else None
    return result


def build_metric_protocol(
    args: argparse.Namespace,
    generation_protocol: Mapping[str, Any],
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    implementation_files = {
        "evaluator": Path(__file__).resolve(),
        "evaluation_utils": project_root / "src" / "generation_evaluation.py",
    }
    if not args.skip_uni2h:
        implementation_files["uni2h_loader"] = (
            project_root / "rectified" / "utils_uni2h.py"
        )
    model_weights: dict[str, Any] = {
        "inception": None,
        "lpips": None,
        "uni2h": None,
    }
    if not args.skip_inception:
        model_weights["inception"] = {
            "enum": "Inception_V3_Weights.IMAGENET1K_V1",
            **cached_torchvision_weight_metadata(
                Inception_V3_Weights.IMAGENET1K_V1.url
            ),
        }
    if not args.skip_lpips:
        import lpips

        lpips_root = Path(lpips.__file__).resolve().parent
        calibration_path = lpips_root / "weights" / "v0.1" / f"{args.lpips_net}.pth"
        backbone_prefix = {
            "alex": "alexnet-",
            "vgg": "vgg16-",
            "squeeze": "squeezenet1_1-",
        }[args.lpips_net]
        backbone_candidates = sorted(
            (Path(torch.hub.get_dir()) / "checkpoints").glob(
                f"{backbone_prefix}*.pth"
            )
        )
        model_weights["lpips"] = {
            "package_version": installed_version("lpips"),
            "network": args.lpips_net,
            "calibration": hashed_file_metadata(calibration_path),
            "backbone_cache": [
                hashed_file_metadata(path) for path in backbone_candidates
            ],
        }
    if not args.skip_uni2h:
        model_weights["uni2h"] = hashed_file_metadata(
            Path(args.uni2h_model_path) / "pytorch_model.bin"
        )

    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    )
    payload: dict[str, Any] = {
        "version": 1,
        "generation_protocol_sha256": generation_protocol["protocol_sha256"],
        "generation_completion_sha256": file_sha256(
            output_dir / "generation_complete.json"
        ),
        "pairs_manifest_sha256": file_sha256(output_dir / "pairs_manifest.csv"),
        "implementation_sha256": {
            name: file_sha256(path) for name, path in implementation_files.items()
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": installed_version("scipy"),
            "scikit_image": installed_version("scikit-image"),
            "lpips": installed_version("lpips"),
            "timm": installed_version("timm"),
            "device_type": device.type,
            "device_name": device_name,
            "cuda_runtime": torch.version.cuda,
        },
        "metric_batch_size": int(args.metric_batch_size),
        "skip_inception": bool(args.skip_inception),
        "skip_lpips": bool(args.skip_lpips),
        "skip_uni2h": bool(args.skip_uni2h),
        "lpips_net": args.lpips_net,
        "kid_subset_size": int(args.kid_subset_size),
        "kid_num_subsets": int(args.kid_num_subsets),
        "kid_seed": int(args.kid_seed),
        "model_weights": model_weights,
    }
    payload["metric_protocol_sha256"] = canonical_payload_sha256(payload)
    return payload


def metric_value_summary(
    rows: Sequence[Mapping[str, Any]], key: str
) -> dict[str, float | int | None]:
    return finite_summary(float(row[key]) for row in rows if key in row and row[key] != "")


def evaluate_saved_corpus(
    args: argparse.Namespace,
    dataset: CellImageGeneDataset,
    protocol: Mapping[str, Any],
    output_dir: Path,
    device: torch.device,
) -> None:
    if not generation_is_complete(
        args, dataset, protocol, output_dir, verify_contents=False
    ):
        raise RuntimeError(
            "The generated corpus has no valid completion marker or is missing PNGs. "
            "Rerun --stage generate with the identical generation protocol first."
        )
    (output_dir / "evaluation_summary.json").unlink(missing_ok=True)
    (output_dir / "metrics_complete.json").unlink(missing_ok=True)
    pair_manifest_rows = load_pairs_manifest(output_dir)
    generated_paths, generated_hashes, real_paths, real_hashes = validate_pairs_manifest(
        pair_manifest_rows,
        dataset,
        args.generation_seeds,
        output_dir,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.metric_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    inception, lpips_metric, uni2h = metric_models(args, device)
    metric_protocol = build_metric_protocol(args, protocol, device, output_dir)
    atomic_write_json(output_dir / "metric_protocol.json", metric_protocol)

    real_inception_batches: list[np.ndarray] = []
    generated_inception_batches: dict[int, list[np.ndarray]] = defaultdict(list)
    real_uni2h_batches: list[np.ndarray] = []
    generated_uni2h_batches: dict[int, list[np.ndarray]] = defaultdict(list)
    pair_metric_rows: list[dict[str, Any]] = []
    diversity_rows: list[dict[str, Any]] = []

    for batch in tqdm(loader, desc="Evaluating saved validation corpus"):
        cell_ids = [str(cell_id) for cell_id in batch["cell_id"]]
        for cell_id in cell_ids:
            actual_real_hash = file_sha256(real_paths[cell_id])
            if actual_real_hash != real_hashes[cell_id]:
                raise ValueError(
                    f"Real-image checksum mismatch for cell={cell_id}: "
                    f"{real_paths[cell_id]}"
                )
        real = quantize_unit_images(batch["image"][:, :3]).to(device)
        generated_by_seed = {
            int(seed): load_rgb_batch(
                [generated_paths[int(seed)][cell_id] for cell_id in cell_ids],
                [generated_hashes[int(seed)][cell_id] for cell_id in cell_ids],
                device,
            )
            for seed in args.generation_seeds
        }

        real_inception = None
        if inception is not None:
            real_inception = inception(real).detach().cpu().numpy()
            real_inception_batches.append(real_inception)
        real_uni2h = None
        if uni2h is not None:
            real_uni2h = uni2h(real).detach().cpu().numpy()
            real_uni2h_batches.append(real_uni2h)

        for seed in args.generation_seeds:
            seed = int(seed)
            generated = generated_by_seed[seed]
            pixel_metrics = paired_image_metrics(real, generated)
            generated_inception = None
            inception_distances = None
            if inception is not None and real_inception is not None:
                generated_inception = inception(generated).detach().cpu().numpy()
                generated_inception_batches[seed].append(generated_inception)
                inception_distances = paired_feature_l2(
                    real_inception, generated_inception
                )
            generated_uni2h = None
            uni2h_cosines = None
            if uni2h is not None and real_uni2h is not None:
                generated_uni2h = uni2h(generated).detach().cpu().numpy()
                generated_uni2h_batches[seed].append(generated_uni2h)
                uni2h_cosines = paired_feature_cosine(real_uni2h, generated_uni2h)
            paired_lpips = (
                lpips_metric(real, generated) if lpips_metric is not None else None
            )
            for index, cell_id in enumerate(cell_ids):
                row: dict[str, Any] = {
                    "cell_id": cell_id,
                    "generation_seed": seed,
                    "ssim": float(pixel_metrics["ssim"][index]),
                    "psnr": float(pixel_metrics["psnr"][index]),
                }
                if inception_distances is not None:
                    row["inception_featdist_l2"] = float(inception_distances[index])
                if uni2h_cosines is not None:
                    row["uni2h_paired_cosine"] = float(uni2h_cosines[index])
                if paired_lpips is not None:
                    row["paired_lpips_to_real"] = float(paired_lpips[index])
                pair_metric_rows.append(row)

        if len(args.generation_seeds) >= 2:
            lpips_pair_values: list[np.ndarray] = []
            ssim_pair_values: list[np.ndarray] = []
            psnr_pair_values: list[np.ndarray] = []
            seed_pairs = list(itertools.combinations(args.generation_seeds, 2))
            for first_seed, second_seed in seed_pairs:
                first_generated = generated_by_seed[int(first_seed)]
                second_generated = generated_by_seed[int(second_seed)]
                seed_pair_pixels = paired_image_metrics(
                    first_generated, second_generated
                )
                ssim_pair_values.append(seed_pair_pixels["ssim"])
                psnr_pair_values.append(seed_pair_pixels["psnr"])
                if lpips_metric is not None:
                    lpips_pair_values.append(
                        lpips_metric(
                            first_generated,
                            second_generated,
                        )
                    )
            stacked_ssim = np.stack(ssim_pair_values, axis=1)
            stacked_psnr = np.stack(psnr_pair_values, axis=1)
            stacked_lpips = (
                np.stack(lpips_pair_values, axis=1)
                if lpips_pair_values
                else None
            )
            for index, cell_id in enumerate(cell_ids):
                row = {
                    "cell_id": cell_id,
                    "generation_seed_pair_count": len(seed_pairs),
                    "same_rna_diversity_ssim_mean": float(
                        stacked_ssim[index].mean()
                    ),
                    "same_rna_diversity_ssim_std": (
                        float(stacked_ssim[index].std(ddof=1))
                        if stacked_ssim.shape[1] > 1
                        else 0.0
                    ),
                    "same_rna_diversity_psnr_mean": float(
                        stacked_psnr[index].mean()
                    ),
                    "same_rna_diversity_psnr_std": (
                        float(stacked_psnr[index].std(ddof=1))
                        if stacked_psnr.shape[1] > 1
                        else 0.0
                    ),
                }
                if stacked_lpips is not None:
                    row.update(
                        {
                            "same_rna_diversity_lpips_mean": float(
                                stacked_lpips[index].mean()
                            ),
                            "same_rna_diversity_lpips_std": (
                                float(stacked_lpips[index].std(ddof=1))
                                if stacked_lpips.shape[1] > 1
                                else 0.0
                            ),
                        }
                    )
                diversity_rows.append(row)

    write_csv(output_dir / "per_pair_metrics.csv", pair_metric_rows)
    if diversity_rows:
        write_csv(output_dir / "same_rna_diversity_metrics.csv", diversity_rows)

    real_inception_features = (
        np.concatenate(real_inception_batches, axis=0)
        if real_inception_batches
        else None
    )
    real_uni2h_features = (
        np.concatenate(real_uni2h_batches, axis=0) if real_uni2h_batches else None
    )
    per_seed_summary: dict[str, dict[str, Any]] = {}
    for seed in args.generation_seeds:
        seed = int(seed)
        seed_rows = [
            row for row in pair_metric_rows if int(row["generation_seed"]) == seed
        ]
        summary: dict[str, Any] = {
            "sample_count": len(seed_rows),
            "ssim": metric_value_summary(seed_rows, "ssim"),
            "psnr": metric_value_summary(seed_rows, "psnr"),
        }
        if real_inception_features is not None:
            generated_features = np.concatenate(
                generated_inception_batches[seed], axis=0
            )
            summary["inception_fid_global"] = frechet_distance_from_features(
                real_inception_features, generated_features
            )
            summary["inception_kid"] = kid_from_features(
                real_inception_features,
                generated_features,
                subset_size=args.kid_subset_size,
                num_subsets=args.kid_num_subsets,
                seed=args.kid_seed,
            )
            summary["inception_featdist_l2"] = metric_value_summary(
                seed_rows, "inception_featdist_l2"
            )
        if real_uni2h_features is not None:
            generated_features = np.concatenate(generated_uni2h_batches[seed], axis=0)
            summary["uni2h_fid_global"] = frechet_distance_from_features(
                real_uni2h_features, generated_features
            )
            summary["uni2h_kid"] = kid_from_features(
                real_uni2h_features,
                generated_features,
                subset_size=args.kid_subset_size,
                num_subsets=args.kid_num_subsets,
                seed=args.kid_seed,
            )
            summary["uni2h_paired_cosine"] = metric_value_summary(
                seed_rows, "uni2h_paired_cosine"
            )
        if lpips_metric is not None:
            summary["paired_lpips_to_real"] = metric_value_summary(
                seed_rows, "paired_lpips_to_real"
            )
        per_seed_summary[str(seed)] = summary

    distribution_keys = (
        "inception_fid_global",
        "uni2h_fid_global",
    )
    across_seed_summary = {
        key: finite_summary(
            summary[key]
            for summary in per_seed_summary.values()
            if key in summary
        )
        for key in distribution_keys
        if any(key in summary for summary in per_seed_summary.values())
    }
    summary_payload: dict[str, Any] = {
        "evaluation": "GeneFlowV2 guarded validation image quality",
        "protocol_sha256": protocol["protocol_sha256"],
        "generation_completion_sha256": metric_protocol[
            "generation_completion_sha256"
        ],
        "metric_protocol_sha256": metric_protocol["metric_protocol_sha256"],
        "split_manifest_sha256": protocol["split_manifest_sha256"],
        "checkpoint_sha256": protocol["checkpoint_sha256"],
        "sample_count": len(dataset),
        "generation_seeds": args.generation_seeds,
        "metric_batch_size": int(args.metric_batch_size),
        "metric_definitions": {
            "fid": "one global Frechet distance per generation seed; never batch averaged",
            "ssim_psnr": "paired real/generated RGB in [0,1] after 8-bit PNG quantization",
            "inception_featdist": "paired L2 in legacy Inception-v3 FC-2048 feature space",
            "paired_lpips": f"LPIPS-{args.lpips_net} between paired real/generated RGB",
            "same_rna_diversity": (
                "SSIM, PSNR, and LPIPS over all unordered generation-seed pairs "
                "for the same RNA"
            ),
            "uni2h_paired_cosine": (
                "paired cosine similarity of UNI2-h embeddings; this is not the "
                "legacy batch-wise 1-KS embedding-distribution score"
            ),
            "kid": "unbiased degree-3 polynomial MMD over deterministic subsets",
        },
        "metric_models": {
            "inception": None
            if args.skip_inception
            else "torchvision Inception-v3 IMAGENET1K_V1, FC replaced by identity",
            "lpips": (
                None
                if args.skip_lpips
                else (
                    f"lpips {metric_protocol['runtime']['lpips']}, "
                    f"{args.lpips_net} backbone"
                )
            ),
            "uni2h_path": None
            if args.skip_uni2h
            else str(Path(args.uni2h_model_path).resolve()),
        },
        "per_generation_seed": per_seed_summary,
        "across_generation_seeds": across_seed_summary,
        "same_rna_diversity": (
            None
            if not diversity_rows
            else {
                "cell_count": len(diversity_rows),
                "generation_seed_count": len(args.generation_seeds),
                "seed_pair_count_per_cell": int(
                    diversity_rows[0]["generation_seed_pair_count"]
                ),
                "ssim": metric_value_summary(
                    diversity_rows, "same_rna_diversity_ssim_mean"
                ),
                "psnr": metric_value_summary(
                    diversity_rows, "same_rna_diversity_psnr_mean"
                ),
                "lpips": (
                    metric_value_summary(
                        diversity_rows, "same_rna_diversity_lpips_mean"
                    )
                    if "same_rna_diversity_lpips_mean" in diversity_rows[0]
                    else None
                ),
            }
        ),
    }
    atomic_write_json(output_dir / "evaluation_summary.json", summary_payload)

    if args.save_embeddings:
        embedding_dir = output_dir / "embeddings"
        embedding_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            embedding_dir / "cell_ids.json",
            [str(cell_id) for cell_id in dataset.cell_ids],
        )
        if real_inception_features is not None:
            np.save(embedding_dir / "inception_real.npy", real_inception_features)
            for seed in args.generation_seeds:
                np.save(
                    embedding_dir / f"inception_generated_seed_{int(seed)}.npy",
                    np.concatenate(generated_inception_batches[int(seed)], axis=0),
                )
        if real_uni2h_features is not None:
            np.save(embedding_dir / "uni2h_real.npy", real_uni2h_features)
            for seed in args.generation_seeds:
                np.save(
                    embedding_dir / f"uni2h_generated_seed_{int(seed)}.npy",
                    np.concatenate(generated_uni2h_batches[int(seed)], axis=0),
                )

    metric_artifacts = {
        "metric_protocol.json": file_sha256(output_dir / "metric_protocol.json"),
        "per_pair_metrics.csv": file_sha256(output_dir / "per_pair_metrics.csv"),
        "evaluation_summary.json": file_sha256(
            output_dir / "evaluation_summary.json"
        ),
    }
    diversity_path = output_dir / "same_rna_diversity_metrics.csv"
    if diversity_path.is_file():
        metric_artifacts[diversity_path.name] = file_sha256(diversity_path)
    atomic_write_json(
        output_dir / "metrics_complete.json",
        {
            "generation_protocol_sha256": protocol["protocol_sha256"],
            "metric_protocol_sha256": metric_protocol["metric_protocol_sha256"],
            "artifacts_sha256": metric_artifacts,
            "complete": True,
        },
    )

    print(json.dumps(summary_payload, indent=2, allow_nan=False))


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = resolve_device(args)
    output_dir = Path(args.output_dir)
    dataset, _, protocol = prepare_dataset_and_protocol(args, device)
    protocol = ensure_protocol(output_dir, protocol, args.stage)
    atomic_write_json(
        output_dir / "evaluation_cell_ids.json",
        [str(cell_id) for cell_id in dataset.cell_ids],
    )

    if args.stage in {"generate", "all"}:
        generate_validation_corpus(args, dataset, protocol, output_dir, device)
    if args.stage in {"metrics", "all"}:
        evaluate_saved_corpus(args, dataset, protocol, output_dir, device)


if __name__ == "__main__":
    main()
