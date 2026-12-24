#!/usr/bin/env python3
"""Guarded image-quality evaluation for the official-arch/V2-hparams baseline."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torchvision
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rectified import geneflowv2_evaluate_image_quality as shared
from rectified.geneflow_official_evaluate_image_quality import (
    same_resolved_path,
    strip_module_prefix,
)
from rectified.train_geneflow_matched_baseline import normalize_config_value
from rectified.train_geneflow_official_arch_v2_hparams import (
    ARCHITECTURE,
    METHOD,
    TRAINING_VARIANT,
)
from src.dataset import CellImageGeneDataset
from src.generation_evaluation import (
    EVALUATION_UTILS_VERSION,
    canonical_payload_sha256,
    deterministic_subset,
    file_sha256,
    validate_protocol_payload,
)
from src.single_model import RNAtoHnEModel
from src.spatial_split import cell_id_sha256, dataset_view, load_split_manifest
from src.utils import parse_adata


PROTOCOL_VERSION = 1
METHOD_NAME = "GeneFlow-OfficialArch-V2Hparams"


def run_root(model_path: str | Path) -> Path:
    path = Path(model_path).resolve()
    if path.parent.name != "checkpoints":
        raise ValueError("Checkpoint must be inside RUN_ROOT/checkpoints")
    return path.parent.parent


def read_provenance(model_path: str | Path) -> tuple[Path, dict[str, Any], Path, dict[str, Any]]:
    root = run_root(model_path)
    config_path = root / "training_config.json"
    marker_path = root / "BASELINE_RUN.json"
    for path in (config_path, marker_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing training provenance: {path}")
    config = json.loads(config_path.read_text())
    marker = json.loads(marker_path.read_text())
    for name, payload in (("training_config.json", config), ("BASELINE_RUN.json", marker)):
        if payload.get("method") != METHOD:
            raise ValueError(f"{name} has the wrong method")
        if payload.get("architecture") != ARCHITECTURE:
            raise ValueError(f"{name} has the wrong architecture")
        if payload.get("training_variant") != TRAINING_VARIANT:
            raise ValueError(f"{name} has the wrong training variant")
    if config.get("split_manifest_sha256") != marker.get("split_manifest_sha256"):
        raise ValueError("Training config and marker use different splits")
    return config_path, config, marker_path, marker


def checkpoint_payload(model_path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary")
    if checkpoint.get("method") != METHOD:
        raise ValueError("Checkpoint is not the official-arch/V2-hparams baseline")
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Checkpoint architecture is incompatible")
    if checkpoint.get("training_variant") != TRAINING_VARIANT:
        raise ValueError("Checkpoint training variant is incompatible")
    objective = checkpoint.get("objective", {})
    if objective.get("condition_dropout") is not False:
        raise ValueError("Checkpoint does not certify condition dropout as disabled")
    if objective.get("condition_ranking") is not False:
        raise ValueError("Checkpoint does not certify condition ranking as disabled")
    raw_state = checkpoint.get("ema_model_state_dict")
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError("Checkpoint is missing EMA weights")
    state = strip_module_prefix(raw_state)
    if not any(key.startswith("rna_encoder.") for key in state):
        raise ValueError("Checkpoint is missing RNA encoder weights")
    if not any(key.startswith("unet.") for key in state):
        raise ValueError("Checkpoint is missing UNet weights")
    validation = checkpoint.get("metrics", {}).get("val", {})
    if not np.isclose(
        float(validation.get("loss", np.nan)),
        float(checkpoint.get("best_val_loss", np.nan)),
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError("Requested checkpoint is not its recorded best validation point")
    return checkpoint, state


def validate_training_arguments(args: Any, trained: Mapping[str, Any]) -> None:
    for field in ("adata", "image_paths", "split_manifest"):
        if not same_resolved_path(getattr(args, field), trained.get(field)):
            raise ValueError(f"Evaluation {field} differs from training")
    for field in (
        "layer", "gene_symbols", "missing_gene_symbols", "concat_mask",
        "cell_type", "exclude_cell_type", "cell_type_label", "min_total_counts",
        "max_total_counts", "min_total_pct", "max_total_pct", "nsamples_test",
        "normalize_aux",
    ):
        current = getattr(args, field)
        saved = trained.get(field)
        if field in {"gene_symbols", "missing_gene_symbols"}:
            matches = same_resolved_path(current, saved)
        elif isinstance(current, float) or isinstance(saved, float):
            try:
                matches = bool(np.isclose(float(current), float(saved), equal_nan=True))
            except (TypeError, ValueError):
                matches = current == saved
        else:
            matches = normalize_config_value(current) == normalize_config_value(saved)
        if not matches:
            raise ValueError(f"Evaluation preprocessing {field} differs from training")


class ConditionalGeneFlowAdapter(torch.nn.Module):
    def __init__(self, model: RNAtoHnEModel):
        super().__init__()
        self.model = model
        self.img_channels = model.img_channels
        self.img_size = model.img_size

    def forward_with_cfg(
        self,
        state: torch.Tensor,
        time: torch.Tensor,
        expression: torch.Tensor,
        gene_mask: torch.Tensor | None,
        guidance_scale: float,
    ) -> torch.Tensor:
        if not np.isclose(float(guidance_scale), 1.0):
            raise ValueError("This baseline is conditional-only; guidance_scale must be 1")
        return self.model(state, time, expression, gene_mask)


def load_model(
    model_path: str | Path,
    model_config: Mapping[str, Any],
    device: torch.device,
) -> ConditionalGeneFlowAdapter:
    checkpoint, state = checkpoint_payload(model_path)
    if normalize_config_value(checkpoint.get("model_config")) != normalize_config_value(model_config):
        raise ValueError("Checkpoint model configuration changed during evaluation")
    model = RNAtoHnEModel(**dict(model_config))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError("EMA weights do not match the saved official architecture") from error
    return ConditionalGeneFlowAdapter(model).to(device).eval()


def prepare_dataset_and_protocol(
    args: Any,
    device: torch.device,
) -> tuple[CellImageGeneDataset, dict[str, Any], dict[str, Any]]:
    config_path, run_config, marker_path, marker = read_provenance(args.model_path)
    checkpoint, _ = checkpoint_payload(args.model_path)
    training_arguments = checkpoint.get("training_config")
    if not isinstance(training_arguments, dict):
        raise ValueError("Checkpoint is missing training arguments")
    validate_training_arguments(args, training_arguments)
    if normalize_config_value(run_config.get("args")) != normalize_config_value(training_arguments):
        raise ValueError("Checkpoint and training_config.json arguments differ")
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("Checkpoint is missing model_config")
    if normalize_config_value(run_config.get("model_config")) != normalize_config_value(model_config):
        raise ValueError("Checkpoint and training_config.json model settings differ")
    if tuple(model_config.get("channel_mult", ())) != (1, 2, 2, 2):
        raise ValueError("Evaluation requires the official four-level GeneFlow UNet")
    if not np.isclose(float(model_config.get("dropout", np.nan)), 0.1):
        raise ValueError("Evaluation requires official GeneFlow dropout=0.1")

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    gene_names = [str(name) for name in expr_df.columns]
    if gene_names != [str(name) for name in checkpoint.get("gene_names", [])]:
        raise ValueError("Evaluation gene order differs from training")
    if int(model_config["rna_dim"]) != len(gene_names):
        raise ValueError("RNA dimension differs from saved gene order")

    dataset = CellImageGeneDataset(
        expr_df,
        shared.load_image_paths(args.image_paths),
        img_size=int(model_config["img_size"]),
        img_channels=int(model_config["img_channels"]),
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((int(model_config["img_size"]), int(model_config["img_size"])), antialias=True),
        ]),
        missing_gene_symbols=missing_gene_symbols,
        normalize_aux=args.normalize_aux,
        strict_images=True,
    )
    split = load_split_manifest(args.split_manifest, dataset.cell_ids)
    split_hashes = {
        checkpoint.get("split_manifest_sha256"),
        run_config.get("split_manifest_sha256"),
        marker.get("split_manifest_sha256"),
        split.get("manifest_sha256"),
    }
    if len(split_hashes) != 1:
        raise ValueError(f"Guarded split SHA256 mismatch: {split_hashes}")
    if split.get("strategy") != "spatial_contiguous_holdout_with_guard_band":
        raise ValueError("A guarded spatial split is required")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("Guarded split overlap audit is not zero")
    if float(split.get("patch_size_pixels", 0.0)) < float(model_config["img_size"]):
        raise ValueError("Split guard width is smaller than the crop width")
    evaluation_ids = deterministic_subset(split["val_cell_ids"], args.max_samples, args.selection_seed)
    if args.stage in {"metrics", "all"} and len(evaluation_ids) < 2 and (not args.skip_inception or not args.skip_uni2h):
        raise ValueError("The selected cell set is too small for FID/KID")
    dataset = dataset_view(dataset, evaluation_ids)

    project_root = Path(__file__).resolve().parents[1]
    implementation_files = {
        "evaluator": Path(__file__).resolve(),
        "shared_corpus_and_metrics": Path(shared.__file__).resolve(),
        "trainer": project_root / "rectified" / "train_geneflow_official_arch_v2_hparams.py",
        "official_model": project_root / "src" / "single_model.py",
        "official_unet": project_root / "src" / "unet.py",
        "official_flow": project_root / "rectified" / "rectified_flow.py",
        "evaluation_utils": project_root / "src" / "generation_evaluation.py",
        "dataset": project_root / "src" / "dataset.py",
        "spatial_split": project_root / "src" / "spatial_split.py",
        "adata_parser": project_root / "src" / "utils.py",
    }
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    validation = checkpoint["metrics"]["val"]
    protocol: dict[str, Any] = {
        "version": PROTOCOL_VERSION,
        "evaluation_utils_version": EVALUATION_UTILS_VERSION,
        "method": METHOD_NAME,
        "checkpoint_method": METHOD,
        "checkpoint_architecture": ARCHITECTURE,
        "checkpoint_path": str(Path(args.model_path).resolve()),
        "checkpoint_sha256": file_sha256(args.model_path),
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_validation_selection_score": float(validation["loss"]),
        "checkpoint_validation_flow_loss": float(validation["velocity_mse"]),
        "weights": "ema_model_state_dict",
        "training_config_path": str(config_path.resolve()),
        "training_config_sha256": file_sha256(config_path),
        "baseline_marker_path": str(marker_path.resolve()),
        "baseline_marker_sha256": file_sha256(marker_path),
        "reference_v2_checkpoint": checkpoint.get("reference_v2_checkpoint"),
        "reference_v2_config": checkpoint.get("reference_v2_config"),
        "model_config": dict(model_config),
        "implementation_sha256": {name: file_sha256(path) for name, path in implementation_files.items()},
        "runtime": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "device_type": device.type, "device_name": device_name,
            "cuda_runtime": torch.version.cuda, "generation_dtype": "float32",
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
            "max_samples": int(args.max_samples), "selection_seed": int(args.selection_seed),
            "rule": "sha256(seed, cell_id), then canonical cell-ID order",
        },
        "gene_count": len(gene_names),
        "gene_names_sha256": canonical_payload_sha256({"genes": gene_names}),
        "image_size": int(model_config["img_size"]),
        "image_channels": int(model_config["img_channels"]),
        "metric_image_channels": "RGB channels 0:3 only",
        "image_storage": "lossless 8-bit PNG; metrics use stored quantized RGB",
        "stain_normalization": False,
        "save_aux": bool(args.save_aux),
        "data_preprocessing": {
            "layer": args.layer, "gene_symbols": args.gene_symbols,
            "missing_gene_symbols": args.missing_gene_symbols,
            "concat_mask": bool(args.concat_mask), "cell_type": args.cell_type,
            "exclude_cell_type": args.exclude_cell_type,
            "cell_type_label": args.cell_type_label,
            "min_total_counts": int(args.min_total_counts),
            "max_total_counts": None if not np.isfinite(args.max_total_counts) else float(args.max_total_counts),
            "min_total_pct": float(args.min_total_pct), "max_total_pct": float(args.max_total_pct),
            "nsamples_test": int(args.nsamples_test), "normalize_aux": bool(args.normalize_aux),
        },
        "generation_seeds": args.generation_seeds,
        "noise_rule": "independent CPU torch.Generator seed = sha256(base_seed, cell_id)",
        "solver": args.solver,
        "generation_steps": int(args.gen_steps),
        "generation_batch_size": int(args.batch_size),
        "guidance_scale": float(args.guidance_scale),
        "conditioning": {"mode": "official GeneFlow conditional-only", "cfg_supported": False},
        "dopri5": {
            "implementation": "shared validated per-sample Dormand-Prince 5(4): embedded error, adaptive accept/reject, and mandatory final_time=1",
            "batch_note": "error control and accept/reject are independent per sample",
            "initial_dt": float(args.dopri5_initial_dt), "rtol": float(args.dopri5_rtol),
            "atol": float(args.dopri5_atol),
        },
    }
    validate_protocol_payload(protocol)
    request = {key: value for key, value in protocol.items() if key not in {"implementation_sha256", "runtime"}}
    protocol["generation_request_sha256"] = canonical_payload_sha256(request)
    protocol["protocol_sha256"] = canonical_payload_sha256(protocol)
    return dataset, split, protocol


def correct_summary_label(output_dir: Path) -> None:
    summary_path = output_dir / "evaluation_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["evaluation"] = "GeneFlow official architecture/loss with GeneFlowV2 hyperparameters guarded validation image quality"
    summary["generator"] = {
        "family": "official GeneFlow RNAtoHnEModel and four-level UNet",
        "training_protocol": "official flow/loss with GeneFlowV2 hyperparameters",
        "conditioning": "conditional-only; no condition dropout or ranking",
        "weights": "best official-loss EMA",
    }
    shared.atomic_write_json(summary_path, summary)
    completion_path = output_dir / "metrics_complete.json"
    completion = json.loads(completion_path.read_text())
    completion["artifacts_sha256"]["evaluation_summary.json"] = file_sha256(summary_path)
    shared.atomic_write_json(completion_path, completion)


def main() -> None:
    args = shared.parse_args()
    shared.validate_args(args)
    if not np.isclose(float(args.guidance_scale), 1.0):
        raise ValueError("This baseline requires --guidance_scale 1.0")
    device = shared.resolve_device(args)
    output_dir = Path(args.output_dir)
    dataset, _, protocol = prepare_dataset_and_protocol(args, device)
    protocol = shared.ensure_protocol(output_dir, protocol, args.stage)
    shared.atomic_write_json(output_dir / "evaluation_cell_ids.json", [str(cell_id) for cell_id in dataset.cell_ids])
    if args.stage in {"generate", "all"}:
        model_config = dict(protocol["model_config"])
        shared.load_v2_model = lambda path, target_device: load_model(path, model_config, target_device)
        shared.generate_validation_corpus(args, dataset, protocol, output_dir, device)
    if args.stage in {"metrics", "all"}:
        shared.evaluate_saved_corpus(args, dataset, protocol, output_dir, device)
        correct_summary_label(output_dir)


if __name__ == "__main__":
    main()
