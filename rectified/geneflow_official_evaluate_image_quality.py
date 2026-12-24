#!/usr/bin/env python3
"""Evaluate the guarded-spatial official GeneFlow retraining.

The saved-corpus and metric implementation is shared with the GeneFlowV2
image-quality evaluator.  This entry point changes only the model-specific
parts: it validates and loads the official ``RNAtoHnEModel`` checkpoint and
adapts its conditional forward method to the shared, corrected ODE solver.
"""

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
TRAINING_VARIANT = "official_training_with_guarded_spatial_split"
METHOD_NAME = "GeneFlow-Spatial-Reproduction"


def strip_module_prefix(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state.items()
    }


def official_run_root(model_path: str | Path) -> Path:
    checkpoint_path = Path(model_path).resolve()
    if checkpoint_path.parent.name != "checkpoints":
        raise ValueError(
            "Official GeneFlow checkpoint must be inside RUN_ROOT/checkpoints so "
            "the sibling training_config.json can be authenticated"
        )
    return checkpoint_path.parent.parent


def read_training_config(model_path: str | Path) -> tuple[Path, dict[str, Any]]:
    path = official_run_root(model_path) / "training_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing official training provenance: {path}")
    with path.open() as handle:
        payload = json.load(handle)
    if payload.get("method") != "GeneFlow":
        raise ValueError("training_config.json is not a GeneFlow run")
    if payload.get("training_variant") != TRAINING_VARIANT:
        raise ValueError(
            "training_config.json is not the official guarded-spatial reproduction"
        )
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict) or arguments.get("model_type") != "single":
        raise ValueError("Official image-quality evaluation requires model_type=single")
    return path, payload


def checkpoint_payload(model_path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("Official GeneFlow checkpoint must be a dictionary")
    raw_state = checkpoint.get("model_state_dict")
    if not isinstance(raw_state, dict) or not raw_state:
        raise ValueError("Official checkpoint is missing model_state_dict")
    state = strip_module_prefix(raw_state)
    if not any(key.startswith("rna_encoder.") for key in state):
        raise ValueError("Checkpoint has no official GeneFlow RNA encoder weights")
    if not any(key.startswith("unet.") for key in state):
        raise ValueError("Checkpoint has no official GeneFlow UNet weights")
    if checkpoint.get("data_split") != "guarded_spatial_manifest":
        raise ValueError("Checkpoint was not trained with a guarded spatial manifest")
    if checkpoint.get("split_strategy") != "spatial_contiguous_holdout_with_guard_band":
        raise ValueError("Checkpoint split strategy is not guarded spatial holdout")
    if int(checkpoint.get("split_overlap_audit", -1)) != 0:
        raise ValueError("Checkpoint does not certify zero train/validation overlap")
    if not np.isclose(
        float(checkpoint.get("val_loss", np.nan)),
        float(checkpoint.get("best_val_loss", np.nan)),
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError("Requested checkpoint is not its recorded best validation point")
    return checkpoint, state


def same_resolved_path(first: Any, second: Any) -> bool:
    if first is None or second is None:
        return first is None and second is None
    return Path(str(first)).resolve() == Path(str(second)).resolve()


def validate_training_arguments(
    args: Any,
    training_arguments: Mapping[str, Any],
) -> None:
    path_fields = ("adata", "image_paths", "split_manifest")
    for field in path_fields:
        if not same_resolved_path(getattr(args, field), training_arguments.get(field)):
            raise ValueError(
                f"Evaluation {field} differs from the official training configuration"
            )

    preprocessing_fields = (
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
    for field in preprocessing_fields:
        trained_value = training_arguments.get(field)
        evaluation_value = getattr(args, field)
        if field in {"gene_symbols", "missing_gene_symbols"}:
            matches = same_resolved_path(evaluation_value, trained_value)
        elif isinstance(trained_value, float) or isinstance(evaluation_value, float):
            try:
                matches = bool(
                    np.isclose(
                        float(evaluation_value),
                        float(trained_value),
                        equal_nan=True,
                    )
                )
            except (TypeError, ValueError):
                matches = evaluation_value == trained_value
        else:
            matches = evaluation_value == trained_value
        if not matches:
            raise ValueError(
                f"Evaluation preprocessing field {field!r} differs from training: "
                f"{evaluation_value!r} != {trained_value!r}"
            )


def official_model_config(
    training_arguments: Mapping[str, Any],
    rna_dim: int,
) -> dict[str, Any]:
    return {
        "rna_dim": int(rna_dim),
        "img_channels": int(training_arguments["img_channels"]),
        "img_size": int(training_arguments["img_size"]),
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
        "concat_mask": bool(training_arguments.get("concat_mask", False)),
        "relation_rank": int(training_arguments.get("relation_rank", 50)),
        "use_gene_attention": bool(training_arguments.get("use_gene_attention", True)),
        "use_multi_head_attention": bool(
            training_arguments.get("use_multi_head_attention", True)
        ),
        "use_feature_gating": bool(
            training_arguments.get("use_feature_gating", True)
        ),
        "use_residual_blocks": bool(
            training_arguments.get("use_residual_blocks", True)
        ),
        "use_layer_norm": bool(training_arguments.get("use_layer_norm", True)),
        "use_gene_relations": bool(
            training_arguments.get("use_gene_relations", True)
        ),
    }


def checkpoint_gene_dimension(state: Mapping[str, torch.Tensor]) -> int | None:
    attention = state.get("rna_encoder.gene_attention")
    if torch.is_tensor(attention) and attention.ndim == 1:
        return int(attention.shape[0])
    relation_input = state.get("rna_encoder.gene_relation_net_base.0.weight")
    if torch.is_tensor(relation_input) and relation_input.ndim == 2:
        return int(relation_input.shape[1])
    return None


class OfficialGeneFlowAdapter(torch.nn.Module):
    """Expose the conditional-only official model to the shared solver API."""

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
            raise ValueError("Official GeneFlow is conditional-only and has no CFG branch")
        return self.model(state, time, expression, gene_mask)


def load_official_model(
    model_path: str | Path,
    model_config: Mapping[str, Any],
    device: torch.device,
) -> OfficialGeneFlowAdapter:
    checkpoint, state = checkpoint_payload(model_path)
    del checkpoint
    model = RNAtoHnEModel(**dict(model_config))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "Official GeneFlow weights do not match the architecture reconstructed "
            "from training_config.json and the current AnnData gene dimension"
        ) from error
    del state
    return OfficialGeneFlowAdapter(model).to(device).eval()


def prepare_dataset_and_protocol(
    args: Any,
    device: torch.device,
) -> tuple[CellImageGeneDataset, dict[str, Any], dict[str, Any]]:
    training_config_path, training_config = read_training_config(args.model_path)
    training_arguments = training_config["arguments"]
    validate_training_arguments(args, training_arguments)
    checkpoint, state = checkpoint_payload(args.model_path)

    expr_df, missing_gene_symbols = parse_adata(args)
    expr_df.index = expr_df.index.astype(str)
    gene_names = [str(gene) for gene in expr_df.columns]
    if not gene_names:
        raise ValueError("The training AnnData produced no evaluation genes")
    saved_gene_dimension = checkpoint_gene_dimension(state)
    if saved_gene_dimension is None:
        raise ValueError("Could not infer the RNA input dimension from the checkpoint")
    if saved_gene_dimension != len(gene_names):
        raise ValueError(
            "Current AnnData gene dimension differs from the trained model: "
            f"{len(gene_names)} != {saved_gene_dimension}"
        )
    del state
    config = official_model_config(training_arguments, len(gene_names))

    dataset = CellImageGeneDataset(
        expr_df,
        shared.load_image_paths(args.image_paths),
        img_size=int(config["img_size"]),
        img_channels=int(config["img_channels"]),
        transform=transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(
                    (int(config["img_size"]), int(config["img_size"])),
                    antialias=True,
                ),
            ]
        ),
        missing_gene_symbols=missing_gene_symbols,
        normalize_aux=args.normalize_aux,
        strict_images=True,
    )
    split = load_split_manifest(args.split_manifest, dataset.cell_ids)
    split_hashes = {
        "checkpoint": checkpoint.get("split_manifest_sha256"),
        "training_config": training_config.get("split_metadata", {}).get(
            "split_manifest_sha256"
        ),
        "evaluation_manifest": split["manifest_sha256"],
    }
    if len(set(split_hashes.values())) != 1:
        raise ValueError(f"Guarded split SHA256 mismatch: {split_hashes}")
    if split.get("strategy") != "spatial_contiguous_holdout_with_guard_band":
        raise ValueError("Image-quality evaluation requires a guarded spatial split")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("Guarded split audit is not zero")
    if float(split.get("patch_size_pixels", 0.0)) < float(config["img_size"]):
        raise ValueError("Split guard width is smaller than the evaluated crop width")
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
        "shared_corpus_and_metrics": Path(shared.__file__).resolve(),
        "evaluation_utils": project_root / "src" / "generation_evaluation.py",
        "official_model": project_root / "src" / "single_model.py",
        "official_unet": project_root / "src" / "unet.py",
        "dataset": project_root / "src" / "dataset.py",
        "spatial_split": project_root / "src" / "spatial_split.py",
        "adata_parser": project_root / "src" / "utils.py",
    }
    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    )
    protocol: dict[str, Any] = {
        "version": PROTOCOL_VERSION,
        "evaluation_utils_version": EVALUATION_UTILS_VERSION,
        "method": METHOD_NAME,
        "checkpoint_path": str(Path(args.model_path).resolve()),
        "checkpoint_sha256": file_sha256(args.model_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)) + 1,
        "checkpoint_validation_loss": float(checkpoint["val_loss"]),
        "weights": "model_state_dict (no EMA)",
        "training_config_path": str(training_config_path.resolve()),
        "training_config_sha256": file_sha256(training_config_path),
        "model_config": config,
        "implementation_sha256": {
            name: file_sha256(path) for name, path in implementation_files.items()
        },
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
        "gene_count": len(gene_names),
        "gene_names_source": (
            "reconstructed from the training AnnData with identical parse arguments; "
            "the legacy checkpoint does not store gene names"
        ),
        "gene_names_sha256": canonical_payload_sha256({"genes": gene_names}),
        "image_size": int(config["img_size"]),
        "image_channels": int(config["img_channels"]),
        "metric_image_channels": "RGB channels 0:3 only",
        "image_storage": "lossless 8-bit PNG; metrics use stored quantized RGB",
        "stain_normalization": False,
        "save_aux": bool(args.save_aux),
        "data_preprocessing": {
            "layer": args.layer,
            "gene_symbols": args.gene_symbols,
            "missing_gene_symbols": args.missing_gene_symbols,
            "concat_mask": bool(args.concat_mask),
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
        "guidance_scale": 1.0,
        "conditioning": {
            "mode": "conditional-only official GeneFlow forward",
            "cfg_supported": False,
        },
        "dopri5": {
            "implementation": (
                "shared validated per-sample Dormand-Prince 5(4): embedded error, "
                "adaptive accept/reject, and mandatory final_time=1"
            ),
            "batch_note": "error control and accept/reject are independent per sample",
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
    protocol["generation_request_sha256"] = canonical_payload_sha256(request_payload)
    protocol["protocol_sha256"] = canonical_payload_sha256(protocol)
    return dataset, split, protocol


def correct_summary_label(output_dir: Path) -> None:
    summary_path = output_dir / "evaluation_summary.json"
    with summary_path.open() as handle:
        summary = json.load(handle)
    summary["evaluation"] = "GeneFlow-Spatial-Reproduction guarded validation image quality"
    summary["generator"] = {
        "family": "official GeneFlow RNAtoHnEModel",
        "conditioning": "conditional-only (no CFG branch)",
        "weights": "best validation-loss model_state_dict (no EMA)",
    }
    shared.atomic_write_json(summary_path, summary)

    completion_path = output_dir / "metrics_complete.json"
    with completion_path.open() as handle:
        completion = json.load(handle)
    completion["artifacts_sha256"]["evaluation_summary.json"] = file_sha256(
        summary_path
    )
    shared.atomic_write_json(completion_path, completion)


def main() -> None:
    args = shared.parse_args()
    shared.validate_args(args)
    if not np.isclose(float(args.guidance_scale), 1.0):
        raise ValueError("Official GeneFlow has no CFG; guidance_scale must equal 1.0")
    device = shared.resolve_device(args)
    output_dir = Path(args.output_dir)
    dataset, _, protocol = prepare_dataset_and_protocol(args, device)
    protocol = shared.ensure_protocol(output_dir, protocol, args.stage)
    shared.atomic_write_json(
        output_dir / "evaluation_cell_ids.json",
        [str(cell_id) for cell_id in dataset.cell_ids],
    )

    if args.stage in {"generate", "all"}:
        model_config = dict(protocol["model_config"])
        shared.load_v2_model = lambda path, target_device: load_official_model(
            path, model_config, target_device
        )
        shared.generate_validation_corpus(
            args, dataset, protocol, output_dir, device
        )
    if args.stage in {"metrics", "all"}:
        shared.evaluate_saved_corpus(args, dataset, protocol, output_dir, device)
        correct_summary_label(output_dir)


if __name__ == "__main__":
    main()
