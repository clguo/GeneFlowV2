#!/usr/bin/env python3
"""Authenticate checkpoints used by the isolated five-model evaluation suite.

The standard GeneFlowV2 evaluator can strict-load all three GeneFlowV2 architectures,
but a ``method=GeneFlowV2`` checkpoint alone does not identify an ablation and
does not prove that training finished.  This module adds those two checks while
leaving the established generation and metric implementation untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geneflowv2_model import GENEFLOWV2_ARCHITECTURE, checkpoint_method
from eval.five_model_suite import C1_SPLIT_SHA256


V2_VARIANTS = ("full_v2", "all_observed", "no_ranking")
FROZEN_V2_EPOCHS = 50
FROZEN_V2_PATIENCE = 15
REPORT_METHODS = {
    "full_v2": "GeneFlowV2",
    "all_observed": "GeneFlowV2-AllObserved",
    "no_ranking": "GeneFlowV2-NoRanking",
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return payload


def normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): normalized(current) for key, current in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized(current) for current in value]
    return value


def normalized_model_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    # Full GeneFlowV2 checkpoints predating the explicit routing CLI used these exact
    # defaults.  Normalizing metadata does not alter the loaded model state.
    config.setdefault("routing_mode", "hard")
    config.setdefault("soft_routing_temperature", 1.0)
    return normalized(config)


def load_v2_checkpoint(path: Path, role: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"GeneFlowV2 {role} checkpoint is not a dictionary: {path}")
    if checkpoint_method(checkpoint) != "GeneFlowV2":
        raise ValueError(f"GeneFlowV2 {role} checkpoint has the wrong method: {path}")
    if checkpoint.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError(f"GeneFlowV2 {role} checkpoint has an incompatible architecture")
    state = checkpoint.get("ema_model_state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"GeneFlowV2 {role} checkpoint has no EMA weights")
    for field in (
        "epoch",
        "model_config",
        "training_config",
        "gene_names",
        "split_manifest_sha256",
        "best_selection_score",
    ):
        if field not in checkpoint:
            raise ValueError(f"GeneFlowV2 {role} checkpoint is missing {field}")
    return checkpoint


def assert_close(first: Any, second: Any, context: str) -> None:
    if not math.isclose(float(first), float(second), rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{context} differs: {first!r} != {second!r}")


def validate_variant_contract(
    expected_variant: str,
    config_args: Mapping[str, Any],
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    split_manifest_sha256: str,
) -> dict[str, Any]:
    routing_mode = str(model_config.get("routing_mode", "hard"))
    condition_weight = float(training_config.get("condition_ranking_weight", 0.0))
    selection_weight = float(training_config.get("selection_ranking_weight", 0.0))
    recorded_ablation = config_args.get("ablation_variant")
    reference_config = config_args.get("reference_v2_config")

    reference_metadata: dict[str, Any] = {
        "reference_v2_config": None,
        "reference_v2_config_sha256": None,
    }
    if expected_variant == "full_v2":
        if recorded_ablation not in (None, "") or reference_config not in (None, ""):
            raise ValueError("Full GeneFlowV2 config unexpectedly declares an ablation reference")
        if routing_mode != "hard" or condition_weight <= 0 or selection_weight <= 0:
            raise ValueError(
                "Full GeneFlowV2 requires hard routing and positive training/selection "
                "ranking weights"
            )
    elif expected_variant == "all_observed":
        if recorded_ablation != "all_observed" or routing_mode != "all_observed":
            raise ValueError("All-observed checkpoint does not declare all_observed routing")
        if condition_weight <= 0 or selection_weight <= 0:
            raise ValueError("All-observed must retain both positive ranking weights")
    elif expected_variant == "no_ranking":
        if recorded_ablation != "no_ranking" or routing_mode != "hard":
            raise ValueError("No-ranking checkpoint does not declare the matched hard route")
        if condition_weight != 0.0 or selection_weight != 0.0:
            raise ValueError("No-ranking requires both ranking weights to equal zero")
    else:  # pragma: no cover - argparse and the public API guard this.
        raise ValueError(f"Unknown GeneFlowV2 variant: {expected_variant}")

    if expected_variant != "full_v2":
        if not reference_config:
            raise ValueError(f"{expected_variant} has no Full GeneFlowV2 reference config")
        reference_path = Path(str(reference_config)).resolve()
        reference = read_json(reference_path)
        if reference.get("architecture") != GENEFLOWV2_ARCHITECTURE:
            raise ValueError("Ablation reference is not a compatible Full GeneFlowV2 config")
        if reference.get("split_manifest", {}).get("sha256") != split_manifest_sha256:
            raise ValueError("Ablation reference and current run use different splits")
        reference_model = normalized_model_config(reference.get("model_config", {}))
        reference_training = normalized(reference.get("training_config", {}))
        if reference_model.get("routing_mode") != "hard":
            raise ValueError("Ablation reference is not the hard-routed Full GeneFlowV2")
        if (
            float(reference_training.get("condition_ranking_weight", 0.0)) <= 0.0
            or float(reference_training.get("selection_ranking_weight", 0.0)) <= 0.0
        ):
            raise ValueError("Ablation reference is not the ranked Full GeneFlowV2")
        expected_model = dict(reference_model)
        expected_training = dict(reference_training)
        if expected_variant == "all_observed":
            expected_model["routing_mode"] = "all_observed"
        else:
            expected_training["condition_ranking_weight"] = 0.0
            expected_training["selection_ranking_weight"] = 0.0
        if normalized(model_config) != normalized(expected_model):
            raise ValueError(
                f"{expected_variant} model config differs from Full GeneFlowV2 beyond its "
                "declared ablation"
            )
        if normalized(training_config) != normalized(expected_training):
            raise ValueError(
                f"{expected_variant} training config differs from Full GeneFlowV2 beyond "
                "its declared ablation"
            )

        ignored_arg_keys = {
            "adata",
            "image_paths",
            "output_dir",
            "split_manifest",
            "resume_from",
            "reference_v2_config",
            "ablation_variant",
            "routing_mode",
            "condition_ranking_weight",
            "selection_ranking_weight",
        }
        reference_args = reference.get("args", {})
        if not isinstance(reference_args, Mapping):
            raise ValueError("Ablation Full GeneFlowV2 reference has no argument provenance")
        mismatches = []
        for key, reference_value in sorted(reference_args.items()):
            if key in ignored_arg_keys or key not in config_args:
                continue
            current_value = config_args[key]
            if normalized(reference_value) != normalized(current_value):
                mismatches.append(
                    f"{key}: reference={reference_value!r}, current={current_value!r}"
                )
        if mismatches:
            raise ValueError(
                f"{expected_variant} run differs from Full GeneFlowV2 beyond the declared "
                "ablation: " + "; ".join(mismatches[:20])
            )
        reference_metadata = {
            "reference_v2_config": str(reference_path),
            "reference_v2_config_sha256": file_sha256(reference_path),
        }

    return {
        "routing_mode": routing_mode,
        "condition_ranking_weight": condition_weight,
        "selection_ranking_weight": selection_weight,
        "recorded_ablation_variant": recorded_ablation,
        **reference_metadata,
    }


def validate_ema_state_layout(
    best_state: Mapping[str, Any], latest_state: Mapping[str, Any]
) -> None:
    best_keys = {str(key) for key in best_state}
    latest_keys = {str(key) for key in latest_state}
    if best_keys != latest_keys:
        raise ValueError("GeneFlowV2 best/latest EMA state-dict keys differ")
    normalized_keys = {key.removeprefix("module.") for key in best_keys}
    if not any(key.startswith("rna_encoder.") for key in normalized_keys):
        raise ValueError("GeneFlowV2 EMA state has no RNA encoder weights")
    if not any(key.startswith("unet.") for key in normalized_keys):
        raise ValueError("GeneFlowV2 EMA state has no UNet weights")
    for key in best_state:
        first = best_state[key]
        second = latest_state[key]
        if not torch.is_tensor(first) or not torch.is_tensor(second):
            raise TypeError(f"GeneFlowV2 EMA state value is not a tensor: {key}")
        if first.shape != second.shape or first.dtype != second.dtype:
            raise ValueError(f"GeneFlowV2 best/latest EMA tensor layout differs: {key}")


def validate_v2_ready(
    model_path: str | Path,
    split_manifest_path: str | Path,
    expected_variant: str,
) -> dict[str, Any]:
    """Return authenticated, JSON-safe GeneFlowV2 provenance or raise."""

    if expected_variant not in V2_VARIANTS:
        raise ValueError(f"expected_variant must be one of {V2_VARIANTS}")
    best_path = Path(model_path).resolve()
    if best_path.name != "best_checkpoint.pt" or best_path.parent.name != "checkpoints":
        raise ValueError("GeneFlowV2 evaluation requires RUN_ROOT/checkpoints/best_checkpoint.pt")
    run_root = best_path.parent.parent
    latest_path = best_path.parent / "latest_checkpoint.pt"
    config_path = run_root / "geneflowv2_config.json"

    run_config = read_json(config_path)
    split_manifest = read_json(Path(split_manifest_path).resolve())
    best = load_v2_checkpoint(best_path, "best")
    latest = load_v2_checkpoint(latest_path, "latest")

    if run_config.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError("geneflowv2_config.json has an incompatible architecture")
    config_args = run_config.get("args")
    config_model = run_config.get("model_config")
    config_training = run_config.get("training_config")
    if not all(isinstance(value, Mapping) for value in (config_args, config_model, config_training)):
        raise ValueError("geneflowv2_config.json is missing args/model/training metadata")

    split_hash = str(split_manifest.get("manifest_sha256", ""))
    split_values = {
        str(best.get("split_manifest_sha256", "")),
        str(latest.get("split_manifest_sha256", "")),
        str(run_config.get("split_manifest", {}).get("sha256", "")),
        split_hash,
    }
    if len(split_values) != 1 or len(split_hash) != 64:
        raise ValueError(f"GeneFlowV2 best/latest/config/evaluation split provenance differs: {split_values}")
    if split_hash != C1_SPLIT_SHA256:
        raise ValueError(
            "GeneFlowV2 evaluation does not use the frozen C1 guarded split: "
            f"{split_hash} != {C1_SPLIT_SHA256}"
        )
    if split_manifest.get("strategy") != "spatial_contiguous_holdout_with_guard_band":
        raise ValueError("GeneFlowV2 evaluation split is not guarded spatial holdout")
    if int(split_manifest.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("GeneFlowV2 evaluation split does not certify zero patch overlap")

    best_model = normalized_model_config(best["model_config"])
    latest_model = normalized_model_config(latest["model_config"])
    configured_model = normalized_model_config(config_model)
    if best_model != latest_model or best_model != configured_model:
        raise ValueError("GeneFlowV2 best/latest/run model configurations differ")
    best_training = normalized(best["training_config"])
    latest_training = normalized(latest["training_config"])
    configured_training = normalized(config_training)
    if best_training != latest_training or best_training != configured_training:
        raise ValueError("GeneFlowV2 best/latest/run training configurations differ")
    if normalized(best["gene_names"]) != normalized(latest["gene_names"]):
        raise ValueError("GeneFlowV2 best/latest checkpoints use different gene orders")
    validate_ema_state_layout(
        best["ema_model_state_dict"], latest["ema_model_state_dict"]
    )

    best_epoch = int(best["epoch"]) + 1
    completed_epoch = int(latest["epoch"]) + 1
    if completed_epoch < best_epoch:
        raise ValueError("GeneFlowV2 latest checkpoint predates the selected best checkpoint")
    configured_epochs = int(config_args.get("epochs", -1))
    configured_patience = int(config_args.get("patience", -1))
    if configured_epochs != FROZEN_V2_EPOCHS:
        raise ValueError(
            "GeneFlowV2 run does not use the frozen epoch budget: "
            f"{configured_epochs} != {FROZEN_V2_EPOCHS}"
        )
    if configured_patience != FROZEN_V2_PATIENCE:
        raise ValueError(
            "GeneFlowV2 run does not use the frozen early-stopping patience: "
            f"{configured_patience} != {FROZEN_V2_PATIENCE}"
        )
    planned_epochs = FROZEN_V2_EPOCHS
    patience = FROZEN_V2_PATIENCE
    patience_counter = int(latest.get("patience_counter", -1))
    training_complete = (
        completed_epoch >= FROZEN_V2_EPOCHS
        or patience_counter >= FROZEN_V2_PATIENCE
    )
    if not training_complete:
        raise RuntimeError(
            f"{expected_variant} training is incomplete: epochs={completed_epoch}/"
            f"{planned_epochs}, patience={patience_counter}/{patience}. Resume training "
            "before image-quality evaluation."
        )

    assert_close(
        best["best_selection_score"],
        latest["best_selection_score"],
        "GeneFlowV2 best selection score in best/latest checkpoints",
    )
    best_val_selection = best.get("metrics", {}).get("val", {}).get("selection_score")
    if best_val_selection is None:
        raise ValueError("GeneFlowV2 best checkpoint has no validation selection score")
    assert_close(
        best_val_selection,
        best["best_selection_score"],
        "GeneFlowV2 selected best checkpoint score",
    )

    contract = validate_variant_contract(
        expected_variant,
        config_args,
        configured_model,
        configured_training,
        split_hash,
    )
    metadata = {
        "expected_variant": expected_variant,
        "report_method": REPORT_METHODS[expected_variant],
        "run_root": str(run_root),
        "best_checkpoint_path": str(best_path),
        "best_checkpoint_sha256": file_sha256(best_path),
        "latest_checkpoint_path": str(latest_path),
        "latest_checkpoint_sha256": file_sha256(latest_path),
        "run_config_path": str(config_path),
        "run_config_sha256": file_sha256(config_path),
        "split_manifest_sha256": split_hash,
        "best_epoch": best_epoch,
        "completed_epoch": completed_epoch,
        "planned_epochs": planned_epochs,
        "patience_counter": patience_counter,
        "patience": patience,
        "model_config": configured_model,
        "training_config": configured_training,
        "variant_contract": contract,
    }
    del best, latest
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--split_manifest", required=True)
    parser.add_argument("--expected_variant", choices=V2_VARIANTS, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            validate_v2_ready(
                args.model_path,
                args.split_manifest,
                args.expected_variant,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
