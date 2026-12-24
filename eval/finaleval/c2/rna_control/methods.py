"""Strict C2-only registry for the two generators in the comparison."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

from src.geneflowv2_model import checkpoint_method

from .common import (
    C2_SPLIT_SHA256,
    DEFAULT_SPLIT,
    EXPECTED_GENE_COUNT,
    PROJECT_ROOT,
    file_sha256,
)


GENEFLOWV2_ARCHITECTURE = (
    "gene_token_transformer_expression_routed_cross_attention_condition_only_ranking"
)
BASELINE_ARCHITECTURE = "official_geneflow_single_global_conditioning_v1"
BASELINE_TRAINING_VARIANT = "official_architecture_loss_v2_hyperparameters_v1"


@dataclass(frozen=True)
class MethodSpec:
    key: str
    display_name: str
    family: str
    loader_kind: str
    default_checkpoint: Path
    loader_module: str
    loader_callable: str
    guidance_scale: float


METHODS = (
    MethodSpec(
        key="official_arch_v2_hparams",
        display_name="GeneFlow (C2, GeneFlowV2 training setup, CFG=1)",
        family="official_geneflow",
        loader_kind="official_arch_v2_hparams",
        default_checkpoint=PROJECT_ROOT
        / "h100_results/geneflow_official_arch_v2_hparams_c2_spatial_80_20_seed42/checkpoints/best_checkpoint.pt",
        loader_module="eval.geneflow_official_arch_v2_hparams_evaluate_image_quality",
        loader_callable="load_model",
        guidance_scale=1.0,
    ),
    MethodSpec(
        key="full_v2",
        display_name="GeneFlowV2 (C2, CFG=2)",
        family="geneflowv2",
        loader_kind="geneflowv2",
        default_checkpoint=PROJECT_ROOT
        / "h100_results/geneflowv2_c2_expression_routed_spatial_80_20_seed42_v2/checkpoints/best_checkpoint.pt",
        loader_module="rectified.geneflowv2_evaluate_image_quality",
        loader_callable="load_v2_model",
        guidance_scale=2.0,
    ),
)
METHOD_ORDER = tuple(spec.key for spec in METHODS)
METHOD_REGISTRY = MappingProxyType({spec.key: spec for spec in METHODS})


def get_method(method: str | MethodSpec) -> MethodSpec:
    if isinstance(method, MethodSpec):
        if METHOD_REGISTRY.get(method.key) != method:
            raise ValueError(f"unregistered method spec: {method.key}")
        return method
    try:
        return METHOD_REGISTRY[str(method)]
    except KeyError as error:
        raise KeyError(f"unknown C2 method {method!r}; expected {METHOD_ORDER}") from error


def resolve_loader(method: str | MethodSpec) -> Callable[..., Any]:
    spec = get_method(method)
    loader = getattr(importlib.import_module(spec.loader_module), spec.loader_callable, None)
    if not callable(loader):
        raise AttributeError(f"{spec.loader_module}.{spec.loader_callable} is not callable")
    return loader


def _torch_checkpoint(path: Path) -> Mapping[str, Any]:
    import torch

    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must contain a mapping")
    return payload


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError(f"JSON must contain an object: {path}")
    return payload


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    return value


def _validate_split(path: Path) -> Mapping[str, Any]:
    split = _read_json(path)
    if split.get("strategy") != "spatial_contiguous_holdout_with_guard_band":
        raise ValueError("C2 comparison requires the guarded spatial split")
    if split.get("manifest_sha256") != C2_SPLIT_SHA256:
        raise ValueError("C2 split digest differs from the frozen split")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("C2 split does not certify zero train/validation overlap")
    if len(split.get("val_cell_ids", ())) != 12607:
        raise ValueError("C2 split must contain 12,607 held-out cells")
    return split


def _validate_shared(checkpoint: Mapping[str, Any]) -> list[str]:
    if checkpoint.get("split_manifest_sha256") != C2_SPLIT_SHA256:
        raise ValueError("checkpoint uses another split")
    genes = [str(value) for value in checkpoint.get("gene_names", ())]
    if len(genes) != EXPECTED_GENE_COUNT or len(set(genes)) != len(genes):
        raise ValueError("checkpoint must contain 382 unique C2 genes")
    config = checkpoint.get("model_config")
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint has no model_config")
    expected = {"rna_dim": EXPECTED_GENE_COUNT, "img_channels": 4, "img_size": 256}
    for field, value in expected.items():
        if int(config.get(field, -1)) != value:
            raise ValueError(f"checkpoint model_config.{field} differs")
    state = checkpoint.get("ema_model_state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("checkpoint has no EMA model state")
    return genes


def _validate_baseline(checkpoint: Mapping[str, Any], run_root: Path) -> tuple[Path, ...]:
    if checkpoint.get("method") != "GeneFlowOfficialArchV2Hparams":
        raise ValueError("baseline checkpoint has the wrong method")
    if checkpoint.get("architecture") != BASELINE_ARCHITECTURE:
        raise ValueError("baseline checkpoint has the wrong architecture")
    if checkpoint.get("training_variant") != BASELINE_TRAINING_VARIANT:
        raise ValueError("baseline checkpoint has the wrong training variant")
    objective = checkpoint.get("objective")
    if not isinstance(objective, Mapping):
        raise ValueError("baseline checkpoint has no objective")
    if objective.get("condition_dropout") is not False:
        raise ValueError("baseline must not claim classifier-free dropout")
    if objective.get("condition_ranking") is not False:
        raise ValueError("baseline must not use GeneFlowV2 ranking")
    config = checkpoint["model_config"]
    if tuple(config.get("channel_mult", ())) != (1, 2, 2, 2):
        raise ValueError("baseline does not use its frozen four-level UNet")
    training_config = run_root / "training_config.json"
    marker = run_root / "BASELINE_RUN.json"
    for path in (training_config, marker):
        if not path.is_file():
            raise FileNotFoundError(path)
    for payload in (_read_json(training_config), _read_json(marker)):
        if payload.get("split_manifest_sha256") != C2_SPLIT_SHA256:
            raise ValueError(f"baseline provenance uses another split: {payload}")
    return training_config, marker


def _validate_v2(checkpoint: Mapping[str, Any], run_root: Path) -> tuple[Path, ...]:
    if checkpoint_method(checkpoint) != "GeneFlowV2":
        raise ValueError("GeneFlowV2 checkpoint has the wrong method")
    if checkpoint.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError("GeneFlowV2 checkpoint has the wrong architecture")
    config = checkpoint["model_config"]
    training = checkpoint.get("training_config")
    if not isinstance(training, Mapping):
        raise ValueError("GeneFlowV2 checkpoint has no training_config")
    if config.get("routing_mode") != "hard":
        raise ValueError("full GeneFlowV2 must use hard expression routing")
    for field in ("condition_dropout_prob", "condition_ranking_weight", "selection_ranking_weight"):
        if float(training.get(field, 0.0)) <= 0.0:
            raise ValueError(f"full GeneFlowV2 requires positive {field}")
    config_path = run_root / "geneflowv2_config.json"
    latest_path = run_root / "checkpoints/latest_checkpoint.pt"
    genes_path = run_root / "gene_names.json"
    for path in (config_path, latest_path, genes_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_config = _read_json(config_path)
    if run_config.get("split_manifest", {}).get("sha256") != C2_SPLIT_SHA256:
        raise ValueError("GeneFlowV2 run config uses another split")
    if _normalized(run_config.get("model_config")) != _normalized(
        checkpoint["model_config"]
    ):
        raise ValueError("GeneFlowV2 run/checkpoint model_config differ")
    if _normalized(run_config.get("training_config")) != _normalized(
        checkpoint["training_config"]
    ):
        raise ValueError("GeneFlowV2 run/checkpoint training_config differ")
    if run_config.get("args", {}).get("ablation_variant") not in (None, ""):
        raise ValueError("full C2 GeneFlowV2 unexpectedly declares an ablation")
    latest = _torch_checkpoint(latest_path)
    if latest.get("split_manifest_sha256") != C2_SPLIT_SHA256:
        raise ValueError("GeneFlowV2 latest checkpoint uses another split")
    patience = int(run_config.get("args", {}).get("patience", -1))
    epochs = int(run_config.get("args", {}).get("epochs", -1))
    completed_epoch = int(latest.get("epoch", -1)) + 1
    if not (completed_epoch >= epochs > 0 or int(latest.get("patience_counter", -1)) >= patience > 0):
        raise ValueError("GeneFlowV2 training is not complete")
    return config_path, latest_path, genes_path


def authenticate_checkpoint(
    method: str | MethodSpec,
    checkpoint_path: str | Path | None = None,
    *,
    split_manifest_path: str | Path = DEFAULT_SPLIT,
) -> Mapping[str, Any]:
    """Authenticate the exact completed C2 run selected for this experiment."""

    spec = get_method(method)
    requested = Path(checkpoint_path or spec.default_checkpoint).expanduser().resolve()
    if requested != spec.default_checkpoint.resolve():
        raise ValueError(f"{spec.key} must use the frozen C2 checkpoint: {spec.default_checkpoint}")
    if not requested.is_file() or requested.name != "best_checkpoint.pt":
        raise FileNotFoundError(requested)
    _validate_split(Path(split_manifest_path).resolve())
    checkpoint = _torch_checkpoint(requested)
    genes = _validate_shared(checkpoint)
    run_root = requested.parent.parent
    metadata_paths = (
        _validate_baseline(checkpoint, run_root)
        if spec.loader_kind == "official_arch_v2_hparams"
        else _validate_v2(checkpoint, run_root)
    )
    return MappingProxyType(
        {
            "method_key": spec.key,
            "checkpoint_path": str(requested),
            "checkpoint_sha256": file_sha256(requested),
            "split_manifest_sha256": C2_SPLIT_SHA256,
            "gene_count": len(genes),
            "metadata_paths": tuple(str(path.resolve()) for path in metadata_paths),
        }
    )
