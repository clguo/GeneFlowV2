"""Strict P1-only registry for the two generators in the comparison."""

from __future__ import annotations

import csv
import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping

from src.geneflowv2_model import checkpoint_method

from .protocol import (
    EXPERIMENT_VARIANT,
    OUTER_SPLIT_MANIFEST_SHA256,
    OUTER_SPLIT,
    OUTER_SPLIT_STRATEGY,
    OUTER_VALIDATION_COUNT,
    EXPECTED_GENE_COUNT,
    PROJECT_ROOT,
    sha256_file,
)


GENEFLOWV2_ARCHITECTURE = (
    "gene_token_transformer_expression_routed_cross_attention_condition_only_ranking"
)
BASELINE_ARCHITECTURE = "official_geneflow_single_global_conditioning_v1"
BASELINE_TRAINING_VARIANT = "official_architecture_loss_v2_hyperparameters_v1"
if EXPERIMENT_VARIANT == "multiblock_20261007":
    V2_SELECTED_EPOCH = 16
    V2_HISTORY_FIRST_EPOCH = 1
    V2_TRAINING_COMPLETED_EPOCH = 21
else:
    V2_SELECTED_EPOCH = 21
    V2_HISTORY_FIRST_EPOCH = 18
    V2_TRAINING_COMPLETED_EPOCH = None

if EXPERIMENT_VARIANT == "multiblock_20261007":
    BASELINE_RUN_ROOT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflow_official_arch_v2_hparams_p1_multiblock_80_20_splitseed424242"
    )
else:
    BASELINE_RUN_ROOT = (
        PROJECT_ROOT
        / "h100_results/geneflow_official_arch_v2_hparams_p1_spatial_80_20_seed42"
    )
if EXPERIMENT_VARIANT == "multiblock_20261007":
    V2_RUN_ROOT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflowv2_p1_expression_routed_k128_multiblock_80_20_"
        "splitseed424242_trainseed42_batch4"
    )
else:
    V2_RUN_ROOT = (
        PROJECT_ROOT
        / "h100_results/"
        "geneflowv2_p1_expression_routed_spatial_80_20_seed42_"
        "patience15_from_best17"
    )

@dataclass(frozen=True)
class MethodSpec:
    key: str
    display_name: str
    family: str
    loader_kind: str
    run_root: Path
    default_checkpoint: Path
    loader_module: str
    loader_callable: str
    guidance_scale: float


_BASELINE_METHOD = MethodSpec(
    key="official_arch_v2_hparams",
    display_name=(
        "GeneFlow (P1 multiblock, GeneFlowV2 training setup, CFG=1)"
        if EXPERIMENT_VARIANT == "multiblock_20261007"
        else "GeneFlow (P1, GeneFlowV2 training setup, CFG=1)"
    ),
    family="official_geneflow",
    loader_kind="official_arch_v2_hparams",
    run_root=BASELINE_RUN_ROOT,
    default_checkpoint=BASELINE_RUN_ROOT / "checkpoints/best_checkpoint.pt",
    loader_module="eval.geneflow_official_arch_v2_hparams_evaluate_image_quality",
    loader_callable="load_model",
    guidance_scale=1.0,
)
_V2_METHOD = MethodSpec(
    key="full_v2",
    display_name="GeneFlowV2 (P1; CFG set by condition)",
    family="geneflowv2",
    loader_kind="geneflowv2",
    run_root=V2_RUN_ROOT,
    default_checkpoint=(
        V2_RUN_ROOT / "checkpoints/best_checkpoint.pt"
        if EXPERIMENT_VARIANT == "multiblock_20261007"
        else V2_RUN_ROOT
        / "checkpoints/generation_snapshot_epoch21/best_checkpoint_epoch21.pt"
    ),
    loader_module="rectified.geneflowv2_evaluate_image_quality",
    loader_callable="load_v2_model",
    guidance_scale=2.0,
)
METHODS = (_BASELINE_METHOD, _V2_METHOD)
METHOD_ORDER = tuple(spec.key for spec in METHODS)
METHOD_REGISTRY = MappingProxyType({spec.key: spec for spec in METHODS})
EXPECTED_CHECKPOINT_SHA256 = MappingProxyType(
    {
        "official_arch_v2_hparams": (
            "6beebb4d9f4bbf5da6b693ca25889b738c617fa601ef4460639aaac9d872d401"
            if EXPERIMENT_VARIANT == "multiblock_20261007"
            else "c37d0671a01b5ae4247ef3e3340580f88027bd7bd5b4cc46d572ced5122e7ef4"
        ),
        "full_v2": (
            "1a1c669caaab4c2792df36505df7f8b00b40032974e84ef38d56af93fbcad841"
            if EXPERIMENT_VARIANT == "multiblock_20261007"
            else "57f1065036d1eb4a61ea310a578730adcaef1a9cd5e7645972a3091de241fca7"
        ),
    }
)


def get_method(method: str | MethodSpec) -> MethodSpec:
    if isinstance(method, MethodSpec):
        if METHOD_REGISTRY.get(method.key) != method:
            raise ValueError(f"unregistered method spec: {method.key}")
        return method
    try:
        return METHOD_REGISTRY[str(method)]
    except KeyError as error:
        raise KeyError(f"unknown P1 method {method!r}; expected {METHOD_ORDER}") from error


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
    if split.get("strategy") != OUTER_SPLIT_STRATEGY:
        raise ValueError("P1 comparison requires the guarded spatial split")
    if split.get("manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("P1 split digest differs from the frozen split")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("P1 split does not certify zero train/validation overlap")
    if len(split.get("val_cell_ids", ())) != OUTER_VALIDATION_COUNT:
        raise ValueError(
            f"P1 split must contain {OUTER_VALIDATION_COUNT:,} held-out cells"
        )
    return split


def _validate_shared(checkpoint: Mapping[str, Any]) -> list[str]:
    if checkpoint.get("split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("checkpoint uses another split")
    genes = [str(value) for value in checkpoint.get("gene_names", ())]
    if len(genes) != EXPECTED_GENE_COUNT or len(set(genes)) != len(genes):
        raise ValueError("checkpoint must contain 5006 unique P1 genes")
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
        if payload.get("split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
            raise ValueError(f"baseline provenance uses another split: {payload}")
    return training_config, marker


def _validate_v2(
    checkpoint: Mapping[str, Any], run_root: Path, checkpoint_path: Path
) -> tuple[Path, ...]:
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
    if int(config.get("max_cross_attention_genes", -1)) != 128:
        raise ValueError("full GeneFlowV2 must use k=128 expression routing")
    for field in ("condition_dropout_prob", "condition_ranking_weight", "selection_ranking_weight"):
        if float(training.get(field, 0.0)) <= 0.0:
            raise ValueError(f"full GeneFlowV2 requires positive {field}")
    completed_epoch = int(checkpoint.get("epoch", -1)) + 1
    if completed_epoch != V2_SELECTED_EPOCH:
        raise ValueError(
            f"GeneFlowV2 comparison requires epoch {V2_SELECTED_EPOCH}, got {completed_epoch}"
        )
    if checkpoint.get("epoch_complete") is not True:
        raise ValueError("selected GeneFlowV2 epoch is not complete")
    if checkpoint.get("train_epoch_state") is not None or int(
        checkpoint.get("next_batch_index", -1)
    ) != 0:
        raise ValueError("selected GeneFlowV2 checkpoint is a partial-epoch state")
    if EXPERIMENT_VARIANT == "multiblock_20261007":
        if checkpoint_path.name != "best_checkpoint.pt":
            raise ValueError("latest-split GeneFlowV2 must use the frozen best checkpoint")
    elif checkpoint_path.parent.name != "generation_snapshot_epoch21":
        raise ValueError("GeneFlowV2 checkpoint is not the frozen epoch-21 generation snapshot")
    config_path = run_root / "geneflowv2_config.json"
    genes_path = run_root / "gene_names.json"
    history_path = run_root / "training_history.csv"
    for path in (config_path, genes_path, history_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_config = _read_json(config_path)
    if run_config.get("split_manifest", {}).get("sha256") != OUTER_SPLIT_MANIFEST_SHA256:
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
        raise ValueError("full P1 GeneFlowV2 unexpectedly declares an ablation")

    with history_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    history_epochs = [int(row["epoch"]) for row in rows]
    if not history_epochs or min(history_epochs) != V2_HISTORY_FIRST_EPOCH:
        raise ValueError(
            f"GeneFlowV2 history does not start at epoch {V2_HISTORY_FIRST_EPOCH}"
        )
    validation_rows = [
        row
        for row in rows
        if row.get("split") == "val" and int(row["epoch"]) <= V2_SELECTED_EPOCH
    ]
    selected_rows = [
        row for row in validation_rows if int(row["epoch"]) == V2_SELECTED_EPOCH
    ]
    if len(selected_rows) != 1:
        raise ValueError(
            f"GeneFlowV2 history must contain one validation row for epoch {V2_SELECTED_EPOCH}"
        )
    selected_score = float(selected_rows[0]["selection_score"])
    if min(float(row["selection_score"]) for row in validation_rows) != selected_score:
        raise ValueError(
            f"epoch {V2_SELECTED_EPOCH} is not the best validation checkpoint"
        )
    metrics = checkpoint.get("metrics")
    validation_metrics = metrics.get("val") if isinstance(metrics, Mapping) else None
    if not isinstance(validation_metrics, Mapping) or not math.isclose(
        float(validation_metrics.get("selection_score", math.inf)),
        selected_score,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("GeneFlowV2 checkpoint metrics differ from training history")
    if not math.isclose(
        float(checkpoint.get("best_selection_score", math.inf)),
        selected_score,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("GeneFlowV2 checkpoint is not the saved best selection state")

    metadata_paths: tuple[Path, ...] = (config_path, genes_path, history_path)
    if V2_TRAINING_COMPLETED_EPOCH is not None:
        latest_path = run_root / "checkpoints/latest_checkpoint.pt"
        if not latest_path.is_file():
            raise FileNotFoundError(latest_path)
        latest = _torch_checkpoint(latest_path)
        if checkpoint_method(latest) != "GeneFlowV2":
            raise ValueError("latest GeneFlowV2 checkpoint has the wrong method")
        if latest.get("split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
            raise ValueError("latest GeneFlowV2 checkpoint uses another split")
        if int(latest.get("epoch", -1)) + 1 != V2_TRAINING_COMPLETED_EPOCH:
            raise ValueError("GeneFlowV2 training did not stop at the frozen completion epoch")
        if latest.get("epoch_complete") is not True:
            raise ValueError("latest GeneFlowV2 checkpoint is not a complete epoch")
        patience = int(run_config.get("args", {}).get("patience", -1))
        if patience <= 0 or int(latest.get("patience_counter", -1)) < patience:
            raise ValueError("GeneFlowV2 latest checkpoint does not certify early stopping")
        metadata_paths += (latest_path,)
    return metadata_paths


def authenticate_checkpoint(
    method: str | MethodSpec,
    checkpoint_path: str | Path | None = None,
    *,
    split_manifest_path: str | Path = OUTER_SPLIT,
) -> Mapping[str, Any]:
    """Authenticate the exact completed P1 run selected for this experiment."""

    spec = get_method(method)
    requested = Path(checkpoint_path or spec.default_checkpoint).expanduser().resolve()
    if requested != spec.default_checkpoint.resolve():
        raise ValueError(f"{spec.key} must use the frozen P1 checkpoint: {spec.default_checkpoint}")
    observed_checkpoint_sha256 = sha256_file(requested) if requested.is_file() else ""
    if observed_checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256[spec.key]:
        raise ValueError(f"{spec.key} checkpoint SHA-256 differs from the frozen P1 artifact")
    if not requested.is_file():
        raise FileNotFoundError(requested)
    _validate_split(Path(split_manifest_path).resolve())
    checkpoint = _torch_checkpoint(requested)
    genes = _validate_shared(checkpoint)
    run_root = spec.run_root.resolve()
    metadata_paths = (
        _validate_baseline(checkpoint, run_root)
        if spec.loader_kind == "official_arch_v2_hparams"
        else _validate_v2(checkpoint, run_root, requested)
    )
    return MappingProxyType(
        {
            "method_key": spec.key,
            "checkpoint_path": str(requested),
            "checkpoint_sha256": observed_checkpoint_sha256,
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)) + 1,
            "split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
            "gene_count": len(genes),
            "metadata_paths": tuple(str(path.resolve()) for path in metadata_paths),
        }
    )
