"""Frozen five-method registry for the RNA-control v1 evaluation.

Only standard-library modules are imported here. Model loaders and authoritative
on-disk authenticators are imported lazily by ``resolve_loader`` and
``authenticate_checkpoint`` so registry-only tooling remains CPU-light.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from src.geneflowv2_model import checkpoint_method


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_MANIFEST = PROJECT_ROOT / "h100_results/splits/c1_spatial_80_20_seed42.json"
C1_SPLIT_SHA256 = "408703b437c75d504f9d5c50702c9f8240ebe02906e19a05715531a7545e4d20"
GENEFLOWV2_ARCHITECTURE = (
    "gene_token_transformer_expression_routed_cross_attention_condition_only_ranking"
)
OFFICIAL_TRAINING_VARIANT = "official_training_with_guarded_spatial_split"
OFFICIAL_ARCH_V2_HPARAMS_METHOD = "GeneFlowOfficialArchV2Hparams"
OFFICIAL_ARCH_V2_HPARAMS_ARCHITECTURE = "official_geneflow_single_global_conditioning_v1"
OFFICIAL_ARCH_V2_HPARAMS_TRAINING_VARIANT = (
    "official_architecture_loss_v2_hyperparameters_v1"
)


@dataclass(frozen=True)
class MethodSpec:
    """Identity and lazy-loader contract for one frozen generator."""

    key: str
    display_name: str
    family: str
    loader_kind: str
    default_checkpoint: Path
    loader_module: str
    loader_callable: str
    state_dict_key: str
    guidance_scale: float = 1.0
    v2_variant: str | None = None
    provenance_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.key or not self.display_name:
            raise ValueError("Method key and display name must be non-empty")
        if self.family not in {"official_geneflow", "geneflowv2"}:
            raise ValueError(f"Unsupported model family: {self.family}")
        if self.loader_kind not in {
            "official_reproduction",
            "official_arch_v2_hparams",
            "geneflowv2",
        }:
            raise ValueError(f"Unsupported loader kind: {self.loader_kind}")
        if self.guidance_scale != 1.0:
            raise ValueError("RNA-control v1 freezes guidance_scale at 1.0")
        if (self.loader_kind == "geneflowv2") != (self.v2_variant is not None):
            raise ValueError("Exactly GeneFlowV2 methods must declare v2_variant")


METHODS: tuple[MethodSpec, ...] = (
    MethodSpec(
        key="official",
        display_name="GeneFlow (reprod.)",
        family="official_geneflow",
        loader_kind="official_reproduction",
        default_checkpoint=PROJECT_ROOT / (
            "h100_results/geneflow_official_spatial_80_20_seed42/"
            "checkpoints/best_checkpoint.pt"
        ),
        loader_module="rectified.geneflow_official_evaluate_image_quality",
        loader_callable="load_official_model",
        state_dict_key="model_state_dict",
        provenance_files=("training_config.json",),
    ),
    MethodSpec(
        key="official_arch_v2_hparams",
        display_name="Official architecture + GeneFlowV2 hyperparameters",
        family="official_geneflow",
        loader_kind="official_arch_v2_hparams",
        default_checkpoint=PROJECT_ROOT / (
            "h100_results/geneflow_official_arch_v2_hparams_spatial_80_20_seed42/"
            "checkpoints/best_checkpoint.pt"
        ),
        loader_module="eval.geneflow_official_arch_v2_hparams_evaluate_image_quality",
        loader_callable="load_model",
        state_dict_key="ema_model_state_dict",
        provenance_files=("training_config.json", "BASELINE_RUN.json"),
    ),
    MethodSpec(
        key="all_observed",
        display_name="All-observed",
        family="geneflowv2",
        loader_kind="geneflowv2",
        default_checkpoint=PROJECT_ROOT / (
            "h100_results/geneflowv2_all_observed_spatial_80_20_seed42/"
            "checkpoints/best_checkpoint.pt"
        ),
        loader_module="rectified.geneflowv2_evaluate_image_quality",
        loader_callable="load_v2_model",
        state_dict_key="ema_model_state_dict",
        v2_variant="all_observed",
        provenance_files=("geneflowv2_config.json", "checkpoints/latest_checkpoint.pt"),
    ),
    MethodSpec(
        key="no_ranking",
        display_name="No-ranking",
        family="geneflowv2",
        loader_kind="geneflowv2",
        default_checkpoint=PROJECT_ROOT / (
            "h100_results/geneflowv2_expression_routed_no_ranking_spatial_80_20_seed42/"
            "checkpoints/best_checkpoint.pt"
        ),
        loader_module="rectified.geneflowv2_evaluate_image_quality",
        loader_callable="load_v2_model",
        state_dict_key="ema_model_state_dict",
        v2_variant="no_ranking",
        provenance_files=("geneflowv2_config.json", "checkpoints/latest_checkpoint.pt"),
    ),
    MethodSpec(
        key="full_v2",
        display_name="Full GeneFlowV2",
        family="geneflowv2",
        loader_kind="geneflowv2",
        default_checkpoint=PROJECT_ROOT / (
            "h100_results/geneflowv2_expression_routed_spatial_80_20/"
            "checkpoints/best_checkpoint.pt"
        ),
        loader_module="rectified.geneflowv2_evaluate_image_quality",
        loader_callable="load_v2_model",
        state_dict_key="ema_model_state_dict",
        v2_variant="full_v2",
        provenance_files=("geneflowv2_config.json", "checkpoints/latest_checkpoint.pt"),
    ),
)

METHOD_ORDER = tuple(spec.key for spec in METHODS)
METHOD_REGISTRY: Mapping[str, MethodSpec] = MappingProxyType(
    {spec.key: spec for spec in METHODS}
)
METHOD_BY_KEY = METHOD_REGISTRY


def get_method(method: str | MethodSpec) -> MethodSpec:
    """Resolve a key and reject unregistered ad-hoc specs."""

    if isinstance(method, MethodSpec):
        registered = METHOD_REGISTRY.get(method.key)
        if registered != method:
            raise ValueError(f"MethodSpec is not the frozen entry: {method.key}")
        return registered
    try:
        return METHOD_REGISTRY[str(method)]
    except KeyError as error:
        raise KeyError(f"Unknown method {method!r}; expected one of {METHOD_ORDER}") from error


def resolve_loader(method: str | MethodSpec) -> Callable[..., Any]:
    """Lazily import and return the established loader callable."""

    spec = get_method(method)
    module = importlib.import_module(spec.loader_module)
    loader = getattr(module, spec.loader_callable, None)
    if not callable(loader):
        raise AttributeError(f"{spec.loader_module}.{spec.loader_callable} is not callable")
    return loader


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a mapping")
    return value


def _sequence(value: Any, context: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{context} must be a non-string sequence")
    if not value:
        raise ValueError(f"{context} must be non-empty")
    return value


def _equal(observed: Any, expected: Any, context: str) -> None:
    if observed != expected:
        raise ValueError(f"{context} differs: {observed!r} != {expected!r}")


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{context} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{context} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def _close(first: Any, second: Any, context: str) -> None:
    left = _number(first, f"{context} first value")
    right = _number(second, f"{context} second value")
    if not math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{context} differs: {left!r} != {right!r}")


def _sha256(value: Any, context: str) -> str:
    text = str(value or "").lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"{context} is not a SHA256 digest")
    return text


def _normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    return value


def _state_keys(checkpoint: Mapping[str, Any], key: str, context: str) -> set[str]:
    state = _mapping(checkpoint.get(key), f"{context}.{key}")
    if not state:
        raise ValueError(f"{context}.{key} must be non-empty")
    keys = {str(name).removeprefix("module.") for name in state}
    for prefix in ("rna_encoder.", "unet."):
        if not any(name.startswith(prefix) for name in keys):
            raise ValueError(f"{context}.{key} has no {prefix[:-1]} weights")
    return keys


def _v2_contract(
    spec: MethodSpec,
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    config_args: Mapping[str, Any] | None = None,
) -> None:
    routing = str(model_config.get("routing_mode", "hard"))
    condition = _number(
        training_config.get("condition_ranking_weight"),
        "training_config.condition_ranking_weight",
    )
    selection = _number(
        training_config.get("selection_ranking_weight"),
        "training_config.selection_ranking_weight",
    )
    if spec.v2_variant == "full_v2":
        if routing != "hard" or condition <= 0.0 or selection <= 0.0:
            raise ValueError("Full GeneFlowV2 requires hard routing and positive ranking weights")
    elif spec.v2_variant == "all_observed":
        if routing != "all_observed" or condition <= 0.0 or selection <= 0.0:
            raise ValueError("All-observed requires all_observed routing and positive ranking weights")
    elif spec.v2_variant == "no_ranking":
        if routing != "hard" or condition != 0.0 or selection != 0.0:
            raise ValueError("No-ranking requires hard routing and zero ranking weights")
    else:
        raise ValueError(f"Unsupported GeneFlowV2 variant: {spec.v2_variant}")
    if config_args is None:
        return
    recorded = config_args.get("ablation_variant")
    reference = config_args.get("reference_v2_config")
    if spec.v2_variant == "full_v2":
        if recorded not in (None, "") or reference not in (None, ""):
            raise ValueError("Full GeneFlowV2 metadata unexpectedly declares an ablation")
    else:
        _equal(recorded, spec.v2_variant, "args.ablation_variant")
        if not str(reference or ""):
            raise ValueError(f"{spec.v2_variant} metadata has no Full GeneFlowV2 reference")


def _official_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    _state_keys(checkpoint, "model_state_dict", "official checkpoint")
    _equal(checkpoint.get("data_split"), "guarded_spatial_manifest", "official data_split")
    _equal(
        checkpoint.get("split_strategy"),
        "spatial_contiguous_holdout_with_guard_band",
        "official split_strategy",
    )
    _equal(checkpoint.get("split_overlap_audit"), 0, "official overlap audit")
    _sha256(checkpoint.get("split_manifest_sha256"), "official split_manifest_sha256")
    if isinstance(checkpoint.get("epoch"), bool) or not isinstance(checkpoint.get("epoch"), int):
        raise TypeError("official checkpoint epoch must be an integer")
    _close(checkpoint.get("val_loss"), checkpoint.get("best_val_loss"), "official best loss")


def _official_arch_checkpoint(checkpoint: Mapping[str, Any]) -> None:
    _equal(checkpoint.get("method"), OFFICIAL_ARCH_V2_HPARAMS_METHOD, "official-arch method")
    _equal(
        checkpoint.get("architecture"),
        OFFICIAL_ARCH_V2_HPARAMS_ARCHITECTURE,
        "official-arch architecture",
    )
    _equal(
        checkpoint.get("training_variant"),
        OFFICIAL_ARCH_V2_HPARAMS_TRAINING_VARIANT,
        "official-arch training_variant",
    )
    _state_keys(checkpoint, "ema_model_state_dict", "official-arch checkpoint")
    objective = _mapping(checkpoint.get("objective"), "official-arch objective")
    if objective.get("condition_dropout") is not False:
        raise ValueError("Official-arch checkpoint must disable condition dropout")
    if objective.get("condition_ranking") is not False:
        raise ValueError("Official-arch checkpoint must disable condition ranking")
    model_config = _mapping(checkpoint.get("model_config"), "official-arch model_config")
    if tuple(model_config.get("channel_mult", ())) != (1, 2, 2, 2):
        raise ValueError("Official-arch checkpoint must use the four-level UNet")
    _close(model_config.get("dropout"), 0.1, "official-arch dropout")
    _mapping(checkpoint.get("training_config"), "official-arch training_config")
    _sequence(checkpoint.get("gene_names"), "official-arch gene_names")
    _sha256(checkpoint.get("split_manifest_sha256"), "official-arch split SHA256")
    validation = _mapping(
        _mapping(checkpoint.get("metrics"), "official-arch metrics").get("val"),
        "official-arch metrics.val",
    )
    _close(validation.get("loss"), checkpoint.get("best_val_loss"), "official-arch best loss")


def _v2_checkpoint(spec: MethodSpec, checkpoint: Mapping[str, Any]) -> None:
    _equal(checkpoint_method(checkpoint), "GeneFlowV2", "GeneFlowV2 method")
    _equal(checkpoint.get("architecture"), GENEFLOWV2_ARCHITECTURE, "GeneFlowV2 architecture")
    _state_keys(checkpoint, "ema_model_state_dict", "GeneFlowV2 checkpoint")
    if isinstance(checkpoint.get("epoch"), bool) or not isinstance(checkpoint.get("epoch"), int):
        raise TypeError("GeneFlowV2 checkpoint epoch must be an integer")
    model_config = _mapping(checkpoint.get("model_config"), "GeneFlowV2 model_config")
    training_config = _mapping(checkpoint.get("training_config"), "GeneFlowV2 training_config")
    _sequence(checkpoint.get("gene_names"), "GeneFlowV2 gene_names")
    _sha256(checkpoint.get("split_manifest_sha256"), "GeneFlowV2 split_manifest_sha256")
    _number(checkpoint.get("best_selection_score"), "GeneFlowV2 best_selection_score")
    _v2_contract(spec, model_config, training_config)


def validate_checkpoint_identity(
    method: str | MethodSpec, checkpoint: Mapping[str, Any]
) -> MethodSpec:
    """Reject checkpoints belonging to another family or GeneFlowV2 ablation.

    State dictionaries are checked by key layout without importing torch. The
    established loader still performs strict tensor-shape loading afterwards.
    """

    spec = get_method(method)
    payload = _mapping(checkpoint, f"{spec.key} checkpoint")
    if spec.loader_kind == "official_reproduction":
        _official_checkpoint(payload)
    elif spec.loader_kind == "official_arch_v2_hparams":
        _official_arch_checkpoint(payload)
    else:
        _v2_checkpoint(spec, payload)
    return spec


def _metadata_split_hash(spec: MethodSpec, metadata: Mapping[str, Any]) -> str:
    if spec.loader_kind == "official_reproduction":
        split = _mapping(metadata.get("split_metadata"), "official split_metadata")
        _equal(split.get("data_split"), "guarded_spatial_manifest", "official metadata data_split")
        _equal(
            split.get("split_strategy"),
            "spatial_contiguous_holdout_with_guard_band",
            "official metadata split_strategy",
        )
        _equal(split.get("split_overlap_audit"), 0, "official metadata overlap audit")
        return _sha256(split.get("split_manifest_sha256"), "official metadata split SHA256")
    if spec.loader_kind == "official_arch_v2_hparams":
        return _sha256(metadata.get("split_manifest_sha256"), "official-arch metadata split SHA256")
    split = _mapping(metadata.get("split_manifest"), "GeneFlowV2 metadata split_manifest")
    _equal(
        split.get("strategy"),
        "spatial_contiguous_holdout_with_guard_band",
        "GeneFlowV2 metadata split strategy",
    )
    return _sha256(split.get("sha256"), "GeneFlowV2 metadata split SHA256")


def validate_metadata_identity(
    method: str | MethodSpec,
    metadata: Mapping[str, Any],
    *,
    checkpoint: Mapping[str, Any] | None = None,
) -> MethodSpec:
    """Validate a training/run JSON payload and optional checkpoint cross-links."""

    spec = get_method(method)
    payload = _mapping(metadata, f"{spec.key} metadata")
    if spec.loader_kind == "official_reproduction":
        _equal(payload.get("method"), "GeneFlow", "official metadata method")
        _equal(
            payload.get("training_variant"),
            OFFICIAL_TRAINING_VARIANT,
            "official metadata training_variant",
        )
        arguments = _mapping(payload.get("arguments"), "official metadata arguments")
        _equal(arguments.get("model_type"), "single", "official metadata model_type")
    elif spec.loader_kind == "official_arch_v2_hparams":
        _equal(payload.get("method"), OFFICIAL_ARCH_V2_HPARAMS_METHOD, "official-arch metadata method")
        _equal(
            payload.get("architecture"),
            OFFICIAL_ARCH_V2_HPARAMS_ARCHITECTURE,
            "official-arch metadata architecture",
        )
        _equal(
            payload.get("training_variant"),
            OFFICIAL_ARCH_V2_HPARAMS_TRAINING_VARIANT,
            "official-arch metadata training_variant",
        )
        if "model_config" in payload:
            config = _mapping(payload["model_config"], "official-arch metadata model_config")
            if tuple(config.get("channel_mult", ())) != (1, 2, 2, 2):
                raise ValueError("Official-arch metadata must use the four-level UNet")
            _close(config.get("dropout"), 0.1, "official-arch metadata dropout")
    else:
        _equal(payload.get("architecture"), GENEFLOWV2_ARCHITECTURE, "GeneFlowV2 metadata architecture")
        arguments = _mapping(payload.get("args"), "GeneFlowV2 metadata args")
        _equal(arguments.get("epochs"), 50, "GeneFlowV2 metadata epochs")
        _equal(arguments.get("patience"), 15, "GeneFlowV2 metadata patience")
        model_config = _mapping(payload.get("model_config"), "GeneFlowV2 metadata model_config")
        training_config = _mapping(payload.get("training_config"), "GeneFlowV2 metadata training_config")
        _v2_contract(spec, model_config, training_config, arguments)

    split_hash = _metadata_split_hash(spec, payload)
    if split_hash != C1_SPLIT_SHA256:
        raise ValueError(f"{spec.key} metadata does not use the frozen C1 split: {split_hash}")
    if checkpoint is not None:
        validate_checkpoint_identity(spec, checkpoint)
        checkpoint_hash = _sha256(
            checkpoint.get("split_manifest_sha256"),
            f"{spec.key} checkpoint split_manifest_sha256",
        )
        if checkpoint_hash != split_hash:
            raise ValueError(f"{spec.key} checkpoint and metadata use different splits")
        if spec.loader_kind == "official_arch_v2_hparams" and "model_config" in payload:
            if _normalized(payload["model_config"]) != _normalized(checkpoint["model_config"]):
                raise ValueError("Official-arch checkpoint and metadata model_config differ")
        if spec.loader_kind == "geneflowv2":
            for field in ("model_config", "training_config"):
                if _normalized(payload[field]) != _normalized(checkpoint[field]):
                    raise ValueError(f"GeneFlowV2 checkpoint and metadata {field} differ")
    return spec


def validate_method_identity(
    method: str | MethodSpec,
    checkpoint: Mapping[str, Any],
    metadata: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> MethodSpec:
    """Validate a checkpoint and every supplied provenance JSON payload."""

    spec = validate_checkpoint_identity(method, checkpoint)
    if metadata is None:
        return spec
    if isinstance(metadata, Mapping):
        payloads: Sequence[Mapping[str, Any]] = (metadata,)
    elif isinstance(metadata, Sequence) and not isinstance(metadata, (str, bytes)):
        if not metadata:
            raise ValueError("metadata sequence must be non-empty")
        payloads = metadata
    else:
        raise TypeError("metadata must be a mapping or sequence of mappings")
    for payload in payloads:
        validate_metadata_identity(spec, payload, checkpoint=checkpoint)
    return spec


def authenticate_checkpoint(
    method: str | MethodSpec,
    checkpoint_path: str | Path | None = None,
    *,
    split_manifest_path: str | Path = DEFAULT_SPLIT_MANIFEST,
) -> Mapping[str, Any]:
    """Run the established heavyweight on-disk authenticator only on demand."""

    spec = get_method(method)
    requested_path = Path(checkpoint_path or spec.default_checkpoint).expanduser()
    if not requested_path.is_absolute():
        requested_path = Path.cwd() / requested_path
    if (
        requested_path.name != "best_checkpoint.pt"
        or requested_path.parent.name != "checkpoints"
    ):
        raise ValueError("Checkpoint must be RUN_ROOT/checkpoints/best_checkpoint.pt")
    # Validate the logical checkpoint name before resolving it. The official
    # reproduction stores best_checkpoint.pt as a same-directory symlink to the
    # epoch checkpoint; resolving first changes the basename and falsely rejects
    # that authenticated best-checkpoint pointer.
    requested_checkpoint_dir = requested_path.parent.resolve()
    path = requested_path.resolve()
    if path.parent != requested_checkpoint_dir:
        raise ValueError(
            "best_checkpoint.pt must resolve inside its declared checkpoints directory"
        )
    if spec.loader_kind == "official_reproduction":
        module = importlib.import_module(spec.loader_module)
        checkpoint, _ = module.checkpoint_payload(path)
        metadata_path, metadata = module.read_training_config(path)
        validate_method_identity(spec, checkpoint, metadata)
        result = {
            "method_key": spec.key,
            "checkpoint_path": str(path),
            "metadata_paths": (str(Path(metadata_path).resolve()),),
            "split_manifest_sha256": checkpoint["split_manifest_sha256"],
        }
    elif spec.loader_kind == "official_arch_v2_hparams":
        module = importlib.import_module(spec.loader_module)
        checkpoint, _ = module.checkpoint_payload(path)
        config_path, config, marker_path, marker = module.read_provenance(path)
        validate_method_identity(spec, checkpoint, (config, marker))
        result = {
            "method_key": spec.key,
            "checkpoint_path": str(path),
            "metadata_paths": (
                str(Path(config_path).resolve()),
                str(Path(marker_path).resolve()),
            ),
            "split_manifest_sha256": checkpoint["split_manifest_sha256"],
        }
    else:
        validator = importlib.import_module("eval.validate_model_checkpoint")
        authenticated = validator.validate_v2_ready(
            path, Path(split_manifest_path).resolve(), spec.v2_variant
        )
        if authenticated.get("expected_variant") != spec.v2_variant:
            raise ValueError("Authoritative GeneFlowV2 validator returned the wrong variant")
        authenticated_path = Path(
            str(authenticated.get("best_checkpoint_path", ""))
        ).resolve()
        if authenticated_path != path:
            raise ValueError(
                "Authoritative GeneFlowV2 validator authenticated another checkpoint"
            )
        # All loader kinds expose one normalized key to model_runtime. The
        # authoritative GeneFlowV2 validator historically called this field
        # ``best_checkpoint_path``; retain that provenance field as well.
        result = {
            "method_key": spec.key,
            **dict(authenticated),
            "checkpoint_path": str(authenticated_path),
        }
    return MappingProxyType(result)


__all__ = [
    "C1_SPLIT_SHA256",
    "DEFAULT_SPLIT_MANIFEST",
    "GENEFLOWV2_ARCHITECTURE",
    "METHODS",
    "METHOD_BY_KEY",
    "METHOD_ORDER",
    "METHOD_REGISTRY",
    "MethodSpec",
    "PROJECT_ROOT",
    "authenticate_checkpoint",
    "get_method",
    "resolve_loader",
    "validate_checkpoint_identity",
    "validate_metadata_identity",
    "validate_method_identity",
]
