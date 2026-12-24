#!/usr/bin/env python3
"""Shared authentication helpers for the isolated five-model C1 evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


SEEDS = (1000, 2000, 3000)
C1_SPLIT_SHA256 = "408703b437c75d504f9d5c50702c9f8240ebe02906e19a05715531a7545e4d20"


@dataclass(frozen=True)
class MethodSpec:
    report_method: str
    display_name: str
    directory: str
    source_method: str
    v2_variant: str | None
    output_suffix: str


METHODS = (
    MethodSpec(
        "OfficialGeneFlow",
        "GeneFlow (reprod.)",
        "official",
        "GeneFlow-Spatial-Reproduction",
        None,
        "dopri5_conditional",
    ),
    MethodSpec(
        "GeneFlow-Global-V2-Matched",
        "GeneFlow-Matched",
        "matched",
        "GeneFlow-Global-V2-Matched",
        None,
        "dopri5_cfg1",
    ),
    MethodSpec(
        "GeneFlowV2-AllObserved",
        "All-observed",
        "all_observed",
        "GeneFlowV2",
        "all_observed",
        "dopri5_cfg1",
    ),
    MethodSpec(
        "GeneFlowV2-NoRanking",
        "No-ranking",
        "no_ranking",
        "GeneFlowV2",
        "no_ranking",
        "dopri5_cfg1",
    ),
    MethodSpec(
        "GeneFlowV2",
        "Full GeneFlowV2",
        "full_v2",
        "GeneFlowV2",
        "full_v2",
        "dopri5_cfg1",
    ),
)
METHOD_BY_REPORT = {method.report_method: method for method in METHODS}


SHARED_GENERATION_IMPLEMENTATION_KEYS = (
    "evaluation_utils",
    "dataset",
    "spatial_split",
    "adata_parser",
)
GENERATION_RUNTIME_KEYS = (
    "python",
    "torch",
    "torchvision",
    "numpy",
    "device_type",
    "cuda_runtime",
    "generation_dtype",
)
METRIC_RUNTIME_KEYS = (
    "python",
    "torch",
    "torchvision",
    "numpy",
    "scipy",
    "scikit_image",
    "lpips",
    "timm",
    "device_type",
    "cuda_runtime",
)
METHOD_PROVENANCE_SHA256_FIELDS = (
    "checkpoint_sha256",
    "latest_checkpoint_sha256",
    "run_config_sha256",
    "baseline_config_sha256",
    "training_config_sha256",
    "run_marker_sha256",
    "reference_v2_checkpoint_sha256",
    "reference_v2_config_sha256",
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cell_id_sha256(cell_ids: Sequence[str]) -> str:
    payload = "\n".join(sorted(set(str(value) for value in cell_ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return json.load(handle)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def require_sha256(value: Any, context: str) -> str:
    text = str(value or "").lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"Missing or invalid SHA256 for {context}")
    return text


def require_int(payload: Mapping[str, Any], field: str, context: str | Path) -> int:
    if field not in payload or isinstance(payload[field], bool):
        raise ValueError(f"Missing or invalid integer {field} for {context}")
    try:
        value = int(payload[field])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Missing or invalid integer {field} for {context}") from error
    return value


def validated_sha256_mapping(value: Any, context: str | Path) -> dict[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"Missing implementation SHA256 mapping for {context}")
    return {
        str(name): require_sha256(digest, f"{context}/{name}")
        for name, digest in value.items()
    }


def selected_runtime(
    protocol: Mapping[str, Any],
    keys: Sequence[str],
    context: str,
) -> dict[str, Any]:
    runtime = protocol.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError(f"{context} has no runtime provenance")
    missing = [key for key in keys if key not in runtime]
    if missing:
        raise ValueError(f"{context} runtime is missing {missing}")
    return {key: runtime[key] for key in keys}


def present_value(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    """Preserve absent versus explicitly-null provenance during comparison."""

    if field not in payload:
        return {"present": False}
    return {"present": True, "value": payload[field]}


def present_sha256(
    payload: Mapping[str, Any], field: str, context: str | Path
) -> dict[str, Any]:
    if field not in payload:
        return {"present": False}
    return {
        "present": True,
        "value": require_sha256(payload[field], f"{context}/{field}"),
    }


def run_directory(result_root: str | Path, method: MethodSpec, seed: int) -> Path:
    return (
        Path(result_root)
        / "corpora"
        / method.directory
        / f"seed_{int(seed)}_{method.output_suffix}"
    )


def expected_runs(result_root: str | Path) -> list[tuple[MethodSpec, int, Path]]:
    return [
        (method, seed, run_directory(result_root, method, seed))
        for method in METHODS
        for seed in SEEDS
    ]


@dataclass(frozen=True)
class AuthenticatedRun:
    method: MethodSpec
    seed: int
    root: Path
    generation_protocol: Mapping[str, Any]
    metric_protocol: Mapping[str, Any]
    summary: Mapping[str, Any]
    cell_ids: tuple[str, ...]
    noise: Mapping[str, tuple[int, str]]
    real_images: Mapping[str, tuple[str, str]]


def verify_self_hash(payload: Mapping[str, Any], field: str, context: Path) -> str:
    expected = require_sha256(payload.get(field), f"{context}/{field}")
    unhashed = dict(payload)
    unhashed.pop(field, None)
    if canonical_payload_sha256(unhashed) != expected:
        raise ValueError(f"Self-hash mismatch for {context}")
    return expected


def verify_completion_artifacts(
    root: Path,
    generation_complete: Mapping[str, Any],
    metrics_complete: Mapping[str, Any],
) -> None:
    if generation_complete.get("complete") is not True:
        raise ValueError(f"Generation is not marked complete: {root}")
    if metrics_complete.get("complete") is not True:
        raise ValueError(f"Metrics are not marked complete: {root}")
    generation_artifacts = {
        "pairs_manifest.csv": generation_complete.get("pairs_manifest_sha256"),
        "generation_batches.csv": generation_complete.get("generation_batches_sha256"),
    }
    for filename, expected_value in generation_artifacts.items():
        expected = require_sha256(expected_value, f"{root}/{filename}")
        if file_sha256(root / filename) != expected:
            raise ValueError(f"Completed generation artifact changed: {root / filename}")
    metric_artifacts = metrics_complete.get("artifacts_sha256")
    if not isinstance(metric_artifacts, Mapping):
        raise ValueError(f"metrics_complete.json has no artifact hashes: {root}")
    for filename in (
        "metric_protocol.json",
        "per_pair_metrics.csv",
        "evaluation_summary.json",
    ):
        expected = require_sha256(metric_artifacts.get(filename), f"{root}/{filename}")
        if file_sha256(root / filename) != expected:
            raise ValueError(f"Completed metric artifact changed: {root / filename}")


def fixed_generation_fingerprint(protocol: Mapping[str, Any]) -> Mapping[str, Any]:
    preprocessing = protocol.get("data_preprocessing") or {}
    subset = protocol.get("subset_selection") or {}
    dopri5 = protocol.get("dopri5") or {}
    implementation = validated_sha256_mapping(
        protocol.get("implementation_sha256"), "generation protocol"
    )
    missing_implementation = [
        key for key in SHARED_GENERATION_IMPLEMENTATION_KEYS if key not in implementation
    ]
    if missing_implementation:
        raise ValueError(
            "Generation protocol is missing shared implementation hashes: "
            f"{missing_implementation}"
        )
    shared_corpus_sha256 = implementation.get("shared_corpus_and_metrics")
    if shared_corpus_sha256 is None:
        # GeneFlowV2 directly executes this evaluator; the official and matched
        # adapters record the same file under shared_corpus_and_metrics.
        shared_corpus_sha256 = implementation.get("evaluator")
    if shared_corpus_sha256 is None:
        raise ValueError(
            "Generation protocol has no shared corpus/integrator implementation hash"
        )
    return {
        "shared_corpus_and_metrics_sha256": require_sha256(
            shared_corpus_sha256, "generation protocol/shared corpus and integrator"
        ),
        "shared_implementation_sha256": {
            key: implementation[key]
            for key in SHARED_GENERATION_IMPLEMENTATION_KEYS
        },
        "scientific_runtime": selected_runtime(
            protocol, GENERATION_RUNTIME_KEYS, "Generation protocol"
        ),
        "evaluation_utils_version": protocol.get("evaluation_utils_version"),
        "adata_sha256": protocol.get("adata_sha256"),
        "image_paths_manifest_sha256": protocol.get("image_paths_manifest_sha256"),
        "split_manifest_sha256": protocol.get("split_manifest_sha256"),
        "evaluation_cell_id_sha256": protocol.get("evaluation_cell_id_sha256"),
        "evaluation_cell_count": protocol.get("evaluation_cell_count"),
        "full_validation_cell_count": protocol.get("full_validation_cell_count"),
        "gene_count": protocol.get("gene_count"),
        "gene_names_sha256": protocol.get("gene_names_sha256"),
        "image_size": protocol.get("image_size"),
        "image_channels": protocol.get("image_channels"),
        "metric_image_channels": protocol.get("metric_image_channels"),
        "stain_normalization": protocol.get("stain_normalization"),
        "save_aux": protocol.get("save_aux"),
        "data_preprocessing": {
            "layer": preprocessing.get("layer"),
            "gene_symbols": preprocessing.get("gene_symbols"),
            "missing_gene_symbols": preprocessing.get("missing_gene_symbols"),
            "concat_mask": bool(preprocessing.get("concat_mask", False)),
            "cell_type": preprocessing.get("cell_type"),
            "exclude_cell_type": preprocessing.get("exclude_cell_type"),
            "cell_type_label": preprocessing.get("cell_type_label"),
            "min_total_counts": preprocessing.get("min_total_counts"),
            "max_total_counts": preprocessing.get("max_total_counts"),
            "min_total_pct": preprocessing.get("min_total_pct"),
            "max_total_pct": preprocessing.get("max_total_pct"),
            "nsamples_test": preprocessing.get("nsamples_test"),
            "normalize_aux": bool(preprocessing.get("normalize_aux", False)),
        },
        "subset_selection": {
            "max_samples": subset.get("max_samples"),
            "selection_seed": subset.get("selection_seed"),
            "rule": subset.get("rule"),
        },
        "noise_rule": protocol.get("noise_rule"),
        "solver": protocol.get("solver"),
        "generation_steps": protocol.get("generation_steps"),
        "generation_batch_size": protocol.get("generation_batch_size"),
        "guidance_scale": protocol.get("guidance_scale"),
        "dopri5": {
            "initial_dt": dopri5.get("initial_dt"),
            "rtol": dopri5.get("rtol"),
            "atol": dopri5.get("atol"),
        },
    }


def scientific_metric_fingerprint(protocol: Mapping[str, Any]) -> Mapping[str, Any]:
    weights = protocol.get("model_weights")
    if not isinstance(weights, Mapping):
        raise ValueError("Metric protocol has no model-weight provenance")
    inception = weights.get("inception") or {}
    lpips = weights.get("lpips") or {}
    uni2h = weights.get("uni2h") or {}
    calibration = lpips.get("calibration") or {}
    backbone = lpips.get("backbone_cache") or []
    return {
        "implementation_sha256": validated_sha256_mapping(
            protocol.get("implementation_sha256"), "metric protocol"
        ),
        "scientific_runtime": selected_runtime(
            protocol, METRIC_RUNTIME_KEYS, "Metric protocol"
        ),
        "version": protocol.get("version"),
        "metric_batch_size": protocol.get("metric_batch_size"),
        "skip_inception": protocol.get("skip_inception"),
        "skip_lpips": protocol.get("skip_lpips"),
        "skip_uni2h": protocol.get("skip_uni2h"),
        "lpips_net": protocol.get("lpips_net"),
        "kid_subset_size": protocol.get("kid_subset_size"),
        "kid_num_subsets": protocol.get("kid_num_subsets"),
        "kid_seed": protocol.get("kid_seed"),
        "inception": {
            "enum": inception.get("enum"),
            "sha256": require_sha256(
                inception.get("sha256"), "metric protocol/Inception weights"
            ),
        },
        "lpips": {
            "package_version": lpips.get("package_version"),
            "network": lpips.get("network"),
            "calibration_sha256": require_sha256(
                calibration.get("sha256"), "metric protocol/LPIPS calibration"
            ),
            "backbone_sha256": sorted(
                require_sha256(
                    item.get("sha256"), "metric protocol/LPIPS backbone"
                )
                for item in backbone
                if isinstance(item, Mapping)
            ),
        },
        "uni2h_sha256": require_sha256(
            uni2h.get("sha256"), "metric protocol/UNI2-h weights"
        ),
    }


def require_finite_float(
    payload: Mapping[str, Any], field: str, context: str | Path
) -> float:
    if field not in payload:
        raise ValueError(f"Missing {field} for {context}")
    try:
        value = float(payload[field])
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid {field} for {context}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field} for {context}")
    return value


def validate_v2_variant_contract(
    method: MethodSpec, protocol: Mapping[str, Any], root: Path
) -> None:
    if method.v2_variant is None:
        return
    contract = protocol.get("variant_contract")
    model_config = protocol.get("model_config")
    training_config = protocol.get("training_config")
    if not isinstance(contract, Mapping):
        raise ValueError(f"GeneFlowV2 variant contract is missing: {root}")
    if not isinstance(model_config, Mapping) or not isinstance(training_config, Mapping):
        raise ValueError(f"GeneFlowV2 model/training configuration is missing: {root}")
    required_contract_fields = {
        "routing_mode",
        "condition_ranking_weight",
        "selection_ranking_weight",
        "recorded_ablation_variant",
        "reference_v2_config",
        "reference_v2_config_sha256",
    }
    missing = sorted(required_contract_fields.difference(contract))
    if missing:
        raise ValueError(f"GeneFlowV2 variant contract is missing {missing}: {root}")

    routing_mode = str(contract["routing_mode"])
    condition_weight = require_finite_float(
        contract, "condition_ranking_weight", f"{root}/variant_contract"
    )
    selection_weight = require_finite_float(
        contract, "selection_ranking_weight", f"{root}/variant_contract"
    )
    configured_routing = str(model_config.get("routing_mode", "hard"))
    configured_condition = require_finite_float(
        training_config, "condition_ranking_weight", f"{root}/training_config"
    )
    configured_selection = require_finite_float(
        training_config, "selection_ranking_weight", f"{root}/training_config"
    )
    if routing_mode != configured_routing:
        raise ValueError(f"GeneFlowV2 contract/model routing mismatch: {root}")
    if condition_weight != configured_condition or selection_weight != configured_selection:
        raise ValueError(f"GeneFlowV2 contract/training ranking-weight mismatch: {root}")

    recorded_ablation = contract["recorded_ablation_variant"]
    reference_path = contract["reference_v2_config"]
    reference_sha = contract["reference_v2_config_sha256"]
    if method.v2_variant == "full_v2":
        if recorded_ablation not in (None, ""):
            raise ValueError(f"Full GeneFlowV2 declares an ablation: {root}")
        if routing_mode != "hard" or condition_weight <= 0.0 or selection_weight <= 0.0:
            raise ValueError(f"Full GeneFlowV2 contract has invalid routing/ranking semantics: {root}")
        if reference_path not in (None, "") or reference_sha not in (None, ""):
            raise ValueError(f"Full GeneFlowV2 unexpectedly declares a reference config: {root}")
    elif method.v2_variant == "all_observed":
        if recorded_ablation != "all_observed" or routing_mode != "all_observed":
            raise ValueError(f"All-observed contract has invalid routing semantics: {root}")
        if condition_weight <= 0.0 or selection_weight <= 0.0:
            raise ValueError(f"All-observed contract dropped ranking losses: {root}")
        if not str(reference_path or ""):
            raise ValueError(f"All-observed contract has no Full GeneFlowV2 reference: {root}")
        require_sha256(reference_sha, f"{root}/variant reference config")
    elif method.v2_variant == "no_ranking":
        if recorded_ablation != "no_ranking" or routing_mode != "hard":
            raise ValueError(f"No-ranking contract has invalid routing semantics: {root}")
        if condition_weight != 0.0 or selection_weight != 0.0:
            raise ValueError(f"No-ranking contract retains a ranking loss: {root}")
        if not str(reference_path or ""):
            raise ValueError(f"No-ranking contract has no Full GeneFlowV2 reference: {root}")
        require_sha256(reference_sha, f"{root}/variant reference config")


def method_provenance_fingerprint(
    method: MethodSpec, protocol: Mapping[str, Any], root: Path
) -> Mapping[str, Any]:
    fingerprint: dict[str, Any] = {
        field: present_sha256(protocol, field, root)
        for field in METHOD_PROVENANCE_SHA256_FIELDS
    }
    for field in (
        "checkpoint_path",
        "latest_checkpoint_path",
        "run_config_path",
        "baseline_config_path",
        "training_config_path",
        "run_marker_path",
        "reference_v2_checkpoint_path",
        "reference_v2_config_path",
        "checkpoint_epoch",
        "completed_training_epoch",
        "checkpoint_selection_score",
        "weights",
        "model_config",
        "training_config",
        "evaluation_suite",
        "variant_contract",
    ):
        fingerprint[field] = present_value(protocol, field)
    fingerprint["generation_implementation_sha256"] = validated_sha256_mapping(
        protocol.get("implementation_sha256"), f"{root}/generation implementation"
    )

    required_hashes: tuple[str, ...]
    if method.report_method == "OfficialGeneFlow":
        required_hashes = ("checkpoint_sha256", "training_config_sha256")
    elif method.report_method == "GeneFlow-Global-V2-Matched":
        required_hashes = (
            "checkpoint_sha256",
            "latest_checkpoint_sha256",
            "baseline_config_sha256",
            "run_marker_sha256",
            "reference_v2_checkpoint_sha256",
            "reference_v2_config_sha256",
        )
    else:
        required_hashes = (
            "checkpoint_sha256",
            "latest_checkpoint_sha256",
            "run_config_sha256",
        )
        if not isinstance(protocol.get("training_config"), Mapping):
            raise ValueError(f"GeneFlowV2 protocol has no training configuration: {root}")
    missing = [field for field in required_hashes if field not in protocol]
    if missing:
        raise ValueError(f"Required training provenance is missing {missing}: {root}")
    return fingerprint


def validate_cross_v2_references(runs: Sequence[AuthenticatedRun]) -> None:
    by_method: dict[str, list[AuthenticatedRun]] = {}
    for run in runs:
        by_method.setdefault(run.method.report_method, []).append(run)

    full = by_method["GeneFlowV2"][0].generation_protocol
    full_checkpoint_sha = require_sha256(
        full.get("checkpoint_sha256"), "Full GeneFlowV2 checkpoint"
    )
    full_config_sha = require_sha256(
        full.get("run_config_sha256"), "Full GeneFlowV2 run config"
    )
    full_model = full.get("model_config")
    full_training = full.get("training_config")
    if not isinstance(full_model, Mapping) or not isinstance(full_training, Mapping):
        raise ValueError("Full GeneFlowV2 protocol has no model/training configuration")

    for report_method in ("GeneFlowV2-AllObserved", "GeneFlowV2-NoRanking"):
        protocol = by_method[report_method][0].generation_protocol
        contract = protocol["variant_contract"]
        if require_sha256(
            contract.get("reference_v2_config_sha256"),
            f"{report_method} Full GeneFlowV2 reference config",
        ) != full_config_sha:
            raise ValueError(f"{report_method} does not reference the evaluated Full GeneFlowV2 config")

    all_observed = by_method["GeneFlowV2-AllObserved"][0].generation_protocol
    expected_all_model = dict(full_model)
    expected_all_model["routing_mode"] = "all_observed"
    if dict(all_observed["model_config"]) != expected_all_model:
        raise ValueError("All-observed model differs from evaluated Full GeneFlowV2 beyond routing")
    if dict(all_observed["training_config"]) != dict(full_training):
        raise ValueError("All-observed training differs from evaluated Full GeneFlowV2")

    no_ranking = by_method["GeneFlowV2-NoRanking"][0].generation_protocol
    expected_no_training = dict(full_training)
    expected_no_training["condition_ranking_weight"] = 0.0
    expected_no_training["selection_ranking_weight"] = 0.0
    if dict(no_ranking["model_config"]) != dict(full_model):
        raise ValueError("No-ranking model differs from evaluated Full GeneFlowV2")
    if dict(no_ranking["training_config"]) != expected_no_training:
        raise ValueError("No-ranking training differs from evaluated Full GeneFlowV2 beyond ranking")

    matched = by_method["GeneFlow-Global-V2-Matched"][0].generation_protocol
    if require_sha256(
        matched.get("reference_v2_checkpoint_sha256"),
        "GeneFlow-Matched Full GeneFlowV2 reference checkpoint",
    ) != full_checkpoint_sha:
        raise ValueError("GeneFlow-Matched does not reference the evaluated Full GeneFlowV2 checkpoint")
    if require_sha256(
        matched.get("reference_v2_config_sha256"),
        "GeneFlow-Matched Full GeneFlowV2 reference config",
    ) != full_config_sha:
        raise ValueError("GeneFlow-Matched does not reference the evaluated Full GeneFlowV2 config")


def validate_fixed_protocol(protocol: Mapping[str, Any], seed: int, root: Path) -> None:
    expected = {
        "evaluation_utils_version": 2,
        "generation_seeds": [int(seed)],
        "solver": "dopri5",
        "generation_steps": 50,
        "generation_batch_size": 4,
        "guidance_scale": 1.0,
        "metric_image_channels": "RGB channels 0:3 only",
        "stain_normalization": False,
        "save_aux": False,
    }
    observed = {key: protocol.get(key) for key in expected}
    if observed != expected:
        raise ValueError(f"Generation protocol is not frozen at {root}: {observed}")
    if protocol.get("split_manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError(f"Evaluation does not use the frozen C1 split: {root}")
    subset = protocol.get("subset_selection") or {}
    if int(subset.get("max_samples", 0)) != -1 or int(
        subset.get("selection_seed", -1)
    ) != 42:
        raise ValueError(f"Evaluation does not use the complete guarded validation set: {root}")
    dopri5 = protocol.get("dopri5") or {}
    expected_dopri5 = {"initial_dt": 0.01, "rtol": 0.001, "atol": 0.0001}
    for key, expected_value in expected_dopri5.items():
        if not math.isclose(
            float(dopri5.get(key, math.nan)), expected_value, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"DOPRI5 {key} differs at {root}")


def validate_fixed_metrics(protocol: Mapping[str, Any], root: Path) -> None:
    expected = {
        "version": 1,
        "metric_batch_size": 4,
        "skip_inception": False,
        "skip_lpips": False,
        "skip_uni2h": False,
        "lpips_net": "alex",
        "kid_subset_size": 1000,
        "kid_num_subsets": 50,
        "kid_seed": 42,
    }
    observed = {key: protocol.get(key) for key in expected}
    if observed != expected:
        raise ValueError(f"Metric protocol is not frozen at {root}: {observed}")


def authenticate_run(method: MethodSpec, seed: int, root: str | Path) -> AuthenticatedRun:
    root = Path(root).resolve()
    generation_protocol = read_json(root / "generation_protocol.json")
    generation_complete = read_json(root / "generation_complete.json")
    metric_protocol = read_json(root / "metric_protocol.json")
    metrics_complete = read_json(root / "metrics_complete.json")
    summary = read_json(root / "evaluation_summary.json")
    cell_ids_payload = read_json(root / "evaluation_cell_ids.json")
    if not isinstance(cell_ids_payload, list) or not cell_ids_payload:
        raise ValueError(f"Invalid evaluation_cell_ids.json: {root}")
    cell_ids = tuple(str(value) for value in cell_ids_payload)
    if len(cell_ids) != len(set(cell_ids)):
        raise ValueError(f"Duplicate evaluation cell IDs: {root}")

    generation_hash = verify_self_hash(
        generation_protocol, "protocol_sha256", root / "generation_protocol.json"
    )
    metric_hash = verify_self_hash(
        metric_protocol, "metric_protocol_sha256", root / "metric_protocol.json"
    )
    verify_completion_artifacts(root, generation_complete, metrics_complete)
    if generation_complete.get("protocol_sha256") != generation_hash:
        raise ValueError(f"Generation completion/protocol mismatch: {root}")
    if metrics_complete.get("generation_protocol_sha256") != generation_hash:
        raise ValueError(f"Metric completion/generation mismatch: {root}")
    if metrics_complete.get("metric_protocol_sha256") != metric_hash:
        raise ValueError(f"Metric completion/protocol mismatch: {root}")
    if metric_protocol.get("generation_protocol_sha256") != generation_hash:
        raise ValueError(f"Metric protocol/generation mismatch: {root}")
    if metric_protocol.get("generation_completion_sha256") != file_sha256(
        root / "generation_complete.json"
    ):
        raise ValueError(f"Metric protocol/generation-completion mismatch: {root}")
    if metric_protocol.get("pairs_manifest_sha256") != file_sha256(
        root / "pairs_manifest.csv"
    ):
        raise ValueError(f"Metric protocol/pairs-manifest mismatch: {root}")
    if summary.get("protocol_sha256") != generation_hash:
        raise ValueError(f"Summary/generation protocol mismatch: {root}")
    if summary.get("metric_protocol_sha256") != metric_hash:
        raise ValueError(f"Summary/metric protocol mismatch: {root}")

    if generation_protocol.get("method") != method.source_method:
        raise ValueError(
            f"{method.report_method} expects source {method.source_method}, got "
            f"{generation_protocol.get('method')}: {root}"
        )
    if method.v2_variant is not None:
        if generation_protocol.get("v2_variant") != method.v2_variant:
            raise ValueError(f"GeneFlowV2 variant identity mismatch for {method.report_method}: {root}")
        if generation_protocol.get("report_method") != method.report_method:
            raise ValueError(f"GeneFlowV2 report-method provenance mismatch: {root}")
        validate_v2_variant_contract(method, generation_protocol, root)
    validate_fixed_protocol(generation_protocol, seed, root)
    validate_fixed_metrics(metric_protocol, root)
    evaluation_cell_count = require_int(
        generation_protocol, "evaluation_cell_count", root / "generation_protocol.json"
    )
    full_validation_cell_count = require_int(
        generation_protocol,
        "full_validation_cell_count",
        root / "generation_protocol.json",
    )
    if evaluation_cell_count != full_validation_cell_count:
        raise ValueError(f"Evaluation does not cover the full validation set: {root}")
    if evaluation_cell_count != len(cell_ids):
        raise ValueError(f"Evaluation cell count differs from saved IDs: {root}")
    generation_seeds = generation_protocol.get("generation_seeds")
    if not isinstance(generation_seeds, list):
        raise ValueError(f"Generation protocol has invalid seeds: {root}")
    generation_seed_count = len(generation_seeds)
    expected_aux_count = (
        evaluation_cell_count
        * generation_seed_count
        * max(
            0,
            require_int(
                generation_protocol,
                "image_channels",
                root / "generation_protocol.json",
            )
            - 3,
        )
        if generation_protocol.get("save_aux") is True
        else 0
    )
    completion_counts = {
        "cell_count": evaluation_cell_count,
        "generation_seed_count": generation_seed_count,
        "generated_rgb_count": evaluation_cell_count * generation_seed_count,
        "generated_aux_count": expected_aux_count,
    }
    observed_completion_counts = {
        field: require_int(
            generation_complete, field, root / "generation_complete.json"
        )
        for field in completion_counts
    }
    if observed_completion_counts != completion_counts:
        raise ValueError(
            f"Generation completion counts are inconsistent at {root}: "
            f"observed={observed_completion_counts}, expected={completion_counts}"
        )
    if cell_id_sha256(cell_ids) != generation_protocol.get("evaluation_cell_id_sha256"):
        raise ValueError(f"Evaluation cell-ID hash mismatch: {root}")
    if summary.get("generation_seeds") != [int(seed)]:
        raise ValueError(f"Summary generation seed mismatch: {root}")
    if int(summary.get("sample_count", -1)) != len(cell_ids):
        raise ValueError(f"Summary sample count mismatch: {root}")

    pair_rows = read_csv_rows(root / "pairs_manifest.csv")
    if len(pair_rows) != len(cell_ids):
        raise ValueError(f"pairs_manifest row count mismatch: {root}")
    expected_cells = set(cell_ids)
    noise: dict[str, tuple[int, str]] = {}
    real_images: dict[str, tuple[str, str]] = {}
    generated_paths: set[Path] = set()
    generated_directory = (root / "generated_rgb" / f"seed_{int(seed)}").resolve()
    for row in pair_rows:
        cell_id = str(row.get("cell_id", ""))
        if cell_id not in expected_cells or cell_id in noise:
            raise ValueError(f"Unexpected or duplicate pair row {cell_id!r}: {root}")
        if int(row.get("generation_seed", -1)) != int(seed):
            raise ValueError(f"Pair row generation seed mismatch: {root}")
        noise[cell_id] = (
            int(row.get("noise_seed", -1)),
            require_sha256(row.get("noise_sha256"), f"{root}/{cell_id} latent"),
        )
        if noise[cell_id][0] < 0:
            raise ValueError(f"Missing or invalid latent seed for {cell_id}: {root}")
        generated_path_value = row.get("generated_rgb_path")
        if not str(generated_path_value or ""):
            raise ValueError(f"Missing generated RGB path for {cell_id}: {root}")
        generated_path = Path(str(generated_path_value)).resolve()
        try:
            relative_generated_path = generated_path.relative_to(generated_directory)
        except ValueError as error:
            raise ValueError(
                f"Generated RGB path escapes {generated_directory}: {generated_path}"
            ) from error
        if not relative_generated_path.parts or generated_path in generated_paths:
            raise ValueError(f"Duplicate or invalid generated RGB path: {generated_path}")
        generated_paths.add(generated_path)
        require_sha256(
            row.get("generated_rgb_sha256"), f"{root}/{cell_id} generated RGB"
        )
        real_images[cell_id] = (
            str(Path(row.get("real_image_path", "")).resolve()),
            require_sha256(row.get("real_image_sha256"), f"{root}/{cell_id} real image"),
        )
    if set(noise) != expected_cells:
        raise ValueError(f"pairs_manifest does not cover the frozen cells: {root}")
    if len(set(noise.values())) != len(noise):
        raise ValueError(f"Latent (seed, SHA256) pairs are not unique within run: {root}")
    if len({value[1] for value in noise.values()}) != len(noise):
        raise ValueError(f"Latent SHA256 values are not unique within run: {root}")

    return AuthenticatedRun(
        method=method,
        seed=int(seed),
        root=root,
        generation_protocol=generation_protocol,
        metric_protocol=metric_protocol,
        summary=summary,
        cell_ids=cell_ids,
        noise=noise,
        real_images=real_images,
    )


def authenticate_suite(result_root: str | Path) -> list[AuthenticatedRun]:
    runs = [
        authenticate_run(method, seed, root)
        for method, seed, root in expected_runs(result_root)
    ]
    reference_cells = set(runs[0].cell_ids)
    reference_real = runs[0].real_images
    generation_fingerprint = fixed_generation_fingerprint(runs[0].generation_protocol)
    metric_fingerprint = scientific_metric_fingerprint(runs[0].metric_protocol)
    reference_noise: dict[int, Mapping[str, tuple[int, str]]] = {}
    provenance_by_method: dict[str, Mapping[str, Any]] = {}
    for run in runs:
        if set(run.cell_ids) != reference_cells:
            raise ValueError(f"Frozen evaluation cells differ: {run.root}")
        if run.real_images != reference_real:
            raise ValueError(f"Real-image provenance differs: {run.root}")
        if fixed_generation_fingerprint(run.generation_protocol) != generation_fingerprint:
            raise ValueError(f"Cross-model generation protocol differs: {run.root}")
        if scientific_metric_fingerprint(run.metric_protocol) != metric_fingerprint:
            raise ValueError(f"Cross-model metric model/settings differ: {run.root}")
        if run.seed not in reference_noise:
            reference_noise[run.seed] = run.noise
        elif run.noise != reference_noise[run.seed]:
            raise ValueError(
                f"Per-cell latent noise differs across models for seed {run.seed}: {run.root}"
            )
        provenance = method_provenance_fingerprint(
            run.method, run.generation_protocol, run.root
        )
        previous = provenance_by_method.setdefault(run.method.report_method, provenance)
        if provenance != previous:
            raise ValueError(
                f"{run.method.report_method} changes training/configuration provenance "
                "across seeds"
            )

    if set(reference_noise) != set(SEEDS):
        raise ValueError("The suite does not contain all frozen generation seeds")
    for cell_id in sorted(reference_cells):
        latent_pairs = [reference_noise[seed][cell_id] for seed in SEEDS]
        if len(set(latent_pairs)) != len(SEEDS):
            raise ValueError(
                f"Cell {cell_id!r} reuses a latent across generation seeds"
            )
        if len({latent_seed for latent_seed, _ in latent_pairs}) != len(SEEDS):
            raise ValueError(
                f"Cell {cell_id!r} reuses a latent seed across generation seeds"
            )
        if len({latent_sha for _, latent_sha in latent_pairs}) != len(SEEDS):
            raise ValueError(
                f"Cell {cell_id!r} reuses latent noise across generation seeds"
            )

    validate_cross_v2_references(runs)
    return runs
