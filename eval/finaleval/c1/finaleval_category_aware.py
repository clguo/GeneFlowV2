#!/usr/bin/env python3
"""C1 hooks for the certified five-category UNI2-h RNA evaluator.

The image metrics continue to use the frozen shared C1 implementation and the
foundation UNI2-h checkpoint.  Only the H&E-to-RNA evaluator authentication and
the reported pair-accuracy definition are replaced here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

import finaleval_core as core
from src.he2rna_validator import HE2RNA_VALIDATOR_FORMAT


HERE = Path(__file__).resolve().parent
HE2RNA_ROOT = HERE / "he2rna/results/uni2h_five_category_aware_spatial_block_v3_seed2718"
HE2RNA = HE2RNA_ROOT / "best_he2rna_validator.pt"
HE2RNA_CERTIFICATION = HE2RNA_ROOT / "training_protocol.json"

C1_OUTER_SPLIT_SHA256 = "408703b437c75d504f9d5c50702c9f8240ebe02906e19a05715531a7545e4d20"
C1_INNER_SPLIT_SHA256 = "35356e9d09dcba3bdcf56a704d9b038ef66795c90027757f46013b26fd87f212"
C1_HE2RNA_SHA256 = "d89820a877455ad38132c28e500b17b9859d71391ec3935fddc9ff6790127eb2"
C1_CELL_COUNT = 20_049
C1_GENE_COUNT = 282
C1_FINITE_PEARSON_GENES = 282
C1_EVALUATION_ID = "c1_finaleval_nine_metrics_v3_5class_smooth_l1_pair"
C1_TRAINING_VARIANT = "uni2h_c1_five_category_aware_head_v3"
LEGACY_IMAGE_STAGE_CORE_SHA256 = "b5361f2761152b689876eeb88cb6a2c07b12d18786b55b56ca34530f27b194a4"
C1_CATEGORIES = (
    "Endothelial cells",
    "Epithelial/Keratinocytes",
    "Fibroblasts/Stromal cells",
    "Macrophages/Myeloid cells",
    "Melanoma cells",
)
SMOOTH_L1_PAIR_KEY = "smooth_l1_pair_accuracy"
SMOOTH_L1_PAIR_DEFINITION = (
    "Fraction where mean gene-balanced Smooth-L1 distance from predicted "
    "standardized RNA to the true target is lower than to one deterministic "
    "global derangement; exact ties receive one half."
)


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _validate_c1_he2rna_evaluator(
    checkpoint_path: Path,
    certification_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, Mapping[str, Any], str]:
    """Authenticate the nested-split C1 evaluator and its outer-test audit."""
    for required in (checkpoint_path, certification_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    checkpoint_sha = core.file_sha256(checkpoint_path)
    if checkpoint_sha != C1_HE2RNA_SHA256:
        raise ValueError("C1 H&E-to-RNA checkpoint SHA256 mismatch")

    model, checkpoint = core.cycle.load_he2rna_validator(str(checkpoint_path), device)
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unexpected C1 H&E-to-RNA checkpoint format")
    if checkpoint.get("training_variant") != C1_TRAINING_VARIANT:
        raise ValueError("C1 evaluator is not the selected five-category variant")
    if checkpoint.get("split_manifest_sha256") != C1_OUTER_SPLIT_SHA256:
        raise ValueError("C1 evaluator outer split differs from the generated corpus")
    if checkpoint.get("selection_split_manifest_sha256") != C1_INNER_SPLIT_SHA256:
        raise ValueError("C1 evaluator inner split is not the audited spatial block split")
    if checkpoint.get("outer_test_evaluated_during_selection") is not False:
        raise ValueError("C1 outer test was used during model selection")
    if checkpoint.get("independent_test_role") not in {
        "outer_spatial_holdout",
        "outer_spatial_holdout_evaluated_once_after_selection",
    }:
        raise ValueError("C1 outer test role is not independent post-selection evaluation")
    if int((checkpoint.get("split_counts") or {}).get("independent_outer_test", -1)) != C1_CELL_COUNT:
        raise ValueError("C1 checkpoint records the wrong independent-test count")

    config = checkpoint.get("model_config") or {}
    backbone_name = config.get("backbone_name", config.get("backbone"))
    robust = (
        backbone_name == "uni2h"
        and config.get("freeze_backbone") is False
        and config.get("preprocessing_mode") == "roi_crop"
        and float(config.get("context_fraction", -1.0)) == 0.0
        and int(config.get("num_genes", -1)) == C1_GENE_COUNT
    )
    if not robust:
        raise ValueError("C1 evaluator is not the frozen robust ROI-only UNI2-h model")
    if len(checkpoint.get("gene_names") or ()) != C1_GENE_COUNT:
        raise ValueError("C1 evaluator gene count mismatch")
    training = checkpoint.get("training") or {}
    if tuple(training.get("effective_fit_categories") or ()) != C1_CATEGORIES:
        raise ValueError("C1 evaluator does not use the exact five-category ontology")
    if list(training.get("excluded_dataset_categories") or ()):
        raise ValueError("C1 evaluator excluded one or more dataset categories")

    certification = _read_json(certification_path)
    if Path(str(certification.get("checkpoint", ""))).resolve() != checkpoint_path.resolve():
        raise ValueError("C1 evaluator certification points to another checkpoint")
    if certification.get("outer_split_manifest_sha256") != C1_OUTER_SPLIT_SHA256:
        raise ValueError("C1 evaluator certification uses another outer split")
    if certification.get("selection_split_manifest_sha256") != C1_INNER_SPLIT_SHA256:
        raise ValueError("C1 evaluator certification uses another inner split")
    if certification.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError("C1 evaluator certification has the wrong checkpoint SHA256")
    if certification.get("training_variant") != C1_TRAINING_VARIANT:
        raise ValueError("C1 evaluator certification has the wrong training variant")
    if certification.get("outer_test_evaluated_during_selection") is not False:
        raise ValueError("C1 evaluator certification used outer test during selection")
    if int(certification.get("independent_outer_test_count", -1)) != C1_CELL_COUNT:
        raise ValueError("C1 evaluator certification has the wrong test count")
    if int(certification.get("effective_category_count", -1)) != len(C1_CATEGORIES):
        raise ValueError("C1 evaluator certification has the wrong category count")

    provenance = checkpoint.get("backbone_provenance") or {}
    if provenance.get("initialization_sha256") != core.UNI2H_FOUNDATION_SHA256:
        raise ValueError("C1 evaluator was initialized from unexpected UNI2-h weights")

    certified_metrics = certification.get("independent_test_metrics") or {}
    checkpoint_metrics = checkpoint.get("independent_test_metrics") or {}
    if certified_metrics != checkpoint_metrics:
        raise ValueError("Checkpoint and certification independent-test metrics differ")
    pearson = float(certified_metrics.get("mean_gene_pearson", float("nan")))
    finite_genes = int(certified_metrics.get("finite_pearson_genes", -1))
    certified_gene_count = int(certified_metrics.get("num_genes", -1))
    if (
        not math.isfinite(pearson)
        or finite_genes != C1_FINITE_PEARSON_GENES
        or certified_gene_count != C1_GENE_COUNT
    ):
        raise ValueError("C1 evaluator independent-test audit is incomplete")

    completion_path = certification_path.parent / "training_complete.json"
    metrics_path = certification_path.parent / "independent_test_metrics.json"
    completion = _read_json(completion_path)
    if completion.get("complete") is not True:
        raise ValueError("C1 evaluator training is not marked complete")
    expected_hashes = {
        "checkpoint_sha256": checkpoint_sha,
        "independent_test_metrics_sha256": core.file_sha256(metrics_path),
        "training_protocol_sha256": core.file_sha256(certification_path),
    }
    if {key: completion.get(key) for key in expected_hashes} != expected_hashes:
        raise ValueError("C1 evaluator completion hashes do not authenticate its artifacts")
    return model, checkpoint, checkpoint_sha


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


_shared_finalize_metrics = core.finalize_metrics
_shared_authenticate_stage_marker = core._authenticate_stage_marker


def _authenticate_c1_stage_marker(
    output: Path,
    marker_name: str,
    expected_source_sha: str,
    spec: core.EvaluationSpec,
) -> Mapping[str, Any]:
    """Accept the audited legacy image stage while enforcing its own core hash."""
    marker = _read_json(output / marker_name)
    is_audited_legacy_image = (
        marker_name == "image_metrics_complete.json"
        and marker.get("finaleval_core_sha256") == LEGACY_IMAGE_STAGE_CORE_SHA256
    )
    if not is_audited_legacy_image:
        return _shared_authenticate_stage_marker(
            output, marker_name, expected_source_sha, spec
        )
    if marker.get("complete") is not True:
        raise ValueError(f"Incomplete stage marker: {output / marker_name}")
    if marker.get("source_generation_protocol_file_sha256") != expected_source_sha:
        raise ValueError(f"Stage marker belongs to a different generated corpus: {marker_name}")
    if marker.get("method_key") != spec.key or not core._isclose(marker.get("cfg"), spec.cfg):
        raise ValueError(f"Stage marker belongs to a different method/CFG: {marker_name}")
    outputs = marker.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise ValueError(f"Stage marker has no authenticated outputs: {marker_name}")
    for name, metadata in outputs.items():
        path = output / str(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = core._require_sha256(
            (metadata or {}).get("sha256"), f"{marker_name}/{name}"
        )
        if core.file_sha256(path) != expected:
            raise ValueError(f"Completed stage artifact changed: {path}")
    return marker


def _finalize_c1_metrics(
    spec: core.EvaluationSpec,
    corpus: core.AuthenticatedCorpus,
    entrypoint: Path,
) -> Mapping[str, Any]:
    """Finalize C1 with Smooth-L1 rather than cosine pair accuracy."""
    shared_payload = _shared_finalize_metrics(spec, corpus, entrypoint)
    output = spec.output_dir
    rna_payload = _read_json(output / "rna_cycle_summary.json")
    rna_summary = rna_payload.get("summary") or {}
    smooth_l1_pair_accuracy = float(rna_summary["global_smooth_l1_pair_accuracy"])
    if not math.isfinite(smooth_l1_pair_accuracy):
        raise ValueError("C1 Smooth-L1 pair accuracy is non-finite")

    metric_order = [
        "inception_fid",
        "uni2h_fid",
        "uni2h_cosine",
        "spatial_energy",
        "lpips",
        "featdist",
        SMOOTH_L1_PAIR_KEY,
        "mrr_at_32",
        "gene_pearson",
    ]
    row = {
        key: shared_payload[key]
        for key in ("method", "family", "cfg", "generation_seed", "sample_count")
    }
    for key in metric_order:
        row[key] = (
            smooth_l1_pair_accuracy
            if key == SMOOTH_L1_PAIR_KEY
            else shared_payload[key]
        )
    core._write_csv(output / "final_metrics.csv", [row])

    shared_definitions = dict(shared_payload.get("metrics") or {})
    shared_definitions.pop("cosine_pair_accuracy", None)
    metrics = {
        key: (
            {
                "value": smooth_l1_pair_accuracy,
                "direction": "up",
                "definition": SMOOTH_L1_PAIR_DEFINITION,
            }
            if key == SMOOTH_L1_PAIR_KEY
            else shared_definitions[key]
        )
        for key in metric_order
    }
    payload = {
        **row,
        "metrics": metrics,
        "rna_audit": {
            **dict(shared_payload.get("rna_audit") or {}),
            "pair_accuracy_metric": "global_smooth_l1_pair_accuracy",
            "pair_accuracy_negative": "one deterministic global derangement",
        },
    }
    _write_json_atomic(output / "final_metrics.json", payload)

    latex_values = (
        f"{row['inception_fid']:.2f}",
        f"{row['uni2h_fid']:.2f}",
        f"{row['uni2h_cosine']:.3f}",
        f"{row['spatial_energy']:.3f}",
        f"{row['lpips']:.3f}",
        f"{row['featdist']:.2f}",
        f"{row[SMOOTH_L1_PAIR_KEY]:.3f}",
        f"{row['mrr_at_32']:.3f}",
        f"{row['gene_pearson']:.3f}",
    )
    latex_path = output / "final_metrics_row.tex"
    temporary_latex = latex_path.with_suffix(".tex.tmp")
    temporary_latex.write_text(
        spec.display_name.replace("_", r"\_")
        + " & "
        + " & ".join(latex_values)
        + r" \\"
        + "\n"
    )
    temporary_latex.replace(latex_path)

    protocol_path = output / "evaluation_protocol.json"
    protocol = dict(_read_json(protocol_path))
    protocol["evaluation"] = C1_EVALUATION_ID
    protocol["dataset"] = "C1"
    protocol["cell_count"] = C1_CELL_COUNT
    protocol["split_manifest_sha256"] = C1_OUTER_SPLIT_SHA256
    protocol["metric_order"] = metric_order
    metric_definitions = dict(protocol.get("metric_definitions") or {})
    metric_definitions.pop("cosine_pair_accuracy", None)
    metric_definitions[SMOOTH_L1_PAIR_KEY] = {
        "direction": "up",
        "definition": SMOOTH_L1_PAIR_DEFINITION,
    }
    protocol["metric_definitions"] = {
        key: metric_definitions[key] for key in metric_order
    }
    image_marker = _read_json(output / "image_metrics_complete.json")
    protocol["image_stage_reuse"] = {
        "reason": "RNA-only evaluator upgrade; the six image metrics are unchanged",
        "legacy_finaleval_core_sha256": image_marker["finaleval_core_sha256"],
        "image_metric_core_sha256": image_marker["image_metric_core_sha256"],
    }
    implementation_sha = dict(protocol.get("implementation_sha256") or {})
    implementation_sha["category_aware_adapter"] = core.file_sha256(Path(__file__).resolve())
    protocol["implementation_sha256"] = implementation_sha
    protocol["rna_protocol"] = {
        **dict(protocol.get("rna_protocol") or {}),
        "target_space": "282-gene checkpoint-standardized AnnData.X",
        "evaluator_certification": str(HE2RNA_CERTIFICATION),
        "evaluator_certification_sha256": core.file_sha256(HE2RNA_CERTIFICATION),
        "pair_accuracy_metric": "global_smooth_l1_pair_accuracy",
        "pair_accuracy_distance": "mean gene-balanced Smooth-L1 in standardized RNA space",
        "pair_accuracy_negative": "one deterministic global derangement",
    }
    protocol.pop("protocol_sha256", None)
    protocol["protocol_sha256"] = core.canonical_payload_sha256(protocol)
    _write_json_atomic(protocol_path, protocol)

    final_files = (
        "final_metrics.csv",
        "final_metrics.json",
        "final_metrics_row.tex",
        "evaluation_protocol.json",
        "image_metrics_complete.json",
        "rna_metrics_complete.json",
    )
    completion = {
        "complete": True,
        "evaluation": C1_EVALUATION_ID,
        "protocol_sha256": protocol["protocol_sha256"],
        "method": spec.key,
        "cfg": float(spec.cfg),
        "sample_count": C1_CELL_COUNT,
        "outputs": {
            name: {
                "sha256": core.file_sha256(output / name),
                "bytes": (output / name).stat().st_size,
            }
            for name in final_files
        },
    }
    _write_json_atomic(output / "evaluation_complete.json", completion)
    return payload


def configure_shared_core() -> None:
    """Install the certified C1 evaluator hooks in the frozen metric module."""
    core.HE2RNA_LAST2_FINETUNED_SHA256 = C1_HE2RNA_SHA256
    core.DEFAULT_HE2RNA = HE2RNA
    core.DEFAULT_SANITY = HE2RNA_CERTIFICATION
    core._validate_he2rna_evaluator = _validate_c1_he2rna_evaluator
    core._authenticate_stage_marker = _authenticate_c1_stage_marker
    core.finalize_metrics = _finalize_c1_metrics
