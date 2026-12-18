#!/usr/bin/env python3
"""Compute the frozen nine image/RNA metrics for the completed P1 GeneFlow corpus.

The metric implementations are shared with the audited C1 final evaluation.
This entry point replaces only the dataset-specific authentication contract and
records the resulting run as a P1 evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import torch


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval/p1"
SOURCE = (
    HERE
    / "results/geneflow_official_arch_v4_hparams"
    / "seed_1000_dopri5_conditional"
)
OUTPUT = (
    HERE
    / "results/geneflow_official_arch_v4_hparams"
    / "seed_1000_dopri5_conditional_9metrics_7class_smoothl1"
)
ADATA = (
    PROJECT
    / "processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad"
)
SPLIT = PROJECT / "processed_data/derived/p1_singlecell/split_manifest_seed42.json"
HE2RNA_ROOT = HERE / "he2rna/results/uni2h_seven_category_aware_spatial_block_v3_seed2718"
HE2RNA = HE2RNA_ROOT / "best_he2rna_validator.pt"
HE2RNA_CERTIFICATION = HE2RNA_ROOT / "training_protocol.json"

P1_SPLIT_SHA256 = "081502d6e640826a1f98a37d027d457b3c7062642d7cd3d16780c9684b507d24"
P1_INNER_SPLIT_SHA256 = "0bd4584e0dde60544d3edb5b944de1358488412bd53239ea06088d553e981079"
P1_HE2RNA_SHA256 = "fd3201de6e016bef366af7cf3a6950fcf6aba3b1adcbfca63b44d45c10c40f36"
P1_CELL_COUNT = 18_220
P1_GENE_COUNT = 5_006
P1_FINITE_PEARSON_GENES = 5_005
P1_EVALUATION_ID = "p1_finaleval_nine_metrics_v2_7class_smooth_l1_pair"
P1_TRAINING_VARIANT = "uni2h_seven_category_aware_head_p1_v3"
P1_CATEGORIES = (
    "B cells/Plasma cells",
    "Endothelial cells",
    "Epithelial cells",
    "Fibroblasts",
    "Melanoma cells",
    "Monocytes/Macrophages",
    "T cells",
)
SMOOTH_L1_PAIR_KEY = "smooth_l1_pair_accuracy"
SMOOTH_L1_PAIR_DEFINITION = (
    "Fraction where mean gene-balanced Smooth-L1 distance from predicted "
    "standardized RNA to the true target is lower than to one deterministic "
    "global derangement; exact ties receive one half."
)

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.c1 import finaleval_core as core  # noqa: E402
from src.he2rna_validator import HE2RNA_VALIDATOR_FORMAT  # noqa: E402


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _validate_p1_he2rna_evaluator(
    checkpoint_path: Path,
    certification_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, Mapping[str, Any], str]:
    """Authenticate the P1 nested-split evaluator and independent test audit."""
    for required in (checkpoint_path, certification_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    checkpoint_sha = core.file_sha256(checkpoint_path)
    if checkpoint_sha != P1_HE2RNA_SHA256:
        raise ValueError("P1 H&E-to-RNA checkpoint SHA256 mismatch")

    model, checkpoint = core.cycle.load_he2rna_validator(str(checkpoint_path), device)
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unexpected P1 H&E-to-RNA checkpoint format")
    if checkpoint.get("training_variant") != P1_TRAINING_VARIANT:
        raise ValueError("P1 evaluator is not the selected seven-category variant")
    if checkpoint.get("split_manifest_sha256") != P1_SPLIT_SHA256:
        raise ValueError("P1 evaluator outer split differs from the generated corpus")
    if checkpoint.get("selection_split_manifest_sha256") != P1_INNER_SPLIT_SHA256:
        raise ValueError("P1 evaluator inner selection split is not the audited spatial block split")
    if checkpoint.get("outer_test_evaluated_during_selection") is not False:
        raise ValueError("P1 outer test was used during model selection")
    if checkpoint.get("independent_test_role") != "outer_spatial_holdout_evaluated_once_after_selection":
        raise ValueError("P1 outer test role is not independent post-selection evaluation")
    if int((checkpoint.get("split_counts") or {}).get("independent_outer_test", -1)) != P1_CELL_COUNT:
        raise ValueError("P1 checkpoint records the wrong independent-test count")

    config = checkpoint.get("model_config") or {}
    robust = (
        config.get("backbone") == "uni2h"
        and config.get("freeze_backbone") is False
        and config.get("preprocessing_mode") == "roi_crop"
        and float(config.get("context_fraction", -1.0)) == 0.0
        and int(config.get("num_genes", -1)) == P1_GENE_COUNT
    )
    if not robust:
        raise ValueError("P1 evaluator is not the frozen robust ROI-only UNI2-h model")
    if len(checkpoint.get("gene_names") or ()) != P1_GENE_COUNT:
        raise ValueError("P1 evaluator gene count mismatch")
    training = checkpoint.get("training") or {}
    if tuple(training.get("effective_fit_categories") or ()) != P1_CATEGORIES:
        raise ValueError("P1 evaluator does not use the exact seven-category ontology")

    certification = _read_json(certification_path)
    if Path(str(certification.get("checkpoint", ""))).resolve() != checkpoint_path.resolve():
        raise ValueError("P1 evaluator certification points to another checkpoint")
    if certification.get("outer_split_manifest_sha256") != P1_SPLIT_SHA256:
        raise ValueError("P1 evaluator certification uses another outer split")
    if int(certification.get("independent_outer_test_count", -1)) != P1_CELL_COUNT:
        raise ValueError("P1 evaluator certification has the wrong test count")
    if certification.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError("P1 evaluator certification has the wrong checkpoint SHA256")
    if certification.get("selection_split_manifest_sha256") != P1_INNER_SPLIT_SHA256:
        raise ValueError("P1 evaluator certification uses another inner split")
    if certification.get("training_variant") != P1_TRAINING_VARIANT:
        raise ValueError("P1 evaluator certification has the wrong training variant")
    if certification.get("outer_test_evaluated_during_selection") is not False:
        raise ValueError("P1 evaluator certification used outer test during selection")
    if int(certification.get("effective_category_count", -1)) != len(P1_CATEGORIES):
        raise ValueError("P1 evaluator certification has the wrong category count")
    provenance = checkpoint.get("backbone_provenance") or {}
    if provenance.get("initialization_sha256") != core.UNI2H_FOUNDATION_SHA256:
        raise ValueError("P1 evaluator was initialized from unexpected UNI2-h weights")

    certified_metrics = certification.get("independent_test_metrics") or {}
    checkpoint_metrics = checkpoint.get("independent_test_metrics") or {}
    if certified_metrics != checkpoint_metrics:
        raise ValueError("Checkpoint and certification independent-test metrics differ")
    pearson = float(certified_metrics.get("mean_gene_pearson", float("nan")))
    finite_genes = int(certified_metrics.get("finite_pearson_genes", -1))
    certified_gene_count = int(certified_metrics.get("num_genes", -1))
    if (
        not math.isfinite(pearson)
        or finite_genes != P1_FINITE_PEARSON_GENES
        or certified_gene_count != P1_GENE_COUNT
    ):
        raise ValueError("P1 evaluator independent-test audit is incomplete")

    completion_path = certification_path.parent / "training_complete.json"
    metrics_path = certification_path.parent / "independent_test_metrics.json"
    completion = _read_json(completion_path)
    if completion.get("complete") is not True:
        raise ValueError("P1 evaluator training is not marked complete")
    expected_hashes = {
        "checkpoint_sha256": checkpoint_sha,
        "independent_test_metrics_sha256": core.file_sha256(metrics_path),
        "training_protocol_sha256": core.file_sha256(certification_path),
    }
    if {key: completion.get(key) for key in expected_hashes} != expected_hashes:
        raise ValueError("P1 evaluator completion hashes do not authenticate its artifacts")
    return model, checkpoint, checkpoint_sha


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


_shared_finalize_metrics = core.finalize_metrics


def _finalize_p1_metrics(
    spec: core.EvaluationSpec,
    corpus: core.AuthenticatedCorpus,
    entrypoint: Path,
) -> Mapping[str, Any]:
    """Finalize P1 with Smooth-L1 rather than cosine pair accuracy."""
    shared_payload = _shared_finalize_metrics(spec, corpus, entrypoint)
    output = spec.output_dir
    rna_payload = _read_json(output / "rna_cycle_summary.json")
    rna_summary = rna_payload.get("summary") or {}
    smooth_l1_pair_accuracy = float(rna_summary["global_smooth_l1_pair_accuracy"])
    if not math.isfinite(smooth_l1_pair_accuracy):
        raise ValueError("P1 Smooth-L1 pair accuracy is non-finite")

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
    protocol["evaluation"] = P1_EVALUATION_ID
    protocol["dataset"] = "P1"
    protocol["cell_count"] = P1_CELL_COUNT
    protocol["split_manifest_sha256"] = P1_SPLIT_SHA256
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
    protocol["rna_protocol"] = {
        **dict(protocol.get("rna_protocol") or {}),
        "target_space": "5006-gene checkpoint-standardized AnnData.X",
        "evaluator_certification": str(HE2RNA_CERTIFICATION),
        "evaluator_certification_sha256": core.file_sha256(HE2RNA_CERTIFICATION),
        "pair_accuracy_metric": "global_smooth_l1_pair_accuracy",
        "pair_accuracy_distance": (
            "mean gene-balanced Smooth-L1 in standardized RNA space"
        ),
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
        "evaluation": P1_EVALUATION_ID,
        "protocol_sha256": protocol["protocol_sha256"],
        "method": spec.key,
        "cfg": float(spec.cfg),
        "sample_count": P1_CELL_COUNT,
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
    """Install only P1-specific constants and hooks into the shared metric module."""
    core.EXPECTED_CELL_COUNT = P1_CELL_COUNT
    # P1 corpora were generated with three audited runtime batch sizes.  The
    # adaptive solver state and noise generator are independent per sample, so
    # this runtime choice does not alter the stored-image metric protocol.
    core.EXPECTED_GENERATION_BATCH_SIZES = (4, 8, 16)
    core.C1_SPLIT_SHA256 = P1_SPLIT_SHA256
    core.HE2RNA_LAST2_FINETUNED_SHA256 = P1_HE2RNA_SHA256
    core.DEFAULT_HE2RNA = HE2RNA
    core.DEFAULT_SANITY = HE2RNA_CERTIFICATION
    core.DEFAULT_ADATA = ADATA
    core.DEFAULT_SPLIT = SPLIT
    core._validate_he2rna_evaluator = _validate_p1_he2rna_evaluator
    core.finalize_metrics = _finalize_p1_metrics


def main() -> None:
    configure_shared_core()
    parser = argparse.ArgumentParser(
        description="Evaluate the completed P1 GeneFlow corpus with all nine frozen metrics."
    )
    core.add_common_arguments(parser)
    args = parser.parse_args()
    source = Path(args.source_run).resolve() if args.source_run else SOURCE.resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else OUTPUT.resolve()
    spec = core.EvaluationSpec(
        key="geneflow_p1",
        display_name="GeneFlow (P1)",
        family="GeneFlow-OfficialArch-V4Hparams",
        cfg=1.0,
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlow-OfficialArch-V4Hparams",
        expected_report_method=None,
        expected_v4_variant=None,
    )
    core.run_final_evaluation(spec, args, Path(__file__))


if __name__ == "__main__":
    main()
