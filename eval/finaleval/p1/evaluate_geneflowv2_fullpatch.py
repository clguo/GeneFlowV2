#!/usr/bin/env python3
"""Evaluate the completed P1 GeneFlowV2 CFG=2 corpus with full-patch UNI2-H.

The six image metrics reuse the frozen C1/C2 implementation.  The three
image-to-RNA metrics use the independently trained P1 full-patch UNI2-H
checkpoint and never append a real-image mask to a generated patch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval/p1"
SOURCE = HERE / "results/geneflowv2/seed_1000_dopri5_cfg2"
OUTPUT = HERE / "results/geneflowv2/seed_1000_dopri5_cfg2_9metrics"
EVALUATION_ID = "p1_geneflowv2_nine_metrics_v1_full_patch_uni2h"

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


from eval.finaleval.p1 import evaluate_geneflow as p1_eval  # noqa: E402
from eval.finaleval.paper_report.full_patch_he2rna import (  # noqa: E402
    evaluate_full_patch_rna3 as full_patch,
)


core = p1_eval.core
_shared_run_rna_metrics = core.run_rna_metrics


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _run_full_patch_rna_metrics(spec, corpus, args):
    """Run the shared RNA metrics and record the full-patch input contract."""
    result = _shared_run_rna_metrics(spec, corpus, args)
    output = spec.output_dir
    summary_path = output / "rna_cycle_summary.json"
    summary = _read_json(summary_path)
    summary.update(
        {
            "input_protocol": "generated RGB full patch only; no paired-real cell mask",
            "generated_input": "generated RGB full patch only; no paired-real cell mask",
            "evaluator_preprocessing_mode": "full_patch",
            "evaluator_training_protocol": str(full_patch.checkpoint_paths("p1")[1]),
            "evaluator_training_protocol_sha256": core.file_sha256(
                full_patch.checkpoint_paths("p1")[1]
            ),
            "full_patch_adapter": str(Path(full_patch.__file__).resolve()),
            "full_patch_adapter_sha256": core.file_sha256(
                Path(full_patch.__file__).resolve()
            ),
        }
    )
    _write_json(summary_path, summary)

    marker_path = output / "rna_metrics_complete.json"
    marker = _read_json(marker_path)
    marker["input_protocol"] = summary["input_protocol"]
    marker["evaluator_preprocessing_mode"] = "full_patch"
    marker["full_patch_adapter_sha256"] = summary["full_patch_adapter_sha256"]
    for name in tuple((marker.get("outputs") or {}).keys()):
        artifact = output / name
        marker["outputs"][name] = {
            "sha256": core.file_sha256(artifact),
            "bytes": artifact.stat().st_size,
        }
    _write_json(marker_path, marker)
    return result


_p1_finalize_metrics = p1_eval._finalize_p1_metrics


def _finalize_full_patch_metrics(spec, corpus, entrypoint):
    payload = _p1_finalize_metrics(spec, corpus, entrypoint)
    output = spec.output_dir
    protocol_path = output / "evaluation_protocol.json"
    protocol = _read_json(protocol_path)
    protocol["evaluation"] = EVALUATION_ID
    protocol["input_protocol"] = "complete generated RGB patches; no ROI crop or mask"
    protocol["rna_protocol"] = {
        **dict(protocol.get("rna_protocol") or {}),
        "preprocessing_mode": "full_patch",
        "input_protocol": "generated RGB full patch only; no paired-real cell mask",
        "generated_input": "generated RGB full patch only; no paired-real cell mask",
        "evaluator_checkpoint_sha256": full_patch.DATASETS["p1"]["checkpoint_sha256"],
    }
    protocol.pop("protocol_sha256", None)
    protocol["protocol_sha256"] = core.canonical_payload_sha256(protocol)
    _write_json(protocol_path, protocol)

    completion_path = output / "evaluation_complete.json"
    completion = _read_json(completion_path)
    completion["evaluation"] = EVALUATION_ID
    completion["protocol_sha256"] = protocol["protocol_sha256"]
    completion["input_protocol"] = protocol["input_protocol"]
    for name in tuple((completion.get("outputs") or {}).keys()):
        artifact = output / name
        completion["outputs"][name] = {
            "sha256": core.file_sha256(artifact),
            "bytes": artifact.stat().st_size,
        }
    _write_json(completion_path, completion)
    return payload


def configure_full_patch_core() -> None:
    p1_eval.configure_shared_core()
    checkpoint, training_protocol = full_patch.checkpoint_paths("p1")
    contract = full_patch.DATASETS["p1"]

    p1_eval.HE2RNA_ROOT = checkpoint.parent
    p1_eval.HE2RNA = checkpoint
    p1_eval.HE2RNA_CERTIFICATION = training_protocol
    p1_eval.P1_HE2RNA_SHA256 = str(contract["checkpoint_sha256"])
    p1_eval.P1_EVALUATION_ID = EVALUATION_ID

    core.HE2RNA_LAST2_FINETUNED_SHA256 = str(contract["checkpoint_sha256"])
    core.DEFAULT_HE2RNA = checkpoint
    core.DEFAULT_SANITY = training_protocol
    core.GeneratedHE2RNADataset = full_patch.GeneratedRGBFullPatchDataset
    core._validate_he2rna_evaluator = full_patch.make_validator("p1")
    core.run_rna_metrics = _run_full_patch_rna_metrics
    core.finalize_metrics = _finalize_full_patch_metrics


def main() -> None:
    configure_full_patch_core()
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate P1 GeneFlowV2 CFG=2 with six frozen image metrics and "
            "three full-patch UNI2-H image-to-RNA metrics."
        )
    )
    core.add_common_arguments(parser)
    args = parser.parse_args()
    source = Path(args.source_run).resolve() if args.source_run else SOURCE.resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else OUTPUT.resolve()
    spec = core.EvaluationSpec(
        key="geneflowv2_p1_fullpatch",
        display_name="GeneFlowV2 (P1, CFG=2)",
        family="GeneFlowV2",
        cfg=2.0,
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlowV2",
        expected_report_method=None,
        expected_v2_variant=None,
    )
    core.run_final_evaluation(spec, args, Path(__file__).resolve())


if __name__ == "__main__":
    main()
