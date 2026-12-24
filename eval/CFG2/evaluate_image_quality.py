#!/usr/bin/env python3
"""Authenticated seed-1000 GeneFlowV2 evaluator for this fixed CFG folder."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CFG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.validate_model_checkpoint import V2_VARIANTS, file_sha256, validate_v2_ready  # noqa: E402
from rectified import geneflowv2_evaluate_image_quality as shared  # noqa: E402
from src.generation_evaluation import canonical_payload_sha256, validate_protocol_payload  # noqa: E402

EXPECTED_VARIANT = "full_v2"
EXPECTED_GENERATION_SEED = 1000
SUITE_NAME = "geneflowv2_cfg_sweep_seed1000_v1"


def cfg_number() -> int:
    name = CFG_DIR.name
    if not name.startswith("CFG") or not name[3:].isdigit():
        raise ValueError(f"Expected this code under eval/CFGN, observed {CFG_DIR}")
    number = int(name[3:])
    if number not in {2, 3, 4}:
        raise ValueError(f"Only CFG2, CFG3, and CFG4 are supported, observed {name}")
    return number


def extract_suite_arguments(argv: list[str]) -> tuple[str, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--expected_variant", choices=V2_VARIANTS, required=True)
    known, remaining = parser.parse_known_args(argv[1:])
    return str(known.expected_variant), [argv[0], *remaining]


def validate_local_contract(argv: list[str], number: int) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage", required=True, choices=("generate", "metrics"))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--guidance_scale", required=True, type=float)
    parser.add_argument("--generation_seeds", required=True, type=int, nargs="+")
    known, _ = parser.parse_known_args(argv[1:])
    if known.guidance_scale != float(number):
        raise ValueError(f"{CFG_DIR.name} requires guidance_scale={number}.0")
    if known.generation_seeds != [EXPECTED_GENERATION_SEED]:
        raise ValueError("This sweep is restricted to generation seed 1000")
    expected = (CFG_DIR / "results" / f"seed_1000_dopri5_cfg{number}").resolve()
    if Path(known.output_dir).resolve() != expected:
        raise ValueError(f"Output must be exactly {expected}")
    return known


def require_complete(output_dir: Path, stage: str) -> Path:
    name = "generation_complete.json" if stage == "generate" else "metrics_complete.json"
    marker = output_dir / name
    if not marker.is_file():
        raise RuntimeError(f"Missing completion marker: {marker}")
    with marker.open() as handle:
        payload = json.load(handle)
    if payload.get("complete") is not True:
        raise RuntimeError(f"Incomplete marker: {marker}")
    if stage == "metrics" and not (output_dir / "evaluation_summary.json").is_file():
        raise RuntimeError(f"Missing evaluation_summary.json in {output_dir}")
    return marker


def main() -> None:
    number = cfg_number()
    expected_variant, delegated_argv = extract_suite_arguments(sys.argv)
    if expected_variant != EXPECTED_VARIANT:
        raise ValueError(f"Expected {EXPECTED_VARIANT}, observed {expected_variant}")
    local = validate_local_contract(delegated_argv, number)
    output_dir = Path(local.output_dir).resolve()
    if local.stage == "metrics":
        require_complete(output_dir, "generate")
    sys.argv = delegated_argv

    original_prepare = shared.prepare_dataset_and_protocol
    ready_metadata: dict[str, Any] = {}
    runner_path = CFG_DIR / "run_stage.sh"

    def prepare_with_sweep_provenance(args: argparse.Namespace, device: Any):
        ready = validate_v2_ready(args.model_path, args.split_manifest, EXPECTED_VARIANT)
        ready_metadata.update(ready)
        dataset, split, protocol = original_prepare(args, device)
        if protocol.get("checkpoint_sha256") != ready["best_checkpoint_sha256"]:
            raise ValueError("Evaluator and checkpoint validator disagree")
        protocol.pop("generation_request_sha256", None)
        protocol.pop("protocol_sha256", None)
        protocol["evaluation_suite"] = {
            "name": SUITE_NAME,
            "suite_protocol_version": 1,
            "cfg_folder": CFG_DIR.name,
            "guidance_scale": float(number),
            "generation_seed": EXPECTED_GENERATION_SEED,
            "wrapper_path": str(Path(__file__).resolve()),
            "wrapper_sha256": file_sha256(__file__),
            "runner_path": str(runner_path.resolve()),
            "runner_sha256": file_sha256(runner_path),
        }
        protocol["report_method"] = ready["report_method"]
        protocol["v2_variant"] = ready["expected_variant"]
        protocol["completed_training_epoch"] = ready["completed_epoch"]
        protocol["latest_checkpoint_path"] = ready["latest_checkpoint_path"]
        protocol["latest_checkpoint_sha256"] = ready["latest_checkpoint_sha256"]
        protocol["run_config_path"] = ready["run_config_path"]
        protocol["run_config_sha256"] = ready["run_config_sha256"]
        protocol["model_config"] = ready["model_config"]
        protocol["training_config"] = ready["training_config"]
        protocol["variant_contract"] = ready["variant_contract"]
        validate_protocol_payload(protocol)
        request = {key: value for key, value in protocol.items() if key not in {"implementation_sha256", "runtime"}}
        protocol["generation_request_sha256"] = canonical_payload_sha256(request)
        protocol["protocol_sha256"] = canonical_payload_sha256(protocol)
        return dataset, split, protocol

    shared.prepare_dataset_and_protocol = prepare_with_sweep_provenance
    try:
        shared.main()
        if local.stage == "metrics":
            summary_path = output_dir / "evaluation_summary.json"
            with summary_path.open() as handle:
                summary = json.load(handle)
            summary["evaluation"] = f"{ready_metadata['report_method']} guarded validation image quality at CFG={number}, generation seed 1000"
            summary["cfg_sweep"] = {
                "suite": SUITE_NAME,
                "cfg_folder": CFG_DIR.name,
                "guidance_scale": float(number),
                "generation_seed": EXPECTED_GENERATION_SEED,
                "primary_paper_operating_point": False,
            }
            summary["generator"] = {
                "family": "GeneFlowV2",
                "variant": ready_metadata["expected_variant"],
                "routing_mode": ready_metadata["variant_contract"]["routing_mode"],
                "condition_ranking_weight": ready_metadata["variant_contract"][
                    "condition_ranking_weight"
                ],
                "selection_ranking_weight": ready_metadata["variant_contract"][
                    "selection_ranking_weight"
                ],
                "weights": "best-selection EMA",
            }
            shared.atomic_write_json(summary_path, summary)
            completion_path = output_dir / "metrics_complete.json"
            with completion_path.open() as handle:
                completion = json.load(handle)
            completion["artifacts_sha256"]["evaluation_summary.json"] = file_sha256(summary_path)
            shared.atomic_write_json(completion_path, completion)
    finally:
        shared.prepare_dataset_and_protocol = original_prepare

    marker = require_complete(output_dir, local.stage)
    record = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": local.stage,
        "evaluation_suite": SUITE_NAME,
        "cfg_folder": CFG_DIR.name,
        "guidance_scale": float(number),
        "generation_seed": EXPECTED_GENERATION_SEED,
        "output_dir": str(output_dir),
        "wrapper_sha256": file_sha256(__file__),
        "runner_sha256": file_sha256(runner_path),
        "shared_core_path": str(Path(shared.__file__).resolve()),
        "shared_core_sha256": file_sha256(shared.__file__),
        "completion_marker_sha256": file_sha256(marker),
        "arguments": delegated_argv[1:],
    }
    shared.atomic_write_json(CFG_DIR / "run_records" / f"{local.stage}_seed_1000.json", record)


if __name__ == "__main__":
    main()
