#!/usr/bin/env python3
"""Generate one deterministic shard of the latest-split P1 validation corpus."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rectified import geneflowv4_evaluate_image_quality as shared
from src.generation_evaluation import (
    canonical_payload_sha256,
    file_sha256,
    validate_protocol_payload,
)
from src.spatial_split import cell_id_sha256, dataset_view


def main() -> None:
    shard_count = int(os.environ.get("P1_GF4_SHARD_COUNT", "2"))
    shard_index = int(os.environ["P1_GF4_SHARD_INDEX"])
    if shard_count < 2 or not 0 <= shard_index < shard_count:
        raise ValueError(
            f"Invalid shard specification index={shard_index}, count={shard_count}"
        )

    args = shared.parse_args()
    shared.validate_args(args)
    if args.stage != "generate":
        raise ValueError("The parallel P1 entry point supports --stage generate only")
    if args.max_samples != -1:
        raise ValueError("Parallel P1 generation requires the complete validation set")
    if args.overwrite_images:
        raise ValueError("Overwrite is disabled for resumable shard generation")

    device = shared.resolve_device(args)
    full_dataset, _, protocol = shared.prepare_dataset_and_protocol(args, device)
    full_ids = [str(cell_id) for cell_id in full_dataset.cell_ids]
    if len(full_ids) != 18_548:
        raise ValueError(f"Expected 18,548 validation cells, found {len(full_ids)}")
    shard_ids = full_ids[shard_index::shard_count]
    dataset = dataset_view(full_dataset, shard_ids)

    protocol["evaluation"] = (
        "deterministic parallel shard of complete latest-split P1 validation generation"
    )
    protocol["full_evaluation_cell_count"] = len(full_ids)
    protocol["full_evaluation_cell_id_sha256"] = cell_id_sha256(full_ids)
    protocol["evaluation_cell_count"] = len(shard_ids)
    protocol["evaluation_cell_id_sha256"] = cell_id_sha256(shard_ids)
    protocol["parallel_shard"] = {
        "index": shard_index,
        "count": shard_count,
        "rule": "canonical full validation order, zero-based index modulo shard count",
    }
    protocol["implementation_sha256"]["parallel_shard_driver"] = file_sha256(
        Path(__file__).resolve()
    )
    protocol.pop("generation_request_sha256", None)
    protocol.pop("protocol_sha256", None)
    validate_protocol_payload(protocol)
    request_payload = {
        key: value
        for key, value in protocol.items()
        if key not in {"implementation_sha256", "runtime"}
    }
    protocol["generation_request_sha256"] = canonical_payload_sha256(request_payload)
    protocol["protocol_sha256"] = canonical_payload_sha256(protocol)

    output_dir = Path(args.output_dir).resolve()
    protocol = shared.ensure_protocol(output_dir, protocol, args.stage)
    shared.atomic_write_json(output_dir / "evaluation_cell_ids.json", shard_ids)
    shared.generate_validation_corpus(args, dataset, protocol, output_dir, device)


if __name__ == "__main__":
    main()
