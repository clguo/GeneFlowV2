#!/usr/bin/env python3
"""GeneFlowV2 (epoch 12) zero-shot generation on the TENX125 panel.

Runs HEST1K/generate_geneflowv4_full_validation_shard.py unchanged, with:
- validation IDs taken from panel/panel_manifest.json (8,192 TENX125 cells);
- the checkpoint verified as trained on paired_377_fullsamples_v2;
- the protocol label changed to the zero-shot evaluation.
Same CLI as the original (use --hest-root pointing at this folder).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import zeroshot_common as zs  # noqa: E402
from HEST1K import generate_geneflowv4_full_validation_shard as gen  # noqa: E402

gen.EXPECTED_VALIDATION_COUNT = zs.panel_size()
gen.load_split_manifest = zs.load_panel

_original_metadata = gen.load_checkpoint_metadata


def load_checkpoint_metadata(checkpoint_path, dataset, split):
    # The checkpoint must come from the latest-split training run.
    metadata = _original_metadata(checkpoint_path, dataset, {"manifest_sha256": zs.LATEST_SPLIT_SHA256})
    metadata["training_split_manifest_sha256"] = zs.LATEST_SPLIT_SHA256
    return metadata


gen.load_checkpoint_metadata = load_checkpoint_metadata

_original_request = gen.build_request


def build_request(*args, **kwargs):
    request = _original_request(*args, **kwargs)
    request.pop("generation_request_sha256", None)
    request["evaluation"] = "GeneFlowV2 epoch-12 " + zs.EVALUATION_LABEL
    request["panel_manifest_path"] = str(zs.PANEL_PATH)
    request["panel_manifest_sha256"] = gen.file_sha256(zs.PANEL_PATH)
    request["implementation_sha256"]["zero_shot_wrapper"] = gen.file_sha256(Path(__file__).resolve())
    request["generation_request_sha256"] = gen.canonical_payload_sha256(request)
    return request


gen.build_request = build_request

if __name__ == "__main__":
    raise SystemExit(gen.main())
