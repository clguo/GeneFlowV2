"""Authenticate and freeze the epoch-12 disease-state CF evaluation inputs."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
for directory in (PROJECT, HERE.parent / "newrnacontrol", HERE):
    sys.path.insert(0, str(directory))

from finetuned_readout import assert_independent_endpoints
from protocol import (
    GENEFLOW_CHECKPOINT,
    OUTER_SPLIT_MANIFEST_SHA256,
    TRAIN_ROWS,
    VAL_ROWS,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_file,
)


def main():
    results = HERE / "results_disease_state_epoch12_uni2h_last2_v1"
    panel = read_json(results / "panel/pair_protocol.json")
    payload = dict(panel)
    assert payload.pop("protocol_sha256") == canonical_json_sha256(payload)
    assert panel["outer_split_manifest_sha256"] == OUTER_SPLIT_MANIFEST_SHA256
    pairs = read_csv(results / "panel/pair_manifest.csv")
    references = read_csv(results / "panel/state_reference_manifest.csv")
    assert sha256_file(results / "panel/pair_manifest.csv") == panel["pair_manifest_sha256"]
    assert sha256_file(results / "panel/state_reference_manifest.csv") == panel["state_reference_manifest_sha256"]
    assert len(pairs) == 300 and panel["direction_count"] == 600
    assert Counter(row["organ"] for row in pairs if row["pair_kind"] == "cross_state") == {"Kidney": 120, "Liver": 120}
    within = Counter((row["organ"], row["rna_a_disease_state"]) for row in pairs if row["pair_kind"] == "within_state")
    assert within == {(organ, state): 15 for organ in ("Kidney", "Liver") for state in ("Healthy", "Cancer")}
    endpoint_ids = {row[field] for row in pairs for field in ("rna_a_id", "rna_b_id")}
    reference_ids = {row["pair_id"] for row in references}
    assert len(endpoint_ids) == 600 and len(reference_ids) == 512
    assert not endpoint_ids & reference_ids
    validation_ids = set(pd.read_parquet(VAL_ROWS, columns=["pair_id"]).pair_id)
    assert (endpoint_ids | reference_ids) <= validation_ids
    nested_path = HERE.parent / "he2rna_nested_split_seed31415.json"
    nested = read_json(nested_path)
    assert_independent_endpoints(endpoint_ids, reference_ids, nested)
    assert nested["source_train_sha256"] == sha256_file(TRAIN_ROWS)
    assert nested["source_val_sha256"] == sha256_file(VAL_ROWS)
    checkpoint_path = PROJECT / "HEST1K/geneflowv2_fullsamples_training/checkpoints/checkpoint_epoch_12.pt"
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", mmap=True, weights_only=False)
    assert checkpoint["epoch"] + 1 == 12 and checkpoint["epoch_complete"]
    assert checkpoint["split_manifest_sha256"] == OUTER_SPLIT_MANIFEST_SHA256
    assert checkpoint["gene_names"] == panel["gene_names"]
    evaluator_path = PROJECT / "HEST1K/he2rna_uni2h_last2_fullsamples_v2_c1c2_aligned_seed1701/best_he2rna_validator.pt"
    evaluator = torch.load(str(evaluator_path), map_location="cpu", mmap=True, weights_only=False)
    assert evaluator["gene_names"] == panel["gene_names"]
    assert evaluator["best_epoch"] == 19
    assert evaluator["nested_split_protocol_sha256"] == nested["protocol_sha256"]
    inputs = [
        checkpoint_path, evaluator_path, GENEFLOW_CHECKPOINT, nested_path,
        results / "panel/pair_protocol.json", results / "panel/pair_manifest.csv",
        results / "panel/state_reference_manifest.csv",
    ]
    protocol = {
        "suite": panel["suite"], "status": "inputs_frozen",
        "v2_checkpoint": str(checkpoint_path), "v2_epoch": 12,
        "he2rna_checkpoint": str(evaluator_path), "he2rna_epoch": 19,
        "conditions": ["geneflow_cfg1", "geneflowv2_cfg2"],
        "guidance_selection": "CFG=2 fixed from the existing primary protocol before this evaluation",
        "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
        "pair_count": 300, "direction_count_per_condition": 600,
        "shard_count": 4, "steps_per_leg": 50, "solver": "fixed-step Euler",
        "primary_metric": "target_profile_distance_gain_vs_reconstruction",
        "uncertainty": "organ-stratified bootstrap after averaging both directions per unordered pair",
        "file_sha256": {str(path.resolve()): sha256_file(path) for path in inputs},
        "source_sha256": {
            name: sha256_file(HERE / name) for name in (
                "generate.py", "evaluate_within_organ_pilot.py", "finetuned_readout.py",
                "build_within_organ_pilot.py", "run_epoch12_disease_state_cf.sh",
            )
        },
    }
    destination = results / "run_protocol.json"
    if destination.exists():
        previous = read_json(destination)
        previous.pop("protocol_sha256", None)
        if previous != protocol:
            raise ValueError("Refusing to replace an existing experiment protocol")
    else:
        atomic_json(destination, protocol)
    print({"status": "preflight_passed", "pairs": len(pairs), "references": len(references),
           "v2_epoch": 12, "evaluator_epoch": 19, "protocol": str(destination)}, flush=True)


if __name__ == "__main__":
    main()
