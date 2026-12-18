#!/usr/bin/env python3
"""Authenticate and freeze the epoch-12 disease-state RNA-control inputs.

Writes ``experiment_protocol.json`` once.  The run script refuses to start if
any checkpoint, panel file or source file differs from the frozen digests.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
for value in (PROJECT_ROOT, HERE):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from disease_state_protocol import (  # noqa: E402
    CONDITIONS, GENERATION_SEEDS, HE2RNA_CHECKPOINT, HE2RNA_EPOCH, NESTED_SPLIT, NEWCF_RESULTS,
    RESULTS, STEPS, STRATUM_NAMES, SUITE, V4_CHECKPOINT, V4_EPOCH,
)
from protocol import (  # noqa: E402
    GENEFLOW_CHECKPOINT, OUTER_SPLIT_MANIFEST_SHA256, atomic_json, canonical_json_sha256, read_json, sha256_file,
)

SOURCES = (
    "disease_state_protocol.py", "build_disease_state_panel.py", "generate_disease_state.py",
    "evaluate_disease_state.py", "summarize_disease_state.py", "model_runtime.py", "protocol.py",
    "run_epoch12_disease_state_rnacontrol.sh", "../newcf/finetuned_readout.py",
)


def main() -> None:
    import torch

    panel_dir = RESULTS / "panel"
    panel = read_json(panel_dir / "panel_protocol.json")
    payload = dict(panel)
    assert payload.pop("protocol_sha256") == canonical_json_sha256(payload)
    assert panel["suite"] == SUITE and panel["categories"] == list(STRATUM_NAMES)
    assert panel["outer_split_manifest_sha256"] == OUTER_SPLIT_MANIFEST_SHA256
    checkpoint = torch.load(str(V4_CHECKPOINT), map_location="cpu", mmap=True, weights_only=False)
    assert checkpoint["epoch"] + 1 == V4_EPOCH and checkpoint["epoch_complete"]
    assert checkpoint["split_manifest_sha256"] == OUTER_SPLIT_MANIFEST_SHA256
    assert checkpoint["gene_names"] == panel["gene_names"]
    evaluator = torch.load(str(HE2RNA_CHECKPOINT), map_location="cpu", mmap=True, weights_only=False)
    assert evaluator["best_epoch"] == HE2RNA_EPOCH and evaluator["gene_names"] == panel["gene_names"]
    newcf = read_json(NEWCF_RESULTS / "experiment_protocol.json")
    inputs = [
        V4_CHECKPOINT, GENEFLOW_CHECKPOINT, HE2RNA_CHECKPOINT, NESTED_SPLIT,
        panel_dir / "panel_protocol.json", panel_dir / "rna_panel_manifest.csv",
        panel_dir / "real_reference_manifest.csv", panel_dir / "evaluator_audit_manifest.csv",
    ]
    file_sha256 = {str(path.resolve()): sha256_file(path) for path in inputs}
    for path in (V4_CHECKPOINT, GENEFLOW_CHECKPOINT, HE2RNA_CHECKPOINT):
        if newcf["file_sha256"][str(path.resolve())] != file_sha256[str(path.resolve())]:
            raise ValueError(f"checkpoint differs from the newcf epoch-12 run: {path}")
    protocol = {
        "suite": SUITE,
        "status": "design_frozen_before_generation",
        "companion_experiment": str(NEWCF_RESULTS / "experiment_protocol.json"),
        "companion_experiment_protocol_sha256": newcf["protocol_sha256"],
        "categories": list(STRATUM_NAMES),
        "conditions": list(CONDITIONS),
        "condition_details": {key: dict(value) for key, value in CONDITIONS.items()},
        "primary_comparison": "geneflowv4_cfg2 versus geneflow_cfg1",
        "diagnostic_comparisons": ["geneflowv4_cfg1 versus geneflow_cfg1", "geneflowv4_cfg2 versus geneflowv4_cfg1"],
        "guidance_selection": "CFG=2 fixed by the existing primary protocol; no sweep, no outcome-based selection",
        "v4_checkpoint": str(V4_CHECKPOINT), "v4_epoch": V4_EPOCH,
        "geneflow_checkpoint": str(GENEFLOW_CHECKPOINT),
        "he2rna_checkpoint": str(HE2RNA_CHECKPOINT), "he2rna_epoch": HE2RNA_EPOCH,
        "generation_seeds": list(GENERATION_SEEDS),
        "panels": panel["panel_count"],
        "images_per_condition": panel["panel_count"] * len(STRATUM_NAMES) * len(GENERATION_SEEDS),
        "solver": "fixed-step Euler, noise t=0 to image t=1", "steps": STEPS,
        "primary_metrics": [
            "cfid", "ckid", "rna_top1_percent (4-way)", "state_top1_percent (within organ)",
            "target_centroid_margin", "rna_alignment (exact RNA direction cosine, 6 pairs)",
        ],
        "secondary_metrics": [
            "organ_top1_percent", "state_pair_rna_alignment (2 within-organ pairs)",
            "C1/C2/P1-compatible 11-column table", "per-stratum and per-pair tables",
        ],
        "aggregation": "seeds averaged within panel; panels within stratum/pair; strata/pairs macro-averaged; cFID/cKID macro over four strata",
        "uncertainty": "paired panel bootstrap (2000 resamples, seed 261107) over the 64 shared-latent panels; technical, not patient-level",
        "no_success_filtering": True,
        "claim_boundary": "Observed-RNA conditioning response under a guarded spatial split; one slide per organ/state, so state is confounded with slide; not causal disease induction",
        "outer_split_manifest_sha256": OUTER_SPLIT_MANIFEST_SHA256,
        "file_sha256": file_sha256,
        "source_sha256": {name: sha256_file(HERE / name) for name in SOURCES},
    }
    destination = RESULTS / "experiment_protocol.json"
    if destination.exists():
        previous = read_json(destination)
        previous.pop("protocol_sha256", None)
        if previous != protocol:
            raise ValueError("refusing to replace an existing frozen experiment protocol")
        print(f"Existing protocol authenticated: {destination}")
        return
    atomic_json(destination, protocol)
    print({"status": "frozen", "protocol": str(destination), "images_per_condition": protocol["images_per_condition"]})


if __name__ == "__main__":
    main()
