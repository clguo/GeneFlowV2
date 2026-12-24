"""Report the four newcf metrics with bidirectional category-pair aggregation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "newrnacontrol"))

from protocol import atomic_csv, atomic_json, read_json, sha256_file


def pair_macro_mean(frame, metric):
    grouped = frame.groupby(["category_pair", "pair_id"], sort=True)
    if not (grouped.size() == 2).all():
        raise ValueError("Each unordered counterfactual pair must have two directions")
    if not (grouped.direction.nunique() == 2).all():
        raise ValueError("Duplicate counterfactual direction")
    pairs = grouped[metric].mean()
    return float(pairs.groupby(level="category_pair").mean().mean())


def four_metrics(frame, conditional_fid):
    cross = frame[frame.pair_kind.isin(["cross_organ", "cross_state"])].copy()
    if cross.empty:
        raise ValueError("No cross-category edits to summarize")
    if not cross.rna_top1.isin([0, 1]).all():
        raise ValueError("Per-direction RNA Top-1 must be binary")
    return {
        "cfid": float(np.mean(conditional_fid)),
        "rna_top1_percent": 100.0 * pair_macro_mean(cross, "rna_top1"),
        "rna_alignment": pair_macro_mean(cross, "rna_direction_cosine"),
        "source_ssim": pair_macro_mean(cross, "edit_ssim_to_source"),
    }


def authenticated_csv(directory, name):
    completion = read_json(directory / "evaluation_complete.json")
    path = directory / name
    if completion["outputs"].get(name) != sha256_file(path):
        raise ValueError(f"Evaluation artifact changed: {path}")
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    args = parser.parse_args()
    root = args.result_root.resolve()
    experiment_path = root / "experiment_protocol.json"
    experiment = read_json(experiment_path) if experiment_path.is_file() else None
    panel = pd.read_csv(root / "panel/pair_manifest.csv")
    pair_labels = panel.set_index("pair_id").category_pair
    rows = []
    controls = []
    specificity_rows = []
    audit_frames = []
    for condition in args.conditions:
        if experiment is not None:
            checkpoint_key = "v2_checkpoint" if condition.startswith("geneflowv2_") else "geneflow_checkpoint"
            expected_sha256 = experiment["file_sha256"][experiment[checkpoint_key]]
            for shard_index in range(experiment["shard_count"]):
                shard = root / "runs" / condition / f"shard_{shard_index:02d}"
                generation_path = shard / "generation_protocol.json"
                completion = read_json(shard / "generation_complete.json")
                if completion["generation_protocol_sha256"] != sha256_file(generation_path):
                    raise ValueError("Generation protocol changed before final reporting")
                generation = read_json(generation_path)
                if generation["model"]["checkpoint_sha256"] != expected_sha256:
                    raise ValueError("Generation used a different checkpoint")
                if checkpoint_key == "v2_checkpoint" and generation["model"]["epoch"] != 12:
                    raise ValueError("Expected GeneFlowV2 epoch 12")
        state_directory = root / "evaluation" / condition
        if state_directory.is_dir():
            frame = authenticated_csv(state_directory, "per_direction_metrics.csv")
            quality = authenticated_csv(state_directory, "state_quality.csv")
            frame["rna_top1"] = frame["rna_edit_target_state_top1"]
            fid = quality.conditional_uni2h_fid
        else:
            frame = authenticated_csv(root / "rna_evaluation" / condition, "per_direction_metrics.csv")
            quality_rows = authenticated_csv(root / "quality" / condition, "per_direction_metrics.csv")
            quality = authenticated_csv(root / "quality" / condition, "quality_by_target_organ.csv")
            frame = frame.merge(
                quality_rows[["pair_id", "direction", "edit_ssim_to_source"]],
                on=["pair_id", "direction"], validate="one_to_one",
            )
            frame["rna_top1"] = frame["edit_qualified_target_top1"]
            fid = quality.conditional_uni2h_fid_mean
        frame["category_pair"] = frame.pair_id.map(pair_labels)
        if frame.category_pair.isna().any():
            raise ValueError("Evaluation pairs differ from the frozen panel")
        rows.append({"condition": condition, **four_metrics(frame, fid)})
        if state_directory.is_dir():
            control_quality = authenticated_csv(state_directory, "control_state_quality.csv")
            audit = authenticated_csv(state_directory, "real_pair_label_audit.csv")
            audit["condition"] = condition
            audit_frames.append(audit)
            for variant in ("no_edit", "reconstruction"):
                current = frame.copy()
                if variant == "no_edit":
                    current["rna_top1"] = current.rna_source_target_state_top1
                    current["rna_direction_cosine"] = 0.0
                    current["edit_ssim_to_source"] = 1.0
                else:
                    current["rna_top1"] = current.rna_reconstruction_target_state_top1
                    current["rna_direction_cosine"] = current.rna_reconstruction_alignment
                    current["edit_ssim_to_source"] = current.reconstruction_ssim_to_source
                controls.append({
                    "condition": condition, "control": variant,
                    **four_metrics(current, control_quality.loc[control_quality.variant == variant, "conditional_uni2h_fid"]),
                })
            within = frame[frame.pair_kind == "within_state"]
            specificity_rows.append({
                "condition": condition, "pair_count": within.pair_id.nunique(),
                "rna_top1_percent": 100.0 * pair_macro_mean(within, "rna_top1"),
                "rna_alignment": pair_macro_mean(within, "rna_direction_cosine"),
                "source_ssim": pair_macro_mean(within, "edit_ssim_to_source"),
            })
    output = root / "report_four_metrics"
    output.mkdir(exist_ok=True)
    atomic_csv(output / "newcf_four_metrics.csv", rows)
    if controls:
        atomic_csv(output / "no_edit_and_reconstruction_controls.csv", controls)
        atomic_csv(output / "within_state_specificity_controls.csv", specificity_rows)
        pd.concat(audit_frames, ignore_index=True).to_csv(output / "independent_real_label_audit.csv", index=False)
    lines = [
        "# HEST-1K newcf", "",
        "| Method | cFID ↓ | RNA Top-1 (%) ↑ | RNA Alignment ↑ | Source SSIM† |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {row['condition']} | {row['cfid']:.3f} | {row['rna_top1_percent']:.2f} | {row['rna_alignment']:.4f} | {row['source_ssim']:.4f} |"
            for row in rows
        ],
        "", "† Source SSIM measures preservation of the real source; an unchanged image can also score highly.",
        "", "No-edit, source-conditioned reconstruction, and within-state controls are reported separately.",
    ]
    panel_protocol = read_json(root / "panel/pair_protocol.json")
    if "state_pairs" in panel_protocol:
        lines.extend([
            "", "RNA Top-1 compares the two disease-state RNA centroids within the fixed organ; random balanced prediction is 50%.",
            "Kidney and liver receive equal weight. The independent real-pair audit reports state-label fidelity of observed RNA and decoded image RNA.",
            "Each organ/state is represented by one slide. Results describe this spatially held-out panel, not patient-independent or causal disease conversion.",
        ])
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    atomic_json(output / "metric_protocol.json", {
        "primary_metrics": ["cfid", "rna_top1_percent", "rna_alignment", "source_ssim"],
        "cfid": "Original frozen UNI2-h features; balanced real/generated sets per target category; equal target-category macro average",
        "rna_top1_percent": "Target-category nearest RNA centroid under standardized SmoothL1; centroids from outer-training RNA only; percentage",
        "rna_alignment": "Cosine of predicted edit-minus-real-source RNA and requested target-minus-source RNA",
        "source_ssim": "Global RGB SSIM between edited image and its real source",
        "aggregation": "Cross-category edits only; average two directions per pair, pairs per category combination, then category combinations equally",
        "target_strata": panel_protocol.get("state_pairs", panel_protocol.get("categories")),
        "centroid_selection": "all real evaluator-fit cells within each organ/state",
        "generator_selection": "fixed epoch 12; CFG=2 primary and CFG=1 guidance control; no generated-outcome selection",
        "panel_protocol_sha256": sha256_file(root / "panel/pair_protocol.json"),
        "experiment_protocol_sha256": sha256_file(experiment_path) if experiment is not None else None,
        "table_sha256": sha256_file(output / "newcf_four_metrics.csv"),
    })
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
