#!/usr/bin/env python3
"""Authenticate, aggregate, and test the complete C1 within-type study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.withintypecontrol.protocol import (  # noqa: E402
    CATEGORIES,
    COARSE_RETENTION_NONINFERIORITY_MARGIN,
    EXPERIMENT_CONDITIONS,
    GENERATION_SEEDS,
    PAIRS_PER_CATEGORY,
    atomic_json,
    read_json,
    sha256_file,
    stable_priority,
)


HERE = Path(__file__).resolve().parent
PAIR_METRICS = (
    "exact_profile_swap_margin",
    "permuted_exact_profile_swap_margin",
    "target_permutation_margin_drop",
    "residual_direction_cosine",
    "two_candidate_accuracy",
    "coarse_type_retention",
    "predicted_rna_change_l2",
)
COMPARISONS = (
    ("geneflowv2_cfg2", "geneflow_cfg1", "primary_system"),
    ("geneflowv2_cfg1", "geneflow_cfg1", "same_cfg_diagnostic"),
    ("geneflowv2_cfg2", "geneflowv2_cfg1", "guidance_amplification"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--audit-dir", type=Path, default=HERE / "results/evaluator_audit")
    parser.add_argument("--quality-dir", type=Path, default=HERE / "results/quality")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/report")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--sign-flip-resamples", type=int, default=100000)
    return parser.parse_args()


def authenticate(path: Path) -> None:
    completion = read_json(path / "evaluation_complete.json")
    for field, filename in (
        ("predictions_sha256", "predictions.npz"),
        ("per_endpoint_metrics_sha256", "per_endpoint_metrics.csv"),
        ("per_pair_metrics_sha256", "per_pair_metrics.csv"),
        ("evaluation_protocol_sha256", "evaluation_protocol.json"),
    ):
        if completion[field] != sha256_file(path / filename):
            raise ValueError(f"evaluation artifact changed: {path / filename}")


def macro_mean(frame: pd.DataFrame, metric: str) -> float:
    values = frame.groupby("cell_type", sort=True)[metric].mean()
    if set(values.index) != set(CATEGORIES):
        raise ValueError("macro estimate does not contain all five cell types")
    return float(values.mean())


def cluster_bootstrap(
    frame: pd.DataFrame, metric: str, resamples: int, seed: int
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    groups: dict[str, dict[str, pd.DataFrame]] = {}
    for category in CATEGORIES:
        current = frame[frame.cell_type == category]
        groups[category] = {
            str(block): block_frame for block, block_frame in current.groupby("spatial_block")
        }
        if not groups[category]:
            raise ValueError(f"no clusters for {category}")
    estimates = np.empty(resamples, dtype=np.float64)
    for draw in range(resamples):
        type_means = []
        for category in CATEGORIES:
            blocks = sorted(groups[category])
            sampled = rng.choice(blocks, size=len(blocks), replace=True)
            values = np.concatenate(
                [groups[category][str(block)][metric].to_numpy(dtype=np.float64) for block in sampled]
            )
            type_means.append(float(values.mean()))
        estimates[draw] = float(np.mean(type_means))
    return (
        macro_mean(frame, metric),
        float(np.percentile(estimates, 2.5)),
        float(np.percentile(estimates, 97.5)),
    )


def cluster_signflip(
    frame: pd.DataFrame, metric: str, resamples: int, seed: int
) -> float:
    values = frame[metric].to_numpy(dtype=np.float64)
    type_index = np.asarray([CATEGORIES.index(value) for value in frame.cell_type], dtype=np.int64)
    cluster_labels = [f"{category}\0{block}" for category, block in zip(frame.cell_type, frame.spatial_block)]
    unique_clusters = sorted(set(cluster_labels))
    cluster_lookup = {value: index for index, value in enumerate(unique_clusters)}
    cluster_index = np.asarray([cluster_lookup[value] for value in cluster_labels], dtype=np.int64)
    observed = abs(macro_mean(frame, metric))
    rng = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    chunk = 2000
    while completed < resamples:
        count = min(chunk, resamples - completed)
        signs = rng.choice((-1.0, 1.0), size=(count, len(unique_clusters)))
        signed = signs[:, cluster_index] * values[None, :]
        estimates = np.zeros(count, dtype=np.float64)
        for index in range(len(CATEGORIES)):
            estimates += signed[:, type_index == index].mean(axis=1) / len(CATEGORIES)
        exceed += int(np.count_nonzero(np.abs(estimates) >= observed))
        completed += count
    return float((exceed + 1) / (resamples + 1))


def holm_two(pvalues: list[float]) -> list[float]:
    if len(pvalues) != 2:
        raise ValueError("this experiment prespecifies exactly two required tests")
    order = np.argsort(pvalues)
    adjusted = np.empty(2, dtype=np.float64)
    first = min(1.0, 2.0 * pvalues[int(order[0])])
    second = min(1.0, max(first, pvalues[int(order[1])]))
    adjusted[int(order[0])] = first
    adjusted[int(order[1])] = second
    return adjusted.tolist()


def main() -> None:
    args = parse_args()
    authenticate(args.audit_dir)
    audit = pd.read_csv(args.audit_dir / "per_pair_metrics.csv")
    if len(audit) != len(CATEGORIES) * PAIRS_PER_CATEGORY:
        raise ValueError("wrong real-audit pair count")
    if not np.isfinite(audit[list(PAIR_METRICS)].to_numpy(dtype=np.float64)).all():
        raise ValueError("real-image audit contains non-finite values")
    audit_rows: list[dict[str, Any]] = []
    audit_gate_metrics = (
        "exact_profile_swap_margin",
        "residual_direction_cosine",
        "two_candidate_accuracy",
        "target_permutation_margin_drop",
    )
    for metric_index, metric in enumerate(audit_gate_metrics):
        estimate, lower, upper = cluster_bootstrap(
            audit, metric, args.bootstrap_resamples, 26000 + metric_index
        )
        audit_rows.append(
            {
                "metric": metric,
                "macro_estimate": estimate,
                "bootstrap_95ci_lower": lower,
                "bootstrap_95ci_upper": upper,
                "cluster_signflip_pvalue": cluster_signflip(
                    audit, metric, args.sign_flip_resamples, 26100 + metric_index
                )
                if metric != "two_candidate_accuracy"
                else np.nan,
            }
        )
    audit_summary = pd.DataFrame(audit_rows)
    audit_by_type = audit.groupby("cell_type", as_index=False)[list(PAIR_METRICS)].mean()
    audit_margin = audit_summary[audit_summary.metric == "exact_profile_swap_margin"].iloc[0]
    audit_direction = audit_summary[audit_summary.metric == "residual_direction_cosine"].iloc[0]
    audit_accuracy = audit_summary[audit_summary.metric == "two_candidate_accuracy"].iloc[0]
    audit_margin_positive_types = int((audit_by_type.exact_profile_swap_margin > 0).sum())
    audit_direction_positive_types = int((audit_by_type.residual_direction_cosine > 0).sum())
    audit_accuracy_positive_types = int((audit_by_type.two_candidate_accuracy > 0.5).sum())
    audit_permutation = audit_summary[
        audit_summary.metric == "target_permutation_margin_drop"
    ].iloc[0]
    audit_gate = bool(
        audit_margin.bootstrap_95ci_lower > 0
        and audit_direction.bootstrap_95ci_lower > 0
        and audit_accuracy.bootstrap_95ci_lower > 0.5
        and audit_permutation.bootstrap_95ci_lower > 0
        and audit_margin_positive_types >= 4
        and audit_direction_positive_types >= 4
        and audit_accuracy_positive_types >= 4
    )

    frames = []
    reference_noise: dict[tuple[int, str, str], str] = {}
    for condition in EXPERIMENT_CONDITIONS:
        for seed in GENERATION_SEEDS:
            run = args.run_root / condition / f"seed_{seed}"
            evaluation = run / "full_patch_within_type_evaluation"
            authenticate(evaluation)
            current = pd.read_csv(evaluation / "per_pair_metrics.csv")
            if len(current) != len(CATEGORIES) * PAIRS_PER_CATEGORY:
                raise ValueError(f"wrong pair count: {evaluation}")
            if set(current.source) != {condition}:
                raise ValueError("condition identity mismatch")
            frames.append(current)
            generation = pd.read_csv(run / "generation_manifest.csv")
            for _, row in generation.iterrows():
                key = (seed, str(row.pair_id), str(row.endpoint))
                observed = str(row.noise_sha256)
                if key in reference_noise and reference_noise[key] != observed:
                    raise ValueError("cross-method latent hash mismatch")
                reference_noise.setdefault(key, observed)
    raw = pd.concat(frames, ignore_index=True)
    seed_averaged = (
        raw.groupby(
            ["source", "pair_id", "cell_type", "cell_type_index", "spatial_block"],
            as_index=False,
            sort=True,
        )[list(PAIR_METRICS)]
        .mean()
    )
    if len(seed_averaged) != len(EXPERIMENT_CONDITIONS) * len(CATEGORIES) * PAIRS_PER_CATEGORY:
        raise ValueError("seed averaging produced wrong pair count")

    by_type = seed_averaged.groupby(["source", "cell_type"], as_index=False)[list(PAIR_METRICS)].mean()
    summary_rows = []
    for condition in EXPERIMENT_CONDITIONS:
        current = seed_averaged[seed_averaged.source == condition]
        summary_rows.append(
            {
                "condition": condition,
                "display_name": EXPERIMENT_CONDITIONS[condition]["display_name"],
                **{f"macro_{metric}": macro_mean(current, metric) for metric in PAIR_METRICS},
            }
        )
    summary = pd.DataFrame(summary_rows)
    quality_completion = read_json(args.quality_dir / "evaluation_complete.json")
    for filename, digest in quality_completion["outputs"].items():
        if sha256_file(args.quality_dir / filename) != digest:
            raise ValueError(f"quality artifact changed: {filename}")
    quality = pd.read_csv(args.quality_dir / "quality_summary.csv")
    summary = summary.merge(
        quality[
            [
                "condition",
                "conditional_uni2h_fid_macro",
                "conditional_uni2h_kid_macro",
            ]
        ],
        on="condition",
        how="left",
        validate="one_to_one",
    )
    if summary[["conditional_uni2h_fid_macro", "conditional_uni2h_kid_macro"]].isna().any().any():
        raise ValueError("incomplete quality summary")

    inference_rows: list[dict[str, Any]] = []
    difference_frames: dict[str, pd.DataFrame] = {}
    for comparison_index, (left, right, role) in enumerate(COMPARISONS):
        left_frame = seed_averaged[seed_averaged.source == left].set_index("pair_id").sort_index()
        right_frame = seed_averaged[seed_averaged.source == right].set_index("pair_id").sort_index()
        if not left_frame.index.equals(right_frame.index):
            raise ValueError("method conditions have different pair identities")
        difference = left_frame[["cell_type", "spatial_block"]].copy()
        for metric in PAIR_METRICS:
            difference[metric] = left_frame[metric] - right_frame[metric]
        difference = difference.reset_index()
        difference_frames[role] = difference
        for metric_index, metric in enumerate(PAIR_METRICS):
            estimate, lower, upper = cluster_bootstrap(
                difference,
                metric,
                args.bootstrap_resamples,
                27000 + 100 * comparison_index + metric_index,
            )
            inference_rows.append(
                {
                    "comparison_role": role,
                    "left_condition": left,
                    "right_condition": right,
                    "metric": metric,
                    "paired_pair_count": len(difference),
                    "left_minus_right": estimate,
                    "bootstrap_95ci_lower": lower,
                    "bootstrap_95ci_upper": upper,
                    "cluster_signflip_pvalue": cluster_signflip(
                        difference,
                        metric,
                        args.sign_flip_resamples,
                        28000 + 100 * comparison_index + metric_index,
                    ),
                }
            )
    inference = pd.DataFrame(inference_rows)
    required_mask = (
        inference.comparison_role.isin(["primary_system", "same_cfg_diagnostic"])
        & (inference.metric == "exact_profile_swap_margin")
    )
    required_indices = inference.index[required_mask].tolist()
    adjusted = holm_two(inference.loc[required_indices, "cluster_signflip_pvalue"].tolist())
    inference["holm_adjusted_pvalue"] = np.nan
    inference.loc[required_indices, "holm_adjusted_pvalue"] = adjusted

    leaveout_rows = []
    type_effect_rows = []
    for role in ("primary_system", "same_cfg_diagnostic"):
        difference = difference_frames[role]
        for category in CATEGORIES:
            type_effect_rows.append(
                {
                    "comparison_role": role,
                    "cell_type": category,
                    "swap_margin_difference": float(
                        difference[difference.cell_type == category].exact_profile_swap_margin.mean()
                    ),
                }
            )
            retained = difference[difference.cell_type != category]
            leaveout_rows.append(
                {
                    "comparison_role": role,
                    "left_out_cell_type": category,
                    "swap_margin_difference": float(
                        retained.groupby("cell_type").exact_profile_swap_margin.mean().mean()
                    ),
                }
            )
    type_effects = pd.DataFrame(type_effect_rows)
    leaveout = pd.DataFrame(leaveout_rows)

    control_rows: list[dict[str, Any]] = []
    permutation_gate_by_condition: dict[str, bool] = {}
    for condition_index, condition in enumerate(EXPERIMENT_CONDITIONS):
        current = seed_averaged[seed_averaged.source == condition]
        estimate, lower, upper = cluster_bootstrap(
            current,
            "target_permutation_margin_drop",
            args.bootstrap_resamples,
            31000 + condition_index,
        )
        pvalue = cluster_signflip(
            current,
            "target_permutation_margin_drop",
            args.sign_flip_resamples,
            31100 + condition_index,
        )
        control_rows.append(
            {
                "condition": condition,
                "control": "within_type_spatial_block_target_permutation",
                "observed_minus_permuted_margin": estimate,
                "bootstrap_95ci_lower": lower,
                "bootstrap_95ci_upper": upper,
                "cluster_signflip_pvalue": pvalue,
            }
        )
        permutation_gate_by_condition[condition] = bool(lower > 0 and pvalue < 0.05)
    permutation_controls = pd.DataFrame(control_rows)

    main_required = inference[required_mask].copy()
    gate_by_role: dict[str, bool] = {}
    coarse_gate_by_role: dict[str, bool] = {}
    for role in ("primary_system", "same_cfg_diagnostic"):
        row = main_required[main_required.comparison_role == role].iloc[0]
        positive_types = int(
            (
                type_effects[type_effects.comparison_role == role].swap_margin_difference
                > 0
            ).sum()
        )
        leaveout_positive = bool(
            (
                leaveout[leaveout.comparison_role == role].swap_margin_difference > 0
            ).all()
        )
        gate_by_role[role] = bool(
            row.bootstrap_95ci_lower > 0
            and row.holm_adjusted_pvalue < 0.05
            and positive_types >= 4
            and leaveout_positive
        )
        coarse_row = inference[
            (inference.comparison_role == role)
            & (inference.metric == "coarse_type_retention")
        ].iloc[0]
        coarse_gate_by_role[role] = bool(
            coarse_row.bootstrap_95ci_lower
            > -COARSE_RETENTION_NONINFERIORITY_MARGIN
        )
    target_permutation_gate = bool(
        permutation_gate_by_condition["geneflowv2_cfg1"]
        and permutation_gate_by_condition["geneflowv2_cfg2"]
    )
    coarse_category_escape_gate = bool(
        coarse_gate_by_role["primary_system"]
        and coarse_gate_by_role["same_cfg_diagnostic"]
    )
    claim_gate = {
        "real_image_evaluator_gate": audit_gate,
        "geneflowv2_cfg2_stronger_than_geneflow": gate_by_role["primary_system"],
        "geneflowv2_cfg1_stronger_than_geneflow": gate_by_role["same_cfg_diagnostic"],
        "target_permutation_gate": target_permutation_gate,
        "coarse_category_escape_gate": coarse_category_escape_gate,
        "all_claim_gates_pass": bool(
            audit_gate
            and gate_by_role["primary_system"]
            and gate_by_role["same_cfg_diagnostic"]
            and target_permutation_gate
            and coarse_category_escape_gate
        ),
        "coarse_retention_noninferiority_margin": COARSE_RETENTION_NONINFERIORITY_MARGIN,
    }

    generation_seed = GENERATION_SEEDS[0]
    generation_frames = []
    for condition in EXPERIMENT_CONDITIONS:
        manifest = pd.read_csv(
            args.run_root / condition / f"seed_{generation_seed}" / "generation_manifest.csv"
        )
        if set(manifest.condition) != {condition}:
            raise ValueError("qualitative manifest condition mismatch")
        generation_frames.append(manifest)
    generation_images = pd.concat(generation_frames, ignore_index=True)
    random_pairs = []
    for category in CATEGORIES:
        candidates = sorted(
            seed_averaged[
                (seed_averaged.source == "geneflowv2_cfg2")
                & (seed_averaged.cell_type == category)
            ].pair_id.unique(),
            key=lambda pair_id: stable_priority(260923, "qualitative-random", category, pair_id),
        )
        random_pairs.append(candidates[0])
    random_qualitative = generation_images[
        generation_images.pair_id.isin(random_pairs)
    ].copy()
    random_qualitative.insert(0, "selection", "stable_hash_random_before_metrics")
    v2_pairs = seed_averaged[seed_averaged.source == "geneflowv2_cfg2"].sort_values(
        "exact_profile_swap_margin", ascending=True
    )
    failure_pair_ids = v2_pairs.head(max(1, int(np.ceil(0.10 * len(v2_pairs))))).pair_id
    failure_cases = generation_images[generation_images.pair_id.isin(failure_pair_ids)].copy()
    failure_cases.insert(0, "selection", "bottom_decile_v2_cfg2_primary_metric")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output_dir / "real_audit_pairs.csv", index=False)
    audit_summary.to_csv(args.output_dir / "real_audit_summary.csv", index=False)
    audit_by_type.to_csv(args.output_dir / "real_audit_by_cell_type.csv", index=False)
    raw.to_csv(args.output_dir / "all_pair_seed_metrics.csv", index=False)
    seed_averaged.to_csv(args.output_dir / "pair_seed_averaged.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    by_type.to_csv(args.output_dir / "by_cell_type.csv", index=False)
    inference.to_csv(args.output_dir / "paired_inference.csv", index=False)
    permutation_controls.to_csv(args.output_dir / "permutation_controls.csv", index=False)
    type_effects.to_csv(args.output_dir / "type_effects.csv", index=False)
    leaveout.to_csv(args.output_dir / "leave_one_type_out.csv", index=False)
    random_qualitative.to_csv(args.output_dir / "random_qualitative_manifest.csv", index=False)
    failure_cases.to_csv(args.output_dir / "failure_case_manifest.csv", index=False)
    atomic_json(args.output_dir / "claim_gate.json", claim_gate)
    report_files = [
        "real_audit_pairs.csv",
        "real_audit_summary.csv",
        "real_audit_by_cell_type.csv",
        "all_pair_seed_metrics.csv",
        "pair_seed_averaged.csv",
        "summary.csv",
        "by_cell_type.csv",
        "paired_inference.csv",
        "permutation_controls.csv",
        "type_effects.csv",
        "leave_one_type_out.csv",
        "random_qualitative_manifest.csv",
        "failure_case_manifest.csv",
        "claim_gate.json",
    ]
    payload = {
        "suite": "c1_full_patch_within_type_rna_control_v2",
        "status": "complete",
        "conditions": list(EXPERIMENT_CONDITIONS),
        "generation_seeds": list(GENERATION_SEEDS),
        "pair_count_per_condition": len(CATEGORIES) * PAIRS_PER_CATEGORY,
        "all_cross_method_latent_hashes_equal": True,
        "technical_seeds_averaged_before_inference": True,
        "full_patch_only": True,
        "roi_used": False,
        "bootstrap_resamples": args.bootstrap_resamples,
        "sign_flip_resamples": args.sign_flip_resamples,
        "claim_gate": claim_gate,
        "outputs": {name: sha256_file(args.output_dir / name) for name in report_files},
    }
    with (args.output_dir / "summary_complete.json").open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(summary.to_string(index=False))
    print(json.dumps(claim_gate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
