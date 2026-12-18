#!/usr/bin/env python3
"""Authenticate, direction-average, and summarize the seven-category CF study."""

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

from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    CONDITIONS,
    FULL_PATCH_EVALUATION,
    read_json,
    sha256_file,
)

HERE = Path(__file__).resolve().parent
COMPARISONS = (
    ("geneflowv4_cfg2", "geneflow_cfg1", "primary_system"),
    ("geneflowv4_cfg1", "geneflow_cfg1", "same_cfg_diagnostic"),
    ("geneflowv4_cfg2", "geneflowv4_cfg1", "guidance_ablation"),
)
LEGACY_METRICS = (
    "category_switch_margin",
    "target_centroid_margin_after",
    "exact_profile_switch_margin",
    "target_profile_distance_gain",
    "rna_direction_cosine",
    "target_category_top1",
    "source_category_top1_before",
    "reconstruction_rgb_l1",
    "reconstruction_ssim",
    "ssim_to_real_source",
    "rgb_l1_to_real_source",
    "roi_rgb_l1_to_real_source",
    "background_rgb_l1_to_real_source",
    "roi_to_background_change_ratio",
    "residual_roi_high_frequency_l1",
    "residual_roi_high_frequency_fraction",
    "residual_roi_total_variation",
)
FULL_PATCH_METRICS = (
    "category_switch_margin",
    "target_centroid_margin_after",
    "exact_profile_switch_margin",
    "target_profile_distance_gain",
    "rna_direction_cosine",
    "target_category_top1",
    "source_category_top1_before",
    "reconstruction_rgb_l1",
    "reconstruction_ssim",
    "ssim_to_real_source",
    "rgb_l1_to_real_source",
    "full_patch_high_frequency_residual_l1",
    "full_patch_residual_total_variation",
    "full_patch_residual_l2",
)
ALL_METRICS = FULL_PATCH_METRICS if FULL_PATCH_EVALUATION else LEGACY_METRICS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--quality-dir", type=Path, default=HERE / "results/quality")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/report")
    parser.add_argument("--shard-count", type=int, default=12)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--sign-flip-resamples", type=int, default=100000)
    return parser.parse_args()


def cluster_inference(
    frame: pd.DataFrame,
    left: str,
    right: str,
    metric: str,
    boot_count: int,
    sign_count: int,
    seed: int,
) -> tuple[float, float, float, float, int]:
    keys = ["pair_id", "category_pair", "spatial_block"]
    pivot = frame.pivot(index=keys, columns="condition", values=metric)
    if left not in pivot or right not in pivot or pivot[[left, right]].isna().any().any():
        raise ValueError("paired CF inference has incomplete condition rows")
    differences = (pivot[left] - pivot[right]).rename("difference").reset_index()
    block_pair = differences.groupby(["spatial_block", "category_pair"], as_index=False).difference.mean()

    def statistic(current: pd.DataFrame) -> float:
        return float(current.groupby("category_pair").difference.mean().mean())

    estimate = statistic(block_pair)
    blocks = np.asarray(sorted(block_pair.spatial_block.unique()))
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(boot_count):
        sampled = rng.choice(blocks, size=len(blocks), replace=True)
        pieces = []
        for draw, block in enumerate(sampled):
            current = block_pair[block_pair.spatial_block == block].copy()
            current["spatial_block"] = f"draw_{draw:03d}"
            pieces.append(current)
        bootstrap.append(statistic(pd.concat(pieces, ignore_index=True)))
    block_effect = block_pair.groupby("spatial_block").difference.mean().reindex(blocks).to_numpy()
    observed = abs(float(block_effect.mean()))
    exceed = 0
    completed = 0
    while completed < sign_count:
        count = min(2000, sign_count - completed)
        signs = rng.choice((-1.0, 1.0), size=(count, len(block_effect)))
        exceed += int(np.count_nonzero(np.abs((signs * block_effect).mean(axis=1)) >= observed))
        completed += count
    return (
        estimate,
        float(np.percentile(bootstrap, 2.5)),
        float(np.percentile(bootstrap, 97.5)),
        float((exceed + 1) / (sign_count + 1)),
        len(blocks),
    )


def main() -> None:
    args = parse_args()
    panel_protocol = read_json(args.panel_dir / "pair_protocol.json")
    expected_pairs = int(panel_protocol["pair_count"])
    frames = []
    for condition in CONDITIONS:
        for shard_index in range(args.shard_count):
            directory = (
                args.run_root
                / condition
                / f"shard_{shard_index:02d}"
                / "seven_category_evaluation"
            )
            completion = read_json(directory / "evaluation_complete.json")
            path = directory / "per_direction_metrics.csv"
            if completion["per_direction_metrics_sha256"] != sha256_file(path):
                raise ValueError(f"CF metric artifact changed: {path}")
            frame = pd.read_csv(path)
            if set(frame.condition) != {condition}:
                raise ValueError(f"CF condition identity changed: {directory}")
            frames.append(frame)
    metrics = pd.concat(frames, ignore_index=True)
    output_variant_count = 1 if FULL_PATCH_EVALUATION else 2
    expected = len(CONDITIONS) * expected_pairs * 2 * output_variant_count
    if len(metrics) != expected:
        raise ValueError(f"expected {expected} CF metric rows, got {len(metrics)}")
    identity = [
        "condition",
        "output_variant",
        "pair_id",
        "pair_kind",
        "category_pair",
        "spatial_block",
    ]
    numeric = [column for column in metrics.select_dtypes(include=[np.number]).columns]
    pair_averaged = metrics.groupby(identity, as_index=False, sort=True)[numeric].mean()
    if len(pair_averaged) != len(CONDITIONS) * expected_pairs * output_variant_count:
        raise ValueError("A->B/B->A direction averaging produced the wrong row count")
    primary_variant = "raw_target" if FULL_PATCH_EVALUATION else "roi_residual"
    primary = pair_averaged[pair_averaged.output_variant == primary_variant].copy()
    cross = primary[primary.pair_kind == "cross_category"]
    within = primary[primary.pair_kind == "within_category"]

    by_category_pair = (
        pair_averaged.groupby(
            ["condition", "output_variant", "pair_kind", "category_pair"], as_index=False
        )[list(ALL_METRICS)].mean()
    )
    summary_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        current_cross = cross[cross.condition == condition]
        current_within = within[within.condition == condition]
        row: dict[str, Any] = {
            "condition": condition,
            "display_name": CONDITIONS[condition]["display_name"],
            "cross_pair_count": len(current_cross),
            "within_pair_count": len(current_within),
        }
        for metric in ALL_METRICS:
            row[f"cross_macro_{metric}"] = float(
                current_cross.groupby("category_pair")[metric].mean().mean()
            )
            row[f"within_macro_{metric}"] = float(
                current_within.groupby("category_pair")[metric].mean().mean()
            )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    quality_path = args.quality_dir / "quality_summary.csv"
    if quality_path.is_file():
        quality = pd.read_csv(quality_path)
        summary = summary.merge(quality, on=["condition", "display_name"], how="left", validate="one_to_one")

    inference_rows = []
    active_comparisons = tuple(
        comparison
        for comparison in COMPARISONS
        if comparison[0] in CONDITIONS and comparison[1] in CONDITIONS
    )
    for comparison_index, (left, right, role) in enumerate(active_comparisons):
        for metric_index, metric in enumerate(ALL_METRICS):
            estimate, lower, upper, pvalue, block_count = cluster_inference(
                cross,
                left,
                right,
                metric,
                args.bootstrap_resamples,
                args.sign_flip_resamples,
                31410 + 100 * comparison_index + metric_index,
            )
            inference_rows.append(
                {
                    "comparison_role": role,
                    "left_condition": left,
                    "right_condition": right,
                    "metric": metric,
                    "left_minus_right": estimate,
                    "cluster_bootstrap_95ci_lower": lower,
                    "cluster_bootstrap_95ci_upper": upper,
                    "block_sign_flip_pvalue": pvalue,
                    "spatial_block_count": block_count,
                }
            )
    inference = pd.DataFrame(
        inference_rows,
        columns=(
            "comparison_role",
            "left_condition",
            "right_condition",
            "metric",
            "left_minus_right",
            "cluster_bootstrap_95ci_lower",
            "cluster_bootstrap_95ci_upper",
            "block_sign_flip_pvalue",
            "spatial_block_count",
        ),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "cf_summary.csv", index=False)
    by_category_pair.to_csv(args.output_dir / "cf_by_category_pair.csv", index=False)
    pair_averaged.to_csv(args.output_dir / "cf_pair_averaged.csv", index=False)
    inference.to_csv(args.output_dir / "paired_cluster_inference.csv", index=False)
    lines = [
        "# P1 seven-category bidirectional counterfactual results",
        "",
        "A->B and B->A are averaged within pair before all summaries and inference. Real target images are unpaired distributional references, not causal pixel ground truth.",
        "",
        summary.to_html(index=False, float_format=lambda value: f"{value:.6f}", border=0),
        "",
        "All 21 category-pair rows are in `cf_by_category_pair.csv`; no direction or category pair was filtered by success.",
        "",
    ]
    (args.output_dir / "RESULTS.md").write_text("\n".join(lines))
    outputs = {}
    for name in (
        "cf_summary.csv",
        "cf_by_category_pair.csv",
        "cf_pair_averaged.csv",
        "paired_cluster_inference.csv",
        "RESULTS.md",
    ):
        outputs[name] = sha256_file(args.output_dir / name)
    with (args.output_dir / "summary_complete.json").open("w") as handle:
        json.dump(
            {
                "suite": "p1_seven_category_bidirectional_cf_raw_target_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_bidirectional_cf_v2",
                "status": "baseline_complete_pending_v4" if FULL_PATCH_EVALUATION and len(CONDITIONS) == 1 else "complete",
                "primary_output_variant": primary_variant,
                "input_protocol": "complete RGB patches; no ROI crop or mask" if FULL_PATCH_EVALUATION else "zero-context ROI",
                "directions_averaged_within_pair": True,
                "spatial_block_cluster_inference": True,
                "conditions": list(CONDITIONS),
                "primary_system_comparison": "geneflowv4_cfg2 minus geneflow_cfg1" if active_comparisons else None,
                "same_cfg_diagnostic": "geneflowv4_cfg1 minus geneflow_cfg1" if active_comparisons else None,
                "guidance_ablation": "geneflowv4_cfg2 minus geneflowv4_cfg1" if active_comparisons else None,
                "outputs": outputs,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    print(f"Completed seven-category CF report: {args.output_dir}")


if __name__ == "__main__":
    main()

