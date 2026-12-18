#!/usr/bin/env python3
"""Authenticate and summarize the complete seven-category RNA-control study."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.p1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    CONDITIONS,
    FULL_PATCH_EVALUATION,
    GENERATION_SEEDS,
    RNA_DONORS_PER_CATEGORY,
    read_csv,
    read_json,
    sha256_file,
)


HERE = Path(__file__).resolve().parent
IMAGE_METRICS = (
    "target_centroid_margin",
    "target_top1",
    "exact_target_distance",
    "category_candidate_retrieval_margin",
    "category_candidate_retrieval_top1",
)
PAIR_METRICS = (
    "category_centroid_swap_margin",
    "exact_rna_swap_margin",
    "exact_rna_direction_cosine",
    "category_direction_cosine",
)
COMPARISONS = (
    ("geneflowv4_cfg2", "geneflow_cfg1", "primary_system"),
    ("geneflowv4_cfg1", "geneflow_cfg1", "same_cfg_diagnostic"),
    ("geneflowv4_cfg2", "geneflowv4_cfg1", "guidance_ablation"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--quality-dir", type=Path, default=HERE / "results/quality")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/report")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--sign-flip-resamples", type=int, default=100000)
    return parser.parse_args()


def authenticate_evaluation(path: Path) -> None:
    completion = read_json(path / "evaluation_complete.json")
    for field, filename in (
        ("predictions_sha256", "predictions.npz"),
        ("per_image_metrics_sha256", "per_image_metrics.csv"),
        ("per_pair_metrics_sha256", "per_pair_metrics.csv"),
        ("evaluation_protocol_sha256", "evaluation_protocol.json"),
    ):
        if completion[field] != sha256_file(path / filename):
            raise ValueError(f"RNA evaluation artifact changed: {path / filename}")


def bootstrap_and_signflip(
    differences: np.ndarray, bootstrap_resamples: int, sign_resamples: int, seed: int
) -> tuple[float, float, float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("paired inference needs at least two finite panel differences")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(bootstrap_resamples, len(values)))
    boot = values[indices].mean(axis=1)
    observed = abs(float(values.mean()))
    exceed = 0
    chunk = 2000
    completed = 0
    while completed < sign_resamples:
        count = min(chunk, sign_resamples - completed)
        signs = rng.choice((-1.0, 1.0), size=(count, len(values)))
        exceed += int(np.count_nonzero(np.abs((signs * values).mean(axis=1)) >= observed))
        completed += count
    return (
        float(np.percentile(boot, 2.5)),
        float(np.percentile(boot, 97.5)),
        float((exceed + 1) / (sign_resamples + 1)),
    )


def main() -> None:
    args = parse_args()
    image_frames, pair_frames = [], []
    reference_noise: dict[tuple[int, str, str], str] = {}
    for condition in CONDITIONS:
        for seed in GENERATION_SEEDS:
            run = args.run_root / condition / f"seed_{seed}"
            evaluation = run / "seven_category_rna_evaluation"
            authenticate_evaluation(evaluation)
            image = pd.read_csv(evaluation / "per_image_metrics.csv")
            pair = pd.read_csv(evaluation / "per_pair_metrics.csv")
            if set(image.condition) != {condition} or set(pair.condition) != {condition}:
                raise ValueError("condition identity changed in RNA metrics")
            if len(image) != RNA_DONORS_PER_CATEGORY * len(CATEGORIES) or len(pair) != RNA_DONORS_PER_CATEGORY * math.comb(len(CATEGORIES), 2):
                raise ValueError(f"wrong seven-category metric row count: {evaluation}")
            image_frames.append(image)
            pair_frames.append(pair)
            generation = read_csv(run / "generation_manifest.csv")
            for row in generation:
                key = (seed, row["panel_id"], row["category"])
                observed = row["noise_sha256"]
                if key in reference_noise and reference_noise[key] != observed:
                    raise ValueError("method/CFG conditions did not use the same raw latent")
                reference_noise.setdefault(key, observed)

    images = pd.concat(image_frames, ignore_index=True)
    pairs = pd.concat(pair_frames, ignore_index=True)
    seed_averaged_images = (
        images.groupby(
            ["condition", "panel_id", "category", "rna_cell_id", "rna_spatial_block"],
            as_index=False,
            sort=True,
        )[list(IMAGE_METRICS)]
        .mean()
    )
    seed_averaged_pairs = (
        pairs.groupby(
            ["condition", "panel_id", "category_pair", "category_a", "category_b"],
            as_index=False,
            sort=True,
        )[list(PAIR_METRICS)]
        .mean()
    )

    per_category = (
        seed_averaged_images.groupby(["condition", "category"], as_index=False)[
            list(IMAGE_METRICS)
        ]
        .mean()
    )
    per_category_pair = (
        seed_averaged_pairs.groupby(["condition", "category_pair"], as_index=False)[
            list(PAIR_METRICS)
        ]
        .mean()
    )
    summary_rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        image_current = per_category[per_category.condition == condition]
        pair_current = per_category_pair[per_category_pair.condition == condition]
        summary_rows.append(
            {
                "condition": condition,
                "display_name": CONDITIONS[condition]["display_name"],
                **{
                    f"macro_{metric}": float(image_current[metric].mean())
                    for metric in IMAGE_METRICS
                },
                **{
                    f"macro_{metric}": float(pair_current[metric].mean())
                    for metric in PAIR_METRICS
                },
            }
        )
    summary = pd.DataFrame(summary_rows)
    quality_path = args.quality_dir / "quality_summary.csv"
    if quality_path.is_file():
        quality = pd.read_csv(quality_path)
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

    panel_images = (
        seed_averaged_images.groupby(["condition", "panel_id"], as_index=False)[
            list(IMAGE_METRICS)
        ]
        .mean()
    )
    panel_pairs = (
        seed_averaged_pairs.groupby(["condition", "panel_id"], as_index=False)[
            list(PAIR_METRICS)
        ]
        .mean()
    )
    panel = panel_images.merge(
        panel_pairs, on=["condition", "panel_id"], validate="one_to_one"
    )
    inference_rows: list[dict[str, Any]] = []
    inference_metrics = (*IMAGE_METRICS, *PAIR_METRICS)
    active_comparisons = tuple(
        comparison
        for comparison in COMPARISONS
        if comparison[0] in CONDITIONS and comparison[1] in CONDITIONS
    )
    for comparison_index, (left, right, role) in enumerate(active_comparisons):
        left_frame = panel[panel.condition == left].set_index("panel_id")
        right_frame = panel[panel.condition == right].set_index("panel_id")
        if not left_frame.index.equals(right_frame.index):
            raise ValueError("paired conditions have different panel identities")
        for metric_index, metric in enumerate(inference_metrics):
            difference = left_frame[metric].to_numpy() - right_frame[metric].to_numpy()
            lower, upper, pvalue = bootstrap_and_signflip(
                difference,
                args.bootstrap_resamples,
                args.sign_flip_resamples,
                27180 + 100 * comparison_index + metric_index,
            )
            inference_rows.append(
                {
                    "comparison_role": role,
                    "left_condition": left,
                    "right_condition": right,
                    "metric": metric,
                    "paired_panel_count": len(difference),
                    "left_minus_right": float(difference.mean()),
                    "bootstrap_95ci_lower": lower,
                    "bootstrap_95ci_upper": upper,
                    "paired_sign_flip_pvalue": pvalue,
                }
            )
    inference = pd.DataFrame(
        inference_rows,
        columns=(
            "comparison_role",
            "left_condition",
            "right_condition",
            "metric",
            "paired_panel_count",
            "left_minus_right",
            "bootstrap_95ci_lower",
            "bootstrap_95ci_upper",
            "paired_sign_flip_pvalue",
        ),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "rna_control_summary.csv", index=False)
    per_category.to_csv(args.output_dir / "rna_control_by_category.csv", index=False)
    per_category_pair.to_csv(args.output_dir / "rna_control_by_category_pair.csv", index=False)
    inference.to_csv(args.output_dir / "paired_inference.csv", index=False)
    lines = [
        "# P1 seven-category RNA-control results",
        "",
        "All metrics average the eight technical seeds within RNA donor/panel before macro averaging. Generated images are never filtered by success.",
        "",
        summary.to_html(index=False, float_format=lambda value: f"{value:.6f}", border=0),
        "",
        "The per-category and all-21-category-pair tables are mandatory companion results.",
        "",
    ]
    (args.output_dir / "RESULTS.md").write_text("\n".join(lines))
    payload = {
        "suite": "p1_seven_category_rna_control_full_patch_v3" if FULL_PATCH_EVALUATION else "p1_seven_category_rna_control_v2",
        "status": "baseline_complete_pending_v4" if FULL_PATCH_EVALUATION and len(CONDITIONS) == 1 else "complete",
        "categories": list(CATEGORIES),
        "conditions": list(CONDITIONS),
        "generation_seeds": list(GENERATION_SEEDS),
        "rna_donors_per_category": RNA_DONORS_PER_CATEGORY,
        "latent_seeds_are_technical_replicates": True,
        "seed_averaged_before_inference": True,
        "all_cross_method_latent_hashes_equal": True,
        "primary_system_comparison": "geneflowv4_cfg2 minus geneflow_cfg1" if active_comparisons else None,
        "same_cfg_diagnostic": "geneflowv4_cfg1 minus geneflow_cfg1" if active_comparisons else None,
        "guidance_ablation": "geneflowv4_cfg2 minus geneflowv4_cfg1" if active_comparisons else None,
        "bootstrap_resamples": args.bootstrap_resamples,
        "sign_flip_resamples": args.sign_flip_resamples,
        "outputs": {},
    }
    for name in (
        "rna_control_summary.csv",
        "rna_control_by_category.csv",
        "rna_control_by_category_pair.csv",
        "paired_inference.csv",
        "RESULTS.md",
    ):
        payload["outputs"][name] = sha256_file(args.output_dir / name)
    with (args.output_dir / "summary_complete.json").open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Completed seven-category RNA-control report: {args.output_dir}")


if __name__ == "__main__":
    main()

