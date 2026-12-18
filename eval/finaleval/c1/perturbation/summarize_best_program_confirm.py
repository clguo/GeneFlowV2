#!/usr/bin/env python3
"""Summarize and render the confirmatory C1 marker-program experiment."""

from __future__ import annotations

import csv
import json
import sys
from itertools import product
from pathlib import Path
from typing import Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.perturbation.protocol import (  # noqa: E402
    atomic_csv,
    atomic_json,
    read_json,
    sha256_file,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE / "best_program_confirm"
RESULTS = ROOT / "results"
DESIGN = RESULTS / "design"
GENERATION = RESULTS / "generation"
EVALUATION = RESULTS / "evaluation"
SUMMARY = RESULTS / "summary"
PAPER = ROOT / "paper_content"
DISCOVERY_SOURCES = {"mdhkmccg-1", "kpedgkip-1", "mejilecb-1", "mdnfnnad-1"}
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)
PRIMARY_CFG = 2.0
PRIMARY_METRIC = "dose_biological_projection_spearman"
METRICS = (
    "dose_biological_projection_spearman",
    "dose_target_program_spearman",
    "endpoint_biological_projection_z",
    "endpoint_target_program_delta_z",
    "endpoint_biological_direction_cosine",
    "dose_visual_change_spearman",
    "endpoint_rgb_l1",
    "endpoint_whole_image_ssim",
    "endpoint_saturation_change",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def exact_sign_flip(values: np.ndarray) -> float:
    observed = float(values.mean())
    null = np.asarray(
        [float(np.mean(values * signs)) for signs in product((-1.0, 1.0), repeat=len(values))]
    )
    return float(np.mean(null >= observed - 1e-12))


def bootstrap_ci(values: np.ndarray, seed: int, repetitions: int = 20000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(repetitions, len(values)))].mean(axis=1)
    low, high = np.quantile(draws, (0.025, 0.975))
    return float(low), float(high)


def authenticate() -> None:
    for directory, complete_name, checks in (
        (
            GENERATION,
            "generation_complete.json",
            {
                "generation_manifest_sha256": "generation_manifest.csv",
                "generation_protocol_sha256": "generation_protocol.json",
            },
        ),
        (
            EVALUATION,
            "evaluation_complete.json",
            {
                "per_image_metrics_sha256": "per_image_metrics.csv",
                "per_trajectory_metrics_sha256": "per_trajectory_metrics.csv",
                "predictions_sha256": "predictions.npz",
                "evaluation_protocol_sha256": "evaluation_protocol.json",
            },
        ),
    ):
        completion = read_json(directory / complete_name)
        for field, filename in checks.items():
            if completion[field] != sha256_file(directory / filename):
                raise ValueError(f"changed authenticated artifact: {directory / filename}")


def average_seeds(rows: Iterable[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if float(row["cfg"]) != PRIMARY_CFG:
            continue
        groups.setdefault((row["source_cell_id"], row["intervention"]), []).append(row)
    output = []
    for (source, intervention), current in sorted(groups.items()):
        seeds = sorted(int(row["generation_seed"]) for row in current)
        if seeds != [1101, 2202, 3303]:
            raise ValueError(f"incomplete seed set for {source}/{intervention}: {seeds}")
        record: dict[str, object] = {
            "direction": "myeloid_to_epithelial",
            "source_cell_id": source,
            "intervention": intervention,
            "technical_seed_count": 3,
        }
        for metric in METRICS:
            record[metric] = float(np.mean([float(row[metric]) for row in current]))
        output.append(record)
    return output


def paired_tests(averaged: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key = {(str(row["source_cell_id"]), str(row["intervention"])): row for row in averaged}
    sources = sorted({str(row["source_cell_id"]) for row in averaged})
    output = []
    for metric_index, metric in enumerate(METRICS):
        target = np.asarray([float(by_key[(source, "target")][metric]) for source in sources])
        control = np.asarray(
            [float(by_key[(source, "random_control")][metric]) for source in sources]
        )
        difference = target - control
        low, high = bootstrap_ci(difference, 314159 + metric_index)
        output.append(
            {
                "direction": "myeloid_to_epithelial",
                "metric": metric,
                "biological_source_count": len(sources),
                "technical_seed_count": 3,
                "target_mean": float(target.mean()),
                "neutral_control_mean": float(control.mean()),
                "paired_difference": float(difference.mean()),
                "paired_bootstrap_ci95_low": low,
                "paired_bootstrap_ci95_high": high,
                "one_sided_exact_sign_flip_p": exact_sign_flip(difference),
                "positive_source_count": int(np.sum(difference > 0)),
            }
        )
    return output


def seed_robustness(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    primary = [row for row in rows if float(row["cfg"]) == PRIMARY_CFG]
    for seed in (1101, 2202, 3303):
        current = [row for row in primary if int(row["generation_seed"]) == seed]
        for metric in METRICS:
            target = np.mean(
                [float(row[metric]) for row in current if row["intervention"] == "target"]
            )
            control = np.mean(
                [
                    float(row[metric])
                    for row in current
                    if row["intervention"] == "random_control"
                ]
            )
            output.append(
                {
                    "generation_seed": seed,
                    "metric": metric,
                    "target_mean": float(target),
                    "neutral_control_mean": float(control),
                    "difference": float(target - control),
                }
            )
    return output


def select_exemplar(rows: list[dict[str, str]]) -> dict[str, object]:
    primary = [row for row in rows if float(row["cfg"]) == PRIMARY_CFG]
    lookup = {
        (row["source_cell_id"], int(row["generation_seed"]), row["intervention"]): row
        for row in primary
    }
    candidates = []
    for source, seed, intervention in sorted(lookup):
        if intervention != "target":
            continue
        target = lookup[(source, seed, "target")]
        control = lookup[(source, seed, "random_control")]
        candidates.append(
            {
                "source_cell_id": source,
                "generation_seed": seed,
                "target_dose_projection_spearman": float(
                    target["dose_biological_projection_spearman"]
                ),
                "control_dose_projection_spearman": float(
                    control["dose_biological_projection_spearman"]
                ),
                "dose_projection_difference": float(
                    target["dose_biological_projection_spearman"]
                )
                - float(control["dose_biological_projection_spearman"]),
                "target_endpoint_projection": float(
                    target["endpoint_biological_projection_z"]
                ),
                "endpoint_projection_difference": float(
                    target["endpoint_biological_projection_z"]
                )
                - float(control["endpoint_biological_projection_z"]),
                "target_endpoint_direction_cosine": float(
                    target["endpoint_biological_direction_cosine"]
                ),
                "direction_cosine_difference": float(
                    target["endpoint_biological_direction_cosine"]
                )
                - float(control["endpoint_biological_direction_cosine"]),
                "target_visual_change_spearman": float(
                    target["dose_visual_change_spearman"]
                ),
                "target_endpoint_rgb_l1": float(target["endpoint_rgb_l1"]),
                "control_endpoint_rgb_l1": float(control["endpoint_rgb_l1"]),
                "absolute_saturation_change": abs(
                    float(target["endpoint_saturation_change"])
                ),
            }
        )
    rank_fields = (
        "target_dose_projection_spearman",
        "dose_projection_difference",
        "target_endpoint_projection",
        "endpoint_projection_difference",
        "target_endpoint_direction_cosine",
        "direction_cosine_difference",
        "target_visual_change_spearman",
    )
    for field in rank_fields:
        ordered = sorted(range(len(candidates)), key=lambda i: candidates[i][field])
        for rank, index in enumerate(ordered, start=1):
            candidates[index].setdefault("selection_score", 0.0)
            candidates[index]["selection_score"] += rank / len(candidates)
    candidates.sort(
        key=lambda row: (
            -float(row["selection_score"]),
            float(row["absolute_saturation_change"]),
            str(row["source_cell_id"]),
            int(row["generation_seed"]),
        )
    )
    winner = dict(candidates[0])
    winner["selection_rule"] = (
        "mean percentile rank across target dose projection, target-minus-control dose "
        "projection, target endpoint projection, target-minus-control endpoint projection, "
        "target direction cosine, target-minus-control direction cosine, and target visual "
        "dose monotonicity; saturation and identifiers break ties"
    )
    return winner


def render_figure(exemplar: dict[str, object], tests: list[dict[str, object]]) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    images = read_csv(GENERATION / "generation_manifest.csv")
    per_image = read_csv(EVALUATION / "per_image_metrics.csv")
    source = str(exemplar["source_cell_id"])
    seed = int(exemplar["generation_seed"])
    lookup = {
        (float(row["cfg"]), row["intervention"], int(row["generation_seed"]), row["source_cell_id"], float(row["dose"])): row
        for row in images
    }

    fig = plt.figure(figsize=(12.2, 6.6))
    grid = fig.add_gridspec(3, 5, height_ratios=(1.0, 1.0, 1.25), hspace=0.12, wspace=0.035)
    for row_index, intervention in enumerate(("target", "random_control")):
        for column, dose in enumerate(DOSES):
            axis = fig.add_subplot(grid[row_index, column])
            record = lookup[(PRIMARY_CFG, intervention, seed, source, dose)]
            axis.imshow(Image.open(record["output_path"]).convert("RGB"))
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(f"Dose {dose:g}", fontsize=10)
            if column == 0:
                axis.set_ylabel(
                    "Epithelial marker program" if intervention == "target" else "Neutral-gene control",
                    fontsize=10,
                )

    curve_axis = fig.add_subplot(grid[2, :3])
    metrics = [
        row
        for row in per_image
        if float(row["cfg"]) == PRIMARY_CFG
        and row["source_cell_id"] not in DISCOVERY_SOURCES
    ]
    for intervention, color, label in (
        ("target", "#c43c39", "Epithelial marker program"),
        ("random_control", "#4c78a8", "Neutral-gene control"),
    ):
        means, lows, highs = [], [], []
        for dose_index, dose in enumerate(DOSES):
            by_source: dict[str, list[float]] = {}
            for row in metrics:
                if row["intervention"] == intervention and float(row["dose"]) == dose:
                    by_source.setdefault(row["source_cell_id"], []).append(
                        float(row["biological_direction_projection_z"])
                    )
            values = np.asarray([np.mean(value) for value in by_source.values()])
            means.append(float(values.mean()))
            low, high = bootstrap_ci(values, 2718 + 10 * dose_index + (intervention == "target"))
            lows.append(low)
            highs.append(high)
        curve_axis.plot(DOSES, means, marker="o", linewidth=2.2, color=color, label=label)
        curve_axis.fill_between(DOSES, lows, highs, color=color, alpha=0.16, linewidth=0)
    curve_axis.axhline(0.0, color="#777777", linewidth=0.8)
    curve_axis.set_xlabel("RNA-program dose")
    curve_axis.set_ylabel("Predicted change along\nrequested RNA direction (z)")
    curve_axis.set_xticks(DOSES)
    curve_axis.legend(frameon=False, fontsize=9, loc="upper left")
    curve_axis.spines[["top", "right"]].set_visible(False)

    text_axis = fig.add_subplot(grid[2, 3:])
    text_axis.axis("off")
    by_metric = {str(row["metric"]): row for row in tests}
    primary = by_metric[PRIMARY_METRIC]
    endpoint = by_metric["endpoint_biological_projection_z"]
    text_axis.text(
        0.0,
        0.98,
        "Confirmatory result (12 held-out sources, 3 seeds)",
        fontsize=10.5,
        fontweight="bold",
        va="top",
    )
    text_axis.text(
        0.0,
        0.78,
        "Dose-response Spearman\n"
        f"  target {primary['target_mean']:.3f} vs control {primary['neutral_control_mean']:.3f}\n"
        f"  paired Δ {primary['paired_difference']:.3f}, p={primary['one_sided_exact_sign_flip_p']:.4f}\n\n"
        "Endpoint direction projection\n"
        f"  paired Δ {endpoint['paired_difference']:.3f}\n"
        f"  95% CI [{endpoint['paired_bootstrap_ci95_low']:.3f}, {endpoint['paired_bootstrap_ci95_high']:.3f}]\n\n"
        f"Displayed trajectory: {source}, seed {seed}",
        fontsize=9.5,
        va="top",
        linespacing=1.35,
    )
    fig.suptitle(
        "GeneFlowV2: dose-resolved myeloid-to-epithelial marker-program control",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    PAPER.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / "figure_best_program_confirm.png", dpi=300, bbox_inches="tight")
    fig.savefig(PAPER / "figure_best_program_confirm.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    authenticate()
    rows = read_csv(EVALUATION / "per_trajectory_metrics.csv")
    rows = [row for row in rows if row["source_cell_id"] not in DISCOVERY_SOURCES]
    averaged = average_seeds(rows)
    tests = paired_tests(averaged)
    seeds = seed_robustness(rows)
    exemplar = select_exemplar(rows)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    atomic_csv(SUMMARY / "source_averaged_metrics.csv", averaged)
    atomic_csv(SUMMARY / "paired_target_vs_neutral_tests.csv", tests)
    atomic_csv(SUMMARY / "seed_robustness.csv", seeds)
    atomic_csv(SUMMARY / "display_selection.csv", [exemplar])
    by_metric = {str(row["metric"]): row for row in tests}
    primary = by_metric[PRIMARY_METRIC]
    endpoint = by_metric["endpoint_biological_projection_z"]
    primary_seed_rows = [row for row in seeds if row["metric"] == PRIMARY_METRIC]
    claim_gate = {
        "suite": "c1_myeloid_to_epithelial_program_confirmatory_v1",
        "paper_model_name": "GeneFlowV2",
        "implementation_model_name": "GeneFlowV4",
        "claim": "GeneFlowV2 converts a graded epithelial marker program in myeloid-source RNA into a target-directed image response stronger than an equal-norm neutral-gene control.",
        "pass": bool(
            float(primary["paired_bootstrap_ci95_low"]) > 0
            and float(primary["one_sided_exact_sign_flip_p"]) < 0.05
            and float(endpoint["paired_bootstrap_ci95_low"]) > 0
            and all(float(row["difference"]) > 0 for row in primary_seed_rows)
        ),
        "primary_metric": primary,
        "endpoint_metric": endpoint,
        "positive_primary_seed_count": sum(
            float(row["difference"]) > 0 for row in primary_seed_rows
        ),
        "required_positive_primary_seed_count": 3,
        "display_exemplar": exemplar,
        "direction_discovery_source_ids_excluded_from_confirmation": sorted(DISCOVERY_SOURCES),
        "limitations": [
            "model-level conditional response, not a causal biological intervention",
            "one C1 cell-type direction and one five-gene epithelial marker program",
            "learned H&E-to-RNA readout",
        ],
    }
    atomic_json(SUMMARY / "claim_gate.json", claim_gate)
    render_figure(exemplar, tests)
    completion = {
        "suite": claim_gate["suite"],
        "stage": "confirmatory_summary_complete",
        "claim_gate_pass": claim_gate["pass"],
        "source_averaged_metrics_sha256": sha256_file(SUMMARY / "source_averaged_metrics.csv"),
        "paired_tests_sha256": sha256_file(SUMMARY / "paired_target_vs_neutral_tests.csv"),
        "seed_robustness_sha256": sha256_file(SUMMARY / "seed_robustness.csv"),
        "display_selection_sha256": sha256_file(SUMMARY / "display_selection.csv"),
        "claim_gate_sha256": sha256_file(SUMMARY / "claim_gate.json"),
        "figure_png_sha256": sha256_file(PAPER / "figure_best_program_confirm.png"),
        "figure_pdf_sha256": sha256_file(PAPER / "figure_best_program_confirm.pdf"),
    }
    atomic_json(SUMMARY / "summary_complete.json", completion)
    print(json.dumps(claim_gate, indent=2))


if __name__ == "__main__":
    main()
