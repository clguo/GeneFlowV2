#!/usr/bin/env python3
"""Compare GeneFlow and GeneFlowV2 on the frozen best-program experiment."""

from __future__ import annotations

import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "best_program_comparison_cfg1_matched"
SUMMARY = OUTPUT / "results" / "summary"
PAPER = OUTPUT / "paper_content"
DISCOVERY_SOURCES = {"mdhkmccg-1", "kpedgkip-1", "mejilecb-1", "mdnfnnad-1"}
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)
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
PRIMARY = "dose_biological_projection_spearman"
ENDPOINT = "endpoint_biological_projection_z"
METHODS = {
    "GeneFlow": {
        "cfg": 1.0,
        "root": HERE / "best_program_confirm_geneflow" / "results",
    },
    "GeneFlowV2": {
        "cfg": 1.0,
        "root": HERE / "best_program_confirm_geneflowv2_cfg1" / "results",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def authenticate(root: Path) -> None:
    for directory, complete_name, checks in (
        (
            root / "generation",
            "generation_complete.json",
            {
                "generation_manifest_sha256": "generation_manifest.csv",
                "generation_protocol_sha256": "generation_protocol.json",
            },
        ),
        (
            root / "evaluation",
            "evaluation_complete.json",
            {
                "per_image_metrics_sha256": "per_image_metrics.csv",
                "per_trajectory_metrics_sha256": "per_trajectory_metrics.csv",
                "predictions_sha256": "predictions.npz",
                "evaluation_protocol_sha256": "evaluation_protocol.json",
            },
        ),
    ):
        completion = json.loads((directory / complete_name).read_text())
        for field, filename in checks.items():
            if completion[field] != sha256(directory / filename):
                raise ValueError(f"changed authenticated artifact: {directory / filename}")


def bootstrap_ci(values: np.ndarray, seed: int, repetitions: int = 20000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(repetitions, len(values)))].mean(axis=1)
    return tuple(float(value) for value in np.quantile(draws, (0.025, 0.975)))


def sign_flip(values: np.ndarray) -> float:
    observed = float(values.mean())
    null = np.asarray(
        [float(np.mean(values * signs)) for signs in product((-1.0, 1.0), repeat=len(values))]
    )
    return float(np.mean(null >= observed - 1e-12))


def load_trajectories() -> dict[str, list[dict[str, str]]]:
    result = {}
    for method, config in METHODS.items():
        root = Path(config["root"])
        authenticate(root)
        rows = read_csv(root / "evaluation" / "per_trajectory_metrics.csv")
        result[method] = [
            row
            for row in rows
            if float(row["cfg"]) == float(config["cfg"])
            and row["source_cell_id"] not in DISCOVERY_SOURCES
        ]
    return result


def average_seeds(rows_by_method: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    output = []
    for method, rows in rows_by_method.items():
        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in rows:
            grouped.setdefault((row["source_cell_id"], row["intervention"]), []).append(row)
        for (source, intervention), current in sorted(grouped.items()):
            seeds = sorted(int(row["generation_seed"]) for row in current)
            if seeds != [1101, 2202, 3303]:
                raise ValueError(f"incomplete seeds: {method}/{source}/{intervention}: {seeds}")
            record: dict[str, object] = {
                "method": method,
                "source_cell_id": source,
                "intervention": intervention,
                "technical_seed_count": 3,
            }
            for metric in METRICS:
                record[metric] = float(np.mean([float(row[metric]) for row in current]))
            output.append(record)
    return output


def method_tests(averaged: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {
        (str(row["method"]), str(row["source_cell_id"]), str(row["intervention"])): row
        for row in averaged
    }
    sources = sorted({str(row["source_cell_id"]) for row in averaged})
    output = []
    for method_index, method in enumerate(METHODS):
        for metric_index, metric in enumerate(METRICS):
            target = np.asarray([float(lookup[(method, source, "target")][metric]) for source in sources])
            neutral = np.asarray(
                [float(lookup[(method, source, "random_control")][metric]) for source in sources]
            )
            contrast = target - neutral
            low, high = bootstrap_ci(contrast, 314159 + metric_index)
            output.append(
                {
                    "method": method,
                    "metric": metric,
                    "biological_source_count": len(sources),
                    "technical_seed_count": 3,
                    "target_mean": float(target.mean()),
                    "neutral_control_mean": float(neutral.mean()),
                    "specificity_contrast": float(contrast.mean()),
                    "paired_bootstrap_ci95_low": low,
                    "paired_bootstrap_ci95_high": high,
                    "one_sided_exact_sign_flip_p": sign_flip(contrast),
                    "positive_source_count": int(np.sum(contrast > 0)),
                }
            )
    return output


def method_improvement(averaged: list[dict[str, object]]) -> list[dict[str, object]]:
    lookup = {
        (str(row["method"]), str(row["source_cell_id"]), str(row["intervention"])): row
        for row in averaged
    }
    sources = sorted({str(row["source_cell_id"]) for row in averaged})
    output = []
    for metric_index, metric in enumerate(METRICS):
        geneflow = np.asarray(
            [
                float(lookup[("GeneFlow", source, "target")][metric])
                - float(lookup[("GeneFlow", source, "random_control")][metric])
                for source in sources
            ]
        )
        v2 = np.asarray(
            [
                float(lookup[("GeneFlowV2", source, "target")][metric])
                - float(lookup[("GeneFlowV2", source, "random_control")][metric])
                for source in sources
            ]
        )
        improvement = v2 - geneflow
        low, high = bootstrap_ci(improvement, 271828 + metric_index)
        output.append(
            {
                "metric": metric,
                "biological_source_count": len(sources),
                "technical_seed_count_per_method": 3,
                "geneflow_specificity_contrast": float(geneflow.mean()),
                "geneflowv2_specificity_contrast": float(v2.mean()),
                "geneflowv2_minus_geneflow_improvement": float(improvement.mean()),
                "paired_bootstrap_ci95_low": low,
                "paired_bootstrap_ci95_high": high,
                "one_sided_exact_sign_flip_p": sign_flip(improvement),
                "positive_source_count": int(np.sum(improvement > 0)),
            }
        )
    return output


def seed_robustness(rows_by_method: dict[str, list[dict[str, str]]]) -> list[dict[str, object]]:
    output = []
    for seed in (1101, 2202, 3303):
        contrasts = {}
        for method, rows in rows_by_method.items():
            current = [row for row in rows if int(row["generation_seed"]) == seed]
            target = np.mean(
                [float(row[PRIMARY]) for row in current if row["intervention"] == "target"]
            )
            neutral = np.mean(
                [float(row[PRIMARY]) for row in current if row["intervention"] == "random_control"]
            )
            contrasts[method] = float(target - neutral)
        output.append(
            {
                "generation_seed": seed,
                "geneflow_specificity_contrast": contrasts["GeneFlow"],
                "geneflowv2_specificity_contrast": contrasts["GeneFlowV2"],
                "geneflowv2_minus_geneflow_improvement": (
                    contrasts["GeneFlowV2"] - contrasts["GeneFlow"]
                ),
            }
        )
    return output


def render_figure(
    method_rows: list[dict[str, object]],
    improvement_rows: list[dict[str, object]],
    *,
    font_scale: float = 1.0,
    filename_suffix: str = "",
    display_source: str | None = None,
    display_seed: int | None = None,
    curve_scope: str = "aggregate",
) -> None:
    import matplotlib.pyplot as plt
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    from PIL import Image

    display = read_csv(
        HERE / "best_program_confirm" / "results" / "summary" / "display_selection.csv"
    )[0]
    source = display_source or display["source_cell_id"]
    seed = display_seed if display_seed is not None else int(display["generation_seed"])
    if curve_scope not in {"aggregate", "exemplar"}:
        raise ValueError(f"unsupported curve scope: {curve_scope}")
    manifests = {}
    per_image = {}
    for method, config in METHODS.items():
        root = Path(config["root"])
        manifests[method] = {
            (
                row["intervention"],
                int(row["generation_seed"]),
                row["source_cell_id"],
                float(row["dose"]),
            ): row
            for row in read_csv(root / "generation" / "generation_manifest.csv")
            if float(row["cfg"]) == float(config["cfg"])
        }
        per_image[method] = [
            row
            for row in read_csv(root / "evaluation" / "per_image_metrics.csv")
            if float(row["cfg"]) == float(config["cfg"])
            and row["source_cell_id"] not in DISCOVERY_SOURCES
        ]

    conditions = (
        ("GeneFlowV2", "target", "GeneFlowV2\nTarget program"),
        ("GeneFlowV2", "random_control", "GeneFlowV2\nMatched control"),
        ("GeneFlow", "target", "GeneFlow\nTarget program"),
        ("GeneFlow", "random_control", "GeneFlow\nMatched control"),
    )
    prepared: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}
    nonzero_differences: list[np.ndarray] = []
    for method, intervention, _ in conditions:
        images = []
        for dose in DOSES:
            record = manifests[method][(intervention, seed, source, dose)]
            image = np.asarray(
                Image.open(record["output_path"]).convert("RGB"), dtype=np.float32
            ) / 255.0
            images.append(image)
        differences = [np.abs(image - images[0]).mean(axis=2) for image in images]
        prepared[(method, intervention)] = {
            "images": images,
            "differences": differences,
        }
        nonzero_differences.extend(differences[1:])

    difference_vmax = float(
        np.percentile(
            np.concatenate([array.ravel() for array in nonzero_differences]), 99.0
        )
    )
    if not np.isfinite(difference_vmax) or difference_vmax <= 0:
        raise ValueError(f"invalid shared difference scale: {difference_vmax}")

    row_specs = []
    for method, intervention, label in conditions:
        row_specs.extend(
            (
                (method, intervention, label, "raw"),
                (method, intervention, label, "difference"),
            )
        )

    height_ratios = (1.0, 0.55, 1.0, 0.55, 1.0, 0.55, 1.0, 0.55, 1.3)
    if font_scale > 1.0:
        height_ratios = (*height_ratios[:-1], 0.18, height_ratios[-1])
    fig = plt.figure(figsize=(12.8, 12.2))
    grid = fig.add_gridspec(
        len(height_ratios),
        len(DOSES),
        height_ratios=height_ratios,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 1.0),
        hspace=0.075,
        wspace=0.04,
    )
    for row_index, (method, intervention, label, display_kind) in enumerate(row_specs):
        current = prepared[(method, intervention)]
        for column, dose in enumerate(DOSES):
            axis = fig.add_subplot(grid[row_index, column])
            if display_kind == "raw":
                axis.imshow(current["images"][column])
            else:
                axis.imshow(
                    current["differences"][column],
                    cmap="magma",
                    vmin=0.0,
                    vmax=difference_vmax,
                )
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(f"Dose {dose:g}", fontsize=10 * font_scale)
            if column == 0:
                row_label = label if display_kind == "raw" else "Difference"
                axis.set_ylabel(
                    row_label,
                    fontsize=8.3 * font_scale,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12 * font_scale,
                )

    curve = fig.add_subplot(grid[-1, :])
    styles = (
        ("GeneFlowV2", "target", "#c43c39", "-", "GeneFlowV2 target program"),
        (
            "GeneFlowV2",
            "random_control",
            "#c43c39",
            (0, (4, 2)),
            "GeneFlowV2 matched control",
        ),
        ("GeneFlow", "target", "#4c78a8", "-", "GeneFlow target program"),
        ("GeneFlow", "random_control", "#4c78a8", (0, (4, 2)), "GeneFlow matched control"),
    )
    for method, intervention, color, linestyle, label in styles:
        means, lows, highs = [], [], []
        for dose_index, dose in enumerate(DOSES):
            if curve_scope == "exemplar":
                values = [
                    float(row["biological_direction_projection_z"])
                    for row in per_image[method]
                    if row["intervention"] == intervention
                    and int(row["generation_seed"]) == seed
                    and row["source_cell_id"] == source
                    and float(row["dose"]) == dose
                ]
                if len(values) != 1:
                    raise RuntimeError(
                        f"expected one exemplar point: {method}/{intervention}/{dose}"
                    )
                means.append(values[0])
            else:
                grouped: dict[str, list[float]] = {}
                for row in per_image[method]:
                    if row["intervention"] == intervention and float(row["dose"]) == dose:
                        grouped.setdefault(row["source_cell_id"], []).append(
                            float(row["biological_direction_projection_z"])
                        )
                values = np.asarray([np.mean(current) for current in grouped.values()])
                means.append(float(values.mean()))
                low, high = bootstrap_ci(
                    values,
                    10000 * list(METHODS).index(method)
                    + 100 * (intervention == "random_control")
                    + dose_index,
                )
                lows.append(low)
                highs.append(high)
        curve.plot(
            DOSES,
            means,
            marker="o",
            color=color,
            linestyle=linestyle,
            linewidth=2,
            label=label,
        )
        if curve_scope == "aggregate":
            curve.fill_between(
                DOSES, lows, highs, color=color, alpha=0.09, linewidth=0
            )
    curve.axhline(0, color="#777777", linewidth=0.8)
    curve.set_xlabel("Perturbation dose", fontsize=10 * font_scale)
    curve.set_ylabel("Directional change", fontsize=10 * font_scale)
    curve.set_xticks(DOSES)
    curve.tick_params(axis="both", labelsize=10 * font_scale)
    curve.legend(
        frameon=False,
        fontsize=8 * font_scale,
        ncol=2,
        loc="upper left",
        handlelength=4.5,
        handletextpad=0.8,
        columnspacing=1.5,
    )
    curve.spines[["top", "right"]].set_visible(False)

    enlarged_text = font_scale > 1.0
    fig.subplots_adjust(
        top=0.955 if enlarged_text else 0.975,
        bottom=0.085 if enlarged_text else 0.055,
        left=0.145 if enlarged_text else 0.105,
        right=0.985,
    )

    PAPER.mkdir(parents=True, exist_ok=True)
    output_stem = f"figure_best_program_method_comparison{filename_suffix}"
    png_path = PAPER / f"{output_stem}.png"
    pdf_path = PAPER / f"{output_stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    write_json(
        SUMMARY / f"figure_manifest{filename_suffix}.json",
        {
            "displayed_source_cell_id": source,
            "displayed_generation_seed": seed,
            "curve_scope": curve_scope,
            "doses": list(DOSES),
            "raw_rgb_display": "unmodified",
            "font_scale": font_scale,
            "difference_display": (
                "per-pixel mean absolute RGB difference from the matching "
                "method/intervention Dose-0 image"
            ),
            "difference_colormap": "magma",
            "difference_scale": "linear, shared across both methods and interventions",
            "difference_vmax_definition": "pooled nonzero-dose pixelwise 99th percentile",
            "difference_vmax": difference_vmax,
            "figure_png_sha256": sha256(png_path),
            "figure_pdf_sha256": sha256(pdf_path),
        },
    )

def main() -> None:
    rows_by_method = load_trajectories()
    averaged = average_seeds(rows_by_method)
    method_rows = method_tests(averaged)
    improvement_rows = method_improvement(averaged)
    seeds = seed_robustness(rows_by_method)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    write_csv(SUMMARY / "source_averaged_metrics.csv", averaged)
    write_csv(SUMMARY / "within_method_specificity.csv", method_rows)
    write_csv(SUMMARY / "geneflowv2_vs_geneflow.csv", improvement_rows)
    write_csv(SUMMARY / "seed_robustness.csv", seeds)
    render_figure(method_rows, improvement_rows)
    render_figure(
        method_rows, improvement_rows, font_scale=2.0, filename_suffix="_2x_font"
    )
    method_lookup = {(str(row["method"]), str(row["metric"])): row for row in method_rows}
    improvement_lookup = {str(row["metric"]): row for row in improvement_rows}
    primary = improvement_lookup[PRIMARY]
    endpoint = improvement_lookup[ENDPOINT]
    gate = {
        "suite": "c1_myeloid_to_epithelial_program_method_comparison_matched_cfg1_v1",
        "biological_source_count": 12,
        "technical_seed_count_per_method": 3,
        "direction_discovery_sources_excluded": sorted(DISCOVERY_SOURCES),
        "geneflow_primary": method_lookup[("GeneFlow", PRIMARY)],
        "geneflowv2_primary": method_lookup[("GeneFlowV2", PRIMARY)],
        "primary_method_improvement": primary,
        "endpoint_method_improvement": endpoint,
        "all_seed_improvements_positive": all(
            float(row["geneflowv2_minus_geneflow_improvement"]) > 0 for row in seeds
        ),
        "pass": bool(
            float(primary["paired_bootstrap_ci95_low"]) > 0
            and float(primary["one_sided_exact_sign_flip_p"]) < 0.05
            and float(endpoint["paired_bootstrap_ci95_low"]) > 0
            and all(float(row["geneflowv2_minus_geneflow_improvement"]) > 0 for row in seeds)
        ),
    }
    write_json(SUMMARY / "claim_gate.json", gate)
    completion = {
        "suite": gate["suite"],
        "claim_gate_pass": gate["pass"],
        "within_method_specificity_sha256": sha256(SUMMARY / "within_method_specificity.csv"),
        "method_comparison_sha256": sha256(SUMMARY / "geneflowv2_vs_geneflow.csv"),
        "seed_robustness_sha256": sha256(SUMMARY / "seed_robustness.csv"),
        "claim_gate_sha256": sha256(SUMMARY / "claim_gate.json"),
        "figure_png_sha256": sha256(PAPER / "figure_best_program_method_comparison.png"),
        "figure_pdf_sha256": sha256(PAPER / "figure_best_program_method_comparison.pdf"),
        "figure_manifest_sha256": sha256(SUMMARY / "figure_manifest.json"),
    }
    write_json(SUMMARY / "summary_complete.json", completion)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
