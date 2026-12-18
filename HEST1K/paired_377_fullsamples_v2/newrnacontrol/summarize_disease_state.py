#!/usr/bin/env python3
"""Summarize the HEST epoch-12 four-stratum RNA control across conditions.

Aggregation (C2/P1 rule): average the technical generation seeds within each
RNA donor panel first, then average panels within a stratum (or stratum pair),
then macro-average strata (or pairs) with equal weight.  Kidney and Liver
therefore receive equal weight.  Uncertainty is a paired panel bootstrap; a
panel is the four-way shared-latent unit, not an independent patient.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
for value in (PROJECT_ROOT, HERE):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from disease_state_protocol import CONDITIONS, RESULTS, STRATUM_NAMES, SUITE  # noqa: E402
from protocol import atomic_csv, atomic_json, read_json, sha256_file  # noqa: E402

IMAGE_METRICS = (
    "target_centroid_margin", "target_top1", "organ_top1", "organ_margin",
    "state_top1_within_organ", "state_margin_within_organ", "exact_target_distance",
    "block_retrieval_margin", "block_retrieval_top1",
)
PAIR_METRICS = (
    "category_centroid_swap_margin", "exact_rna_swap_margin",
    "exact_rna_direction_cosine", "category_direction_cosine",
)
CONTRASTS = (
    ("geneflowv4_cfg2", "geneflow_cfg1", "primary system comparison"),
    ("geneflowv4_cfg1", "geneflow_cfg1", "same-guidance diagnostic"),
    ("geneflowv4_cfg2", "geneflowv4_cfg1", "guidance ablation"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=RESULTS)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=261107)
    return parser.parse_args()


def authenticated(path: Path) -> Path:
    complete = read_json(path / "evaluation_complete.json")
    for name, digest in complete["outputs"].items():
        if sha256_file(path / name) != digest:
            raise ValueError(f"evaluation output changed: {path / name}")
    protocol = read_json(path / "evaluation_protocol.json")
    if protocol["suite"] != SUITE:
        raise ValueError(f"foreign evaluation: {path}")
    return path


def panel_tables(path: Path):
    """Seed-averaged per-panel values: image metrics per stratum, pair metrics per pair."""
    images = pd.read_csv(path / "per_image_metrics.csv")
    pairs = pd.read_csv(path / "per_pair_metrics.csv")
    image_panel = images.groupby(["panel_id", "category"], sort=True)[list(IMAGE_METRICS)].mean()
    pair_panel = pairs.groupby(["panel_id", "category_pair", "pair_type"], sort=True)[list(PAIR_METRICS)].mean()
    return image_panel.reset_index(), pair_panel.reset_index()


def panel_scores(image_panel: pd.DataFrame, pair_panel: pd.DataFrame) -> pd.DataFrame:
    """One row per panel holding the macro value of every headline metric."""
    image = image_panel.groupby("panel_id")[list(IMAGE_METRICS)].mean()
    pair = pair_panel.groupby("panel_id")[list(PAIR_METRICS)].mean()
    state_pairs = pair_panel[pair_panel.pair_type == "within_organ_state"].groupby("panel_id")[list(PAIR_METRICS)].mean()
    cross_pairs = pair_panel[pair_panel.pair_type == "cross_organ"].groupby("panel_id")[list(PAIR_METRICS)].mean()
    scores = image.join(pair)
    scores["state_pair_rna_direction_cosine"] = state_pairs["exact_rna_direction_cosine"]
    scores["state_pair_category_direction_cosine"] = state_pairs["category_direction_cosine"]
    scores["cross_organ_rna_direction_cosine"] = cross_pairs["exact_rna_direction_cosine"]
    return scores.sort_index()


def main() -> None:
    args = parse_args()
    evaluation = args.result_root / "evaluation"
    report = args.result_root / "report"
    scores, strata, pairs, quality, real = {}, [], [], {}, []
    for condition in args.conditions:
        path = authenticated(evaluation / condition)
        image_panel, pair_panel = panel_tables(path)
        scores[condition] = panel_scores(image_panel, pair_panel)
        by_stratum = image_panel.groupby("category")[list(IMAGE_METRICS)].mean().reindex(list(STRATUM_NAMES))
        by_stratum.insert(0, "condition", condition)
        strata.append(by_stratum.reset_index())
        by_pair = pair_panel.groupby(["category_pair", "pair_type"])[list(PAIR_METRICS)].mean().reset_index()
        by_pair.insert(0, "condition", condition)
        pairs.append(by_pair)
        quality[condition] = pd.read_csv(path / "quality_by_category.csv").set_index("category").reindex(list(STRATUM_NAMES))
        if not real:
            real_rows = pd.read_csv(path / "real_label_metrics.csv")
            real.append(real_rows)

    main_rows, companion_rows = [], []
    for condition in args.conditions:
        panel = scores[condition]
        fid = quality[condition]
        main_rows.append(
            {
                "condition": condition,
                "display_name": CONDITIONS[condition]["display_name"],
                "cfid": float(fid.conditional_uni2h_fid.mean()),
                "ckid": float(fid.conditional_uni2h_kid.mean()),
                "rna_top1_percent": 100.0 * float(panel.target_top1.mean()),
                "state_top1_percent": 100.0 * float(panel.state_top1_within_organ.mean()),
                "organ_top1_percent": 100.0 * float(panel.organ_top1.mean()),
                "target_centroid_margin": float(panel.target_centroid_margin.mean()),
                "rna_alignment": float(panel.exact_rna_direction_cosine.mean()),
                "state_pair_rna_alignment": float(panel.state_pair_rna_direction_cosine.mean()),
            }
        )
        companion_rows.append(
            {
                "condition": condition,
                "display_name": CONDITIONS[condition]["display_name"],
                "macro_target_centroid_margin": float(panel.target_centroid_margin.mean()),
                "macro_target_top1": float(panel.target_top1.mean()),
                "macro_exact_target_distance": float(panel.exact_target_distance.mean()),
                "macro_category_candidate_retrieval_margin": float(panel.block_retrieval_margin.mean()),
                "macro_category_candidate_retrieval_top1": float(panel.block_retrieval_top1.mean()),
                "macro_category_centroid_swap_margin": float(panel.category_centroid_swap_margin.mean()),
                "macro_exact_rna_swap_margin": float(panel.exact_rna_swap_margin.mean()),
                "macro_exact_rna_direction_cosine": float(panel.exact_rna_direction_cosine.mean()),
                "macro_category_direction_cosine": float(panel.category_direction_cosine.mean()),
                "conditional_uni2h_fid_macro": float(fid.conditional_uni2h_fid.mean()),
                "conditional_uni2h_kid_macro": float(fid.conditional_uni2h_kid.mean()),
            }
        )

    # Real-image reference rows: what the evaluator gives on real patches.
    real_rows = real[0]
    real_summary = []
    for kind, group in real_rows.groupby("kind"):
        per_stratum = group.groupby("category").mean(numeric_only=True).reindex(list(STRATUM_NAMES))
        for source in ("image", "observed_rna"):
            real_summary.append(
                {
                    "kind": kind,
                    "input": "real H&E -> evaluator" if source == "image" else "observed RNA (label ceiling)",
                    "rna_top1_percent": 100.0 * float(per_stratum[f"{source}_target_top1"].mean()),
                    "state_top1_percent": 100.0 * float(per_stratum[f"{source}_state_top1_within_organ"].mean()),
                    "organ_top1_percent": 100.0 * float(per_stratum[f"{source}_organ_top1"].mean()),
                    "target_centroid_margin": float(per_stratum[f"{source}_target_centroid_margin"].mean()),
                    **{f"{name}_top1_percent": 100.0 * float(per_stratum.loc[name, f"{source}_target_top1"]) for name in STRATUM_NAMES},
                    **{f"{name}_state_top1_percent": 100.0 * float(per_stratum.loc[name, f"{source}_state_top1_within_organ"]) for name in STRATUM_NAMES},
                }
            )
    confusion = (
        real_rows[real_rows.kind == "independent_audit"]
        .groupby(["category", "image_predicted_category"]).size().unstack(fill_value=0)
        .reindex(index=list(STRATUM_NAMES), columns=list(STRATUM_NAMES), fill_value=0)
    )

    # Paired panel bootstrap for the RNA-control contrasts.
    bootstrap_metrics = {
        "rna_top1_percent": ("target_top1", 100.0),
        "state_top1_percent": ("state_top1_within_organ", 100.0),
        "organ_top1_percent": ("organ_top1", 100.0),
        "target_centroid_margin": ("target_centroid_margin", 1.0),
        "rna_alignment": ("exact_rna_direction_cosine", 1.0),
        "state_pair_rna_alignment": ("state_pair_rna_direction_cosine", 1.0),
    }
    rng = np.random.default_rng(args.bootstrap_seed)
    panel_ids = scores[args.conditions[0]].index.to_numpy()
    for condition in args.conditions:
        if not np.array_equal(scores[condition].index.to_numpy(), panel_ids):
            raise ValueError("conditions do not share the same panels")
    draws = rng.integers(0, len(panel_ids), size=(args.bootstrap, len(panel_ids)))
    contrast_rows = []
    for treated, control, role in CONTRASTS:
        if treated not in scores or control not in scores:
            continue
        for metric, (column, scale) in bootstrap_metrics.items():
            difference = scale * (scores[treated][column].to_numpy() - scores[control][column].to_numpy())
            boot = difference[draws].mean(axis=1)
            contrast_rows.append(
                {
                    "contrast": f"{treated} - {control}", "role": role, "metric": metric,
                    "estimate": float(difference.mean()),
                    "ci95_low": float(np.quantile(boot, 0.025)),
                    "ci95_high": float(np.quantile(boot, 0.975)),
                    "panels_improved_fraction": float(np.mean(difference > 0)),
                    "bootstrap_resamples": args.bootstrap,
                    "unit": "four-way shared-latent RNA panel (seed-averaged)",
                }
            )

    report.mkdir(parents=True, exist_ok=True)
    atomic_csv(report / "rnacontrol_main_table.csv", main_rows)
    atomic_csv(report / "rnacontrol_c1c2p1_compatible_table.csv", companion_rows)
    atomic_csv(report / "per_stratum_metrics.csv", pd.concat(strata).to_dict("records"))
    atomic_csv(report / "per_pair_metrics.csv", pd.concat(pairs).to_dict("records"))
    atomic_csv(report / "quality_by_stratum.csv", pd.concat(
        [frame.reset_index() for frame in quality.values()]).to_dict("records"))
    atomic_csv(report / "real_image_label_reference.csv", real_summary)
    atomic_csv(report / "independent_audit_confusion.csv",
               [{"true_category": name, **{f"pred_{col}": int(confusion.loc[name, col]) for col in STRATUM_NAMES}} for name in STRATUM_NAMES])
    atomic_csv(report / "paired_bootstrap_contrasts.csv", contrast_rows)

    def fmt(value, digits=3):
        return f"{value:.{digits}f}"

    lines = [
        "# HEST-1K newrnacontrol (epoch 12, four disease-state strata)",
        "",
        "| Method | cFID ↓ | cKID ↓ | RNA Top-1 (4-way, %) ↑ | State Top-1 (%) ↑ | Organ Top-1 (%) ↑ | Centroid margin ↑ | RNA Alignment ↑ | State-pair Alignment ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in main_rows:
        lines.append(
            f"| {row['display_name']} | {fmt(row['cfid'], 2)} | {fmt(row['ckid'], 4)} | {fmt(row['rna_top1_percent'], 2)} | "
            f"{fmt(row['state_top1_percent'], 2)} | {fmt(row['organ_top1_percent'], 2)} | {fmt(row['target_centroid_margin'], 4)} | "
            f"{fmt(row['rna_alignment'], 4)} | {fmt(row['state_pair_rna_alignment'], 4)} |"
        )
    lines += ["", "Real-image reference (same evaluator and centroids; not generated):", "",
              "| Set | Input | RNA Top-1 (%) | State Top-1 (%) | Organ Top-1 (%) | Centroid margin |", "|---|---|---:|---:|---:|---:|"]
    for row in real_summary:
        lines.append(f"| {row['kind']} | {row['input']} | {fmt(row['rna_top1_percent'], 2)} | {fmt(row['state_top1_percent'], 2)} | "
                     f"{fmt(row['organ_top1_percent'], 2)} | {fmt(row['target_centroid_margin'], 4)} |")
    lines += ["", "Paired panel bootstrap (95% percentile CI, 64 shared-latent panels):", "",
              "| Contrast | Metric | Estimate | 95% CI |", "|---|---|---:|---:|"]
    for row in contrast_rows:
        lines.append(f"| {row['contrast']} | {row['metric']} | {fmt(row['estimate'], 4)} | [{fmt(row['ci95_low'], 4)}, {fmt(row['ci95_high'], 4)}] |")
    lines += [
        "",
        "Chance: RNA Top-1 25%, State Top-1 50%, Organ Top-1 50%; alignment 0.",
        "Seeds are averaged within panel before macro-averaging the four strata (Kidney and Liver equal weight).",
        "Each organ/state is one slide; the panel bootstrap describes this held-out panel, not patient-level generalization.",
        "Per-stratum, per-pair, quality, audit confusion and C1/C2/P1-compatible tables are in this directory.",
    ]
    (report / "RESULTS.md").write_text("\n".join(lines) + "\n")
    outputs = sorted(path.name for path in report.iterdir() if path.is_file() and path.name != "report_complete.json")
    atomic_json(report / "report_complete.json", {
        "suite": SUITE, "conditions": args.conditions,
        "outputs": {name: sha256_file(report / name) for name in outputs},
    })
    print((report / "RESULTS.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
