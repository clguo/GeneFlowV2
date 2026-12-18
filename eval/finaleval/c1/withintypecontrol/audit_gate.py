#!/usr/bin/env python3
"""Authenticate and gate the real-image within-type RNA evaluator."""

from __future__ import annotations

import argparse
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
    PAIRS_PER_CATEGORY,
    atomic_csv,
    atomic_json,
    read_json,
    sha256_file,
)
from eval.finaleval.c1.withintypecontrol.summarize import (  # noqa: E402
    PAIR_METRICS,
    cluster_bootstrap,
    cluster_signflip,
)


HERE = Path(__file__).resolve().parent
GATE_METRICS = (
    "exact_profile_swap_margin",
    "residual_direction_cosine",
    "two_candidate_accuracy",
    "target_permutation_margin_drop",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=HERE / "results/evaluator_audit")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--sign-flip-resamples", type=int, default=100000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    completion = read_json(args.audit_dir / "evaluation_complete.json")
    for field, filename in (
        ("predictions_sha256", "predictions.npz"),
        ("per_endpoint_metrics_sha256", "per_endpoint_metrics.csv"),
        ("per_pair_metrics_sha256", "per_pair_metrics.csv"),
        ("evaluation_protocol_sha256", "evaluation_protocol.json"),
    ):
        if completion[field] != sha256_file(args.audit_dir / filename):
            raise ValueError(f"real-image audit artifact changed: {filename}")
    frame = pd.read_csv(args.audit_dir / "per_pair_metrics.csv")
    if len(frame) != len(CATEGORIES) * PAIRS_PER_CATEGORY:
        raise ValueError("wrong real-image audit pair count")
    if set(frame.cell_type) != set(CATEGORIES):
        raise ValueError("real-image audit does not contain all five cell types")
    if not np.isfinite(frame[list(PAIR_METRICS)].to_numpy(dtype=np.float64)).all():
        raise ValueError("real-image audit contains non-finite values")

    rows: list[dict[str, Any]] = []
    for index, metric in enumerate(GATE_METRICS):
        estimate, lower, upper = cluster_bootstrap(
            frame, metric, args.bootstrap_resamples, 26000 + index
        )
        rows.append(
            {
                "metric": metric,
                "macro_estimate": estimate,
                "bootstrap_95ci_lower": lower,
                "bootstrap_95ci_upper": upper,
                "cluster_signflip_pvalue": (
                    np.nan
                    if metric == "two_candidate_accuracy"
                    else cluster_signflip(
                        frame, metric, args.sign_flip_resamples, 26100 + index
                    )
                ),
            }
        )
    summary = pd.DataFrame(rows)
    by_type = frame.groupby("cell_type", as_index=False)[list(PAIR_METRICS)].mean()
    lookup = summary.set_index("metric")
    passed = bool(
        lookup.loc["exact_profile_swap_margin", "bootstrap_95ci_lower"] > 0
        and lookup.loc["residual_direction_cosine", "bootstrap_95ci_lower"] > 0
        and lookup.loc["two_candidate_accuracy", "bootstrap_95ci_lower"] > 0.5
        and lookup.loc["target_permutation_margin_drop", "bootstrap_95ci_lower"] > 0
        and int((by_type.exact_profile_swap_margin > 0).sum()) >= 4
        and int((by_type.residual_direction_cosine > 0).sum()) >= 4
        and int((by_type.two_candidate_accuracy > 0.5).sum()) >= 4
    )

    atomic_csv(args.audit_dir / "audit_summary.csv", rows)
    atomic_csv(args.audit_dir / "audit_by_cell_type.csv", by_type.to_dict("records"))
    atomic_json(
        args.audit_dir / "claim_gate.json",
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "gate": "real_image_within_type_evaluator",
            "passed": passed,
            "all_five_types_present": True,
            "target_permutation_restricted_to_type_and_spatial_block": True,
            "bootstrap_resamples": args.bootstrap_resamples,
            "sign_flip_resamples": args.sign_flip_resamples,
            "audit_summary_sha256": sha256_file(args.audit_dir / "audit_summary.csv"),
            "audit_by_cell_type_sha256": sha256_file(
                args.audit_dir / "audit_by_cell_type.csv"
            ),
        },
    )
    print(summary.to_string(index=False))
    print(by_type.to_string(index=False))
    print(f"REAL_IMAGE_EVALUATOR_GATE={passed}")
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
