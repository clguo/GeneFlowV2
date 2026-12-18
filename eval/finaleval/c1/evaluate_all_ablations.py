#!/usr/bin/env python3
"""Evaluate every C1 ablation through one authenticated RNA-only entry point."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from finaleval_category_aware import (
    C1_CELL_COUNT,
    C1_EVALUATION_ID,
    C1_HE2RNA_SHA256,
    HE2RNA,
    HE2RNA_CERTIFICATION,
    configure_shared_core,
    core,
)


HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parents[1]
DEFAULT_OUTPUT_ROOT = HERE / "ablation_5class_smoothl1"
IMAGE_ARTIFACTS = (
    "image_metrics_complete.json",
    "image_per_cell_metrics.csv",
    "image_quality_summary.json",
)
METRIC_ORDER = (
    "inception_fid",
    "uni2h_fid",
    "uni2h_cosine",
    "spatial_energy",
    "lpips",
    "featdist",
    "smooth_l1_pair_accuracy",
    "mrr_at_32",
    "gene_pearson",
)
METRIC_FORMAT = {
    "inception_fid": (False, 2),
    "uni2h_fid": (False, 2),
    "uni2h_cosine": (True, 3),
    "spatial_energy": (True, 3),
    "lpips": (False, 3),
    "featdist": (False, 2),
    "smooth_l1_pair_accuracy": (True, 3),
    "mrr_at_32": (True, 3),
    "gene_pearson": (True, 3),
}


@dataclass(frozen=True)
class AblationSpec:
    key: str
    display_name: str
    family: str
    source_run: Path
    legacy_metrics: Path
    expected_report_method: str
    expected_v4_variant: str


PATH_CORPORA = EVAL_ROOT / "results/c1_guarded_path_ablation_imgq_seed1000_v1/corpora"
ABLATIONS = {
    "spatial_only": AblationSpec(
        key="spatial_only",
        display_name="GeneFlowV4-SpatialOnly",
        family="GeneFlowV4-PathAblation",
        source_run=PATH_CORPORA / "spatial_only/seed_1000_dopri5_cfg2",
        legacy_metrics=HERE / "spatial_only",
        expected_report_method="GeneFlowV4-SpatialOnly",
        expected_v4_variant="spatial_only",
    ),
    "global_only": AblationSpec(
        key="global_only",
        display_name="GeneFlowV4-GlobalOnly",
        family="GeneFlowV4-PathAblation",
        source_run=PATH_CORPORA / "global_only/seed_1000_dopri5_cfg2",
        legacy_metrics=HERE / "global_only",
        expected_report_method="GeneFlowV4-GlobalOnly",
        expected_v4_variant="global_only",
    ),
    "no_cell_token": AblationSpec(
        key="no_cell_token",
        display_name="GeneFlowV4-NoCellToken",
        family="GeneFlowV4-PathAblation",
        source_run=PATH_CORPORA / "no_cell_token/seed_1000_dopri5_cfg2",
        legacy_metrics=HERE / "no_cell_token",
        expected_report_method="GeneFlowV4-NoCellToken",
        expected_v4_variant="no_cell_token",
    ),
    "all_observed": AblationSpec(
        key="all_observed",
        display_name="GeneFlowV4-AllObserved",
        family="GeneFlowV4-RoutingAblation",
        source_run=HERE / "cfg2_generation/all_observed/seed_1000_dopri5_cfg2",
        legacy_metrics=HERE / "cfg2_generation/all_observed/nine_metrics",
        expected_report_method="GeneFlowV4-AllObserved",
        expected_v4_variant="all_observed",
    ),
    "no_ranking": AblationSpec(
        key="no_ranking",
        display_name="GeneFlowV4-NoRanking",
        family="GeneFlowV4-RoutingAblation",
        source_run=HERE / "cfg2_generation/no_ranking/seed_1000_dopri5_cfg2",
        legacy_metrics=HERE / "cfg2_generation/no_ranking/nine_metrics",
        expected_report_method="GeneFlowV4-NoRanking",
        expected_v4_variant="no_ranking",
    ),
}
ALIASES = {
    "spatial_path_only": "spatial_only",
    "no_global_cell": "no_cell_token",
}


def read_json(path: Path) -> Mapping[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def resolve_variants(values: list[str]) -> list[str]:
    resolved: list[str] = []
    for value in values:
        key = ALIASES.get(value, value)
        if key not in ABLATIONS:
            choices = ", ".join((*ABLATIONS, *ALIASES))
            raise ValueError(f"Unknown ablation {value!r}; choose from {choices}")
        if key not in resolved:
            resolved.append(key)
    return resolved


def make_core_args(args: argparse.Namespace, stage: str) -> SimpleNamespace:
    return SimpleNamespace(
        source_run=None,
        output_dir=None,
        uni2h_model_path=str(core.DEFAULT_UNI2H),
        he2rna_checkpoint=str(HE2RNA),
        evaluator_sanity=str(HE2RNA_CERTIFICATION),
        adata=str(core.DEFAULT_ADATA),
        split_manifest=str(core.DEFAULT_SPLIT),
        device=args.device if stage == "rna" else "cpu",
        image_batch_size=4,
        rna_batch_size=args.rna_batch_size,
        num_workers=args.num_workers,
        use_amp=args.use_amp,
        save_predictions=args.save_predictions,
        save_embeddings=False,
        stage=stage,
        validate_only=args.validate_only,
        overwrite=args.overwrite,
    )


def make_evaluation_spec(
    ablation: AblationSpec, output_root: Path
) -> core.EvaluationSpec:
    return core.EvaluationSpec(
        key=f"geneflowv4_{ablation.key}",
        display_name=ablation.display_name,
        family=ablation.family,
        cfg=2.0,
        source_run=ablation.source_run.resolve(),
        output_dir=(output_root / ablation.key).resolve(),
        expected_source_method="GeneFlowV4",
        expected_report_method=ablation.expected_report_method,
        expected_v4_variant=ablation.expected_v4_variant,
    )


def reuse_image_artifacts(ablation: AblationSpec, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in IMAGE_ARTIFACTS:
        source = ablation.legacy_metrics / name
        destination = output / name
        if not source.is_file():
            raise FileNotFoundError(source)
        if destination.is_file() and core.file_sha256(destination) == core.file_sha256(source):
            continue
        shutil.copy2(source, destination)
        if core.file_sha256(destination) != core.file_sha256(source):
            raise ValueError(f"Copied image artifact failed SHA256 verification: {destination}")


def validate_completed_result(root: Path, expected_key: str) -> Mapping[str, Any]:
    completion = read_json(root / "evaluation_complete.json")
    payload = read_json(root / "final_metrics.json")
    protocol = dict(read_json(root / "evaluation_protocol.json"))
    if completion.get("complete") is not True:
        raise ValueError(f"Incomplete evaluation: {root}")
    if completion.get("evaluation") != C1_EVALUATION_ID:
        raise ValueError(f"Wrong evaluation version: {root}")
    if completion.get("method") != f"geneflowv4_{expected_key}":
        raise ValueError(f"Wrong method marker: {root}")
    if int(completion.get("sample_count", -1)) != C1_CELL_COUNT:
        raise ValueError(f"Wrong sample count: {root}")
    for name, metadata in (completion.get("outputs") or {}).items():
        path = root / str(name)
        if core.file_sha256(path) != (metadata or {}).get("sha256"):
            raise ValueError(f"Completion SHA256 mismatch: {path}")
        if path.stat().st_size != int((metadata or {}).get("bytes", -1)):
            raise ValueError(f"Completion byte count mismatch: {path}")
    recorded_protocol_sha = protocol.pop("protocol_sha256", None)
    if recorded_protocol_sha != core.canonical_payload_sha256(protocol):
        raise ValueError(f"Protocol SHA256 mismatch: {root}")
    metric_payload = payload.get("metrics") or {}
    if set(metric_payload) != set(METRIC_ORDER):
        raise ValueError(f"Unexpected metric set: {root}")
    if tuple(protocol.get("metric_order") or ()) != METRIC_ORDER:
        raise ValueError(f"Unexpected metric order: {root}")
    if "cosine_pair_accuracy" in payload:
        raise ValueError(f"Legacy cosine pair accuracy leaked into {root}")
    rna_summary = read_json(root / "rna_cycle_summary.json").get("summary") or {}
    expected_rna = {
        "smooth_l1_pair_accuracy": rna_summary.get("global_smooth_l1_pair_accuracy"),
        "mrr_at_32": rna_summary.get("global_retrieval_mrr"),
        "gene_pearson": rna_summary.get("mean_gene_pearson"),
    }
    for metric, expected in expected_rna.items():
        if not math.isclose(float(payload[metric]), float(expected), abs_tol=0.0):
            raise ValueError(f"{metric} does not match RNA summary under {root}")
    return payload


def collect_results(output_root: Path, variants: list[str]) -> None:
    rows: list[dict[str, Any]] = []
    for key in variants:
        payload = validate_completed_result(output_root / key, key)
        row = {
            field: payload[field]
            for field in ("method", "family", "cfg", "generation_seed", "sample_count")
        }
        row.update({metric: float(payload[metric]) for metric in METRIC_ORDER})
        rows.append(row)

    csv_path = output_root / "ablation_final_metrics.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        output_root / "ablation_final_metrics.json",
        {
            "evaluation": C1_EVALUATION_ID,
            "he2rna_checkpoint_sha256": C1_HE2RNA_SHA256,
            "rows": rows,
        },
    )

    best = {
        metric: (max if METRIC_FORMAT[metric][0] else min)(
            float(row[metric]) for row in rows
        )
        for metric in METRIC_ORDER
    }
    latex = [
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Method & Inception FID $\downarrow$ & UNI2-h FID $\downarrow$ & UNI2-h Cos. $\uparrow$ & Spatial Energy $\uparrow$ & LPIPS $\downarrow$ & FeatDist $\downarrow$ & Smooth-L1 Pair Acc. $\uparrow$ & MRR@32 $\uparrow$ & Gene Pearson $\uparrow$ \\",
        r"\midrule",
    ]
    for row in rows:
        cells = [str(row["method"]).replace("_", r"\_")]
        for metric in METRIC_ORDER:
            decimals = METRIC_FORMAT[metric][1]
            value = float(row[metric])
            formatted = f"{value:.{decimals}f}"
            if math.isclose(value, best[metric], rel_tol=1e-12, abs_tol=1e-12):
                formatted = r"\textbf{" + formatted + "}"
            cells.append(formatted)
        latex.append(" & ".join(cells) + r" \\")
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    (output_root / "ablation_final_metrics.tex").write_text("\n".join(latex) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(ABLATIONS),
        help="Ablations to run; defaults to all five registered variants.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "rna", "finalize", "collect"),
        default="all",
        help="All means reuse image artifacts, compute RNA, finalize, and collect.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rna-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    configure_shared_core()
    args = parse_args()
    variants = resolve_variants(args.variants)
    output_root = args.output_root.resolve()
    if args.stage == "collect":
        collect_results(output_root, variants)
        return

    for key in variants:
        ablation = ABLATIONS[key]
        spec = make_evaluation_spec(ablation, output_root)
        if args.validate_only:
            core.run_final_evaluation(spec, make_core_args(args, "rna"), Path(__file__))
            continue
        if args.stage in {"all", "rna"}:
            reuse_image_artifacts(ablation, spec.output_dir)
            core.run_final_evaluation(spec, make_core_args(args, "rna"), Path(__file__))
        if args.stage in {"all", "finalize"}:
            core.run_final_evaluation(spec, make_core_args(args, "finalize"), Path(__file__))

    if not args.validate_only and args.stage in {"all", "finalize"}:
        collect_results(output_root, variants)
        print(f"Completed {len(variants)} C1 ablations: {output_root}")


if __name__ == "__main__":
    main()
