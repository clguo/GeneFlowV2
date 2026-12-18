#!/usr/bin/env python3
"""Generate and score one condition/shard of the full paired-image C1 study."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.cf import smoke_counterfactual as shared  # noqa: E402
from eval.finaleval.c1.full_rna_category_control_v1.category_readout import (  # noqa: E402
    train_category_centroids,
)
from eval.finaleval.c1.full_rna_category_control_v1.common import (  # noqa: E402
    DEFAULT_ADATA,
    DEFAULT_HE2RNA_CHECKPOINT,
    DEFAULT_HE2RNA_SANITY,
    DEFAULT_IMAGE_PATHS,
    DEFAULT_SPLIT,
    atomic_write_csv,
    atomic_write_json,
    file_sha256,
    read_csv,
    read_json,
)
from eval.rna_control_v1.evaluate_rna_control import load_target_z  # noqa: E402
from src.he2rna_validator import load_he2rna_validator  # noqa: E402


DEFAULT_PANEL_DIR = (
    PROJECT_ROOT / "eval/finaleval/c1/full_rna_category_control_v1/results/panel"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "eval/finaleval/c1/cf/results/full"
CONDITIONS = {
    "geneflow_cfg1": ("official_arch_v4_hparams", 1.0, "baseline"),
    "geneflowv4_cfg1": ("full_v4", 1.0, "appendix"),
    "geneflowv4_cfg2": ("full_v4", 2.0, "primary"),
    "geneflowv4_cfg3": ("full_v4", 3.0, "appendix"),
    "geneflowv4_cfg4": ("full_v4", 4.0, "appendix"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=10)
    parser.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL_DIR)
    parser.add_argument("--adata", type=Path, default=DEFAULT_ADATA)
    parser.add_argument("--image-paths", type=Path, default=DEFAULT_IMAGE_PATHS)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--eval-checkpoint", type=Path, default=DEFAULT_HE2RNA_CHECKPOINT)
    parser.add_argument("--eval-sanity", type=Path, default=DEFAULT_HE2RNA_SANITY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--score-batch-size", type=int, default=8)
    parser.add_argument("--solver", choices=("euler",), default="euler")
    parser.add_argument("--roi-dilation", type=int, default=15)
    parser.add_argument("--roi-feather", type=int, default=5)
    parser.add_argument("--cell-mask-channel", type=int, default=-2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be in [0, shard-count)")
    if min(args.steps, args.batch_size, args.score_batch_size) < 1:
        parser.error("steps and batch sizes must be positive")
    return args


def reverse_pair(row: dict[str, str]) -> dict[str, str]:
    result = dict(row)
    for suffix in ("id", "cell_type", "expression_sha256"):
        first = f"rna_a_{suffix}"
        second = f"rna_b_{suffix}"
        result[first], result[second] = result[second], result[first]
    result["_direction"] = "B_to_A"
    return result


def directional_pairs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    result = []
    for row in rows:
        forward = dict(row)
        forward["_direction"] = "A_to_B"
        result.extend((forward, reverse_pair(row)))
    return result


def authenticate_completed(output_dir: Path) -> None:
    completion = read_json(output_dir / "shard_complete.json")
    for field, filename in (
        ("protocol_sha256", "protocol.json"),
        ("manifest_sha256", "direction_manifest.csv"),
        ("metrics_sha256", "per_direction_metrics.csv"),
        ("summary_sha256", "summary.csv"),
        ("image_manifest_sha256", "image_manifest.csv"),
    ):
        if completion.get(field) != file_sha256(output_dir / filename):
            raise ValueError(f"completed shard artifact changed: {filename}")


def main() -> None:
    args = parse_args()
    method, guidance_scale, role = CONDITIONS[args.condition]
    output_dir = (
        args.output_root / args.condition / f"shard_{args.shard_index:02d}"
    ).resolve()
    completion_path = output_dir / "shard_complete.json"
    if completion_path.is_file() and not args.overwrite:
        authenticate_completed(output_dir)
        print(f"Authenticated completed shard: {output_dir}")
        return
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to mix with incomplete shard: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    panel_manifest = args.panel_dir / "pair_manifest.csv"
    panel_protocol = args.panel_dir / "pair_selection_protocol.json"
    panel = read_json(panel_protocol)
    if panel.get("pair_manifest_sha256") != file_sha256(panel_manifest):
        raise ValueError("frozen pair manifest hash mismatch")
    sanity = read_json(args.eval_sanity)
    if sanity.get("all_quality_gates_pass") is not True:
        raise ValueError("frozen evaluator sanity gate did not pass")
    if sanity.get("eval_model_sha256") != file_sha256(args.eval_checkpoint):
        raise ValueError("evaluator checkpoint differs from its sanity report")

    all_pairs = sorted(read_csv(panel_manifest), key=lambda row: int(row["pair_rank"]))
    if len(all_pairs) != 500:
        raise ValueError(f"expected the frozen 500-pair panel, got {len(all_pairs)}")
    shard_pairs = all_pairs[args.shard_index :: args.shard_count]
    directions = directional_pairs(shard_pairs)
    if not shard_pairs:
        raise ValueError("empty shard")
    genes = [str(value) for value in panel["gene_names"]]
    inputs = shared.load_inputs(
        directions,
        genes,
        args.adata,
        args.image_paths,
        img_size=256,
        cell_mask_channel=args.cell_mask_channel,
    )
    inputs.pop("target_images", None)
    image_hashes: dict[str, str] = {}
    direction_manifest = []
    for row in directions:
        current = dict(row)
        current["source_image_path"] = inputs["image_paths"][row["rna_a_id"]]
        source_path = current["source_image_path"]
        if source_path not in image_hashes:
            image_hashes[source_path] = file_sha256(source_path)
        current["source_image_sha256"] = image_hashes[source_path]
        current["target_image_path"] = inputs["image_paths"][row["rna_b_id"]]
        target_path = current["target_image_path"]
        if target_path not in image_hashes:
            image_hashes[target_path] = file_sha256(target_path)
        current["target_image_sha256"] = image_hashes[target_path]
        direction_manifest.append(current)
    atomic_write_csv(output_dir / "direction_manifest.csv", direction_manifest)

    device = shared.resolve_device(args.device)
    print(
        f"Condition={args.condition}, shard={args.shard_index}/{args.shard_count}, "
        f"pairs={len(shard_pairs)}, directions={len(directions)}, device={device}"
    )
    outputs, model_protocol = shared.generate_condition(
        method, guidance_scale, inputs, args, device
    )
    image_rows = []
    image_dir = output_dir / "images"
    for index, row in enumerate(directions):
        prefix = f"{row['pair_id']}__{row['_direction'].lower()}"
        for variant in (
            "reconstruction",
            "raw_target",
            "global_residual",
            "roi_residual",
        ):
            path = image_dir / f"{prefix}__{variant}.png"
            shared.save_rgb(outputs[variant][index], path)
            image_rows.append(
                {
                    "condition": args.condition,
                    "pair_id": row["pair_id"],
                    "direction": row["_direction"],
                    "output_variant": variant,
                    "path": str(path.resolve()),
                    "sha256": file_sha256(path),
                }
            )
    atomic_write_csv(output_dir / "image_manifest.csv", image_rows)

    evaluator, evaluator_checkpoint = load_he2rna_validator(
        str(args.eval_checkpoint), device
    )
    evaluator.requires_grad_(False)
    config = dict(evaluator_checkpoint["model_config"])
    if config.get("preprocessing_mode") != "roi_crop" or float(
        config.get("context_fraction", -1)
    ) != 0.0:
        raise ValueError("full evaluation requires the shortcut-resistant ROI readout")
    if [str(value) for value in evaluator_checkpoint["gene_names"]] != genes:
        raise ValueError("evaluator gene order differs from the frozen panel")
    gene_mean = evaluator_checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = evaluator_checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    centroids = train_category_centroids(panel, genes, gene_mean, gene_std)
    target_ids = list(dict.fromkeys(inputs["source_ids"] + inputs["target_ids"]))
    target_z = load_target_z(args.adata, target_ids, genes, gene_mean, gene_std)
    metric_rows = shared.evaluate_condition(
        args.condition,
        outputs,
        inputs,
        directions,
        evaluator,
        evaluator_checkpoint,
        centroids,
        target_z,
        device,
        args,
    )
    atomic_write_csv(output_dir / "per_direction_metrics.csv", metric_rows)
    summary = shared.summarize(metric_rows)
    atomic_write_csv(output_dir / "summary.csv", summary)
    del evaluator, outputs
    gc.collect()
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()

    protocol = {
        "experiment": "c1_full_paired_image_counterfactual_v1",
        "condition": args.condition,
        "condition_role": role,
        "method": method,
        "guidance_scale": guidance_scale,
        "primary_comparison": "geneflowv4_cfg2 minus geneflow_cfg1",
        "appendix_only_conditions": [
            "geneflowv4_cfg1",
            "geneflowv4_cfg3",
            "geneflowv4_cfg4",
        ],
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "pair_count": len(shard_pairs),
        "direction_count": len(directions),
        "directions": ["A_to_B", "B_to_A"],
        "latent_strategy": "model- and CFG-specific deterministic inversion under source RNA",
        "target_condition": "complete observed target RNA profile, dose=1",
        "solver": args.solver,
        "steps": args.steps,
        "roi_dilation": args.roi_dilation,
        "roi_feather": args.roi_feather,
        "model_protocol": model_protocol,
        "panel_manifest": str(panel_manifest.resolve()),
        "panel_manifest_sha256": file_sha256(panel_manifest),
        "evaluator_checkpoint": str(args.eval_checkpoint.resolve()),
        "evaluator_checkpoint_sha256": file_sha256(args.eval_checkpoint),
        "evaluator_sanity_sha256": file_sha256(args.eval_sanity),
        "target_real_image_status": (
            "matched real reference from another cell; never treated as paired causal ground truth"
        ),
    }
    atomic_write_json(output_dir / "protocol.json", protocol)
    completion = {
        "experiment": protocol["experiment"],
        "condition": args.condition,
        "shard_index": args.shard_index,
        "pair_count": len(shard_pairs),
        "direction_count": len(directions),
        "image_count": len(image_rows),
        "protocol_sha256": file_sha256(output_dir / "protocol.json"),
        "manifest_sha256": file_sha256(output_dir / "direction_manifest.csv"),
        "metrics_sha256": file_sha256(output_dir / "per_direction_metrics.csv"),
        "summary_sha256": file_sha256(output_dir / "summary.csv"),
        "image_manifest_sha256": file_sha256(output_dir / "image_manifest.csv"),
    }
    atomic_write_json(completion_path, completion)
    print(json.dumps(completion, indent=2))


if __name__ == "__main__":
    main()
