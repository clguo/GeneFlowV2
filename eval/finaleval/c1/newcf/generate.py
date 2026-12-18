#!/usr/bin/env python3
"""Generate one shard of bidirectional five-category C1 counterfactual edits."""

from __future__ import annotations

import argparse
import gc
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.cf.smoke_counterfactual import load_inputs, save_rgb  # noqa: E402
from eval.finaleval.c1.newrnacontrol.protocol import (  # noqa: E402
    CONDITIONS,
    OUTER_SPLIT,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
)
from eval.rna_control_v1.model_runtime import load_generator  # noqa: E402
from rectified.compare_geneflow_v4_two_rna_counterfactual import integrate_fixed  # noqa: E402
from src.counterfactual_inference_ablation import (  # noqa: E402
    OutputSpecification,
    apply_output_specification,
)


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=12)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--output-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--roi-dilation", type=int, default=15)
    parser.add_argument("--roi-feather", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")
    if min(args.steps, args.batch_size) < 1:
        parser.error("steps and batch-size must be positive")
    if args.roi_dilation < 0 or (args.roi_dilation and args.roi_dilation % 2 == 0):
        parser.error("roi-dilation must be zero or a positive odd integer")
    return args


def reverse_pair(row: dict[str, str]) -> dict[str, str]:
    result = dict(row)
    for suffix in ("id", "cell_type", "expression_sha256"):
        first, second = f"rna_a_{suffix}", f"rna_b_{suffix}"
        result[first], result[second] = result[second], result[first]
    for suffix in ("image_path", "image_sha256"):
        first, second = f"source_a_{suffix}", f"source_b_{suffix}"
        result[first], result[second] = result[second], result[first]
    result["direction"] = "B_to_A"
    return result


def directional_pairs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for row in rows:
        forward = dict(row)
        forward["direction"] = "A_to_B"
        result.extend((forward, reverse_pair(row)))
    return result


def velocity(model: Any, guidance_scale: float):
    return lambda state, time, expression, gene_mask: model.forward_with_cfg(
        state,
        time,
        expression,
        gene_mask=gene_mask,
        guidance_scale=guidance_scale,
    )


def main() -> None:
    args = parse_args()
    condition = dict(CONDITIONS[args.condition])
    output = (
        args.output_root / args.condition / f"shard_{args.shard_index:02d}"
    ).resolve()
    complete_path = output / "generation_complete.json"
    if complete_path.is_file() and not args.overwrite:
        completion = read_json(complete_path)
        for field, filename in (
            ("generation_protocol_sha256", "generation_protocol.json"),
            ("direction_manifest_sha256", "direction_manifest.csv"),
            ("image_manifest_sha256", "image_manifest.csv"),
        ):
            if completion.get(field) != sha256_file(output / filename):
                raise ValueError(f"completed CF shard changed: {filename}")
        print(f"Authenticated completed CF shard: {output}")
        return

    pair_path = args.panel_dir / "pair_manifest.csv"
    protocol_path = args.panel_dir / "pair_protocol.json"
    pairs = read_csv(pair_path)
    panel = read_json(protocol_path)
    payload_digest = panel.pop("protocol_sha256", None)
    if payload_digest != canonical_json_sha256(panel):
        raise ValueError("CF pair protocol payload changed")
    panel["protocol_sha256"] = payload_digest
    if panel["pair_manifest_sha256"] != sha256_file(pair_path):
        raise ValueError("CF pair manifest changed")
    pairs.sort(key=lambda row: int(row["pair_rank"]))
    shard_pairs = pairs[args.shard_index :: args.shard_count]
    directions = directional_pairs(shard_pairs)
    if not directions:
        raise ValueError("empty CF shard")
    if args.verify_image_hashes:
        for row in shard_pairs:
            for side in ("a", "b"):
                expected = row[f"source_{side}_image_sha256"]
                if expected and sha256_file(row[f"source_{side}_image_path"]) != expected:
                    raise ValueError(f"real source image changed for {row['pair_id']} side {side}")

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to mix with incomplete CF shard: {output}")
    complete_path.unlink(missing_ok=True)
    genes = [str(value) for value in panel["gene_names"]]
    inputs = load_inputs(
        directions,
        genes,
        Path(panel["adata_path"]),
        Path(panel["image_paths_manifest"]),
        img_size=256,
        cell_mask_channel=-2,
    )
    for index, row in enumerate(directions):
        if sha256_array(inputs["source_expression"][index].numpy()) != row["rna_a_expression_sha256"]:
            raise ValueError(f"source RNA changed for {row['pair_id']} {row['direction']}")
        if sha256_array(inputs["target_expression"][index].numpy()) != row["rna_b_expression_sha256"]:
            raise ValueError(f"target RNA changed for {row['pair_id']} {row['direction']}")

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model, model_genes, metadata = load_generator(
        str(condition["method"]), device, split_manifest=OUTER_SPLIT
    )
    model.requires_grad_(False)
    if model_genes != genes:
        raise ValueError("generator and CF panel gene orders differ")
    field = velocity(model, float(condition["cfg"]))
    outputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    for start in range(0, len(directions), args.batch_size):
        stop = min(start + args.batch_size, len(directions))
        source = inputs["source_images"][start:stop].to(device)
        source_rna = inputs["source_expression"][start:stop].to(device)
        target_rna = inputs["target_expression"][start:stop].to(device)
        masks = inputs["gene_masks"][start:stop].to(device)
        rois = inputs["rois"][start:stop].to(device)
        latent = integrate_fixed(
            field,
            source,
            source_rna,
            masks,
            start_time=1.0,
            end_time=0.0,
            num_steps=args.steps,
            method="euler",
        )
        reconstruction = integrate_fixed(
            field,
            latent,
            source_rna,
            masks,
            start_time=0.0,
            end_time=1.0,
            num_steps=args.steps,
            method="euler",
        ).clamp(0.0, 1.0)
        raw_target = integrate_fixed(
            field,
            latent,
            target_rna,
            masks,
            start_time=0.0,
            end_time=1.0,
            num_steps=args.steps,
            method="euler",
        ).clamp(0.0, 1.0)
        roi_residual = apply_output_specification(
            source,
            reconstruction,
            raw_target,
            rois,
            OutputSpecification("roi_residual", args.roi_dilation),
            feather=args.roi_feather,
        )
        global_residual = apply_output_specification(
            source,
            reconstruction,
            raw_target,
            rois,
            OutputSpecification("global_residual"),
            feather=0,
        )
        for key, value in (
            ("reconstruction", reconstruction),
            ("raw_target", raw_target),
            ("roi_residual", roi_residual),
            ("global_residual", global_residual),
        ):
            outputs[key].append(value.detach().cpu())
        del source, source_rna, target_rna, masks, rois, latent
        torch.cuda.empty_cache()
    outputs = {key: torch.cat(value) for key, value in outputs.items()}

    direction_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    for index, row in enumerate(directions):
        source_path = inputs["image_paths"][row["rna_a_id"]]
        target_path = inputs["image_paths"][row["rna_b_id"]]
        direction_rows.append(
            {
                **row,
                "condition": args.condition,
                "source_image_path": source_path,
                "source_image_sha256": sha256_file(source_path),
                "target_image_path": target_path,
                "target_image_sha256": sha256_file(target_path),
            }
        )
        prefix = f"{row['pair_id']}__{row['direction'].lower()}"
        for variant in (
            "reconstruction",
            "raw_target",
            "roi_residual",
            "global_residual",
        ):
            path = output / "images" / f"{prefix}__{variant}.png"
            save_rgb(outputs[variant][index], path)
            image_rows.append(
                {
                    "condition": args.condition,
                    "pair_id": row["pair_id"],
                    "direction": row["direction"],
                    "output_variant": variant,
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                }
            )
    atomic_csv(output / "direction_manifest.csv", direction_rows)
    atomic_csv(output / "image_manifest.csv", image_rows)
    protocol = {
        "suite": "c1_five_category_bidirectional_cf_v2",
        "stage": "counterfactual_generation",
        "condition": args.condition,
        **condition,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "pair_count": len(shard_pairs),
        "direction_count": len(directions),
        "directions": ["A_to_B", "B_to_A"],
        "inversion": "real source image under complete observed source RNA",
        "target_condition": "complete observed target RNA, dose=1",
        "solver": "euler",
        "steps_per_leg": args.steps,
        "primary_output": "roi_residual",
        "mandatory_diagnostic_outputs": [
            "reconstruction",
            "raw_target",
            "global_residual",
        ],
        "roi_dilation": args.roi_dilation,
        "roi_feather": args.roi_feather,
        "pair_protocol_sha256": panel["protocol_sha256"],
        "pair_manifest_sha256": panel["pair_manifest_sha256"],
        "model": {**metadata, "guidance_scale": float(condition["cfg"])},
        "target_real_image_status": panel["target_real_image_status"],
    }
    atomic_json(output / "generation_protocol.json", protocol)
    completion = {
        "suite": "c1_five_category_bidirectional_cf_v2",
        "condition": args.condition,
        "shard_index": args.shard_index,
        "pair_count": len(shard_pairs),
        "direction_count": len(directions),
        "image_count": len(image_rows),
        "generation_protocol_sha256": sha256_file(output / "generation_protocol.json"),
        "direction_manifest_sha256": sha256_file(output / "direction_manifest.csv"),
        "image_manifest_sha256": sha256_file(output / "image_manifest.csv"),
    }
    atomic_json(complete_path, completion)
    del model, outputs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Completed CF {args.condition} shard {args.shard_index}: {output}")


if __name__ == "__main__":
    main()

