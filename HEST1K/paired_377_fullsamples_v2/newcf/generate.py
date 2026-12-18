#!/usr/bin/env python3
"""Generate one shard of new-split bidirectional organ-profile CF edits."""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = Path(__file__).resolve().parent
RNA_CONTROL = HERE.parent / "newrnacontrol"
for value in (PROJECT_ROOT, RNA_CONTROL):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from model_runtime import (  # noqa: E402
    integrate_euler,
    load_expression,
    load_generator,
    load_sharded_rgb,
    save_rgb,
    velocity,
)
from protocol import (  # noqa: E402
    CATEGORIES,
    OUTER_SPLIT_MANIFEST_SHA256,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
)
from within_organ_conditions import CONDITIONS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), default="geneflow_cfg1")
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--output-root", type=Path, default=HERE / "results/runs")
    parser.add_argument(
        "--v4-checkpoint",
        type=Path,
        help="Explicit GeneFlowV4 checkpoint; valid only for full_v4 conditions",
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-image-hashes", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be in [0, shard-count)")
    if min(args.steps, args.batch_size) < 1:
        parser.error("steps and batch-size must be positive")
    if args.v4_checkpoint is not None:
        method = CONDITIONS[args.condition]["method"]
        if method != "full_v4":
            parser.error("--v4-checkpoint requires a full_v4 condition")
        args.v4_checkpoint = args.v4_checkpoint.expanduser().resolve()
    return args


def reverse_pair(row: dict[str, str]) -> dict[str, str]:
    result = dict(row)
    for suffix in (
        "id",
        "category",
        "disease_state",
        "sample_id",
        "spatial_block",
        "row",
        "expression_sha256",
    ):
        first, second = f"rna_a_{suffix}", f"rna_b_{suffix}"
        if first in result and second in result:
            result[first], result[second] = result[second], result[first]
    for suffix in ("image_shard", "shard_row", "image_sha256"):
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


def raw_image_digest(tensor: Any) -> str:
    array = (
        tensor.detach().mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    )
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    args = parse_args()
    condition = dict(CONDITIONS[args.condition])
    output = (args.output_root / args.condition / f"shard_{args.shard_index:02d}").resolve()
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
        if args.v4_checkpoint is not None:
            protocol = read_json(output / "generation_protocol.json")
            requested_sha256 = sha256_file(args.v4_checkpoint)
            if protocol.get("model", {}).get("checkpoint_sha256") != requested_sha256:
                raise ValueError(
                    f"completed CF shard used a different checkpoint: {output}"
                )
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
    if panel.get("pair_manifest_sha256") != sha256_file(pair_path):
        raise ValueError("CF pair manifest changed")
    categories = tuple(str(value) for value in panel.get("categories", ()))
    if (
        len(categories) < 2
        or len(set(categories)) != len(categories)
        or categories != tuple(category for category in CATEGORIES if category in categories)
    ):
        raise ValueError("CF panel categories are not an ordered subset of the frozen organs")
    if panel.get("outer_split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
        raise ValueError("CF panel outer split changed")
    pairs.sort(key=lambda row: int(row["pair_rank"]))
    shard_pairs = pairs[args.shard_index :: args.shard_count]
    directions = directional_pairs(shard_pairs)
    if not directions:
        raise ValueError("empty CF shard")

    source_images = []
    target_images = []
    for row in directions:
        source = load_sharded_rgb(row["source_a_image_shard"], int(row["source_a_shard_row"]))
        target = load_sharded_rgb(row["source_b_image_shard"], int(row["source_b_shard_row"]))
        if args.verify_image_hashes:
            if raw_image_digest(source) != row["source_a_image_sha256"]:
                raise ValueError(f"source image changed: {row['rna_a_id']}")
            if raw_image_digest(target) != row["source_b_image_sha256"]:
                raise ValueError(f"target reference image changed: {row['rna_b_id']}")
        source_images.append(source)
        target_images.append(target)

    rows_to_load = [int(row["rna_a_row"]) for row in directions] + [
        int(row["rna_b_row"]) for row in directions
    ]
    expression, expression_genes = load_expression(rows_to_load)
    split = len(directions)
    source_expression = expression[:split]
    target_expression = expression[split:]
    for index, row in enumerate(directions):
        if sha256_array(source_expression[index]) != row["rna_a_expression_sha256"]:
            raise ValueError(f"source RNA changed: {row['rna_a_id']}")
        if sha256_array(target_expression[index]) != row["rna_b_expression_sha256"]:
            raise ValueError(f"target RNA changed: {row['rna_b_id']}")

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model, model_genes, metadata = load_generator(
        str(condition["method"]),
        device,
        v4_checkpoint=args.v4_checkpoint,
    )
    if args.v4_checkpoint is not None:
        condition["display_name"] = (
            f"GeneFlowV4 epoch {metadata['epoch']} (CFG={condition['cfg']:g})"
        )
    model.requires_grad_(False)
    if model_genes != expression_genes or model_genes != panel["gene_names"]:
        raise ValueError("generator and CF panel gene orders differ")
    field = velocity(model, float(condition["cfg"]))
    source_images_tensor = torch.stack(source_images)
    target_images_tensor = torch.stack(target_images)
    source_expression_tensor = torch.from_numpy(source_expression)
    target_expression_tensor = torch.from_numpy(target_expression)
    outputs: dict[str, list[torch.Tensor]] = defaultdict(list)
    for start in range(0, len(directions), args.batch_size):
        stop = min(start + args.batch_size, len(directions))
        source = source_images_tensor[start:stop].to(device)
        source_rna = source_expression_tensor[start:stop].to(device)
        target_rna = target_expression_tensor[start:stop].to(device)
        masks = torch.ones_like(source_rna)
        latent = integrate_euler(
            field, source, source_rna, masks,
            start_time=1.0, end_time=0.0, steps=args.steps,
        )
        reconstruction = integrate_euler(
            field, latent, source_rna, masks,
            start_time=0.0, end_time=1.0, steps=args.steps,
        ).clamp(0.0, 1.0)
        raw_target = integrate_euler(
            field, latent, target_rna, masks,
            start_time=0.0, end_time=1.0, steps=args.steps,
        ).clamp(0.0, 1.0)
        outputs["reconstruction"].append(reconstruction.cpu())
        outputs["raw_target"].append(raw_target.cpu())
        del source, source_rna, target_rna, masks, latent, reconstruction, raw_target
        if device.type == "cuda":
            torch.cuda.empty_cache()
    materialized = {key: torch.cat(value) for key, value in outputs.items()}

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to mix with incomplete CF shard: {output}")
    complete_path.unlink(missing_ok=True)
    direction_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    for index, row in enumerate(directions):
        direction_rows.append(
            {
                **row,
                "condition": args.condition,
                "source_image_sha256_verified": True,
                "target_reference_image_sha256_verified": True,
            }
        )
        prefix = f"{row['pair_id']}__{row['direction'].lower()}"
        for variant in ("reconstruction", "raw_target"):
            path = output / "images" / f"{prefix}__{variant}.png"
            save_rgb(materialized[variant][index], path)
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
    atomic_json(
        output / "generation_protocol.json",
        {
            "suite": panel["suite"],
            "stage": "counterfactual_generation",
            "condition": args.condition,
            **condition,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "pair_count": len(shard_pairs),
            "direction_count": len(directions),
            "categories": list(categories),
            "directions": ["A_to_B", "B_to_A"],
            "inversion": "real source RGB patch under complete observed source RNA",
            "target_condition": "complete observed target 377-gene RNA, dose=1",
            "solver": "fixed-step Euler",
            "steps_per_leg": args.steps,
            "primary_output": "raw_target",
            "mandatory_diagnostic_outputs": ["reconstruction"],
            "pair_protocol_sha256": panel["protocol_sha256"],
            "pair_manifest_sha256": panel["pair_manifest_sha256"],
            "model": {**metadata, "guidance_scale": float(condition["cfg"])},
            "target_real_image_status": panel.get(
                "target_real_image_status",
                "unpaired label-conditional reference; never a pixel-level paired target",
            ),
        },
    )
    atomic_json(
        complete_path,
        {
            "suite": panel["suite"],
            "condition": args.condition,
            "shard_index": args.shard_index,
            "pair_count": len(shard_pairs),
            "direction_count": len(directions),
            "image_count": len(image_rows),
            "generation_protocol_sha256": sha256_file(output / "generation_protocol.json"),
            "direction_manifest_sha256": sha256_file(output / "direction_manifest.csv"),
            "image_manifest_sha256": sha256_file(output / "image_manifest.csv"),
        },
    )
    del model, materialized
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Completed new-split CF {args.condition} shard {args.shard_index}")


if __name__ == "__main__":
    main()
