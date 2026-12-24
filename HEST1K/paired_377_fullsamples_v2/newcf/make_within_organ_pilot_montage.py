#!/usr/bin/env python3
"""Render median-effect examples from the within-organ CF pilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RNA_CONTROL = HERE.parent / "newrnacontrol"
if str(RNA_CONTROL) not in sys.path:
    sys.path.insert(0, str(RNA_CONTROL))

from model_runtime import load_sharded_rgb  # noqa: E402
from within_organ_conditions import CONDITIONS as CONDITION_REGISTRY  # noqa: E402


ROOT = HERE / "results_within_organ_pilot_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=ROOT)
    parser.add_argument(
        "--conditions", nargs="+", choices=tuple(CONDITION_REGISTRY),
        default=["geneflow_cfg1", "geneflowv2_cfg1", "geneflowv2_cfg2"],
    )
    parser.add_argument("--selection-condition", choices=tuple(CONDITION_REGISTRY))
    parser.add_argument("--selection-metric", default="uni2h_target_state_margin_gain")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def tensor_image(tensor) -> Image.Image:
    array = (
        tensor.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    )
    return Image.fromarray(array)


def main() -> None:
    args = parse_args()
    root = args.result_root.resolve()
    conditions = tuple(args.conditions)
    selection_condition = args.selection_condition or conditions[-1]
    labels = tuple(
        (
            f"GeneFlowV2 e{json.loads((root / f'runs/{condition}/shard_00/generation_protocol.json').read_text())['model']['epoch']} CFG={CONDITION_REGISTRY[condition]['cfg']:g}"
            if CONDITION_REGISTRY[condition]["method"] == "full_v2"
            else CONDITION_REGISTRY[condition]["display_name"]
        )
        for condition in conditions
    )
    metrics = pd.read_csv(
        root / f"evaluation/{selection_condition}/per_direction_metrics.csv"
    )
    metrics = metrics[metrics.pair_kind == "cross_state"].copy()
    chosen = []
    for _, group in metrics.groupby(
        ["organ", "source_state", "target_state"], sort=True
    ):
        median = group[args.selection_metric].median()
        index = (group[args.selection_metric] - median).abs().idxmin()
        chosen.append(group.loc[index])

    directions = pd.concat([
        pd.read_csv(path)
        for path in sorted((root / f"runs/{selection_condition}").glob("shard_*/direction_manifest.csv"))
    ], ignore_index=True).set_index(["pair_id", "direction"])
    image_indices = {}
    for condition in conditions:
        image_indices[condition] = pd.concat([
            pd.read_csv(path)
            for path in sorted((root / f"runs/{condition}").glob("shard_*/image_manifest.csv"))
        ], ignore_index=True).set_index(["pair_id", "direction", "output_variant"])

    tile = 256
    left = 210
    header = 62
    row_gap = 34
    width = left + (len(conditions) + 2) * tile
    height = header + len(chosen) * (tile + row_gap)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font
    headers = ("Source", *labels, "Matched target ref.")
    for column, label in enumerate(headers):
        draw.text((left + column * tile + 8, 18), label, fill="black", font=font)

    for row_index, metric in enumerate(chosen):
        key = (metric.pair_id, metric.direction)
        direction = directions.loc[key]
        source = tensor_image(
            load_sharded_rgb(
                direction.source_a_image_shard,
                int(direction.source_a_shard_row),
            )
        )
        target = tensor_image(
            load_sharded_rgb(
                direction.source_b_image_shard,
                int(direction.source_b_shard_row),
            )
        )
        images = [source]
        for condition in conditions:
            path = image_indices[condition].loc[
                (metric.pair_id, metric.direction, "raw_target"), "path"
            ]
            images.append(Image.open(path).convert("RGB"))
        images.append(target)
        y = header + row_index * (tile + row_gap)
        for column, image in enumerate(images):
            canvas.paste(image, (left + column * tile, y))
        label = f"{metric.organ}\n{metric.source_state} → {metric.target_state}"
        draw.multiline_text((8, y + 86), label, fill="black", font=font, spacing=5)
        draw.text(
            (8, y + 150),
            f"median effect={metric[args.selection_metric]:.3f}",
            fill=(70, 70, 70),
            font=small,
        )
    output = args.output or root / "report/representative_edits.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)
    print(output)


if __name__ == "__main__":
    main()
