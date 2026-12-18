#!/usr/bin/env python3
"""Generate one seed of the four-stratum fixed-latent HEST RNA-control panel."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = Path(__file__).resolve().parent
for value in (PROJECT_ROOT, HERE):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from disease_state_protocol import (  # noqa: E402
    CONDITIONS,
    GENERATION_SEEDS,
    RESULTS,
    STEPS,
    STRATUM_NAMES,
    SUITE,
    V4_CHECKPOINT,
    V4_EPOCH,
)
from model_runtime import integrate_euler, load_expression, load_generator, save_rgb, velocity  # noqa: E402
from protocol import (  # noqa: E402
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
)
from src.generation_evaluation import make_per_sample_noise  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--generation-seed", type=int, choices=GENERATION_SEEDS, required=True)
    parser.add_argument("--panel-dir", type=Path, default=RESULTS / "panel")
    parser.add_argument("--output-root", type=Path, default=RESULTS / "runs")
    parser.add_argument("--batch-panels", type=int, default=2)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--max-panels", type=int, default=None, help="smoke tests only")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.batch_panels, args.steps) < 1:
        parser.error("batch-panels and steps must be positive")
    return args


def authenticated_panel(panel_dir: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    panel = read_json(panel_dir / "panel_protocol.json")
    digest = panel.pop("protocol_sha256")
    if digest != canonical_json_sha256(panel):
        raise ValueError("panel protocol payload changed")
    panel["protocol_sha256"] = digest
    if panel["suite"] != SUITE or panel["categories"] != list(STRATUM_NAMES):
        raise ValueError("panel is not the four-stratum disease-state protocol")
    manifest = panel_dir / "rna_panel_manifest.csv"
    if sha256_file(manifest) != panel["rna_panel_manifest_sha256"]:
        raise ValueError("RNA panel manifest changed")
    rows = read_csv(manifest)
    rows.sort(key=lambda row: (int(row["panel_rank"]), int(row["category_index"])))
    if len(rows) != int(panel["panel_count"]) * len(STRATUM_NAMES):
        raise ValueError("incomplete RNA panel manifest")
    for start in range(0, len(rows), len(STRATUM_NAMES)):
        block = rows[start : start + len(STRATUM_NAMES)]
        if [row["category"] for row in block] != list(STRATUM_NAMES):
            raise ValueError(f"{block[0]['panel_id']} is not a complete ordered panel")
        if len({row["noise_key"] for row in block}) != 1:
            raise ValueError("a panel must have a single noise key")
    return panel, rows


def main() -> None:
    args = parse_args()
    condition = dict(CONDITIONS[args.condition])
    run_dir = (args.output_root / args.condition / f"seed_{args.generation_seed}").resolve()
    complete_path = run_dir / "generation_complete.json"
    if complete_path.is_file() and not args.overwrite:
        completion = read_json(complete_path)
        for field, filename in (
            ("generation_manifest_sha256", "generation_manifest.csv"),
            ("generation_protocol_sha256", "generation_protocol.json"),
        ):
            if completion.get(field) != sha256_file(run_dir / filename):
                raise ValueError(f"completed run changed: {filename}")
        print(f"Authenticated completed run: {run_dir}", flush=True)
        return

    panel, rows = authenticated_panel(args.panel_dir)
    category_count = len(STRATUM_NAMES)
    panel_count = int(panel["panel_count"])
    if args.max_panels is not None:
        panel_count = min(panel_count, args.max_panels)
        rows = rows[: panel_count * category_count]
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to mix with an incomplete run: {run_dir}")
    complete_path.unlink(missing_ok=True)

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model, model_genes, metadata = load_generator(
        str(condition["method"]),
        device,
        v4_checkpoint=V4_CHECKPOINT if condition["method"] == "full_v4" else None,
    )
    if condition["method"] == "full_v4" and int(metadata["epoch"]) != V4_EPOCH:
        raise ValueError(f"expected GeneFlowV4 epoch {V4_EPOCH}, got {metadata['epoch']}")
    model.requires_grad_(False)
    if model_genes != panel["gene_names"]:
        raise ValueError("generator and panel gene orders differ")
    expression, expression_genes = load_expression([int(row["rna_row"]) for row in rows])
    if expression_genes != model_genes:
        raise ValueError("AnnData and generator gene orders differ")
    for index, row in enumerate(rows):
        if sha256_array(expression[index]) != row["rna_expression_sha256"]:
            raise ValueError(f"RNA expression changed: {row['rna_cell_id']}")

    field = velocity(model, float(condition["cfg"]))
    atomic_json(
        run_dir / "generation_protocol.json",
        {
            "suite": SUITE,
            "stage": "four_stratum_fixed_latent_generation",
            "condition": args.condition,
            **condition,
            "generation_seed": args.generation_seed,
            "panel_protocol_sha256": panel["protocol_sha256"],
            "rna_panel_manifest_sha256": panel["rna_panel_manifest_sha256"],
            "panel_count": panel_count,
            "smoke_test": args.max_panels is not None,
            "same_latent_contract": "all four strata in one panel share one bitwise-identical float32 noise tensor",
            "cross_condition_noise_contract": "noise derives only from generation_seed and panel noise_key, so every condition sees identical latents",
            "rna_condition": "complete observed 377-gene RNA profile, all-ones gene mask",
            "solver": "fixed-step Euler from t=0 (noise) to t=1 (image)",
            "steps": args.steps,
            "model": {**metadata, "guidance_scale": float(condition["cfg"])},
        },
    )

    output_rows: list[dict[str, Any]] = []
    for panel_start in range(0, panel_count, args.batch_panels):
        panel_stop = min(panel_start + args.batch_panels, panel_count)
        start, stop = panel_start * category_count, panel_stop * category_count
        current_rows = rows[start:stop]
        current_expression = torch.from_numpy(expression[start:stop]).to(device)
        masks = torch.ones_like(current_expression)
        keys = [rows[index * category_count]["noise_key"] for index in range(panel_start, panel_stop)]
        panel_noise, noise_seeds, noise_hashes = make_per_sample_noise(
            keys, int(model.img_channels), int(model.img_size), args.generation_seed,
            dtype=current_expression.dtype,
        )
        shared_noise = panel_noise.repeat_interleave(category_count, dim=0).to(device)
        for offset in range(panel_stop - panel_start):
            block = shared_noise[offset * category_count : (offset + 1) * category_count]
            if any(not torch.equal(block[0], block[index]) for index in range(1, category_count)):
                raise AssertionError("four-way latent equality failed")
        with torch.inference_mode():
            generated = integrate_euler(
                field, shared_noise, current_expression, masks,
                start_time=0.0, end_time=1.0, steps=args.steps,
            ).clamp(0.0, 1.0).cpu()
        for local_index, row in enumerate(current_rows):
            block_offset = local_index // category_count
            path = run_dir / "images" / f"{row['panel_id']}__stratum_{int(row['category_index']):02d}.png"
            save_rgb(generated[local_index], path)
            output_rows.append(
                {
                    "condition": args.condition,
                    "guidance_scale": condition["cfg"],
                    "generation_seed": args.generation_seed,
                    "panel_id": row["panel_id"],
                    "noise_key": row["noise_key"],
                    "noise_seed": noise_seeds[block_offset],
                    "noise_sha256": noise_hashes[block_offset],
                    "category": row["category"],
                    "category_index": row["category_index"],
                    "rna_cell_id": row["rna_cell_id"],
                    "rna_expression_sha256": row["rna_expression_sha256"],
                    "output_path": str(path.resolve()),
                    "output_sha256": sha256_file(path),
                }
            )
        del current_expression, masks, panel_noise, shared_noise, generated
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{args.condition} seed {args.generation_seed}: {panel_stop}/{panel_count} panels", flush=True)

    for panel_index in range(panel_count):
        current = output_rows[panel_index * category_count : (panel_index + 1) * category_count]
        if len({row["noise_sha256"] for row in current}) != 1:
            raise AssertionError("written manifest violates four-way latent equality")
    atomic_csv(run_dir / "generation_manifest.csv", output_rows)
    atomic_json(
        complete_path,
        {
            "suite": SUITE,
            "condition": args.condition,
            "generation_seed": args.generation_seed,
            "panel_count": panel_count,
            "image_count": len(output_rows),
            "smoke_test": args.max_panels is not None,
            "all_four_way_noise_hashes_equal": True,
            "rna_panel_manifest_sha256": panel["rna_panel_manifest_sha256"],
            "generation_protocol_sha256": sha256_file(run_dir / "generation_protocol.json"),
            "generation_manifest_sha256": sha256_file(run_dir / "generation_manifest.csv"),
        },
    )
    del model
    gc.collect()
    print(f"Completed disease-state RNA control {args.condition}, seed {args.generation_seed}", flush=True)


if __name__ == "__main__":
    main()
