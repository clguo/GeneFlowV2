#!/usr/bin/env python3
"""Generate a five-way fixed-latent RNA panel for one method/CFG and seed."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.newrnacontrol.protocol import (  # noqa: E402
    CATEGORIES,
    CONDITIONS,
    GENERATION_SEEDS,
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
from rectified.geneflowv2_evaluate_image_quality import (  # noqa: E402
    generate_v2_batch,
    save_rgb_png,
)
from src.generation_evaluation import make_per_sample_noise  # noqa: E402


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--generation-seed", type=int, choices=GENERATION_SEEDS, required=True)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--output-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--batch-panels", type=int, default=1)
    parser.add_argument("--solver", choices=("dopri5",), default="dopri5")
    parser.add_argument("--gen-steps", type=int, default=50)
    parser.add_argument("--dopri5-initial-dt", type=float, default=0.01)
    parser.add_argument("--dopri5-rtol", type=float, default=1e-3)
    parser.add_argument("--dopri5-atol", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_panels < 1 or args.gen_steps < 1:
        parser.error("batch-panels and gen-steps must be positive")
    return args


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def validate_panel(panel_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest = panel_dir / "rna_panel_manifest.csv"
    protocol_path = panel_dir / "panel_protocol.json"
    rows = read_csv(manifest)
    protocol = read_json(protocol_path)
    digest = protocol.pop("protocol_sha256", None)
    if digest != canonical_json_sha256(protocol):
        raise ValueError("panel protocol payload digest changed")
    protocol["protocol_sha256"] = digest
    if protocol.get("categories") != list(CATEGORIES):
        raise ValueError("panel is not the frozen native five-category ontology")
    if protocol.get("rna_panel_manifest_sha256") != sha256_file(manifest):
        raise ValueError("RNA panel manifest changed")
    expected = int(protocol["panel_count"]) * len(CATEGORIES)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} RNA conditions, got {len(rows)}")
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["panel_id"], []).append(row)
    for panel_id, current in grouped.items():
        current.sort(key=lambda row: int(row["category_index"]))
        if [row["category"] for row in current] != list(CATEGORIES):
            raise ValueError(f"{panel_id} is not a complete ordered five-category block")
        if len({row["noise_key"] for row in current}) != 1:
            raise ValueError(f"{panel_id} has more than one noise key")
        if len({row["anchor_mask_cell_id"] for row in current}) != 1:
            raise ValueError(f"{panel_id} has more than one ROI anchor")
    rows.sort(key=lambda row: (int(row["panel_rank"]), int(row["category_index"])))
    return rows, protocol


def main() -> None:
    args = parse_args()
    condition = dict(CONDITIONS[args.condition])
    run_dir = (args.output_root / args.condition / f"seed_{args.generation_seed}").resolve()
    completion_path = run_dir / "generation_complete.json"
    if completion_path.is_file() and not args.overwrite:
        completion = read_json(completion_path)
        for field, filename in (
            ("generation_manifest_sha256", "generation_manifest.csv"),
            ("generation_protocol_sha256", "generation_protocol.json"),
        ):
            if completion.get(field) != sha256_file(run_dir / filename):
                raise ValueError(f"completed run changed: {filename}")
        print(f"Authenticated completed run: {run_dir}")
        return

    rows, panel = validate_panel(args.panel_dir.resolve())
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"refusing to mix with an incomplete run: {run_dir}")
    completion_path.unlink(missing_ok=True)

    import anndata as ad
    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model, genes, model_metadata = load_generator(
        str(condition["method"]), device, split_manifest=OUTER_SPLIT
    )
    model.requires_grad_(False)
    if genes != [str(value) for value in panel["gene_names"]]:
        raise ValueError("generator gene order differs from the frozen RNA panel")
    cell_ids = [row["rna_cell_id"] for row in rows]
    adata = ad.read_h5ad(panel["adata_path"], backed="r")
    expression = dense_float32(adata[cell_ids, genes].to_memory().X)
    adata.file.close()
    for index, row in enumerate(rows):
        if sha256_array(expression[index]) != row["rna_expression_sha256"]:
            raise ValueError(f"RNA expression changed: {row['rna_cell_id']}")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    solver_args = SimpleNamespace(
        solver=args.solver,
        gen_steps=args.gen_steps,
        dopri5_initial_dt=args.dopri5_initial_dt,
        dopri5_rtol=args.dopri5_rtol,
        dopri5_atol=args.dopri5_atol,
        guidance_scale=float(condition["cfg"]),
    )
    protocol = {
        "suite": "c1_five_category_rna_control_v2",
        "stage": "five_way_fixed_latent_generation",
        "condition": args.condition,
        **condition,
        "generation_seed": args.generation_seed,
        "panel_protocol_sha256": panel["protocol_sha256"],
        "rna_panel_manifest_sha256": panel["rna_panel_manifest_sha256"],
        "same_latent_contract": "all five category rows in one panel repeat one bitwise-identical float32 noise tensor",
        "cross_method_noise_contract": "noise derives only from (generation_seed, panel noise_key), never method, CFG, category, or RNA donor",
        "solver": args.solver,
        "gen_steps_max": args.gen_steps,
        "dopri5_initial_dt": args.dopri5_initial_dt,
        "dopri5_rtol": args.dopri5_rtol,
        "dopri5_atol": args.dopri5_atol,
        "model": {**model_metadata, "guidance_scale": float(condition["cfg"])},
    }
    atomic_json(run_dir / "generation_protocol.json", protocol)

    panel_count = int(panel["panel_count"])
    output_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    rows_per_panel = len(CATEGORIES)
    for panel_start in range(0, panel_count, args.batch_panels):
        panel_stop = min(panel_start + args.batch_panels, panel_count)
        start = panel_start * rows_per_panel
        stop = panel_stop * rows_per_panel
        current_rows = rows[start:stop]
        current_expression = torch.from_numpy(expression[start:stop]).to(device)
        gene_mask = torch.ones_like(current_expression)
        keys = [rows[index * rows_per_panel]["noise_key"] for index in range(panel_start, panel_stop)]
        panel_noise, noise_seeds, noise_hashes = make_per_sample_noise(
            keys,
            int(model.img_channels),
            int(model.img_size),
            args.generation_seed,
            dtype=current_expression.dtype,
        )
        shared_noise = panel_noise.repeat_interleave(rows_per_panel, dim=0)
        for offset in range(panel_stop - panel_start):
            block = shared_noise[offset * rows_per_panel : (offset + 1) * rows_per_panel]
            if any(not torch.equal(block[0], block[index]) for index in range(1, rows_per_panel)):
                raise AssertionError("five-way latent equality failed before integration")
        generated, diagnostics = generate_v2_batch(
            model, current_expression, gene_mask, shared_noise.to(device), solver_args
        )
        generated = generated.detach().cpu()
        for local_index, row in enumerate(current_rows):
            block_offset = local_index // rows_per_panel
            filename = f"{row['panel_id']}__class_{int(row['category_index']):02d}.png"
            path = run_dir / "images" / filename
            save_rgb_png(generated[local_index], path)
            output_rows.append(
                {
                    "condition": args.condition,
                    "method": condition["method"],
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
                    "anchor_mask_cell_id": row["anchor_mask_cell_id"],
                    "output_path": str(path.resolve()),
                    "output_sha256": sha256_file(path),
                }
            )
        batch_rows.append(
            {
                "panel_start": panel_start,
                "panel_count": panel_stop - panel_start,
                **diagnostics,
            }
        )
        del current_expression, gene_mask, panel_noise, shared_noise, generated
        torch.cuda.empty_cache()

    for panel_index in range(panel_count):
        current = output_rows[panel_index * rows_per_panel : (panel_index + 1) * rows_per_panel]
        if len({row["noise_sha256"] for row in current}) != 1:
            raise AssertionError("written manifest violates five-way latent equality")
    atomic_csv(run_dir / "generation_manifest.csv", output_rows)
    atomic_csv(run_dir / "generation_batches.csv", batch_rows)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    completion = {
        "suite": "c1_five_category_rna_control_v2",
        "condition": args.condition,
        "generation_seed": args.generation_seed,
        "panel_count": panel_count,
        "image_count": len(output_rows),
        "all_five_way_noise_hashes_equal": True,
        "rna_panel_manifest_sha256": panel["rna_panel_manifest_sha256"],
        "generation_protocol_sha256": sha256_file(run_dir / "generation_protocol.json"),
        "generation_manifest_sha256": sha256_file(run_dir / "generation_manifest.csv"),
        "generation_batches_sha256": sha256_file(run_dir / "generation_batches.csv"),
    }
    atomic_json(completion_path, completion)
    print(f"Completed {args.condition}, seed {args.generation_seed}: {run_dir}")


if __name__ == "__main__":
    main()

