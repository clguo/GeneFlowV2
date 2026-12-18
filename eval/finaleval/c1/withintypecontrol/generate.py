#!/usr/bin/env python3
"""Generate all endpoints for one C1 within-type condition and latent seed."""

from __future__ import annotations

import argparse
import gc
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.withintypecontrol.protocol import (  # noqa: E402
    CATEGORIES,
    EXPERIMENT_CONDITIONS,
    GENERATION_SEEDS,
    MAX_PAIRS_PER_BLOCK_PER_ROLE,
    MIN_BLOCKS_PER_ROLE,
    OUTER_SPLIT,
    PAIRS_PER_CATEGORY,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
)
from eval.rna_control_v1.model_runtime import load_generator  # noqa: E402
from rectified.geneflowv4_evaluate_image_quality import (  # noqa: E402
    generate_v4_batch,
    save_rgb_png,
)
from src.generation_evaluation import make_per_sample_noise  # noqa: E402


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(EXPERIMENT_CONDITIONS), required=True)
    parser.add_argument("--generation-seed", type=int, choices=GENERATION_SEEDS, required=True)
    parser.add_argument("--panel-dir", type=Path, default=HERE / "results/panel")
    parser.add_argument("--output-root", type=Path, default=HERE / "results/runs")
    parser.add_argument("--batch-pairs", type=int, default=1)
    parser.add_argument("--solver", choices=("dopri5",), default="dopri5")
    parser.add_argument("--gen-steps", type=int, default=50)
    parser.add_argument("--dopri5-initial-dt", type=float, default=0.01)
    parser.add_argument("--dopri5-rtol", type=float, default=1e-3)
    parser.add_argument("--dopri5-atol", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_pairs < 1:
        parser.error("batch-pairs must be positive")
    return args


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def validated_panel(panel_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest = panel_dir / "donor_pair_manifest.csv"
    protocol_path = panel_dir / "panel_protocol.json"
    rows = read_csv(manifest)
    protocol = read_json(protocol_path)
    digest = protocol.pop("protocol_sha256", None)
    if digest != canonical_json_sha256(protocol):
        raise ValueError("panel protocol digest changed")
    protocol["protocol_sha256"] = digest
    if protocol["donor_pair_manifest_sha256"] != sha256_file(manifest):
        raise ValueError("donor manifest changed")
    if protocol["categories"] != list(CATEGORIES) or protocol.get("roi_used") is not False:
        raise ValueError("wrong panel ontology or ROI policy")
    if protocol.get("suite") != "c1_full_patch_within_type_rna_control_v2":
        raise ValueError("generation requires the corrected v2 within-type panel")
    expected = len(CATEGORIES) * PAIRS_PER_CATEGORY * 2
    if len(rows) != expected:
        raise ValueError(f"expected {expected} endpoint rows, got {len(rows)}")
    rows.sort(
        key=lambda row: (
            int(row["cell_type_index"]),
            int(row["pair_rank_within_category"]),
            row["endpoint"],
        )
    )
    for offset in range(0, len(rows), 2):
        first, second = rows[offset : offset + 2]
        if first["pair_id"] != second["pair_id"] or [first["endpoint"], second["endpoint"]] != ["A", "B"]:
            raise ValueError("donor manifest is not ordered complete A/B pairs")
        if first["cell_type"] != second["cell_type"]:
            raise ValueError("cross-type pair found in within-type panel")
        if first["spatial_block"] != second["spatial_block"]:
            raise ValueError("pair endpoints are not in the same spatial block")
        if first["noise_key"] != second["noise_key"]:
            raise ValueError("pair endpoints do not share a noise key")
    if len({row["rna_cell_id"] for row in rows}) != len(rows):
        raise ValueError("RNA donor endpoint reused")
    for category in CATEGORIES:
        category_pairs = [
            rows[index]
            for index in range(0, len(rows), 2)
            if rows[index]["cell_type"] == category
        ]
        counts = Counter(row["spatial_block"] for row in category_pairs)
        if len(category_pairs) != PAIRS_PER_CATEGORY:
            raise ValueError(f"wrong within-type pair count for {category}")
        if len(counts) < MIN_BLOCKS_PER_ROLE or max(counts.values()) > MAX_PAIRS_PER_BLOCK_PER_ROLE:
            raise ValueError(f"spatial-block constraints failed for {category}")
        for row in category_pairs:
            if float(row["pair_scalar_nuisance_max_abs_z"]) > float(row["realized_scalar_caliper"]):
                raise ValueError("scalar nuisance hard caliper violated")
            if float(row["pair_position_max_abs_z"]) > float(row["realized_position_caliper"]):
                raise ValueError("position hard caliper violated")
    return rows, protocol


def main() -> None:
    args = parse_args()
    condition = dict(EXPERIMENT_CONDITIONS[args.condition])
    run_dir = (args.output_root / args.condition / f"seed_{args.generation_seed}").resolve()
    completion_path = run_dir / "generation_complete.json"
    if completion_path.is_file() and not args.overwrite:
        completion = read_json(completion_path)
        for field, filename in (
            ("generation_manifest_sha256", "generation_manifest.csv"),
            ("generation_protocol_sha256", "generation_protocol.json"),
        ):
            if completion[field] != sha256_file(run_dir / filename):
                raise ValueError(f"completed run changed: {filename}")
        print(f"Authenticated completed run: {run_dir}")
        return

    rows, panel = validated_panel(args.panel_dir.resolve())
    run_dir.mkdir(parents=True, exist_ok=True)
    existing = [path for path in run_dir.iterdir() if path.name != "generation_complete.json"]
    if existing and not args.overwrite:
        raise FileExistsError(f"refusing to mix with incomplete run: {run_dir}")
    completion_path.unlink(missing_ok=True)

    import anndata as ad
    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, genes, model_metadata = load_generator(
        str(condition["method"]), device, split_manifest=OUTER_SPLIT
    )
    model.requires_grad_(False)
    if genes != [str(value) for value in panel["gene_names"]]:
        raise ValueError("generator and panel gene order differ")
    cell_ids = [row["rna_cell_id"] for row in rows]
    adata = ad.read_h5ad(panel["adata_path"], backed="r")
    donor_view = adata[cell_ids, genes].to_memory()
    expression = dense_float32(donor_view.X)
    observed_labels = [str(value) for value in donor_view.obs["cell_type"].astype(str)]
    if observed_labels != [row["cell_type"] for row in rows]:
        raise ValueError("donor manifest cell type disagrees with source AnnData")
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
    gpu = None
    if device.type == "cuda":
        gpu = {
            "name": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device)),
        }
    atomic_json(
        run_dir / "generation_protocol.json",
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "stage": "fixed_latent_within_type_generation",
            "condition": args.condition,
            **condition,
            "generation_seed": args.generation_seed,
            "panel_protocol_sha256": panel["protocol_sha256"],
            "donor_pair_manifest_sha256": panel["donor_pair_manifest_sha256"],
            "same_latent_contract": "A and B endpoints share one bitwise-identical float32 tensor",
            "cross_method_noise_contract": "noise depends only on generation seed and pair noise key",
            "full_patch_only": True,
            "roi_used": False,
            "solver": args.solver,
            "gen_steps_max": args.gen_steps,
            "dopri5_initial_dt": args.dopri5_initial_dt,
            "dopri5_rtol": args.dopri5_rtol,
            "dopri5_atol": args.dopri5_atol,
            "model": {**model_metadata, "guidance_scale": float(condition["cfg"])},
            "gpu": gpu,
        },
    )

    output_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    pair_count = len(rows) // 2
    for pair_start in range(0, pair_count, args.batch_pairs):
        pair_stop = min(pair_start + args.batch_pairs, pair_count)
        start, stop = 2 * pair_start, 2 * pair_stop
        current_rows = rows[start:stop]
        current_expression = torch.from_numpy(expression[start:stop]).to(device)
        gene_mask = torch.ones_like(current_expression)
        keys = [rows[2 * index]["noise_key"] for index in range(pair_start, pair_stop)]
        pair_noise, noise_seeds, noise_hashes = make_per_sample_noise(
            keys,
            int(model.img_channels),
            int(model.img_size),
            args.generation_seed,
            dtype=current_expression.dtype,
        )
        shared_noise = pair_noise.repeat_interleave(2, dim=0)
        for offset in range(pair_stop - pair_start):
            if not torch.equal(shared_noise[2 * offset], shared_noise[2 * offset + 1]):
                raise AssertionError("A/B latent equality failed before integration")
        generated, diagnostics = generate_v4_batch(
            model, current_expression, gene_mask, shared_noise.to(device), solver_args
        )
        generated = generated.detach().cpu()
        for local_index, row in enumerate(current_rows):
            pair_offset = local_index // 2
            filename = f"{row['pair_id']}__{row['endpoint']}.png"
            path = run_dir / "images" / filename
            save_rgb_png(generated[local_index], path)
            output_rows.append(
                {
                    "condition": args.condition,
                    "method": condition["method"],
                    "guidance_scale": condition["cfg"],
                    "generation_seed": args.generation_seed,
                    "pair_id": row["pair_id"],
                    "noise_key": row["noise_key"],
                    "noise_seed": noise_seeds[pair_offset],
                    "noise_sha256": noise_hashes[pair_offset],
                    "endpoint": row["endpoint"],
                    "cell_type": row["cell_type"],
                    "cell_type_index": row["cell_type_index"],
                    "spatial_block": row["spatial_block"],
                    "rna_cell_id": row["rna_cell_id"],
                    "rna_expression_sha256": row["rna_expression_sha256"],
                    "output_path": str(path.resolve()),
                    "output_sha256": sha256_file(path),
                }
            )
        batch_rows.append(
            {"pair_start": pair_start, "pair_count": pair_stop - pair_start, **diagnostics}
        )
        del current_expression, gene_mask, pair_noise, shared_noise, generated
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for offset in range(0, len(output_rows), 2):
        if output_rows[offset]["noise_sha256"] != output_rows[offset + 1]["noise_sha256"]:
            raise AssertionError("written manifest violates A/B latent equality")
    atomic_csv(run_dir / "generation_manifest.csv", output_rows)
    atomic_csv(run_dir / "generation_batches.csv", batch_rows)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    atomic_json(
        completion_path,
        {
            "suite": "c1_full_patch_within_type_rna_control_v2",
            "condition": args.condition,
            "generation_seed": args.generation_seed,
            "pair_count": pair_count,
            "image_count": len(output_rows),
            "all_pair_noise_hashes_equal": True,
            "donor_pair_manifest_sha256": panel["donor_pair_manifest_sha256"],
            "generation_protocol_sha256": sha256_file(run_dir / "generation_protocol.json"),
            "generation_manifest_sha256": sha256_file(run_dir / "generation_manifest.csv"),
            "generation_batches_sha256": sha256_file(run_dir / "generation_batches.csv"),
        },
    )
    print(f"Completed {args.condition}, seed {args.generation_seed}: {run_dir}")


if __name__ == "__main__":
    main()
