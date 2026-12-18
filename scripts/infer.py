#!/usr/bin/env python
"""Generate H&E images from RNA with a released GeneFlowV2 checkpoint.

The checkpoint is downloaded from https://huggingface.co/ChangluGuo/GeneFlowV2 unless --checkpoint is given.
Model loading, per-cell noise, the samplers and PNG writing are the functions used for the paper:
  C1, C2, P1: per-sample adaptive DOPRI5 (50 nominal steps, initial dt 0.01, rtol 1e-3, atol 1e-4)
  HEST1K:     50 Euler steps
both with classifier-free guidance 2.0 and generation seed 1000. The noise of a cell depends only on
(seed, cell ID), so an image does not depend on which other cells are generated with it.

RNA input:
  --adata       C1/C2/P1: the processed AnnData of the dataset (expression as stored, as in training).
                HEST1K: raw counts; they are normalized as in training, log1p(10,000 * counts / total).
  --hest_root   HEST1K only: a folder of the GeneFlowV2-HEST1K dataset (paired_377_fullsamples_v2 or
                tenx125_zeroshot_v1); RNA is read from its shards exactly as in the paper.
Cells: --cell_ids a,b,c or --cell_ids_file (a text file with one ID per line, or a split / panel JSON,
whose val_cell_ids are used). Without either, every cell of the input is generated.

Examples:
  python scripts/infer.py --model C1 --adata data/xenium/C1/adata.h5ad \\
      --cell_ids_file data/xenium/C1/c1_spatial_80_20_seed42.json --max_cells 16 --output_dir outputs/c1
  python scripts/infer.py --model HEST1K --hest_root HEST1K/tenx125_zeroshot_v1 \\
      --cell_ids_file HEST1K/tenx125_zeroshot_v1/panel/panel_manifest.json --output_dir outputs/tenx125
Images are written to OUTPUT_DIR/generated_rgb/seed_<seed>/, listed in OUTPUT_DIR/generated.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rectified import geneflowv4_evaluate_image_quality as ev  # noqa: E402
from src.generation_evaluation import make_per_sample_noise  # noqa: E402
from src.utils import parse_adata  # noqa: E402

HF_REPO = "ChangluGuo/GeneFlowV2"
CHECKPOINTS = {
    "C1": "C1/best_checkpoint.pt",
    "C2": "C2/best_checkpoint.pt",
    "P1": "P1/best_checkpoint.pt",
    "HEST1K": "HEST1K/checkpoint_epoch_12.pt",
}
DEFAULT_BATCH = {"C1": 4, "C2": 4, "P1": 8, "HEST1K": 8}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(CHECKPOINTS))
    ap.add_argument("--checkpoint", default=None, help="Local checkpoint; default: download from HuggingFace")
    ap.add_argument("--hf_repo", default=HF_REPO)
    ap.add_argument("--revision", default=None, help="HuggingFace revision (branch, tag or commit)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--adata")
    src.add_argument("--hest_root")
    ap.add_argument("--cell_ids", default=None, help="Comma-separated cell IDs")
    ap.add_argument("--cell_ids_file", default=None)
    ap.add_argument("--max_cells", type=int, default=0, help="Keep only the first N selected cells (0 = all)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--guidance_scale", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=0, help="Default: 4 for C1/C2, 8 for P1/HEST1K")
    ap.add_argument("--fill_missing_genes", action="store_true",
                    help="Allow input without some model genes: they are set to 0 and masked out")
    ap.add_argument("--save_aux", action="store_true", help="C1/C2: also save the generated DAPI channel")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.hest_root and args.model != "HEST1K":
        ap.error("--hest_root is only for --model HEST1K")
    return args


def resolve_checkpoint(args: argparse.Namespace) -> str:
    if args.checkpoint:
        return args.checkpoint
    from huggingface_hub import hf_hub_download

    return hf_hub_download(args.hf_repo, CHECKPOINTS[args.model], revision=args.revision)


def read_cell_ids(args: argparse.Namespace) -> list[str] | None:
    ids = None
    if args.cell_ids:
        ids = [c.strip() for c in args.cell_ids.split(",") if c.strip()]
    elif args.cell_ids_file:
        path = Path(args.cell_ids_file)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            ids = payload["val_cell_ids"] if isinstance(payload, dict) else payload
        else:
            ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        ids = [str(c) for c in ids]
    if ids is not None and args.max_cells > 0:
        ids = ids[: args.max_cells]
    return ids


def align(columns: list[str], genes: list[str], allow_missing: bool) -> tuple[list[str], np.ndarray]:
    present = set(columns)
    missing = [g for g in genes if g not in present]
    if missing and not allow_missing:
        raise SystemExit(
            f"{len(missing)} of the model's {len(genes)} genes are not in the input (e.g. {missing[:5]}); "
            "pass --fill_missing_genes to set them to 0 and mask them out"
        )
    absent = set(missing)
    mask = np.array([0.0 if g in absent else 1.0 for g in genes], dtype=np.float32)
    return missing, mask


def xenium_expression(args, genes, ids):
    """Expression as the paper's generation read it: rectified/geneflowv4_evaluate_image_quality.py with
    its default preprocessing (no layer, no filtering), aligned to the checkpoint's gene order."""
    expr, _ = parse_adata(
        adata=args.adata, layer=None, cell_type=None, exclude_cell_type=None, cell_type_label="cell_type",
        min_total_counts=0, max_total_counts=None, min_total_pct=0.0, max_total_pct=1.0,
        gene_symbols=None, missing_gene_symbols=None, concat_mask=None, nsamples_test=-1,
    )
    expr.index = expr.index.astype(str)
    columns = [str(c) for c in expr.columns]
    missing, mask = align(columns, genes, args.fill_missing_genes)
    if set(columns) == set(genes):
        expr = ev.align_expression(expr, genes)
    elif missing:
        expr = expr.reindex(columns=genes, fill_value=0.0)
    else:
        expr = expr.loc[:, genes]
    ids = ids if ids is not None else sorted(expr.index.tolist(), key=str)
    unknown = [c for c in ids if c not in expr.index]
    if unknown:
        raise SystemExit(f"{len(unknown)} requested cells are not in the AnnData (e.g. {unknown[:3]})")
    values = expr.loc[ids].values.astype(np.float32)
    return ids, values, np.broadcast_to(mask, values.shape).copy()


def hest_normalize(counts: np.ndarray) -> np.ndarray:
    """The normalization of src/hest_dataset.py, applied row by row."""
    counts = counts.astype(np.float32)
    total = float(counts.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"Invalid RNA library size: {total}")
    return np.log1p(counts * (10000.0 / total)).astype(np.float32)


def hest_expression_from_root(args, genes, ids):
    from src.hest_dataset import HestShardedPairDataset

    ds = HestShardedPairDataset(args.hest_root)
    if ds.gene_list != genes:
        raise SystemExit("The HEST folder's gene order differs from the checkpoint")
    index = {c: i for i, c in enumerate(ds.cell_ids)}
    ids = ids if ids is not None else list(ds.cell_ids)
    unknown = [c for c in ids if c not in index]
    if unknown:
        raise SystemExit(f"{len(unknown)} requested cells are not in {args.hest_root} (e.g. {unknown[:3]})")
    expr, masks = [], []
    for c in ids:
        item = ds[index[c]]
        expr.append(item["gene_expr"])
        masks.append(item["gene_mask"])
    ds.close()
    return ids, np.stack(expr), np.stack(masks)


def hest_expression_from_adata(args, genes, ids):
    import anndata as ad
    import scipy.sparse as sp

    adata = ad.read_h5ad(args.adata, backed="r")
    names = [str(g) for g in adata.var_names]
    missing, mask = align(names, genes, args.fill_missing_genes)
    col = {g: i for i, g in enumerate(names)}
    obs = {str(c): i for i, c in enumerate(adata.obs_names)}
    ids = ids if ids is not None else list(obs)
    unknown = [c for c in ids if c not in obs]
    if unknown:
        raise SystemExit(f"{len(unknown)} requested cells are not in the AnnData (e.g. {unknown[:3]})")
    expr = []
    for c in ids:
        row = adata.X[obs[c]]
        row = np.asarray(row.todense() if sp.issparse(row) else row).ravel()
        counts = np.array([row[col[g]] if g in col else 0 for g in genes])
        expr.append(hest_normalize(counts))
    values = np.stack(expr)
    return ids, values, np.broadcast_to(mask, values.shape).copy()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        print("Warning: running on CPU; DOPRI5 generation is slow.", flush=True)
    checkpoint = resolve_checkpoint(args)
    genes = ev.checkpoint_metadata(checkpoint)["genes"]
    ids = read_cell_ids(args)
    if args.model == "HEST1K":
        reader = hest_expression_from_root if args.hest_root else hest_expression_from_adata
    else:
        reader = xenium_expression
    ids, expression, gene_mask = reader(args, genes, ids)
    if args.max_cells > 0:
        ids, expression, gene_mask = ids[: args.max_cells], expression[: args.max_cells], gene_mask[: args.max_cells]
    print(f"{args.model}: {len(ids)} cells, {len(genes)} genes, checkpoint {checkpoint}", flush=True)

    if args.model == "HEST1K":
        from HEST1K.evaluate_geneflow_fullsamples import save_png as hest_save_png
        from HEST1K.generate_geneflowv4_full_validation_shard import generate_batch as hest_generate_batch

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = ev.load_v4_model(checkpoint, device)
    if args.model == "HEST1K":
        model.requires_grad_(False)
    sampler = argparse.Namespace(
        solver="dopri5", gen_steps=50, dopri5_initial_dt=0.01, dopri5_rtol=0.001, dopri5_atol=0.0001,
        guidance_scale=args.guidance_scale,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    batch = args.batch_size or DEFAULT_BATCH[args.model]
    rows = []
    for start in range(0, len(ids), batch):
        cell_ids = ids[start : start + batch]
        expr = torch.from_numpy(expression[start : start + batch]).to(device)
        mask = torch.from_numpy(gene_mask[start : start + batch]).to(device)
        noise, _, _ = make_per_sample_noise(cell_ids, model.img_channels, model.img_size, args.seed, dtype=torch.float32)
        if args.model == "HEST1K":
            generated, _ = hest_generate_batch(model, expr, mask, noise, 50, args.guidance_scale)
        else:
            generated, _ = ev.generate_v4_batch(model, expr, mask, noise.to(device), sampler)
            generated = generated.cpu()
        for i, cell_id in enumerate(cell_ids):
            path = ev.generated_rgb_path(out, args.seed, cell_id)
            if args.model == "HEST1K":
                hest_save_png(generated[i], path)
            else:
                ev.save_rgb_png(generated[i], path)
                if args.save_aux:
                    for channel in range(3, model.img_channels):
                        ev.save_aux_png(generated[i, channel : channel + 1],
                                        ev.generated_aux_path(out, args.seed, cell_id, channel))
            rows.append({"cell_id": cell_id, "image": str(path.relative_to(out))})
        print(f"generated {min(start + batch, len(ids))}/{len(ids)}", flush=True)
    with (out / "generated.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["cell_id", "image"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} images to {out / 'generated_rgb'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
