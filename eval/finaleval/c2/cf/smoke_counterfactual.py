#!/usr/bin/env python3

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.dataset import CellImageGeneDataset  # noqa: E402
from src.he2rna_validator import load_cell_mask  # noqa: E402


def load_inputs(
    pairs: list[dict[str, str]],
    genes: list[str],
    adata_path: Path,
    image_paths_path: Path,
    img_size: int,
    cell_mask_channel: int,
) -> dict[str, Any]:
    import anndata as ad
    import torch

    with image_paths_path.open() as handle:
        all_image_paths = {str(key): str(value) for key, value in json.load(handle).items()}
    cell_ids = list(
        dict.fromkeys(
            value
            for row in pairs
            for value in (str(row["rna_a_id"]), str(row["rna_b_id"]))
        )
    )
    missing_images = sorted(set(cell_ids).difference(all_image_paths))
    if missing_images:
        raise ValueError(f"paired real images are missing: {missing_images[:5]}")

    adata = ad.read_h5ad(adata_path, backed="r")
    missing_cells = sorted(set(cell_ids).difference(str(value) for value in adata.obs_names))
    missing_genes = sorted(set(genes).difference(str(value) for value in adata.var_names))
    if missing_cells or missing_genes:
        raise ValueError(
            f"AnnData mismatch: missing_cells={missing_cells[:5]}, missing_genes={missing_genes[:5]}"
        )
    subset = adata[cell_ids, genes].to_memory()
    adata.file.close()
    expression = subset.to_df()
    expression.index = expression.index.astype(str)
    image_paths = {cell_id: all_image_paths[cell_id] for cell_id in cell_ids}
    dataset = CellImageGeneDataset(
        expression,
        image_paths,
        img_size=img_size,
        img_channels=4,
        strict_images=True,
    )
    items = {str(dataset[index]["cell_id"]): dataset[index] for index in range(len(dataset))}
    sources = [str(row["rna_a_id"]) for row in pairs]
    targets = [str(row["rna_b_id"]) for row in pairs]
    source_images = torch.stack([items[cell_id]["image"].float() for cell_id in sources])
    target_images = torch.stack([items[cell_id]["image"].float() for cell_id in targets])
    source_expression = torch.stack(
        [torch.as_tensor(items[cell_id]["gene_expr"], dtype=torch.float32) for cell_id in sources]
    )
    target_expression = torch.stack(
        [torch.as_tensor(items[cell_id]["gene_expr"], dtype=torch.float32) for cell_id in targets]
    )
    gene_masks = torch.stack(
        [torch.as_tensor(items[cell_id]["gene_mask"], dtype=torch.float32) for cell_id in sources]
    )
    rois = torch.stack(
        [
            load_cell_mask(
                image_paths[cell_id],
                img_size=img_size,
                cell_mask_channel=cell_mask_channel,
            )
            for cell_id in sources
        ]
    )
    return {
        "image_paths": image_paths,
        "source_ids": sources,
        "target_ids": targets,
        "source_images": source_images,
        "target_images": target_images,
        "source_expression": source_expression,
        "target_expression": target_expression,
        "gene_masks": gene_masks,
        "rois": rois,
    }


def save_rgb(image, path: Path) -> None:
    from PIL import Image

    array = (
        image[:3]
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .numpy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
