"""Authenticated GeneFlow/GeneFlowV4 runtime and sharded HEST I/O."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = Path(__file__).resolve().parent
for value in (PROJECT_ROOT, HERE):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from protocol import (  # noqa: E402
    ADATA,
    DATASET_ROOT,
    EXPECTED_GENE_COUNT,
    GENEFLOW_CHECKPOINT,
    GENEFLOW_TRAINING_ROOT,
    GENEFLOWV4_CHECKPOINT,
    GENEFLOWV4_TRAINING_ROOT,
    OUTER_SPLIT_MANIFEST_SHA256,
    normalized_expression,
    read_json,
    sha256_file,
    validate_new_split,
)
from HEST1K.evaluate_geneflow_fullsamples import load_best_model  # noqa: E402


def torch_checkpoint(path: str | Path) -> dict[str, Any]:
    import torch

    try:
        return torch.load(
            str(path), map_location="cpu", weights_only=False, mmap=True
        )
    except TypeError:
        return torch.load(str(path), map_location="cpu", weights_only=False)


def reference_gene_names() -> list[str]:
    genes = (DATASET_ROOT / "genes.txt").read_text().splitlines()
    if len(genes) != EXPECTED_GENE_COUNT or len(set(genes)) != len(genes):
        raise ValueError("HEST full-sample dataset must expose 377 unique genes")
    return genes


def load_generator(
    method_key: str,
    device: Any,
    *,
    v4_checkpoint: str | Path | None = None,
) -> tuple[Any, list[str], dict[str, Any]]:
    import torch

    split = validate_new_split()
    genes = reference_gene_names()
    device = torch.device(device)

    if method_key == "geneflow_fullsamples":
        training_config = GENEFLOW_TRAINING_ROOT / "training_config.json"
        completed_path = GENEFLOW_TRAINING_ROOT / "completed.json"
        for path in (GENEFLOW_CHECKPOINT, training_config, completed_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        contract = read_json(training_config)
        if contract.get("split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
            raise ValueError("GeneFlow checkpoint used a different HEST split")
        if [str(value) for value in contract.get("gene_names", [])] != genes:
            raise ValueError("GeneFlow checkpoint gene order differs from HEST data")
        model, metadata = load_best_model(
            GENEFLOW_CHECKPOINT, training_config, completed_path, device
        )
        metadata.update(
            {
                "method": method_key,
                "checkpoint": str(GENEFLOW_CHECKPOINT.resolve()),
                "checkpoint_sha256": sha256_file(GENEFLOW_CHECKPOINT),
                "training_config": str(training_config.resolve()),
                "training_config_sha256": sha256_file(training_config),
            }
        )
    elif method_key == "full_v4":
        path = (
            Path(v4_checkpoint).expanduser().resolve()
            if v4_checkpoint is not None
            else GENEFLOWV4_CHECKPOINT
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        from rectified import geneflowv4_evaluate_image_quality as v4

        checkpoint = torch_checkpoint(path)
        config, checkpoint_genes = v4.validate_v4_checkpoint(checkpoint)
        if checkpoint.get("split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
            raise ValueError("GeneFlowV4 checkpoint used a different HEST split")
        if checkpoint_genes != genes:
            raise ValueError("GeneFlowV4 checkpoint gene order differs from HEST data")
        if int(config.get("rna_dim", -1)) != EXPECTED_GENE_COUNT:
            raise ValueError("GeneFlowV4 checkpoint has the wrong RNA dimension")
        if int(config.get("img_channels", -1)) != 3 or int(config.get("img_size", -1)) != 256:
            raise ValueError("GeneFlowV4 checkpoint is not RGB 256x256")
        model = v4.load_v4_model(path, device)
        config_path = GENEFLOWV4_TRAINING_ROOT / "geneflowv4_config.json"
        metadata = {
            "method": method_key,
            "checkpoint": str(path.resolve()),
            "checkpoint_sha256": sha256_file(path),
            "model_config": dict(config),
            "epoch": int(checkpoint.get("epoch", -1)) + 1,
            "training_config": str(config_path.resolve()),
            "training_config_sha256": sha256_file(config_path),
        }
    else:
        raise KeyError(f"unknown generator method: {method_key}")

    if int(model.rna_dim) != EXPECTED_GENE_COUNT:
        raise ValueError("loaded generator has the wrong RNA dimension")
    if int(model.img_channels) != 3 or int(model.img_size) != 256:
        raise ValueError("loaded generator geometry differs from HEST protocol")
    metadata.update(
        {
            "outer_split_manifest_sha256": split["manifest_sha256"],
            "gene_count": len(genes),
        }
    )
    return model, genes, metadata


def load_expression(rows: list[int]) -> tuple[np.ndarray, list[str]]:
    import anndata as ad

    adata = ad.read_h5ad(ADATA, backed="r")
    genes = [str(value) for value in adata.var_names]
    values = normalized_expression(adata, rows)
    adata.file.close()
    return values, genes


def load_sharded_rgb(relative_shard: str, shard_row: int):
    import h5py
    import torch

    with h5py.File(DATASET_ROOT / relative_shard, "r") as handle:
        array = np.asarray(handle["images"][int(shard_row)])
    if array.shape != (256, 256, 3) or array.dtype != np.uint8:
        raise ValueError(f"invalid HEST RGB patch: {relative_shard}[{shard_row}]")
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)


def save_rgb(image: Any, path: Path) -> None:
    from PIL import Image

    array = (
        image[:3]
        .detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .byte()
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    Image.fromarray(array).save(temporary, format="PNG", compress_level=4)
    temporary.replace(path)


def velocity(model: Any, guidance_scale: float):
    """Return a CFG-compatible vector field for the original HEST model."""
    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("guidance scale must be finite and non-negative")

    def field(state, time, expression, gene_mask):
        conditional = model(state, time, expression, gene_mask)
        if math.isclose(guidance_scale, 1.0):
            return conditional
        null_expression = expression.new_zeros(expression.shape)
        null_mask = gene_mask.new_zeros(gene_mask.shape)
        unconditional = model(state, time, null_expression, null_mask)
        return unconditional + guidance_scale * (conditional - unconditional)

    return field


def integrate_euler(
    field: Any,
    state: Any,
    expression: Any,
    gene_mask: Any,
    *,
    start_time: float,
    end_time: float,
    steps: int,
) -> Any:
    import torch

    if steps < 1:
        raise ValueError("integration steps must be positive")
    result = state.clone().float()
    dt = (end_time - start_time) / steps
    with torch.inference_mode():
        for step in range(steps):
            times = torch.full(
                (len(result),),
                start_time + step * dt,
                dtype=result.dtype,
                device=result.device,
            )
            update = field(result, times, expression, gene_mask)
            if not torch.isfinite(update).all():
                raise FloatingPointError(f"non-finite velocity at step {step}")
            result.add_(update, alpha=dt)
    if not torch.isfinite(result).all():
        raise FloatingPointError("non-finite integrated image")
    return result
