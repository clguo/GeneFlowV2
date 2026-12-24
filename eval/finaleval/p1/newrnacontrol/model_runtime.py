"""Authenticated lazy loading for the two frozen P1 generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .protocol import OUTER_SPLIT, EXPECTED_GENE_COUNT, sha256_file
from .methods import authenticate_checkpoint, get_method, resolve_loader


def torch_checkpoint(path: str | Path) -> Mapping[str, Any]:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu", weights_only=False)


def reference_gene_names(method_key: str) -> list[str]:
    checkpoint = torch_checkpoint(get_method(method_key).default_checkpoint)
    genes = [str(value) for value in checkpoint.get("gene_names", ())]
    if len(genes) != EXPECTED_GENE_COUNT:
        raise ValueError("frozen P1 checkpoint does not expose 5006 genes")
    return genes


def load_generator(
    method_key: str,
    device: Any,
    *,
    checkpoint_path: str | Path | None = None,
    split_manifest: str | Path = OUTER_SPLIT,
) -> tuple[Any, list[str], dict[str, Any]]:
    spec = get_method(method_key)
    requested = Path(checkpoint_path or spec.default_checkpoint).expanduser().resolve()
    authentication = dict(
        authenticate_checkpoint(spec, requested, split_manifest_path=split_manifest)
    )
    checkpoint = torch_checkpoint(requested)
    genes = reference_gene_names(spec.key)
    saved_genes = [str(value) for value in checkpoint.get("gene_names", ())]
    if saved_genes != genes:
        raise ValueError(f"{spec.key} gene order differs from its frozen P1 checkpoint")
    if spec.loader_kind == "geneflowv2":
        model = resolve_loader(spec)(requested, device)
    else:
        config = checkpoint.get("model_config")
        if not isinstance(config, dict):
            raise ValueError("baseline checkpoint has no model_config")
        model = resolve_loader(spec)(requested, config, device)
    if int(model.img_channels) != 4 or int(model.img_size) != 256:
        raise ValueError("P1 comparison requires 4x256x256 generator output")
    metadata = {
        "method": spec.key,
        "display_name": spec.display_name,
        "checkpoint_path": str(requested),
        "checkpoint_sha256": sha256_file(requested),
        "checkpoint_epoch": authentication["checkpoint_epoch"],
        "authentication": authentication,
        "guidance_scale": spec.guidance_scale,
        "gene_count": len(genes),
        "img_channels": int(model.img_channels),
        "img_size": int(model.img_size),
    }
    return model, genes, metadata

