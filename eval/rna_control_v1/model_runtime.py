"""Authenticated lazy loading of the five frozen generators."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping

from .common import DEFAULT_SPLIT, file_sha256
from .methods import authenticate_checkpoint, get_method, resolve_loader


def torch_checkpoint(path: str | Path) -> Mapping[str, Any]:
    import torch

    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": False}
    try:
        return torch.load(str(path), mmap=True, **kwargs)
    except TypeError:
        return torch.load(str(path), **kwargs)


def reference_gene_names() -> list[str]:
    checkpoint = torch_checkpoint(get_method("full_v2").default_checkpoint)
    genes = [str(value) for value in checkpoint.get("gene_names", [])]
    if not genes:
        raise ValueError("Full GeneFlowV2 checkpoint has no saved gene order")
    return genes


def official_reference_gene_names(
    checkpoint_path: str | Path | None = None,
) -> list[str]:
    """Reconstruct the exact RNA column order used by official GeneFlow."""

    spec = get_method("official")
    path = Path(checkpoint_path or spec.default_checkpoint).resolve()
    module = importlib.import_module(spec.loader_module)
    _, training_config = module.read_training_config(path)
    arguments = training_config["arguments"]
    gene_symbols = arguments.get("gene_symbols")
    if gene_symbols:
        import csv

        with Path(gene_symbols).open(newline="") as handle:
            genes = [str(row[0]) for row in csv.reader(handle) if row]
    else:
        import anndata as ad

        adata = ad.read_h5ad(arguments["adata"], backed="r")
        try:
            genes = [str(value) for value in adata.var_names]
        finally:
            adata.file.close()
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("Official GeneFlow gene order is empty or non-unique")
    return genes


def load_generator(
    method_key: str,
    device: Any,
    *,
    checkpoint_path: str | Path | None = None,
    split_manifest: str | Path = DEFAULT_SPLIT,
) -> tuple[Any, list[str], dict[str, Any]]:
    """Authenticate identity/provenance, then strictly restore one generator."""

    spec = get_method(method_key)
    requested_path = Path(checkpoint_path or spec.default_checkpoint).expanduser()
    if not requested_path.is_absolute():
        requested_path = Path.cwd() / requested_path
    authentication = dict(
        authenticate_checkpoint(spec, requested_path, split_manifest_path=split_manifest)
    )
    path = Path(authentication["checkpoint_path"])
    if not path.is_absolute():
        raise ValueError("Checkpoint authenticator returned a non-absolute path")
    checkpoint = torch_checkpoint(path)
    genes = reference_gene_names()
    if spec.loader_kind == "geneflowv2":
        saved_genes = [str(value) for value in checkpoint.get("gene_names", [])]
        if saved_genes != genes:
            raise ValueError(f"{spec.key} gene order differs from Full GeneFlowV2")
        model = resolve_loader(spec)(path, device)
    elif spec.loader_kind == "official_arch_v2_hparams":
        saved_genes = [str(value) for value in checkpoint.get("gene_names", [])]
        if saved_genes != genes:
            raise ValueError("Official-architecture/V2-hparams gene order differs")
        config = checkpoint.get("model_config")
        if not isinstance(config, dict):
            raise ValueError("Official-architecture/V2-hparams has no model_config")
        model = resolve_loader(spec)(path, config, device)
    else:
        module = importlib.import_module(spec.loader_module)
        _, training_config = module.read_training_config(path)
        arguments = training_config["arguments"]
        _, state = module.checkpoint_payload(path)
        dimension = module.checkpoint_gene_dimension(state)
        del state
        if dimension != len(genes):
            raise ValueError(
                f"Official GeneFlow RNA dimension {dimension} != shared genes {len(genes)}"
            )
        official_genes = official_reference_gene_names(path)
        if official_genes != genes:
            raise ValueError("Official GeneFlow gene order differs from Full GeneFlowV2")
        config = module.official_model_config(arguments, len(genes))
        model = resolve_loader(spec)(path, config, device)
    if int(model.img_channels) != 4 or int(model.img_size) != 256:
        raise ValueError("RNA-control v1 requires every method to generate 4x256x256")
    metadata = {
        "method": spec.key,
        "display_name": spec.display_name,
        "checkpoint_path": str(path),
        "checkpoint_sha256": file_sha256(path),
        "authentication": authentication,
        "guidance_scale": spec.guidance_scale,
        "gene_count": len(genes),
        "img_channels": int(model.img_channels),
        "img_size": int(model.img_size),
    }
    return model, genes, metadata
