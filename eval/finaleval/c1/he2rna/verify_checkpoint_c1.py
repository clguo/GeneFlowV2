#!/usr/bin/env python3
"""Verify a completed C1 UNI2-h evaluator before it can be selected."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import torch


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
ADATA = PROJECT / "processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE/adata.h5ad"
OUTER_SHA256 = "408703b437c75d504f9d5c50702c9f8240ebe02906e19a05715531a7545e4d20"
INNER_SHA256 = "35356e9d09dcba3bdcf56a704d9b038ef66795c90027757f46013b26fd87f212"
CATEGORIES = (
    "Endothelial cells",
    "Epithelial/Keratinocytes",
    "Fibroblasts/Stromal cells",
    "Macrophages/Myeloid cells",
    "Melanoma cells",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("format") != "geneflow_roi_he2rna_validator_v1":
        raise ValueError("Unexpected evaluator checkpoint format")
    if checkpoint.get("split_manifest_sha256") != OUTER_SHA256:
        raise ValueError("Evaluator is not tied to the C1 generation/evaluation outer split")
    if checkpoint.get("selection_split_manifest_sha256") != INNER_SHA256:
        raise ValueError("Evaluator is not tied to the audited C1 inner split")
    if checkpoint.get("outer_test_evaluated_during_selection") is not False:
        raise ValueError("Outer test was not kept out of model selection")
    if checkpoint.get("independent_test_role") not in {"outer_spatial_holdout", "outer_spatial_holdout_evaluated_once_after_selection"}:
        raise ValueError("Outer test role is not independent post-selection evaluation")
    if checkpoint.get("split_counts", {}).get("independent_outer_test") != 20049:
        raise ValueError("Checkpoint outer-test count is not C1's 20,049 cells")

    data = ad.read_h5ad(ADATA, backed="r")
    try:
        genes = list(map(str, data.var_names))
    finally:
        data.file.close()
    if list(map(str, checkpoint.get("gene_names", []))) != genes or len(genes) != 282:
        raise ValueError("Checkpoint gene order does not exactly match C1's 282-gene panel")

    config = checkpoint.get("model_config", {})
    if config.get("backbone_name", config.get("backbone")) != "uni2h":
        raise ValueError("Checkpoint backbone is not UNI2-h")
    if config.get("preprocessing_mode") != "roi_crop" or float(config.get("context_fraction", -1)) != 0.0:
        raise ValueError("Checkpoint is not the shortcut-resistant ROI evaluator")
    training = checkpoint.get("training", {})
    variant = str(checkpoint.get("training_variant", ""))
    category_readout = checkpoint.get("independent_test_metrics", {}).get("category_readout")
    if "category_aware" in variant:
        if training.get("effective_fit_categories") != list(CATEGORIES):
            raise ValueError("Category-aware checkpoint does not use C1's exact five-class ontology")
        if training.get("excluded_dataset_categories") != []:
            raise ValueError("Category-aware checkpoint excluded a C1 class")
        confusion = category_readout.get("confusion_matrix") if category_readout else None
        if not isinstance(confusion, list) or len(confusion) != 5 or any(len(row) != 5 for row in confusion):
            raise ValueError("Category-aware checkpoint lacks a valid C1 five-class outer audit")

    report = {
        "passed": True,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "training_variant": variant,
        "gene_count": len(genes),
        "outer_test_count": 20049,
        "outer_test_used_for_model_selection": False,
        "outer_split_manifest_sha256": OUTER_SHA256,
        "inner_split_manifest_sha256": INNER_SHA256,
        "c1_categories": list(CATEGORIES),
        "independent_test_metrics": checkpoint.get("independent_test_metrics"),
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
