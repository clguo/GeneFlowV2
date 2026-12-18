#!/usr/bin/env python3
"""Validate and fingerprint the sharded HEST contract consumed by GeneFlowV4."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.hest_dataset import HestShardedPairDataset
from src.spatial_split import load_split_manifest


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    split_path = (args.split_manifest or root / "split_manifest_seed42.json").resolve()
    dataset = HestShardedPairDataset(root)
    try:
        split = load_split_manifest(split_path, dataset.cell_ids)
        if split["manifest_sha256"] != dataset.data_provenance["split_manifest_sha256"]:
            raise ValueError("Split differs from the completed HEST overlap audit")
        train = list(split["train_cell_ids"])
        val = list(split["val_cell_ids"])
        buffer_ids = list(split["buffer_dropped_cell_ids"])
        if len(train) + len(val) + len(buffer_ids) != len(dataset):
            raise ValueError("Train, validation and buffer do not account for the dataset")
        sample_ids = []
        for values in (train, val):
            for index in sorted({0, len(values) // 2, len(values) - 1}):
                sample_ids.append(str(values[index]))
        sampled = []
        for cell_id in sample_ids:
            item = dataset[dataset._row_by_id[cell_id]]
            expression = item["gene_expr"]
            image = item["image"]
            if expression.shape != (377,) or not np.isfinite(expression).all():
                raise ValueError(f"Invalid RNA tensor for {cell_id}")
            if tuple(image.shape) != (3, 256, 256) or not bool(image.isfinite().all()):
                raise ValueError(f"Invalid image tensor for {cell_id}")
            sampled.append({
                "pair_id": cell_id,
                "nonzero_genes": int(np.count_nonzero(expression)),
                "rna_sum_after_log1p": float(expression.sum()),
                "image_min": float(image.min()),
                "image_max": float(image.max()),
            })
        checked_shards = set()
        for row_index, shard in enumerate(dataset._image_shards):
            shard = str(shard)
            if shard in checked_shards:
                continue
            item = dataset[row_index]
            if not np.isfinite(item["gene_expr"]).all() or not bool(item["image"].isfinite().all()):
                raise ValueError(f"Non-finite runtime read from shard {shard}")
            checked_shards.add(shard)
        result = {
            "status": "passed",
            "interface": "GeneFlowV4 HEST native sharded input v1",
            **dataset.data_provenance,
            "split_path": str(split_path),
            "split_strategy": split["strategy"],
            "split_scope": split.get("split_scope"),
            "train_pairs": len(train),
            "val_pairs": len(val),
            "buffer_pairs": len(buffer_ids),
            "overlap_audit_train_cells_with_val_overlap": split[
                "overlap_audit_train_cells_with_val_overlap"
            ],
            "runtime_checked_shards": len(checked_shards),
            "sampled_runtime_reads": sampled,
        }
        if args.output:
            write_json(args.output, result)
        print(json.dumps(result, indent=2))
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
