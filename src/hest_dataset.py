"""Validated sharded HEST data access for GeneFlow training."""

from collections import OrderedDict, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class HestShardedPairDataset(Dataset):
    """Read matched HEST RNA/images without densifying the merged AnnData."""

    def __init__(self, root, img_size=256, img_channels=3, max_open_shards=4):
        self.root = Path(root).resolve()
        self.img_size = int(img_size)
        self.img_channels = int(img_channels)
        self.max_open_shards = int(max_open_shards)
        if self.img_size != 256 or self.img_channels != 3:
            raise ValueError("Validated HEST shards require img_size=256 and img_channels=3")

        summary_path = self.root / "dataset_summary.json"
        audit_path = self.root / "splits" / "audit.json"
        if not summary_path.is_file() or not audit_path.is_file():
            raise FileNotFoundError("HEST dataset summary or split audit is missing")
        with summary_path.open() as handle:
            summary = json.load(handle)
        with audit_path.open() as handle:
            audit = json.load(handle)
        if summary.get("status") != "complete_validated":
            raise ValueError("HEST dataset has not completed full validation")
        if audit.get("status") != "passed":
            raise ValueError("HEST train/validation split audit has not passed")
        for key in (
            "train_val_pair_id_overlap",
            "train_val_identical_image_hashes",
            "train_cells_with_overlapping_val_crop_boxes",
        ):
            if int(audit.get(key, -1)) != 0:
                raise ValueError(f"HEST split audit failed: {key}={audit.get(key)!r}")

        gene_blob = (self.root / "genes.txt").read_bytes()
        self.gene_list = gene_blob.decode().splitlines()
        self.gene_sha256 = hashlib.sha256(gene_blob).hexdigest()
        if len(self.gene_list) != 377 or len(set(self.gene_list)) != 377:
            raise ValueError("HEST gene vocabulary must contain 377 unique genes")
        if self.gene_sha256 != summary.get("gene_file_sha256"):
            raise ValueError("HEST gene vocabulary checksum differs from dataset summary")

        manifest_path = self.root / str(summary.get("manifest", "manifest.parquet"))
        digest = hashlib.sha256()
        with manifest_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != audit.get("source_manifest_file_sha256"):
            raise ValueError("HEST manifest checksum differs from audited split source")
        self.rows = pd.read_parquet(
            manifest_path, columns=["pair_id", "image_shard", "shard_row"]
        )
        if len(self.rows) != int(summary.get("pairs", -1)):
            raise ValueError("HEST manifest length differs from dataset summary")
        if not self.rows.pair_id.is_unique:
            raise ValueError("HEST manifest contains duplicate pair IDs")
        self.cell_ids = self.rows.pair_id.astype(str).tolist()
        self._row_by_id = {cell_id: index for index, cell_id in enumerate(self.cell_ids)}
        self._image_shards = self.rows.image_shard.astype(str).to_numpy()
        self._shard_rows = self.rows.shard_row.to_numpy(dtype=np.int64)
        self._files = OrderedDict()
        self._pid = os.getpid()
        self.data_provenance = {
            "dataset_status": summary["status"],
            "dataset_pairs": len(self.rows),
            "gene_file_sha256": self.gene_sha256,
            "source_manifest_file_sha256": digest.hexdigest(),
            "split_manifest_sha256": audit["split_manifest_sha256"],
            "rna_transform": "log1p(10000 * raw_Q20_common377_counts / per_cell_common377_total)",
            "image_transform": "RGB uint8 / 255",
        }

    def __len__(self):
        return len(self.cell_ids)

    def shard_key(self, index):
        cell_id = str(self.cell_ids[index])
        return str(self._image_shards[self._row_by_id[cell_id]])

    def _open(self, relative_path):
        if os.getpid() != self._pid:
            self.close()
            self._pid = os.getpid()
        relative_path = str(relative_path)
        if relative_path not in self._files:
            while len(self._files) >= self.max_open_shards:
                self._files.popitem(last=False)[1].close()
            handle = h5py.File(self.root / relative_path, "r")
            if handle.attrs.get("gene_file_sha256") != self.gene_sha256:
                handle.close()
                raise ValueError(f"Gene checksum mismatch in HEST shard {relative_path}")
            shard_genes = [str(gene) for gene in handle["gene_names"].asstr()[:]]
            if shard_genes != self.gene_list:
                handle.close()
                raise ValueError(f"Gene order mismatch in HEST shard {relative_path}")
            self._files[relative_path] = handle
        self._files.move_to_end(relative_path)
        return self._files[relative_path]

    def __getitem__(self, index):
        cell_id = str(self.cell_ids[index])
        row_index = self._row_by_id[cell_id]
        handle = self._open(self._image_shards[row_index])
        shard_row = int(self._shard_rows[row_index])
        stored_id = str(handle["pair_id"].asstr()[shard_row])
        if stored_id != cell_id:
            raise ValueError(f"RNA/image pair mismatch: expected {cell_id}, found {stored_id}")
        image = handle["images"][shard_row]
        counts = handle["counts"][shard_row].astype(np.float32)
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError(f"Invalid image in HEST shard for {cell_id}: {image.shape}, {image.dtype}")
        total = float(counts.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"Invalid RNA library size for {cell_id}: {total}")
        expression = np.log1p(counts * (10000.0 / total)).astype(np.float32)
        return {
            "cell_id": cell_id,
            "gene_expr": expression,
            "gene_mask": np.ones(len(self.gene_list), dtype=np.float32),
            "image": torch.from_numpy(image.copy()).permute(2, 0, 1).float().div(255.0),
        }

    def close(self):
        for handle in self._files.values():
            handle.close()
        self._files.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_files"] = OrderedDict()
        return state

    def __del__(self):
        if hasattr(self, "_files"):
            self.close()


class ShardGroupedBatchSampler:
    """Shuffle pairs while keeping almost all consecutive reads in one shard."""

    def __init__(self, dataset, batch_size, shuffle, seed=42, drop_last=False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        grouped = defaultdict(list)
        for index in range(len(dataset)):
            grouped[dataset.shard_key(index)].append(index)
        self.groups = [indices for _, indices in sorted(grouped.items())]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = [indices.copy() for indices in self.groups]
        if self.shuffle:
            rng.shuffle(groups)
            for indices in groups:
                rng.shuffle(indices)
        pending = []
        for indices in groups:
            pending.extend(indices)
            while len(pending) >= self.batch_size:
                yield pending[: self.batch_size]
                del pending[: self.batch_size]
        if pending and not self.drop_last:
            yield pending

    def __len__(self):
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return math.ceil(len(self.dataset) / self.batch_size)
