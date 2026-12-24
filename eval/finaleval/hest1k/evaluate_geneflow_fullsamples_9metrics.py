#!/usr/bin/env python3
"""Evaluate the completed full-sample HEST-1k GeneFlow validation corpus.

This is the final nine-metric adapter for the 1,048,973-pair, 377-gene
full-sample dataset and its 207,072-cell guarded validation split.  It scores
the already generated seed-1000 / CFG=2 / Euler-50 RGB corpus; it never
generates or changes images.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import scipy
import torch
import torchvision
from PIL import Image
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval/hest1k"
DATASET = PROJECT / "HEST1K/paired_377_fullsamples_v2"
SOURCE = PROJECT / "HEST1K/geneflow_full_validation_cfg2_seed1000_euler50"
OUTPUT = (
    HERE
    / "results/geneflow_fullsamples"
    / "seed_1000_euler50_cfg2_9metrics"
)
SPLIT = DATASET / "split_manifest_seed42.json"
VAL_ROWS = DATASET / "splits/val.parquet"
ADATA = DATASET / "rna.h5ad"
GENES = DATASET / "genes.txt"
UNI2H = PROJECT / "pretrained/UNI2-h"
READOUT_ROOT = DATASET / "newrnacontrol/results/evaluator"
NEW_RNA_CONTROL = DATASET / "newrnacontrol"

CELL_COUNT = 207_072
GENE_COUNT = 377
GENERATION_SEED = 1000
RETRIEVAL_POOL_SIZE = 32
RETRIEVAL_SEED = 1701
INCEPTION_DIM = 2048
UNI2H_DIM = 1536
SPLIT_MANIFEST_SHA256 = (
    "50da82ec5ec57132d570ae23cd59003b8d8fa920577586e9b62e7e73037fbf7d"
)
SPLIT_FILE_SHA256 = (
    "2f6cd820ac3af8551a8c0c12011e789fc6b6d462bc4164c557868ae066c1a87d"
)
VAL_PARQUET_SHA256 = (
    "51629c98e3c40dc0998b534239b97cf4f1f9acb76a3d8df266946918c998d8eb"
)
GENE_FILE_SHA256 = (
    "b2e0f5dc867b9c57005ab5768bc36155090938a141e9a1660a09d027b320be98"
)
UNI2H_WEIGHTS_SHA256 = (
    "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
)
EVALUATION_ID = "hest1k_fullsamples_geneflow_nine_metrics_v1_top5_at_32"

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(NEW_RNA_CONTROL) not in sys.path:
    sys.path.insert(0, str(NEW_RNA_CONTROL))

from eval import evaluate_generated_he2rna_cycle as cycle  # noqa: E402
from eval.finaleval.c1 import finaleval_core as core  # noqa: E402
from rectified import geneflowv2_evaluate_image_quality as image_quality  # noqa: E402
from src.generation_evaluation import (  # noqa: E402
    finite_summary,
    frechet_distance_from_features,
    paired_feature_cosine,
    paired_feature_l2,
)
from model_runtime import load_expression  # noqa: E402
from readout_runtime import load_readout, predict  # noqa: E402


def file_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return json.load(handle)


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_csv(path: Path, fieldnames: Sequence[str], rows: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def require_sha256(value: Any, context: str) -> str:
    digest = str(value or "").lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"Missing or invalid SHA256 for {context}")
    return digest


def authenticate_source() -> tuple[pd.DataFrame, dict[str, str]]:
    required = {
        "generation_protocol": SOURCE / "generation_protocol.json",
        "generation_complete": SOURCE / "generation_complete.json",
        "generation_progress": SOURCE / "generation_progress.json",
        "pairs_manifest": SOURCE / "pairs_manifest.csv",
        "split": SPLIT,
        "val_rows": VAL_ROWS,
        "genes": GENES,
        "adata": ADATA,
    }
    for path in required.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if file_sha256(SPLIT) != SPLIT_FILE_SHA256:
        raise ValueError("Full-sample HEST split file bytes changed")
    if file_sha256(VAL_ROWS) != VAL_PARQUET_SHA256:
        raise ValueError("Full-sample HEST validation parquet changed")
    if file_sha256(GENES) != GENE_FILE_SHA256:
        raise ValueError("Full-sample HEST gene vocabulary changed")

    split = read_json(SPLIT)
    if split.get("manifest_sha256") != SPLIT_MANIFEST_SHA256:
        raise ValueError("Unexpected full-sample HEST split payload")
    expected_split = {
        "strategy": "spatial_contiguous_holdout_with_guard_band",
        "split_scope": "per_sample_guarded_spatial",
        "dataset_cell_count": 1_048_973,
        "val_count": CELL_COUNT,
        "overlap_audit_train_cells_with_val_overlap": 0,
    }
    observed_split = {key: split.get(key) for key in expected_split}
    if observed_split != expected_split:
        raise ValueError(f"Full-sample HEST split contract changed: {observed_split}")
    cell_ids = [str(value) for value in split.get("val_cell_ids", ())]
    if len(cell_ids) != CELL_COUNT or len(set(cell_ids)) != CELL_COUNT:
        raise ValueError("Full-sample validation IDs are incomplete or duplicated")

    protocol = read_json(required["generation_protocol"])
    completion = read_json(required["generation_complete"])
    progress = read_json(required["generation_progress"])
    protocol_self_hash = require_sha256(
        protocol.get("protocol_sha256"), "generation protocol self hash"
    )
    unhashed_protocol = dict(protocol)
    unhashed_protocol.pop("protocol_sha256", None)
    if canonical_sha256(unhashed_protocol) != protocol_self_hash:
        raise ValueError("Generation protocol self hash changed")
    protocol_file_sha = file_sha256(required["generation_protocol"])
    pairs_file_sha = file_sha256(required["pairs_manifest"])
    if completion.get("status") != "complete":
        raise ValueError("Full-sample validation generation is not marked complete")
    if completion.get("generation_protocol_sha256") != protocol_file_sha:
        raise ValueError("Generation completion/protocol file hash mismatch")
    if completion.get("pairs_manifest_sha256") != pairs_file_sha:
        raise ValueError("Generation completion/pairs manifest hash mismatch")
    if int(completion.get("generated_cell_count", -1)) != CELL_COUNT:
        raise ValueError("Generation completion has the wrong cell count")
    expected_progress = {
        "status": "complete",
        "validation_count": CELL_COUNT,
        "completed_png_count": CELL_COUNT,
        "remaining_png_count": 0,
        "completion_fraction": 1.0,
    }
    if progress != expected_progress:
        raise ValueError(f"Generation progress is not complete: {progress}")
    expected_protocol = {
        "method": "GeneFlow",
        "architecture": "original_RNAtoHnEModel",
        "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
        "split_strategy": "spatial_contiguous_holdout_with_guard_band",
        "split_overlap_audit_train_cells_with_val_overlap": 0,
        "full_validation_cell_count": CELL_COUNT,
        "generation_seed": GENERATION_SEED,
        "solver": "fixed-step Euler",
        "generation_steps": 50,
        "generation_batch_size": 8,
        "guidance_scale": 2.0,
        "image_storage": "lossless RGB uint8 PNG after clipping generated float32 values to [0,1]",
    }
    observed_protocol = {key: protocol.get(key) for key in expected_protocol}
    if observed_protocol != expected_protocol:
        raise ValueError(
            "Source is not the completed seed-1000 / CFG=2 / Euler-50 corpus: "
            f"{observed_protocol}"
        )
    expected_cell_hash = require_sha256(
        completion.get("validation_cell_id_sha256"), "validation cell IDs"
    )
    if protocol.get("validation_cell_id_sha256") != expected_cell_hash:
        raise ValueError("Generation protocol/completion cell-ID hash mismatch")

    with required["pairs_manifest"].open(newline="") as handle:
        generation_rows = list(csv.DictReader(handle))
    if len(generation_rows) != CELL_COUNT:
        raise ValueError("Generation pairs manifest has the wrong row count")
    manifest_ids = [str(row.get("cell_id", "")) for row in generation_rows]
    if manifest_ids != cell_ids:
        raise ValueError("Generation manifest order differs from the frozen split")
    generated_root = (SOURCE / "generated_rgb" / f"seed_{GENERATION_SEED}").resolve()
    expected_names: set[str] = set()
    generated_paths: list[str] = []
    for row in generation_rows:
        if int(row.get("generation_seed", -1)) != GENERATION_SEED:
            raise ValueError(f"Wrong generation seed for {row.get('cell_id')}")
        path = Path(str(row.get("output_path", ""))).resolve()
        try:
            relative = path.relative_to(generated_root)
        except ValueError as error:
            raise ValueError(f"Generated path escapes source run: {path}") from error
        if len(relative.parts) != 1 or path.suffix.lower() != ".png":
            raise ValueError(f"Unexpected generated path layout: {path}")
        if relative.name in expected_names:
            raise ValueError(f"Duplicated generated path: {path}")
        expected_names.add(relative.name)
        generated_paths.append(str(path))
    actual_names = {
        entry.name
        for entry in os.scandir(generated_root)
        if entry.is_file() and entry.name.endswith(".png")
    }
    if actual_names != expected_names:
        raise ValueError(
            "Generated PNG directory differs from the completed manifest: "
            f"missing={len(expected_names - actual_names)}, "
            f"extra={len(actual_names - expected_names)}"
        )

    frame = pd.read_parquet(
        VAL_ROWS,
        columns=[
            "pair_id",
            "sample_id",
            "organ",
            "organ_id",
            "rna_row",
            "image_shard",
            "shard_row",
            "image_sha256",
        ],
    )
    if len(frame) != CELL_COUNT or not frame.pair_id.is_unique:
        raise ValueError("Validation parquet is incomplete or duplicated")
    frame = frame.set_index("pair_id", drop=False).loc[cell_ids].reset_index(drop=True)
    if frame.pair_id.astype(str).tolist() != cell_ids:
        raise ValueError("Failed to align validation parquet to generation order")
    frame["generated_path"] = generated_paths
    for shard in set(frame.image_shard.astype(str)):
        if not (DATASET / shard).is_file():
            raise FileNotFoundError(DATASET / shard)

    source_hashes = {
        "generation_protocol_file_sha256": protocol_file_sha,
        "generation_protocol_payload_sha256": protocol_self_hash,
        "generation_complete_file_sha256": file_sha256(required["generation_complete"]),
        "generation_progress_file_sha256": file_sha256(required["generation_progress"]),
        "pairs_manifest_file_sha256": pairs_file_sha,
        "split_file_sha256": SPLIT_FILE_SHA256,
        "val_parquet_sha256": VAL_PARQUET_SHA256,
        "adata_sha256": file_sha256(ADATA),
        "gene_file_sha256": GENE_FILE_SHA256,
    }
    return frame, source_hashes


class HESTFullsamplePairs(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        calculate_spatial_energy: bool,
        authenticate_pixels: bool,
        max_open_shards: int = 4,
    ) -> None:
        self.cell_ids = frame.pair_id.astype(str).tolist()
        self.generated_paths = frame.generated_path.astype(str).tolist()
        self.image_shards = frame.image_shard.astype(str).tolist()
        self.shard_rows = frame.shard_row.astype(int).tolist()
        self.real_sha256 = frame.image_sha256.astype(str).tolist()
        self.calculate_spatial_energy = bool(calculate_spatial_energy)
        self.authenticate_pixels = bool(authenticate_pixels)
        self.max_open_shards = int(max_open_shards)
        self._files: OrderedDict[str, h5py.File] = OrderedDict()
        self._pid = os.getpid()

    def __len__(self) -> int:
        return len(self.cell_ids)

    def _open(self, relative_path: str) -> h5py.File:
        if os.getpid() != self._pid:
            self.close()
            self._pid = os.getpid()
        if relative_path not in self._files:
            while len(self._files) >= self.max_open_shards:
                self._files.popitem(last=False)[1].close()
            self._files[relative_path] = h5py.File(DATASET / relative_path, "r")
        self._files.move_to_end(relative_path)
        return self._files[relative_path]

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        generated_path = Path(self.generated_paths[index])
        blob = generated_path.read_bytes()
        generated_sha256 = hashlib.sha256(blob).hexdigest() if self.authenticate_pixels else ""
        with Image.open(io.BytesIO(blob)) as image:
            image.load()
            if image.mode != "RGB" or image.size != (256, 256):
                raise ValueError(
                    f"Expected lossless 256x256 RGB PNG, got {image.mode}/{image.size}: "
                    f"{generated_path}"
                )
            generated_array = np.asarray(image, dtype=np.uint8).copy()

        handle = self._open(self.image_shards[index])
        shard_row = self.shard_rows[index]
        if str(handle["pair_id"].asstr()[shard_row]) != self.cell_ids[index]:
            raise ValueError(f"Real-image shard pair mismatch for {self.cell_ids[index]}")
        real_array = np.asarray(handle["images"][shard_row])
        if real_array.shape != (256, 256, 3) or real_array.dtype != np.uint8:
            raise ValueError(f"Invalid real RGB patch for {self.cell_ids[index]}")
        if self.authenticate_pixels:
            observed_real_sha = hashlib.sha256(real_array.tobytes()).hexdigest()
            if observed_real_sha != self.real_sha256[index]:
                raise ValueError(f"Real-image checksum mismatch for {self.cell_ids[index]}")

        generated = torch.from_numpy(generated_array).permute(2, 0, 1).float().div_(255.0)
        real = torch.from_numpy(real_array.copy()).permute(2, 0, 1).float().div_(255.0)
        result: dict[str, Any] = {
            "index": index,
            "real": real,
            "generated": generated,
            "generated_sha256": generated_sha256,
        }
        if self.calculate_spatial_energy:
            result["real_spatial_energy"] = core._glcm_energy(real)
            result["generated_spatial_energy"] = core._glcm_energy(generated)
        return result

    def close(self) -> None:
        for handle in self._files.values():
            handle.close()
        self._files.clear()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_files"] = OrderedDict()
        return state

    def __del__(self) -> None:
        if hasattr(self, "_files"):
            self.close()


def loader(
    dataset: Dataset, batch_size: int, workers: int, device: torch.device
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def open_feature_array(path: Path, rows: int, columns: int) -> np.memmap:
    path.unlink(missing_ok=True)
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(rows, columns)
    )


def image_rows(
    frame: pd.DataFrame,
    generated_hashes: Sequence[str],
    featdist: np.ndarray,
    uni2h_cosine: np.ndarray,
    real_energy: np.ndarray,
    generated_energy: np.ndarray,
    lpips_values: np.ndarray,
) -> Any:
    for index, row in enumerate(frame.itertuples(index=False)):
        yield {
            "cell_id": str(row.pair_id),
            "sample_id": str(row.sample_id),
            "organ": str(row.organ),
            "generation_seed": GENERATION_SEED,
            "generated_png_sha256": generated_hashes[index],
            "inception_featdist_l2": float(featdist[index]),
            "uni2h_paired_cosine": float(uni2h_cosine[index]),
            "spatial_energy_real": float(real_energy[index]),
            "spatial_energy_generated": float(generated_energy[index]),
            "paired_lpips_to_real": float(lpips_values[index]),
        }


def run_image_metrics(
    frame: pd.DataFrame,
    source_hashes: Mapping[str, str],
    args: argparse.Namespace,
) -> Mapping[str, Any]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    weights_path = UNI2H / "pytorch_model.bin"
    if file_sha256(weights_path) != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")
    count = len(frame)
    featdist = np.full(count, np.nan, dtype=np.float64)
    lpips_values = np.full(count, np.nan, dtype=np.float64)
    real_energy = np.full(count, np.nan, dtype=np.float64)
    generated_energy = np.full(count, np.nan, dtype=np.float64)
    generated_hashes = [""] * count

    real_inception_path = OUTPUT / ".inception_real.partial.npy"
    generated_inception_path = OUTPUT / ".inception_generated.partial.npy"
    real_inception = open_feature_array(real_inception_path, count, INCEPTION_DIM)
    generated_inception = open_feature_array(
        generated_inception_path, count, INCEPTION_DIM
    )
    dataset = HESTFullsamplePairs(
        frame, calculate_spatial_energy=True, authenticate_pixels=True
    )
    current_loader = loader(dataset, args.image_batch_size, args.num_workers, device)
    inception = image_quality.InceptionFeatureExtractor(device)
    lpips_metric = image_quality.LPIPSEvaluator(device, "alex")
    for batch in tqdm(
        current_loader, desc="Inception/LPIPS/spatial energy", unit="batch"
    ):
        indices = batch["index"].numpy()
        real = batch["real"].to(device, non_blocking=True)
        generated = batch["generated"].to(device, non_blocking=True)
        real_features = inception(real).detach().float().cpu().numpy()
        generated_features = inception(generated).detach().float().cpu().numpy()
        if real_features.shape[1] != INCEPTION_DIM:
            raise ValueError(f"Unexpected Inception feature shape: {real_features.shape}")
        real_inception[indices] = real_features
        generated_inception[indices] = generated_features
        featdist[indices] = paired_feature_l2(real_features, generated_features)
        lpips_values[indices] = lpips_metric(real, generated)
        real_energy[indices] = batch["real_spatial_energy"].numpy()
        generated_energy[indices] = batch["generated_spatial_energy"].numpy()
        for offset, index in enumerate(indices):
            generated_hashes[int(index)] = str(batch["generated_sha256"][offset])
    del inception, lpips_metric, current_loader, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    real_inception.flush()
    generated_inception.flush()
    inception_fid = float(
        frechet_distance_from_features(real_inception, generated_inception)
    )

    real_uni2h_path = OUTPUT / ".uni2h_real.partial.npy"
    generated_uni2h_partial = OUTPUT / ".uni2h_generated.partial.npy"
    generated_uni2h_path = OUTPUT / "uni2h_generated_features.npy"
    generated_uni2h_path.unlink(missing_ok=True)
    real_uni2h = open_feature_array(real_uni2h_path, count, UNI2H_DIM)
    generated_uni2h = open_feature_array(generated_uni2h_partial, count, UNI2H_DIM)
    uni2h_cosine = np.full(count, np.nan, dtype=np.float64)
    dataset = HESTFullsamplePairs(
        frame, calculate_spatial_energy=False, authenticate_pixels=False
    )
    current_loader = loader(dataset, args.image_batch_size, args.num_workers, device)
    uni2h = image_quality.UNI2HFeatureExtractor(device, str(UNI2H))
    for parameter in uni2h.model.parameters():
        parameter.requires_grad_(False)
    for batch in tqdm(current_loader, desc="UNI2-h image/RNA features", unit="batch"):
        indices = batch["index"].numpy()
        real = batch["real"].to(device, non_blocking=True)
        generated = batch["generated"].to(device, non_blocking=True)
        real_features = uni2h(real).detach().float().cpu().numpy()
        generated_features = uni2h(generated).detach().float().cpu().numpy()
        if real_features.shape[1] != UNI2H_DIM:
            raise ValueError(f"Unexpected UNI2-h feature shape: {real_features.shape}")
        real_uni2h[indices] = real_features
        generated_uni2h[indices] = generated_features
        uni2h_cosine[indices] = paired_feature_cosine(
            real_features, generated_features
        )
    del uni2h, current_loader, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    real_uni2h.flush()
    generated_uni2h.flush()
    uni2h_fid = float(frechet_distance_from_features(real_uni2h, generated_uni2h))

    if not all(generated_hashes):
        raise ValueError("At least one generated PNG was not authenticated")
    finite_arrays = (
        featdist,
        lpips_values,
        real_energy,
        generated_energy,
        uni2h_cosine,
    )
    if not all(np.isfinite(values).all() for values in finite_arrays):
        raise ValueError("Image metric stage produced non-finite values")
    ks_result = ks_2samp(
        real_energy, generated_energy, alternative="two-sided", method="auto"
    )
    spatial_energy = float(1.0 - float(ks_result.statistic))

    image_fields = (
        "cell_id",
        "sample_id",
        "organ",
        "generation_seed",
        "generated_png_sha256",
        "inception_featdist_l2",
        "uni2h_paired_cosine",
        "spatial_energy_real",
        "spatial_energy_generated",
        "paired_lpips_to_real",
    )
    atomic_csv(
        OUTPUT / "image_per_cell_metrics.csv",
        image_fields,
        image_rows(
            frame,
            generated_hashes,
            featdist,
            uni2h_cosine,
            real_energy,
            generated_energy,
            lpips_values,
        ),
    )
    generated_manifest_fields = ("cell_id", "generated_path", "sha256")
    atomic_csv(
        OUTPUT / "authenticated_generated_pngs.csv",
        generated_manifest_fields,
        (
            {
                "cell_id": str(frame.at[index, "pair_id"]),
                "generated_path": str(frame.at[index, "generated_path"]),
                "sha256": generated_hashes[index],
            }
            for index in range(count)
        ),
    )

    summary = {
        "sample_count": count,
        "generation_seed": GENERATION_SEED,
        "inception_fid_global": inception_fid,
        "uni2h_fid_global": uni2h_fid,
        "spatial_energy_similarity_global": spatial_energy,
        "spatial_energy_ks_statistic": float(ks_result.statistic),
        "spatial_energy_ks_pvalue": float(ks_result.pvalue),
        "uni2h_paired_cosine": finite_summary(uni2h_cosine),
        "paired_lpips_to_real": finite_summary(lpips_values),
        "inception_featdist_l2": finite_summary(featdist),
        "spatial_energy_real": finite_summary(real_energy),
        "spatial_energy_generated": finite_summary(generated_energy),
        "uni2h_model_path": str(UNI2H),
        "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
        "source_generation_protocol_file_sha256": source_hashes[
            "generation_protocol_file_sha256"
        ],
        "source_pairs_manifest_file_sha256": source_hashes[
            "pairs_manifest_file_sha256"
        ],
    }
    atomic_json(OUTPUT / "image_quality_summary.json", summary)

    del real_inception, generated_inception, real_uni2h, generated_uni2h
    gc.collect()
    os.replace(generated_uni2h_partial, generated_uni2h_path)
    real_inception_path.unlink(missing_ok=True)
    generated_inception_path.unlink(missing_ok=True)
    real_uni2h_path.unlink(missing_ok=True)

    artifacts = (
        "image_per_cell_metrics.csv",
        "authenticated_generated_pngs.csv",
        "image_quality_summary.json",
        "uni2h_generated_features.npy",
    )
    marker = {
        "complete": True,
        "stage": "image",
        "evaluation": EVALUATION_ID,
        "sample_count": count,
        "source_generation_protocol_file_sha256": source_hashes[
            "generation_protocol_file_sha256"
        ],
        "source_pairs_manifest_file_sha256": source_hashes[
            "pairs_manifest_file_sha256"
        ],
        "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
        "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
        "implementation_sha256": file_sha256(Path(__file__)),
        "outputs": {
            name: {
                "sha256": file_sha256(OUTPUT / name),
                "bytes": (OUTPUT / name).stat().st_size,
            }
            for name in artifacts
        },
    }
    atomic_json(OUTPUT / "image_metrics_complete.json", marker)
    return summary


def verify_marker(
    name: str, source_hashes: Mapping[str, str], *, verify_outputs: bool = True
) -> Mapping[str, Any]:
    marker = read_json(OUTPUT / name)
    if marker.get("complete") is not True:
        raise ValueError(f"Incomplete stage marker: {OUTPUT / name}")
    if marker.get("evaluation") != EVALUATION_ID:
        raise ValueError(f"Stage marker belongs to another evaluation: {name}")
    if int(marker.get("sample_count", -1)) != CELL_COUNT:
        raise ValueError(f"Stage marker has the wrong sample count: {name}")
    if marker.get("source_generation_protocol_file_sha256") != source_hashes[
        "generation_protocol_file_sha256"
    ]:
        raise ValueError(f"Stage marker belongs to another generated corpus: {name}")
    if marker.get("source_pairs_manifest_file_sha256") != source_hashes[
        "pairs_manifest_file_sha256"
    ]:
        raise ValueError(f"Stage marker belongs to another pairs manifest: {name}")
    if marker.get("split_manifest_sha256") != SPLIT_MANIFEST_SHA256:
        raise ValueError(f"Stage marker belongs to another split: {name}")
    if verify_outputs:
        outputs = marker.get("outputs") or {}
        if not outputs:
            raise ValueError(f"Stage marker has no outputs: {name}")
        for artifact, metadata in outputs.items():
            path = OUTPUT / str(artifact)
            if not path.is_file():
                raise FileNotFoundError(path)
            if file_sha256(path) != require_sha256(
                (metadata or {}).get("sha256"), f"{name}/{artifact}"
            ):
                raise ValueError(f"Completed stage artifact changed: {path}")
    return marker


def column_pearson(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    left = np.asarray(prediction, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)
    denominator = np.sqrt(np.sum(left * left, axis=0) * np.sum(right * right, axis=0))
    return np.divide(
        np.sum(left * right, axis=0),
        denominator,
        out=np.full_like(denominator, np.nan),
        where=denominator > 0,
    )


def run_rna_metrics(
    frame: pd.DataFrame,
    source_hashes: Mapping[str, str],
) -> Mapping[str, Any]:
    image_marker = verify_marker("image_metrics_complete.json", source_hashes)
    if image_marker.get("uni2h_weights_sha256") != UNI2H_WEIGHTS_SHA256:
        raise ValueError("Image stage used another UNI2-h foundation checkpoint")
    readout = load_readout(READOUT_ROOT)
    if len(readout["gene_names"]) != GENE_COUNT:
        raise ValueError("RNA readout has the wrong gene count")
    genes = GENES.read_text().splitlines()
    if genes != readout["gene_names"]:
        raise ValueError("RNA readout gene order differs from full-sample HEST")

    feature_path = OUTPUT / "uni2h_generated_features.npy"
    generated_features = np.load(feature_path, mmap_mode="r")
    if generated_features.shape != (CELL_COUNT, UNI2H_DIM):
        raise ValueError(f"Unexpected generated UNI2-h feature shape: {generated_features.shape}")
    prediction_z = predict(generated_features, readout)
    target_expression, target_genes = load_expression(
        frame.rna_row.astype(int).tolist()
    )
    if target_genes != genes:
        raise ValueError("RNA target gene order differs from the readout")
    target_z = (
        (target_expression - readout["gene_mean"][None])
        / readout["gene_std"][None]
    ).astype(np.float32)
    if prediction_z.shape != target_z.shape or prediction_z.shape != (
        CELL_COUNT,
        GENE_COUNT,
    ):
        raise ValueError("RNA predictions and targets have unexpected shapes")
    if not np.isfinite(prediction_z).all() or not np.isfinite(target_z).all():
        raise ValueError("RNA predictions or targets contain non-finite values")

    labels = frame.organ.astype(str).tolist()
    retrieval_plan = cycle.make_retrieval_plan(
        labels, RETRIEVAL_POOL_SIZE, RETRIEVAL_SEED
    )
    retrieval = cycle.retrieval_metrics(
        prediction_z, target_z, retrieval_plan.global_blocks
    )
    gene_pearson = column_pearson(prediction_z, target_z)
    finite = gene_pearson[np.isfinite(gene_pearson)]
    if len(finite) != GENE_COUNT:
        raise ValueError(
            f"Expected {GENE_COUNT} finite gene correlations, observed {len(finite)}"
        )
    summary = {
        "sample_count": CELL_COUNT,
        "generation_seed": GENERATION_SEED,
        "global_retrieval_top5": float(retrieval["top5"]),
        "global_retrieval_top5_percent": 100.0 * float(retrieval["top5"]),
        "global_retrieval_mrr": float(retrieval["mrr"]),
        "global_retrieval_top1": float(retrieval["top1"]),
        "global_retrieval_evaluated_count": int(retrieval["evaluated_count"]),
        "global_retrieval_candidate_count_mean": float(
            retrieval["mean_candidate_count"]
        ),
        "mean_gene_pearson": float(finite.mean()),
        "median_gene_pearson": float(np.median(finite)),
        "finite_gene_pearson_count": int(len(finite)),
        "gene_count": GENE_COUNT,
        "retrieval_pool_size": RETRIEVAL_POOL_SIZE,
        "retrieval_seed": RETRIEVAL_SEED,
        "readout_checkpoint": readout["checkpoint_path"],
        "readout_checkpoint_sha256": readout["checkpoint_sha256"],
        "readout_training_protocol_sha256": readout[
            "training_protocol_sha256"
        ],
        "readout_audit_metrics_sha256": readout["audit_metrics_sha256"],
        "readout_outer_test_audit": readout["audit_metrics"],
        "readout_claim_boundary": (
            "frozen full-patch UNI2-h plus outer-train-only ridge head; "
            "not end-to-end fine-tuning"
        ),
        "target_space": "377-gene fit-set-standardized log-normalized RNA",
        "source_generation_protocol_file_sha256": source_hashes[
            "generation_protocol_file_sha256"
        ],
        "source_pairs_manifest_file_sha256": source_hashes[
            "pairs_manifest_file_sha256"
        ],
    }
    atomic_json(OUTPUT / "rna_cycle_summary.json", summary)
    atomic_csv(
        OUTPUT / "rna_per_gene_metrics.csv",
        ("gene", "gene_pearson"),
        (
            {"gene": gene, "gene_pearson": float(gene_pearson[index])}
            for index, gene in enumerate(genes)
        ),
    )
    artifacts = ("rna_cycle_summary.json", "rna_per_gene_metrics.csv")
    marker = {
        "complete": True,
        "stage": "rna",
        "evaluation": EVALUATION_ID,
        "sample_count": CELL_COUNT,
        "source_generation_protocol_file_sha256": source_hashes[
            "generation_protocol_file_sha256"
        ],
        "source_pairs_manifest_file_sha256": source_hashes[
            "pairs_manifest_file_sha256"
        ],
        "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
        "uni2h_feature_archive_sha256": image_marker["outputs"][
            "uni2h_generated_features.npy"
        ]["sha256"],
        "readout_checkpoint_sha256": readout["checkpoint_sha256"],
        "implementation_sha256": file_sha256(Path(__file__)),
        "outputs": {
            name: {
                "sha256": file_sha256(OUTPUT / name),
                "bytes": (OUTPUT / name).stat().st_size,
            }
            for name in artifacts
        },
    }
    atomic_json(OUTPUT / "rna_metrics_complete.json", marker)
    del generated_features, prediction_z, target_expression, target_z
    gc.collect()
    return summary


METRICS = (
    (
        "inception_fid",
        "down",
        "Global Frechet distance between real and generated legacy Inception-v3 FC-2048 features.",
    ),
    (
        "uni2h_fid",
        "down",
        "Global Frechet distance between real and generated frozen UNI2-h embeddings.",
    ),
    (
        "spatial_energy",
        "up",
        "One minus the global two-sample KS statistic between real and generated per-image four-angle GLCM-energy distributions.",
    ),
    (
        "uni2h_cosine",
        "up",
        "Mean paired real/generated cosine similarity in frozen UNI2-h embedding space.",
    ),
    (
        "lpips",
        "down",
        "Mean paired LPIPS-Alex distance from generated RGB to matched real RGB.",
    ),
    (
        "featdist",
        "down",
        "Mean paired Euclidean distance in legacy Inception-v3 FC-2048 feature space.",
    ),
    (
        "top5_at_32_percent",
        "up",
        "Percentage of matched RNA targets ranked in the top five within deterministic global candidate pools of at most 32.",
    ),
    (
        "mrr_at_32",
        "up",
        "Mean reciprocal rank of the matched RNA target within deterministic global candidate pools of at most 32.",
    ),
    (
        "gene_pearson",
        "up",
        "Macro mean of per-gene Pearson correlations across validation cells between predicted and matched standardized RNA.",
    ),
)


def finalize(source_hashes: Mapping[str, str]) -> Mapping[str, Any]:
    image_marker = verify_marker("image_metrics_complete.json", source_hashes)
    rna_marker = verify_marker("rna_metrics_complete.json", source_hashes)
    image_summary = read_json(OUTPUT / "image_quality_summary.json")
    rna_summary = read_json(OUTPUT / "rna_cycle_summary.json")
    if int(image_summary.get("sample_count", -1)) != CELL_COUNT:
        raise ValueError("Image summary does not cover the full validation set")
    if int(rna_summary.get("sample_count", -1)) != CELL_COUNT:
        raise ValueError("RNA summary does not cover the full validation set")
    values = {
        "inception_fid": float(image_summary["inception_fid_global"]),
        "uni2h_fid": float(image_summary["uni2h_fid_global"]),
        "spatial_energy": float(
            image_summary["spatial_energy_similarity_global"]
        ),
        "uni2h_cosine": float(image_summary["uni2h_paired_cosine"]["mean"]),
        "lpips": float(image_summary["paired_lpips_to_real"]["mean"]),
        "featdist": float(image_summary["inception_featdist_l2"]["mean"]),
        "top5_at_32_percent": float(
            rna_summary["global_retrieval_top5_percent"]
        ),
        "mrr_at_32": float(rna_summary["global_retrieval_mrr"]),
        "gene_pearson": float(rna_summary["mean_gene_pearson"]),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"Final metrics contain non-finite values: {values}")
    row = {
        "method": "GeneFlow (HEST-1k full-sample)",
        "family": "GeneFlow",
        "cfg": 2.0,
        "generation_seed": GENERATION_SEED,
        "sample_count": CELL_COUNT,
        **values,
    }
    atomic_csv(OUTPUT / "final_metrics.csv", tuple(row), (row,))
    payload = {
        **row,
        "metrics": {
            name: {
                "value": values[name],
                "direction": direction,
                "definition": definition,
            }
            for name, direction, definition in METRICS
        },
        "rna_audit": {
            "top5_at_32_fraction": float(
                rna_summary["global_retrieval_top5"]
            ),
            "top5_at_32_percent": values["top5_at_32_percent"],
            "finite_gene_pearson_count": int(
                rna_summary["finite_gene_pearson_count"]
            ),
            "mrr_candidate_count_mean": float(
                rna_summary["global_retrieval_candidate_count_mean"]
            ),
            "retrieval_seed": RETRIEVAL_SEED,
            "readout_checkpoint_sha256": rna_summary[
                "readout_checkpoint_sha256"
            ],
            "readout_claim_boundary": rna_summary["readout_claim_boundary"],
        },
    }
    atomic_json(OUTPUT / "final_metrics.json", payload)
    latex_values = (
        f"{values['inception_fid']:.2f}",
        f"{values['uni2h_fid']:.2f}",
        f"{values['spatial_energy']:.3f}",
        f"{values['uni2h_cosine']:.3f}",
        f"{values['lpips']:.3f}",
        f"{values['featdist']:.2f}",
        f"{values['top5_at_32_percent']:.2f}",
        f"{values['mrr_at_32']:.3f}",
        f"{values['gene_pearson']:.3f}",
    )
    latex_path = OUTPUT / "final_metrics_row.tex"
    temporary_latex = latex_path.with_suffix(".tex.tmp")
    temporary_latex.write_text(
        "GeneFlow (HEST-1k full-sample) & "
        + " & ".join(latex_values)
        + r" \\"
        + "\n"
    )
    os.replace(temporary_latex, latex_path)

    protocol = {
        "evaluation": EVALUATION_ID,
        "dataset": "HEST-1k 377-gene full-sample paired dataset",
        "dataset_pair_count": 1_048_973,
        "validation_cell_count": CELL_COUNT,
        "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
        "split_strategy": "per-sample spatial contiguous holdout with guard band",
        "evaluation_scope": "within-slide spatial holdout; not unseen-patient or unseen-slide generalization",
        "generator": "GeneFlow original RNAtoHnEModel",
        "guidance_scale": 2.0,
        "cfg_limitation": (
            "The checkpoint was trained without condition dropout; CFG=2 uses "
            "an untrained zero-RNA null and is an experimental extrapolation."
        ),
        "generation_seed": GENERATION_SEED,
        "solver": "fixed-step Euler",
        "generation_steps": 50,
        "metric_order": [name for name, _, _ in METRICS],
        "metric_definitions": {
            name: {"direction": direction, "definition": definition}
            for name, direction, definition in METRICS
        },
        "image_protocol": {
            "inception": "torchvision Inception-v3 IMAGENET1K_V1, FC replaced by identity",
            "uni2h": "frozen foundation checkpoint",
            "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
            "lpips": "LPIPS-Alex",
            "spatial_energy": (
                "1 - global two-sample KS statistic for GLCM energy; distance 1, "
                "angles 0, pi/4, pi/2, 3pi/4, 256 levels, symmetric and normalized"
            ),
        },
        "rna_protocol": {
            "target_space": "377-gene fit-set-standardized log-normalized RNA",
            "generated_input": "complete generated 256x256 RGB patch",
            "readout": rna_summary["readout_checkpoint"],
            "readout_checkpoint_sha256": rna_summary[
                "readout_checkpoint_sha256"
            ],
            "readout_training_protocol_sha256": rna_summary[
                "readout_training_protocol_sha256"
            ],
            "readout_audit_metrics_sha256": rna_summary[
                "readout_audit_metrics_sha256"
            ],
            "readout_claim_boundary": rna_summary["readout_claim_boundary"],
            "retrieval_pool_size": RETRIEVAL_POOL_SIZE,
            "retrieval_seed": RETRIEVAL_SEED,
            "top5_storage": "percent in final table; fraction retained in rna_audit",
        },
        "source_artifact_sha256": dict(source_hashes),
        "stage_marker_sha256": {
            "image": file_sha256(OUTPUT / "image_metrics_complete.json"),
            "rna": file_sha256(OUTPUT / "rna_metrics_complete.json"),
        },
        "implementation_sha256": {
            "entrypoint": file_sha256(Path(__file__)),
            "image_metric_core": file_sha256(Path(image_quality.__file__)),
            "retrieval_metric_core": file_sha256(Path(cycle.__file__)),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cuda": torch.version.cuda,
        },
    }
    protocol["protocol_sha256"] = canonical_sha256(protocol)
    atomic_json(OUTPUT / "evaluation_protocol.json", protocol)
    final_artifacts = (
        "final_metrics.csv",
        "final_metrics.json",
        "final_metrics_row.tex",
        "evaluation_protocol.json",
        "image_metrics_complete.json",
        "rna_metrics_complete.json",
    )
    completion = {
        "complete": True,
        "evaluation": EVALUATION_ID,
        "sample_count": CELL_COUNT,
        "protocol_sha256": protocol["protocol_sha256"],
        "outputs": {
            name: {
                "sha256": file_sha256(OUTPUT / name),
                "bytes": (OUTPUT / name).stat().st_size,
            }
            for name in final_artifacts
        },
    }
    atomic_json(OUTPUT / "evaluation_complete.json", completion)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("all", "image", "rna", "finalize"), default="all"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.image_batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and workers non-negative")
    return args


def main() -> None:
    args = parse_args()
    frame, source_hashes = authenticate_source()
    readout = load_readout(READOUT_ROOT)
    if len(readout["gene_names"]) != GENE_COUNT:
        raise ValueError("Authenticated RNA readout has the wrong gene count")
    if args.validate_only:
        dataset = HESTFullsamplePairs(
            frame.iloc[[0, -1]].reset_index(drop=True),
            calculate_spatial_energy=False,
            authenticate_pixels=True,
        )
        for index in range(len(dataset)):
            sample = dataset[index]
            if sample["real"].shape != (3, 256, 256):
                raise ValueError("Real-image validation sample has the wrong shape")
            if sample["generated"].shape != (3, 256, 256):
                raise ValueError("Generated-image validation sample has the wrong shape")
        print(
            json.dumps(
                {
                    "status": "validated",
                    "source": str(SOURCE),
                    "output": str(OUTPUT),
                    "validation_cells": CELL_COUNT,
                    "dataset_pairs": 1_048_973,
                    "split_manifest_sha256": SPLIT_MANIFEST_SHA256,
                    "generation_protocol_file_sha256": source_hashes[
                        "generation_protocol_file_sha256"
                    ],
                    "pairs_manifest_file_sha256": source_hashes[
                        "pairs_manifest_file_sha256"
                    ],
                    "rna_readout_sha256": readout["checkpoint_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    complete_path = OUTPUT / "evaluation_complete.json"
    if complete_path.exists() and not args.overwrite:
        raise FileExistsError(f"Final evaluation already complete: {complete_path}")
    if args.stage in {"all", "image"}:
        image_marker = OUTPUT / "image_metrics_complete.json"
        if image_marker.exists() and not args.overwrite:
            verify_marker(image_marker.name, source_hashes)
            print(f"Reusing completed image metrics: {image_marker}")
        else:
            run_image_metrics(frame, source_hashes, args)
    if args.stage in {"all", "rna"}:
        rna_marker = OUTPUT / "rna_metrics_complete.json"
        if rna_marker.exists() and not args.overwrite:
            verify_marker(rna_marker.name, source_hashes)
            print(f"Reusing completed RNA metrics: {rna_marker}")
        else:
            run_rna_metrics(frame, source_hashes)
    if args.stage in {"all", "finalize"}:
        payload = finalize(source_hashes)
        print(json.dumps(json_safe(payload), indent=2, sort_keys=True))
        print(f"Completed final HEST-1k evaluation: {OUTPUT}")


if __name__ == "__main__":
    main()
