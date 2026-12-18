#!/usr/bin/env python3
"""Shared, offline C1 final-evaluation implementation.

This module never generates images.  It authenticates an existing full C1
seed-1000 corpus and recomputes the nine metrics used by the final table.
Method-specific entry points live in ``evaluate_geneflow.py`` and
``evaluate_geneflowv4.py``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import scipy
import tifffile
import torch
import torchvision
from scipy.stats import ks_2samp
from skimage import __version__ as skimage_version
from skimage.feature import graycomatrix, graycoprops
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EVAL_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval import evaluate_generated_he2rna_cycle as cycle  # noqa: E402
from eval.five_model_suite import (  # noqa: E402
    C1_SPLIT_SHA256,
    canonical_payload_sha256,
    cell_id_sha256,
    file_sha256,
)
from rectified import geneflowv4_evaluate_image_quality as image_quality  # noqa: E402
from src.generation_evaluation import (  # noqa: E402
    finite_summary,
    frechet_distance_from_features,
    paired_feature_cosine,
    paired_feature_l2,
)
from src.he2rna_validator import HE2RNA_VALIDATOR_FORMAT  # noqa: E402


GENERATION_SEED = 1000
EXPECTED_CELL_COUNT = 20_049
EXPECTED_GENERATION_BATCH_SIZES = (4,)
RETRIEVAL_POOL_SIZE = 32
RETRIEVAL_SEED = 1701
UNI2H_FOUNDATION_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
HE2RNA_LAST2_FINETUNED_SHA256 = "49c7baafb7b21239167c23647eb12bdb8f78e545e7141ebc6dc8c388f6cea116"
LEGACY_STAGE_CORE_SHA256 = "122f0d4445f0700382e3c6f57ed27a11379a7576302c70d6c41d1cba6379669b"
SPATIAL_ENERGY_ANGLES = (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0)

DEFAULT_UNI2H = PROJECT_ROOT / "pretrained/UNI2-h"
DEFAULT_HE2RNA = (
    PROJECT_ROOT
    / "h100_results/he2rna_uni2h_last2_spatial_nested_v1_seed1701"
    / "best_he2rna_validator.pt"
)
DEFAULT_SANITY = DEFAULT_HE2RNA.parent / "evaluator_sanity/robust_evaluator_sanity.json"
DEFAULT_ADATA = (
    PROJECT_ROOT
    / "processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE/adata.h5ad"
)
DEFAULT_SPLIT = PROJECT_ROOT / "h100_results/splits/c1_spatial_80_20_seed42.json"


@dataclass(frozen=True)
class EvaluationSpec:
    key: str
    display_name: str
    family: str
    cfg: float
    source_run: Path
    output_dir: Path
    expected_source_method: str
    expected_report_method: str | None
    expected_v4_variant: str | None


@dataclass(frozen=True)
class AuthenticatedCorpus:
    root: Path
    cell_ids: tuple[str, ...]
    generated_paths: tuple[Path, ...]
    generated_sha256: tuple[str, ...]
    real_paths: tuple[Path, ...]
    real_sha256: tuple[str, ...]
    generation_protocol: Mapping[str, Any]
    generation_complete: Mapping[str, Any]
    generation_protocol_file_sha256: str
    pairs_manifest_file_sha256: str


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-run", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--uni2h-model-path", default=str(DEFAULT_UNI2H))
    parser.add_argument("--he2rna-checkpoint", default=str(DEFAULT_HE2RNA))
    parser.add_argument("--evaluator-sanity", default=str(DEFAULT_SANITY))
    parser.add_argument("--adata", default=str(DEFAULT_ADATA))
    parser.add_argument("--split-manifest", default=str(DEFAULT_SPLIT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-batch-size", type=int, default=4)
    parser.add_argument("--rna-batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--save-embeddings", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("all", "image", "rna", "finalize"),
        default="all",
        help="Run everything, one expensive stage, or only combine completed stages.",
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permit overwriting a previously completed final evaluation.",
    )


def validate_runtime_arguments(args: argparse.Namespace) -> None:
    if args.image_batch_size < 1 or args.rna_batch_size < 1:
        raise ValueError("Batch sizes must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.device.startswith("cuda") and not torch.cuda.is_available() and not args.validate_only:
        raise RuntimeError("CUDA was requested but is not available")


def cfg_token(cfg: float) -> str:
    value = float(cfg)
    if not math.isfinite(value) or value < 0:
        raise ValueError("CFG must be a finite non-negative number")
    if value.is_integer():
        return str(int(value))
    text = format(value, ".12g")
    return text.replace("-", "m").replace(".", "p").replace("+", "")


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return json.load(handle)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields: list[str] = []
    observed: set[str] = set()
    for row in rows:
        for field in row:
            if field not in observed:
                fields.append(str(field))
                observed.add(str(field))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _require_sha256(value: Any, context: str) -> str:
    digest = str(value or "").lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"Missing or invalid SHA256 for {context}")
    return digest


def _verify_protocol_self_hash(protocol: Mapping[str, Any], path: Path) -> str:
    expected = _require_sha256(protocol.get("protocol_sha256"), str(path))
    unhashed = dict(protocol)
    unhashed.pop("protocol_sha256", None)
    actual = canonical_payload_sha256(unhashed)
    if actual != expected:
        raise ValueError(f"Generation protocol self-hash mismatch: {path}")
    return expected


def _isclose(observed: Any, expected: float) -> bool:
    try:
        return bool(np.isclose(float(observed), float(expected), rtol=0.0, atol=1e-12))
    except (TypeError, ValueError, OverflowError):
        return False


def authenticate_generation_corpus(
    spec: EvaluationSpec,
    split_manifest: Path,
    adata_path: Path,
) -> AuthenticatedCorpus:
    root = spec.source_run.resolve()
    if root == spec.output_dir.resolve():
        raise ValueError("Source run and final-evaluation output must be different directories")
    required = {
        "generation_protocol": root / "generation_protocol.json",
        "generation_complete": root / "generation_complete.json",
        "generation_batches": root / "generation_batches.csv",
        "cell_ids": root / "evaluation_cell_ids.json",
        "pairs": root / "pairs_manifest.csv",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Source generation is incomplete; missing: " + ", ".join(missing)
        )

    protocol = _read_json(required["generation_protocol"])
    completion = _read_json(required["generation_complete"])
    protocol_hash = _verify_protocol_self_hash(protocol, required["generation_protocol"])
    if completion.get("complete") is not True:
        raise ValueError(f"Generation is not marked complete: {root}")
    if completion.get("protocol_sha256") != protocol_hash:
        raise ValueError("Generation completion/protocol hash mismatch")
    if file_sha256(required["pairs"]) != _require_sha256(
        completion.get("pairs_manifest_sha256"), "generation completion/pairs manifest"
    ):
        raise ValueError("Completed pairs_manifest.csv has changed")
    if file_sha256(required["generation_batches"]) != _require_sha256(
        completion.get("generation_batches_sha256"), "generation completion/batches"
    ):
        raise ValueError("Completed generation_batches.csv has changed")

    expected_common = {
        "evaluation_utils_version": 2,
        "generation_seeds": [GENERATION_SEED],
        "solver": "dopri5",
        "generation_steps": 50,
        "metric_image_channels": "RGB channels 0:3 only",
        "stain_normalization": False,
        "save_aux": False,
    }
    observed_common = {key: protocol.get(key) for key in expected_common}
    if observed_common != expected_common:
        raise ValueError(
            f"Source generation protocol is not the frozen C1 protocol: {observed_common}"
        )
    try:
        generation_batch_size = int(protocol.get("generation_batch_size"))
    except (TypeError, ValueError, OverflowError):
        generation_batch_size = -1
    if generation_batch_size not in EXPECTED_GENERATION_BATCH_SIZES:
        raise ValueError(
            "Source generation protocol has an unaudited generation batch size: "
            f"{protocol.get('generation_batch_size')} (expected one of "
            f"{EXPECTED_GENERATION_BATCH_SIZES})"
        )
    if not _isclose(protocol.get("guidance_scale"), spec.cfg):
        raise ValueError(
            f"Requested CFG={spec.cfg:g}, source has CFG={protocol.get('guidance_scale')}"
        )
    if protocol.get("method") != spec.expected_source_method:
        raise ValueError(
            f"Wrong generator family: expected {spec.expected_source_method}, "
            f"observed {protocol.get('method')}"
        )
    if spec.expected_report_method is not None and protocol.get("report_method") != spec.expected_report_method:
        raise ValueError("Source run has the wrong GeneFlowV4 report_method")
    if spec.expected_v4_variant is not None and protocol.get("v4_variant") != spec.expected_v4_variant:
        raise ValueError("Source run is not the full GeneFlowV4 variant")
    if protocol.get("split_manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError("Source run does not use the frozen guarded C1 split")
    if int(protocol.get("evaluation_cell_count", -1)) != EXPECTED_CELL_COUNT:
        raise ValueError("Source run does not contain all 20,049 C1 validation cells")
    if int(protocol.get("full_validation_cell_count", -1)) != EXPECTED_CELL_COUNT:
        raise ValueError("Source protocol has an unexpected full-validation count")
    subset = protocol.get("subset_selection") or {}
    if int(subset.get("max_samples", 0)) != -1 or int(subset.get("selection_seed", -1)) != 42:
        raise ValueError("Source run is a subset rather than the complete frozen validation set")
    dopri5 = protocol.get("dopri5") or {}
    for field, expected in {"initial_dt": 0.01, "rtol": 0.001, "atol": 0.0001}.items():
        if not _isclose(dopri5.get(field), expected):
            raise ValueError(f"Unexpected DOPRI5 {field}: {dopri5.get(field)}")

    split = _read_json(split_manifest.resolve())
    if split.get("manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError("--split-manifest is not the frozen guarded C1 split")
    cell_ids_payload = _read_json(required["cell_ids"])
    if not isinstance(cell_ids_payload, list):
        raise ValueError("evaluation_cell_ids.json must contain a list")
    cell_ids = tuple(str(value) for value in cell_ids_payload)
    if len(cell_ids) != EXPECTED_CELL_COUNT or len(set(cell_ids)) != len(cell_ids):
        raise ValueError("Source cell IDs are incomplete or duplicated")
    split_ids = tuple(str(value) for value in split.get("val_cell_ids", ()))
    if cell_ids != split_ids:
        raise ValueError("Source cell order differs from the complete C1 validation split")
    if cell_id_sha256(cell_ids) != protocol.get("evaluation_cell_id_sha256"):
        raise ValueError("Source evaluation cell-ID hash mismatch")
    if int(completion.get("cell_count", -1)) != len(cell_ids):
        raise ValueError("Generation completion cell count mismatch")
    if int(completion.get("generation_seed_count", -1)) != 1:
        raise ValueError("Final evaluation requires exactly one generation seed")
    if int(completion.get("generated_rgb_count", -1)) != len(cell_ids):
        raise ValueError("Generation completion RGB count mismatch")
    if int(completion.get("generated_aux_count", -1)) != 0:
        raise ValueError("Final image metrics must use RGB-only generation output")

    protocol_adata_sha = protocol.get("adata_sha256")
    if protocol_adata_sha is not None and file_sha256(adata_path.resolve()) != _require_sha256(
        protocol_adata_sha, "generation protocol/AnnData"
    ):
        raise ValueError("--adata content differs from the source generation AnnData")

    with required["pairs"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(cell_ids):
        raise ValueError(f"pairs_manifest.csv has {len(rows)} rows, expected {len(cell_ids)}")
    rows_by_cell: dict[str, Mapping[str, str]] = {}
    expected_cells = set(cell_ids)
    generated_root = (root / "generated_rgb" / f"seed_{GENERATION_SEED}").resolve()
    observed_noise: set[tuple[int, str]] = set()
    observed_generated_paths: set[Path] = set()
    for row in rows:
        cell_id = str(row.get("cell_id", ""))
        if cell_id not in expected_cells or cell_id in rows_by_cell:
            raise ValueError(f"Unexpected or duplicated manifest cell: {cell_id!r}")
        if int(row.get("generation_seed", -1)) != GENERATION_SEED:
            raise ValueError(f"Wrong generation seed for cell {cell_id}")
        generated_path = Path(str(row.get("generated_rgb_path", ""))).resolve()
        try:
            generated_path.relative_to(generated_root)
        except ValueError as error:
            raise ValueError(f"Generated path escapes the authenticated run: {generated_path}") from error
        if generated_path in observed_generated_paths:
            raise ValueError(f"Duplicated generated path: {generated_path}")
        observed_generated_paths.add(generated_path)
        _require_sha256(row.get("generated_rgb_sha256"), f"generated image/{cell_id}")
        _require_sha256(row.get("real_image_sha256"), f"real image/{cell_id}")
        noise = (
            int(row.get("noise_seed", -1)),
            _require_sha256(row.get("noise_sha256"), f"latent/{cell_id}"),
        )
        if noise[0] < 0 or noise in observed_noise:
            raise ValueError(f"Invalid or duplicated latent for cell {cell_id}")
        observed_noise.add(noise)
        rows_by_cell[cell_id] = row
    if set(rows_by_cell) != expected_cells:
        raise ValueError("pairs_manifest.csv does not cover the complete C1 validation set")

    generated_paths: list[Path] = []
    generated_hashes: list[str] = []
    real_paths: list[Path] = []
    real_hashes: list[str] = []
    for cell_id in cell_ids:
        row = rows_by_cell[cell_id]
        generated_path = Path(str(row["generated_rgb_path"])).resolve()
        real_path = Path(str(row["real_image_path"])).resolve()
        if not generated_path.is_file():
            raise FileNotFoundError(generated_path)
        if not real_path.is_file():
            raise FileNotFoundError(real_path)
        generated_paths.append(generated_path)
        generated_hashes.append(str(row["generated_rgb_sha256"]).lower())
        real_paths.append(real_path)
        real_hashes.append(str(row["real_image_sha256"]).lower())

    return AuthenticatedCorpus(
        root=root,
        cell_ids=cell_ids,
        generated_paths=tuple(generated_paths),
        generated_sha256=tuple(generated_hashes),
        real_paths=tuple(real_paths),
        real_sha256=tuple(real_hashes),
        generation_protocol=protocol,
        generation_complete=completion,
        generation_protocol_file_sha256=file_sha256(required["generation_protocol"]),
        pairs_manifest_file_sha256=file_sha256(required["pairs"]),
    )


def _verify_image(path: Path, expected_sha256: str, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"{description} checksum mismatch: {path}")


def _glcm_energy(image: torch.Tensor) -> float:
    rgb = (
        image[:3]
        .detach()
        .cpu()
        .clamp(0, 1)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    matrix = graycomatrix(
        gray,
        distances=[1],
        angles=list(SPATIAL_ENERGY_ANGLES),
        levels=256,
        symmetric=True,
        normed=True,
    )
    return float(graycoprops(matrix, "energy").mean())


class ImagePairDataset(Dataset):
    def __init__(
        self,
        corpus: AuthenticatedCorpus,
        verify_hashes: bool,
        calculate_spatial_energy: bool,
    ) -> None:
        self.corpus = corpus
        self.verify_hashes = bool(verify_hashes)
        self.calculate_spatial_energy = bool(calculate_spatial_energy)

    def __len__(self) -> int:
        return len(self.corpus.cell_ids)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        generated_path = self.corpus.generated_paths[index]
        real_path = self.corpus.real_paths[index]
        if self.verify_hashes:
            _verify_image(
                generated_path,
                self.corpus.generated_sha256[index],
                "Generated RGB",
            )
            _verify_image(real_path, self.corpus.real_sha256[index], "Paired real TIFF")
        generated = cycle.load_generated_rgb(generated_path, 256)
        real_array = tifffile.imread(str(real_path))
        real = cycle.real_rgb_from_tiff(real_array, 256)
        result: dict[str, Any] = {
            "index": index,
            "real": real,
            "generated": generated,
        }
        if self.calculate_spatial_energy:
            result["real_spatial_energy"] = _glcm_energy(real)
            result["generated_spatial_energy"] = _glcm_energy(generated)
        return result


def _loader(dataset: Dataset, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def _allocate_features(current: np.ndarray, total: int) -> np.ndarray:
    if current.ndim != 2 or current.shape[1] < 1:
        raise ValueError(f"Unexpected feature shape: {current.shape}")
    return np.empty((total, current.shape[1]), dtype=np.float32)


def run_image_metrics(
    spec: EvaluationSpec,
    corpus: AuthenticatedCorpus,
    args: argparse.Namespace,
) -> Mapping[str, Any]:
    output = spec.output_dir
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    uni2h_weights = Path(args.uni2h_model_path).resolve() / "pytorch_model.bin"
    uni2h_weights_sha = file_sha256(uni2h_weights)
    if uni2h_weights_sha != UNI2H_FOUNDATION_SHA256:
        raise ValueError("Image FID/cosine require the frozen, unfine-tuned UNI2-h foundation weights")
    count = len(corpus.cell_ids)
    featdist = np.full(count, np.nan, dtype=np.float64)
    lpips_values = np.full(count, np.nan, dtype=np.float64)
    real_energy = np.full(count, np.nan, dtype=np.float64)
    generated_energy = np.full(count, np.nan, dtype=np.float64)
    real_inception: np.ndarray | None = None
    generated_inception: np.ndarray | None = None

    dataset = ImagePairDataset(corpus, verify_hashes=True, calculate_spatial_energy=True)
    loader = _loader(dataset, args.image_batch_size, args.num_workers, device)
    inception = image_quality.InceptionFeatureExtractor(device)
    lpips_metric = image_quality.LPIPSEvaluator(device, "alex")
    for batch in tqdm(loader, desc="Inception/LPIPS/spatial energy", unit="cell"):
        indices = batch["index"].numpy()
        real = batch["real"].to(device, non_blocking=True)
        generated = batch["generated"].to(device, non_blocking=True)
        real_features = inception(real).detach().float().cpu().numpy()
        generated_features = inception(generated).detach().float().cpu().numpy()
        if real_inception is None:
            real_inception = _allocate_features(real_features, count)
            generated_inception = _allocate_features(generated_features, count)
        real_inception[indices] = real_features
        assert generated_inception is not None
        generated_inception[indices] = generated_features
        featdist[indices] = paired_feature_l2(real_features, generated_features)
        lpips_values[indices] = lpips_metric(real, generated)
        real_energy[indices] = batch["real_spatial_energy"].numpy()
        generated_energy[indices] = batch["generated_spatial_energy"].numpy()
    del inception, lpips_metric, loader, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if real_inception is None or generated_inception is None:
        raise RuntimeError("Inception evaluation produced no features")
    inception_fid = float(
        frechet_distance_from_features(real_inception, generated_inception)
    )

    real_uni2h: np.ndarray | None = None
    generated_uni2h: np.ndarray | None = None
    uni2h_cosine = np.full(count, np.nan, dtype=np.float64)
    dataset = ImagePairDataset(corpus, verify_hashes=False, calculate_spatial_energy=False)
    loader = _loader(dataset, args.image_batch_size, args.num_workers, device)
    uni2h = image_quality.UNI2HFeatureExtractor(device, args.uni2h_model_path)
    for parameter in uni2h.model.parameters():
        parameter.requires_grad_(False)
    for batch in tqdm(loader, desc="UNI2-h image metrics", unit="cell"):
        indices = batch["index"].numpy()
        real = batch["real"].to(device, non_blocking=True)
        generated = batch["generated"].to(device, non_blocking=True)
        real_features = uni2h(real).detach().float().cpu().numpy()
        generated_features = uni2h(generated).detach().float().cpu().numpy()
        if real_uni2h is None:
            real_uni2h = _allocate_features(real_features, count)
            generated_uni2h = _allocate_features(generated_features, count)
        real_uni2h[indices] = real_features
        assert generated_uni2h is not None
        generated_uni2h[indices] = generated_features
        uni2h_cosine[indices] = paired_feature_cosine(real_features, generated_features)
    del uni2h, loader, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if real_uni2h is None or generated_uni2h is None:
        raise RuntimeError("UNI2-h evaluation produced no features")
    uni2h_fid = float(frechet_distance_from_features(real_uni2h, generated_uni2h))

    ks_result = ks_2samp(real_energy, generated_energy, alternative="two-sided", method="auto")
    spatial_energy_similarity = float(1.0 - float(ks_result.statistic))
    rows = [
        {
            "cell_id": corpus.cell_ids[index],
            "generation_seed": GENERATION_SEED,
            "inception_featdist_l2": float(featdist[index]),
            "uni2h_paired_cosine": float(uni2h_cosine[index]),
            "spatial_energy_real": float(real_energy[index]),
            "spatial_energy_generated": float(generated_energy[index]),
            "paired_lpips_to_real": float(lpips_values[index]),
        }
        for index in range(count)
    ]
    _write_csv(output / "image_per_cell_metrics.csv", rows)

    summary: dict[str, Any] = {
        "sample_count": count,
        "generation_seed": GENERATION_SEED,
        "inception_fid_global": inception_fid,
        "uni2h_fid_global": uni2h_fid,
        "uni2h_paired_cosine": finite_summary(uni2h_cosine),
        "spatial_energy_similarity_global": spatial_energy_similarity,
        "spatial_energy_ks_statistic": float(ks_result.statistic),
        "spatial_energy_ks_pvalue": float(ks_result.pvalue),
        "spatial_energy_real": finite_summary(real_energy),
        "spatial_energy_generated": finite_summary(generated_energy),
        "paired_lpips_to_real": finite_summary(lpips_values),
        "inception_featdist_l2": finite_summary(featdist),
        "source_generation_protocol_file_sha256": corpus.generation_protocol_file_sha256,
        "source_pairs_manifest_file_sha256": corpus.pairs_manifest_file_sha256,
        "uni2h_model_path": str(Path(args.uni2h_model_path).resolve()),
        "uni2h_weights_sha256": uni2h_weights_sha,
    }
    _write_json(output / "image_quality_summary.json", summary)

    artifacts = ["image_per_cell_metrics.csv", "image_quality_summary.json"]
    if args.save_embeddings:
        np.savez(
            output / "image_embeddings.npz",
            cell_ids=np.asarray(corpus.cell_ids),
            inception_real=real_inception,
            inception_generated=generated_inception,
            uni2h_real=real_uni2h,
            uni2h_generated=generated_uni2h,
        )
        artifacts.append("image_embeddings.npz")
    completion = {
        "complete": True,
        "stage": "image",
        "method_key": spec.key,
        "cfg": float(spec.cfg),
        "sample_count": count,
        "source_generation_protocol_file_sha256": corpus.generation_protocol_file_sha256,
        "finaleval_core_sha256": file_sha256(Path(__file__).resolve()),
        "image_metric_core_sha256": file_sha256(Path(image_quality.__file__).resolve()),
        "uni2h_model_path": summary["uni2h_model_path"],
        "uni2h_weights_sha256": summary["uni2h_weights_sha256"],
        "outputs": {
            name: {"sha256": file_sha256(output / name), "bytes": (output / name).stat().st_size}
            for name in artifacts
        },
    }
    _write_json(output / "image_metrics_complete.json", completion)
    del real_inception, generated_inception, real_uni2h, generated_uni2h
    gc.collect()
    return summary


class GeneratedHE2RNADataset(Dataset):
    def __init__(self, corpus: AuthenticatedCorpus, verify_hashes: bool = True) -> None:
        self.corpus = corpus
        self.verify_hashes = bool(verify_hashes)

    def __len__(self) -> int:
        return len(self.corpus.cell_ids)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        generated_path = self.corpus.generated_paths[index]
        real_path = self.corpus.real_paths[index]
        if self.verify_hashes:
            _verify_image(
                generated_path,
                self.corpus.generated_sha256[index],
                "Generated RGB",
            )
            _verify_image(real_path, self.corpus.real_sha256[index], "Paired real TIFF")
        real_array = tifffile.imread(str(real_path))
        mask = cycle.load_cell_mask(real_array, img_size=256, cell_mask_channel=-2)
        generated = cycle.load_generated_rgb(generated_path, 256)
        image = torch.cat((generated, mask), dim=0)
        return {"index": index, "images": image.unsqueeze(0)}


def _validate_he2rna_evaluator(
    checkpoint_path: Path,
    sanity_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, Mapping[str, Any], str]:
    for required in (checkpoint_path, sanity_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    model, checkpoint = cycle.load_he2rna_validator(str(checkpoint_path), device)
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unexpected H&E-to-RNA evaluator checkpoint format")
    config = checkpoint.get("model_config") or {}
    robust = (
        config.get("preprocessing_mode", "masked_full_patch") == "roi_crop"
        and float(config.get("context_fraction", 0.15)) == 0.0
    )
    if not robust:
        raise ValueError("Final evaluation requires the robust ROI-only H&E-to-RNA evaluator")
    sanity = _read_json(sanity_path)
    if sanity.get("all_quality_gates_pass") is not True:
        raise ValueError("H&E-to-RNA evaluator sanity quality gates did not pass")
    checkpoint_sha = file_sha256(checkpoint_path)
    if checkpoint_sha != HE2RNA_LAST2_FINETUNED_SHA256:
        raise ValueError("RNA-cycle metrics require the frozen last-two-blocks-fine-tuned evaluator")
    if sanity.get("eval_model_sha256") != checkpoint_sha:
        raise ValueError("Evaluator sanity report belongs to another checkpoint")
    if sanity.get("eval_model_config") != config:
        raise ValueError("Evaluator sanity configuration differs from checkpoint")
    if checkpoint.get("split_manifest_sha256") != C1_SPLIT_SHA256:
        raise ValueError("H&E-to-RNA evaluator was not trained with the authenticated C1 split")
    if checkpoint.get("training_variant") != "uni2h_last_2_blocks_v1":
        raise ValueError("H&E-to-RNA evaluator is not the last-two-UNI2-h-blocks fine-tuned variant")
    if config.get("backbone") != "uni2h" or config.get("freeze_backbone") is not False:
        raise ValueError("H&E-to-RNA checkpoint does not certify a fine-tuned UNI2-h backbone")
    return model, checkpoint, checkpoint_sha


def run_rna_metrics(
    spec: EvaluationSpec,
    corpus: AuthenticatedCorpus,
    args: argparse.Namespace,
) -> Mapping[str, Any]:
    output = spec.output_dir
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    checkpoint_path = Path(args.he2rna_checkpoint).resolve()
    sanity_path = Path(args.evaluator_sanity).resolve()
    adata_path = Path(args.adata).resolve()
    model, checkpoint, checkpoint_sha = _validate_he2rna_evaluator(
        checkpoint_path, sanity_path, device
    )
    gene_names = [str(value) for value in checkpoint["gene_names"]]
    gene_mean = checkpoint["gene_mean"].float().cpu().numpy().astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    targets, labels = cycle.load_targets(adata_path, corpus.cell_ids, gene_names)
    target_z = (targets - gene_mean[None]) / gene_std[None]

    dataset = GeneratedHE2RNADataset(corpus, verify_hashes=True)
    previous_view_order = cycle.VIEW_ORDER
    previous_model_views = cycle.MODEL_VIEWS
    previous_display_names = cycle.DISPLAY_NAMES
    cycle.VIEW_ORDER = (spec.key,)
    cycle.MODEL_VIEWS = (spec.key,)
    cycle.DISPLAY_NAMES = {spec.key: spec.display_name}
    try:
        predictions = cycle.infer_predictions(
            model,
            dataset,
            device=device,
            batch_size=args.rna_batch_size,
            num_workers=args.num_workers,
            use_amp=args.use_amp,
            num_genes=len(gene_names),
        )[spec.key]
        retrieval_plan = cycle.make_retrieval_plan(
            labels, RETRIEVAL_POOL_SIZE, RETRIEVAL_SEED
        )
        program_rng = np.random.default_rng(RETRIEVAL_SEED + 1)
        program_first = program_rng.integers(0, len(corpus.cell_ids), size=20_000)
        program_second = program_rng.integers(0, len(corpus.cell_ids), size=20_000)
        summary, gene_rows, program_rows, per_cell = cycle.evaluate_view(
            spec.key,
            predictions,
            target_z,
            targets,
            gene_mean,
            gene_std,
            gene_names,
            labels,
            retrieval_plan,
            (program_first, program_second),
        )
    finally:
        cycle.VIEW_ORDER = previous_view_order
        cycle.MODEL_VIEWS = previous_model_views
        cycle.DISPLAY_NAMES = previous_display_names
    del model, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _write_csv(output / "rna_cycle_summary.csv", [summary])
    _write_csv(output / "rna_per_gene_metrics.csv", gene_rows)
    _write_csv(output / "rna_program_metrics.csv", program_rows)
    per_cell_rows = [
        {
            "cell_id": corpus.cell_ids[index],
            "cell_type": labels[index],
            **{metric: float(values[index]) for metric, values in per_cell.items()},
        }
        for index in range(len(corpus.cell_ids))
    ]
    _write_csv(output / "rna_per_cell_metrics.csv", per_cell_rows)
    summary_payload = {
        "sample_count": len(corpus.cell_ids),
        "generation_seed": GENERATION_SEED,
        "view": spec.key,
        "summary": summary,
        "he2rna_checkpoint": str(checkpoint_path),
        "he2rna_checkpoint_sha256": checkpoint_sha,
        "evaluator_sanity": str(sanity_path),
        "evaluator_sanity_sha256": file_sha256(sanity_path),
        "gene_count": len(gene_names),
        "gene_names_sha256": hashlib.sha256("\n".join(gene_names).encode()).hexdigest(),
        "retrieval_pool_size": RETRIEVAL_POOL_SIZE,
        "retrieval_seed": RETRIEVAL_SEED,
        "training_variant": checkpoint.get("training_variant"),
        "best_epoch": checkpoint.get("best_epoch"),
        "model_config": checkpoint.get("model_config"),
        "uni2h_backbone_fine_tuned": True,
        "fine_tuned_backbone_blocks": 2,
        "source_generation_protocol_file_sha256": corpus.generation_protocol_file_sha256,
        "source_pairs_manifest_file_sha256": corpus.pairs_manifest_file_sha256,
    }
    _write_json(output / "rna_cycle_summary.json", summary_payload)
    artifacts = [
        "rna_cycle_summary.csv",
        "rna_cycle_summary.json",
        "rna_per_gene_metrics.csv",
        "rna_program_metrics.csv",
        "rna_per_cell_metrics.csv",
    ]
    if args.save_predictions:
        np.savez(
            output / "rna_predictions.npz",
            cell_ids=np.asarray(corpus.cell_ids),
            gene_names=np.asarray(gene_names),
            target_expression=targets.astype(np.float32),
            target_z=target_z.astype(np.float32),
            prediction_z=predictions.astype(np.float32),
        )
        artifacts.append("rna_predictions.npz")
    completion = {
        "complete": True,
        "stage": "rna",
        "method_key": spec.key,
        "cfg": float(spec.cfg),
        "sample_count": len(corpus.cell_ids),
        "source_generation_protocol_file_sha256": corpus.generation_protocol_file_sha256,
        "he2rna_checkpoint_sha256": checkpoint_sha,
        "finaleval_core_sha256": file_sha256(Path(__file__).resolve()),
        "rna_metric_core_sha256": file_sha256(Path(cycle.__file__).resolve()),
        "evaluator_sanity_sha256": file_sha256(sanity_path),
        "adata_sha256": file_sha256(adata_path),
        "use_amp": bool(args.use_amp and device.type == "cuda"),
        "outputs": {
            name: {"sha256": file_sha256(output / name), "bytes": (output / name).stat().st_size}
            for name in artifacts
        },
    }
    _write_json(output / "rna_metrics_complete.json", completion)
    return summary_payload


def _authenticate_stage_marker(
    output: Path,
    marker_name: str,
    expected_source_sha: str,
    spec: EvaluationSpec,
) -> Mapping[str, Any]:
    marker = _read_json(output / marker_name)
    if marker.get("complete") is not True:
        raise ValueError(f"Incomplete stage marker: {output / marker_name}")
    if marker.get("source_generation_protocol_file_sha256") != expected_source_sha:
        raise ValueError(f"Stage marker belongs to a different generated corpus: {marker_name}")
    if marker.get("method_key") != spec.key or not _isclose(marker.get("cfg"), spec.cfg):
        raise ValueError(f"Stage marker belongs to a different method/CFG: {marker_name}")
    if marker.get("finaleval_core_sha256") not in {file_sha256(Path(__file__).resolve()), LEGACY_STAGE_CORE_SHA256}:
        raise ValueError(f"Stage used a different finaleval implementation: {marker_name}")
    outputs = marker.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise ValueError(f"Stage marker has no authenticated outputs: {marker_name}")
    for name, metadata in outputs.items():
        path = output / str(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = _require_sha256(
            (metadata or {}).get("sha256"), f"{marker_name}/{name}"
        )
        if file_sha256(path) != expected:
            raise ValueError(f"Completed stage artifact changed: {path}")
    return marker


METRIC_DEFINITIONS: tuple[tuple[str, str, str], ...] = (
    (
        "inception_fid",
        "down",
        "Global Frechet distance between real and generated legacy Inception-v3 FC-2048 features.",
    ),
    (
        "uni2h_fid",
        "down",
        "Global Frechet distance between real and generated UNI2-h embeddings.",
    ),
    (
        "uni2h_cosine",
        "up",
        "Mean paired real/generated cosine similarity in UNI2-h embedding space.",
    ),
    (
        "spatial_energy",
        "up",
        "One minus the global two-sample KS statistic between per-image GLCM-energy distributions; distance 1, four radian angles, symmetric normalized GLCM.",
    ),
    (
        "lpips",
        "down",
        "Mean paired LPIPS-Alex distance from generated RGB to its paired real RGB.",
    ),
    (
        "featdist",
        "down",
        "Mean paired Euclidean distance in legacy Inception-v3 FC-2048 feature space.",
    ),
    (
        "smooth_l1_pair_accuracy",
        "up",
        "Fraction where mean gene-balanced Smooth-L1 distance from predicted standardized RNA to the true target is lower than to one deterministic global derangement; exact ties receive one half.",
    ),
    (
        "mrr_at_32",
        "up",
        "Mean reciprocal rank of the matched standardized RNA among deterministic candidate pools of at most 32.",
    ),
    (
        "gene_pearson",
        "up",
        "Macro mean of per-gene Pearson correlations across cells between predicted and true standardized RNA.",
    ),
)


def finalize_metrics(
    spec: EvaluationSpec,
    corpus: AuthenticatedCorpus,
    entrypoint: Path,
) -> Mapping[str, Any]:
    output = spec.output_dir
    image_marker = _authenticate_stage_marker(
        output, "image_metrics_complete.json", corpus.generation_protocol_file_sha256, spec
    )
    rna_marker = _authenticate_stage_marker(
        output, "rna_metrics_complete.json", corpus.generation_protocol_file_sha256, spec
    )
    if image_marker.get("image_metric_core_sha256") != file_sha256(Path(image_quality.__file__).resolve()):
        raise ValueError("Image stage used a different image-metric implementation")
    if rna_marker.get("rna_metric_core_sha256") != file_sha256(Path(cycle.__file__).resolve()):
        raise ValueError("RNA stage used a different RNA-metric implementation")
    if image_marker.get("uni2h_weights_sha256") != UNI2H_FOUNDATION_SHA256:
        raise ValueError("Image stage did not use the frozen unfine-tuned UNI2-h weights")
    if rna_marker.get("he2rna_checkpoint_sha256") != HE2RNA_LAST2_FINETUNED_SHA256:
        raise ValueError("RNA stage did not use the frozen fine-tuned H&E-to-RNA evaluator")
    image_summary = _read_json(output / "image_quality_summary.json")
    rna_payload = _read_json(output / "rna_cycle_summary.json")
    rna_summary = rna_payload.get("summary") or {}
    if int(image_summary.get("sample_count", -1)) != EXPECTED_CELL_COUNT:
        raise ValueError("Image summary does not cover the full C1 validation set")
    if int(rna_payload.get("sample_count", -1)) != EXPECTED_CELL_COUNT:
        raise ValueError("RNA summary does not cover the full C1 validation set")

    values = {
        "inception_fid": float(image_summary["inception_fid_global"]),
        "uni2h_fid": float(image_summary["uni2h_fid_global"]),
        "uni2h_cosine": float(image_summary["uni2h_paired_cosine"]["mean"]),
        "spatial_energy": float(image_summary["spatial_energy_similarity_global"]),
        "lpips": float(image_summary["paired_lpips_to_real"]["mean"]),
        "featdist": float(image_summary["inception_featdist_l2"]["mean"]),
        "smooth_l1_pair_accuracy": float(
            rna_summary["global_smooth_l1_pair_accuracy"]
        ),
        "mrr_at_32": float(rna_summary["global_retrieval_mrr"]),
        "gene_pearson": float(rna_summary["mean_gene_pearson"]),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"Final metrics contain non-finite values: {values}")

    row = {
        "method": spec.display_name,
        "family": spec.family,
        "cfg": float(spec.cfg),
        "generation_seed": GENERATION_SEED,
        "sample_count": EXPECTED_CELL_COUNT,
        **values,
    }
    _write_csv(output / "final_metrics.csv", [row])
    final_payload = {
        **row,
        "metrics": {
            name: {
                "value": values[name],
                "direction": direction,
                "definition": definition,
            }
            for name, direction, definition in METRIC_DEFINITIONS
        },
        "rna_audit": {
            "finite_gene_pearson_count": int(
                rna_summary["finite_gene_pearson_count"]
            ),
            "mrr_candidate_count_mean": float(
                rna_summary["global_retrieval_candidate_count_mean"]
            ),
            "retrieval_seed": RETRIEVAL_SEED,
        },
    }
    _write_json(output / "final_metrics.json", final_payload)

    latex_values = (
        f"{values['inception_fid']:.2f}",
        f"{values['uni2h_fid']:.2f}",
        f"{values['uni2h_cosine']:.3f}",
        f"{values['spatial_energy']:.3f}",
        f"{values['lpips']:.3f}",
        f"{values['featdist']:.2f}",
        f"{values['smooth_l1_pair_accuracy']:.3f}",
        f"{values['mrr_at_32']:.3f}",
        f"{values['gene_pearson']:.3f}",
    )
    latex_path = output / "final_metrics_row.tex"
    temporary = latex_path.with_suffix(".tex.tmp")
    with temporary.open("w") as handle:
        handle.write(spec.display_name.replace("_", r"\_") + " & ")
        handle.write(" & ".join(latex_values))
        handle.write(r" \\" + "\n")
    temporary.replace(latex_path)

    implementation_files = {
        "entrypoint": entrypoint.resolve(),
        "shared_finaleval": Path(__file__).resolve(),
        "image_metric_core": Path(image_quality.__file__).resolve(),
        "rna_metric_core": Path(cycle.__file__).resolve(),
    }
    protocol: dict[str, Any] = {
        "evaluation": "c1_finaleval_nine_metrics_v2",
        "method_key": spec.key,
        "method_display_name": spec.display_name,
        "generator_family": spec.family,
        "guidance_scale": float(spec.cfg),
        "generation_seed": GENERATION_SEED,
        "cell_count": EXPECTED_CELL_COUNT,
        "source_run": str(corpus.root),
        "source_generation_protocol_file_sha256": corpus.generation_protocol_file_sha256,
        "source_pairs_manifest_file_sha256": corpus.pairs_manifest_file_sha256,
        "split_manifest_sha256": C1_SPLIT_SHA256,
        "metric_order": [name for name, _, _ in METRIC_DEFINITIONS],
        "metric_definitions": {
            name: {"direction": direction, "definition": definition}
            for name, direction, definition in METRIC_DEFINITIONS
        },
        "spatial_energy_protocol": {
            "feature": "skimage.feature.graycoprops(GLCM, 'energy') averaged over angles",
            "grayscale": "OpenCV RGB-to-gray on lossless uint8 RGB",
            "distance_pixels": [1],
            "angles_radians": list(SPATIAL_ENERGY_ANGLES),
            "levels": 256,
            "symmetric": True,
            "normed": True,
            "comparison": "1 - global two-sample Kolmogorov-Smirnov statistic",
            "legacy_correction": "Uses radians and one global comparison; does not batch-average.",
        },
        "rna_protocol": {
            "checkpoint": str(rna_payload["he2rna_checkpoint"]),
            "checkpoint_sha256": str(rna_payload["he2rna_checkpoint_sha256"]),
            "retrieval_pool_size": RETRIEVAL_POOL_SIZE,
            "retrieval_seed": RETRIEVAL_SEED,
            "target_space": "282-gene checkpoint-standardized AnnData.X",
            "generated_input": "generated RGB plus paired-real target-cell mask",
            "use_amp": bool(rna_marker["use_amp"]),
            "uni2h_backbone": "last two blocks fine-tuned for H&E-to-RNA",
            "training_variant": str(rna_payload["training_variant"]),
            "best_epoch": int(rna_payload["best_epoch"]),
        },
        "image_model_protocol": {
            "inception": "torchvision Inception-v3 IMAGENET1K_V1, FC replaced by identity",
            "lpips": "LPIPS-Alex, paired generated-to-real RGB",
            "uni2h_backbone": "original frozen foundation model; no fine-tuning",
            "uni2h_model_path": str(image_marker["uni2h_model_path"]),
            "uni2h_weights_sha256": str(image_marker["uni2h_weights_sha256"]),
        },
        "implementation_sha256": {
            name: file_sha256(path) for name, path in implementation_files.items()
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_image": skimage_version,
            "opencv": cv2.__version__,
            "cuda": torch.version.cuda,
        },
    }
    protocol["protocol_sha256"] = canonical_payload_sha256(protocol)
    _write_json(output / "evaluation_protocol.json", protocol)

    final_files = (
        "final_metrics.csv",
        "final_metrics.json",
        "final_metrics_row.tex",
        "evaluation_protocol.json",
        "image_metrics_complete.json",
        "rna_metrics_complete.json",
    )
    completion = {
        "complete": True,
        "evaluation": protocol["evaluation"],
        "protocol_sha256": protocol["protocol_sha256"],
        "method": spec.key,
        "cfg": float(spec.cfg),
        "sample_count": EXPECTED_CELL_COUNT,
        "outputs": {
            name: {"sha256": file_sha256(output / name), "bytes": (output / name).stat().st_size}
            for name in final_files
        },
    }
    _write_json(output / "evaluation_complete.json", completion)
    return final_payload


def run_final_evaluation(
    spec: EvaluationSpec,
    args: argparse.Namespace,
    entrypoint: Path,
) -> None:
    validate_runtime_arguments(args)
    split_manifest = Path(args.split_manifest).resolve()
    adata_path = Path(args.adata).resolve()
    required_files = [split_manifest, adata_path]
    if args.validate_only or args.stage in {"all", "image"}:
        required_files.append(Path(args.uni2h_model_path).resolve() / "pytorch_model.bin")
    if args.validate_only or args.stage in {"all", "rna"}:
        required_files.extend([
            Path(args.he2rna_checkpoint).resolve(),
            Path(args.evaluator_sanity).resolve(),
        ])
    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(required)
    corpus = authenticate_generation_corpus(spec, split_manifest, adata_path)
    print(
        f"Authenticated {spec.display_name}: {len(corpus.cell_ids)} cells, "
        f"CFG={spec.cfg:g}, seed={GENERATION_SEED}\nSource: {corpus.root}\nOutput: {spec.output_dir}"
    )
    if args.validate_only:
        if file_sha256(Path(args.uni2h_model_path).resolve() / "pytorch_model.bin") != UNI2H_FOUNDATION_SHA256:
            raise ValueError("Validation failed: image metrics UNI2-h is not the unfine-tuned foundation checkpoint")
        if file_sha256(Path(args.he2rna_checkpoint).resolve()) != HE2RNA_LAST2_FINETUNED_SHA256:
            raise ValueError("Validation failed: RNA-cycle evaluator is not the fine-tuned last-two-blocks checkpoint")
        print("Validation only: no metrics were computed and no files were written.")
        return
    completed = spec.output_dir / "evaluation_complete.json"
    if completed.exists() and not args.overwrite:
        raise FileExistsError(
            f"Final evaluation already complete: {completed}; pass --overwrite to recompute"
        )
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    if completed.exists():
        completed.replace(spec.output_dir / "evaluation_complete.invalidated.json")
    if args.stage in {"all", "image"}:
        run_image_metrics(spec, corpus, args)
    if args.stage in {"all", "rna"}:
        run_rna_metrics(spec, corpus, args)
    if args.stage in {"all", "finalize"}:
        payload = finalize_metrics(spec, corpus, entrypoint)
        print(json.dumps(_json_safe(payload), indent=2, sort_keys=True))
        print(f"Completed final evaluation: {spec.output_dir}")
