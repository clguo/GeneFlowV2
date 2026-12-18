"""Frozen train-only full-gene category centroids and directional metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .common import CATEGORIES, cosine_similarity_rows, read_json, smooth_l1_rows


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def train_category_centroids(
    panel: Mapping[str, Any],
    genes: Sequence[str],
    gene_mean: np.ndarray,
    gene_std: np.ndarray,
) -> np.ndarray:
    """Compute five references from outer-train true RNA only."""

    import anndata as ad

    split = read_json(panel["split_manifest_path"])
    adata = ad.read_h5ad(Path(panel["adata_path"]), backed="r")
    obs_ids = set(str(value) for value in adata.obs_names)
    train_ids = [str(value) for value in split["train_cell_ids"] if str(value) in obs_ids]
    view = adata[train_ids, list(genes)].to_memory()
    labels = np.asarray(view.obs[panel["cell_type_key"]].astype(str), dtype=object)
    expression = dense_float32(view.X)
    standardized = (expression - gene_mean[None]) / gene_std[None]
    centroids = []
    for category in CATEGORIES:
        selected = standardized[labels == category]
        if len(selected) < 100:
            raise ValueError(f"too few outer-train cells for {category}: {len(selected)}")
        centroids.append(selected.mean(axis=0, dtype=np.float64))
    result = np.asarray(centroids, dtype=np.float32)
    if result.shape != (len(CATEGORIES), len(genes)) or not np.isfinite(result).all():
        raise ValueError("invalid train-only category centroids")
    return result


def centroid_distance_matrix(
    predictions: np.ndarray, centroids: np.ndarray
) -> np.ndarray:
    pred = np.asarray(predictions, dtype=np.float64)
    refs = np.asarray(centroids, dtype=np.float64)
    absolute = np.abs(pred[:, None, :] - refs[None, :, :])
    return np.mean(
        np.where(absolute < 1.0, 0.5 * absolute**2, absolute - 0.5), axis=2
    )


def paired_margin(
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    target_a: np.ndarray,
    target_b: np.ndarray,
) -> float:
    """Positive means A/B predictions align with their designated targets."""

    own = smooth_l1_rows(
        np.stack((prediction_a, prediction_b)), np.stack((target_a, target_b))
    ).sum()
    swapped = smooth_l1_rows(
        np.stack((prediction_a, prediction_b)), np.stack((target_b, target_a))
    ).sum()
    return float(0.5 * (swapped - own))


def direction_cosine(
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    target_a: np.ndarray,
    target_b: np.ndarray,
) -> float:
    value = cosine_similarity_rows(
        (prediction_b - prediction_a)[None], (target_b - target_a)[None]
    )
    return float(value[0])
