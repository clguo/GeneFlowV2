"""Deterministic endpoint-disjoint nuisance matching for P1."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from eval.finaleval.p1.newrnacontrol.protocol import stable_priority



def robust_zscore(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    center = np.nanmedian(array, axis=0, keepdims=True)
    scale = 1.4826 * np.nanmedian(np.abs(array - center), axis=0, keepdims=True)
    fallback = np.nanstd(array, axis=0, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    result = (array - center) / scale
    if not np.isfinite(result).all():
        raise ValueError("nuisance covariates contain NaN/Inf")
    return result



def match_cross(
    first: Sequence[int],
    second: Sequence[int],
    nuisance: np.ndarray,
    count: int,
    *,
    ids: Sequence[str],
    selection_seed: int,
) -> list[tuple[int, int]]:
    """Greedy endpoint-disjoint matching over an expanding k-NN candidate graph."""
    from scipy.spatial import cKDTree

    left = np.asarray(first, dtype=np.int64)
    right = np.asarray(second, dtype=np.int64)
    if min(len(left), len(right)) < count:
        raise ValueError("quota exceeds remaining cells")
    tree = cKDTree(np.asarray(nuisance[right], dtype=np.float64))
    k = min(len(right), max(8, 2 * count))
    while True:
        distances, neighbors = tree.query(nuisance[left], k=k)
        if k == 1:
            distances = distances[:, None]
            neighbors = neighbors[:, None]
        edges = sorted(
            (
                float(distances[i, j]),
                stable_priority(selection_seed, "match", ids[int(left[i])], ids[int(right[neighbors[i, j]])]),
                int(left[i]),
                int(right[neighbors[i, j]]),
            )
            for i in range(len(left))
            for j in range(k)
        )
        used_left: set[int] = set()
        used_right: set[int] = set()
        matched: list[tuple[int, int]] = []
        for _, _, left_index, right_index in edges:
            if left_index in used_left or right_index in used_right:
                continue
            matched.append((left_index, right_index))
            used_left.add(left_index)
            used_right.add(right_index)
            if len(matched) == count:
                return matched
        if k == len(right):
            raise RuntimeError("k-NN candidate graph could not satisfy the matching quota")
        k = min(len(right), 2 * k)


def match_within(
    candidates: Sequence[int],
    nuisance: np.ndarray,
    count: int,
    *,
    ids: Sequence[str],
    selection_seed: int,
) -> list[tuple[int, int]]:
    ordered = sorted(
        (int(value) for value in candidates),
        key=lambda index: stable_priority(
            selection_seed, "within", ids[index]
        ),
    )
    if len(ordered) < 2 * count:
        raise ValueError("quota exceeds remaining within-category cells")
    pool = ordered[: 2 * count]
    return match_cross(
        pool[:count],
        pool[count:],
        nuisance,
        count,
        ids=ids,
        selection_seed=selection_seed,
    )
