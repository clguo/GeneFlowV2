"""Deterministic same-block allocation and nuisance matching."""

from __future__ import annotations
from typing import Sequence

import numpy as np

from .common import stable_priority, stable_tie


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
    from scipy.optimize import linear_sum_assignment

    left = np.asarray(first, dtype=np.int64)
    right = np.asarray(second, dtype=np.int64)
    if min(len(left), len(right)) < count:
        raise ValueError("quota exceeds remaining cells")
    delta = nuisance[left, None] - nuisance[right]
    cost = np.sqrt(np.sum(delta * delta, axis=2))
    tie = np.empty_like(cost)
    for i, left_index in enumerate(left):
        for j, right_index in enumerate(right):
            tie[i, j] = stable_tie(
                selection_seed, "match", ids[left_index], ids[right_index]
            )
    row, column = linear_sum_assignment(cost + 1e-10 * tie)
    matched = sorted(
        (
            (int(left[i]), int(right[j]), float(cost[i, j]))
            for i, j in zip(row, column)
        ),
        key=lambda value: (
            value[2],
            stable_priority(
                selection_seed, "chosen", ids[value[0]], ids[value[1]]
            ),
        ),
    )
    return [
        (first_index, second_index)
        for first_index, second_index, _ in matched[:count]
    ]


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
