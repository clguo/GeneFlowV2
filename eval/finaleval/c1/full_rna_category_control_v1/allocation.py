"""Deterministic same-block allocation and nuisance matching."""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Sequence

import numpy as np

from .common import CATEGORIES, stable_priority, stable_tie


def pair_specs(
    cross_count: int, within_count: int
) -> list[tuple[str, str, str, int]]:
    result = [
        ("cross_category", first, second, cross_count)
        for first, second in itertools.combinations(CATEGORIES, 2)
    ]
    result.extend(
        ("within_category", category, category, within_count)
        for category in CATEGORIES
    )
    return result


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


def solve_spatial_quotas(
    labels: Sequence[str],
    blocks: Sequence[str],
    *,
    cross_count: int,
    within_count: int,
    max_per_block: int,
    selection_seed: int,
) -> dict[tuple[int, str], int]:
    """Joint allocation prevents rare categories being greedily exhausted."""

    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    labels = [str(value) for value in labels]
    blocks = [str(value) for value in blocks]
    counts = Counter(zip(labels, blocks))
    unique_blocks = sorted(set(blocks))
    specs = pair_specs(cross_count, within_count)
    variables: list[tuple[int, str]] = []
    upper: list[float] = []
    objective: list[float] = []
    for spec_index, (kind, first, second, _) in enumerate(specs):
        for block in unique_blocks:
            capacity = (
                min(counts[first, block], counts[second, block])
                if kind == "cross_category"
                else counts[first, block] // 2
            )
            capacity = min(int(capacity), int(max_per_block))
            if capacity > 0:
                variables.append((spec_index, block))
                upper.append(float(capacity))
                objective.append(
                    stable_tie(selection_seed, "quota", kind, first, second, block)
                )
    if not variables:
        raise ValueError("no same-block pairs are available")

    resources = [
        (category, block) for category in CATEGORIES for block in unique_blocks
    ]
    n_equal = len(specs)
    matrix = lil_matrix((n_equal + len(resources), len(variables)), dtype=float)
    lower = np.full(matrix.shape[0], -np.inf)
    constraint_upper = np.full(matrix.shape[0], np.inf)
    for index, (_, _, _, requested) in enumerate(specs):
        lower[index] = constraint_upper[index] = requested
    resource_row = {key: n_equal + index for index, key in enumerate(resources)}
    for column, (spec_index, block) in enumerate(variables):
        kind, first, second, _ = specs[spec_index]
        matrix[spec_index, column] = 1.0
        matrix[resource_row[(first, block)], column] += 1.0
        matrix[resource_row[(second, block)], column] += 1.0
    for key, row in resource_row.items():
        constraint_upper[row] = counts[key]

    result = milp(
        c=np.asarray(objective),
        integrality=np.ones(len(variables), dtype=np.int8),
        bounds=Bounds(np.zeros(len(variables)), np.asarray(upper)),
        constraints=LinearConstraint(
            matrix.tocsr(), lower, constraint_upper
        ),
        options={"time_limit": 120.0, "mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        raise ValueError(f"same-block allocation is infeasible: {result.message}")
    rounded = np.rint(result.x).astype(int)
    if not np.allclose(result.x, rounded, atol=1e-6):
        raise RuntimeError("MILP returned a non-integral solution")
    quotas = {
        key: int(value)
        for key, value in zip(variables, rounded)
        if int(value) > 0
    }
    for spec_index, (_, _, _, requested) in enumerate(specs):
        observed = sum(
            value for (current, _), value in quotas.items() if current == spec_index
        )
        if observed != requested:
            raise RuntimeError(f"quota mismatch for stratum {spec_index}")
    return quotas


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
