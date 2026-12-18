"""Deterministic statistics for the fixed-latent RNA-control evaluation.

The primary distance is mean-per-gene SmoothL1 in standardized H&E-to-RNA
prediction space, matching the evaluator's training loss. Cosine distance is
available as a sensitivity analysis. Bootstrap resampling uses spatial blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


PRIMARY_DISTANCE = "smooth_l1"
SENSITIVITY_DISTANCE = "cosine"
DISTANCE_NAMES = (PRIMARY_DISTANCE, SENSITIVITY_DISTANCE)


@dataclass(frozen=True)
class RetrievalResult:
    """Per-query and aggregate metrics for an eight-candidate retrieval."""

    per_query: pd.DataFrame
    evaluated_count: int
    top1: float
    mrr: float


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile confidence interval from a spatial-block bootstrap."""

    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    n_rows: int
    n_blocks: int
    n_resamples: int
    seed: int

    def as_dict(self) -> dict[str, float | int]:
        """Return a flat, CSV-friendly representation."""

        return {
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "confidence": self.confidence,
            "n_rows": self.n_rows,
            "n_blocks": self.n_blocks,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class PredictionTableSummary:
    """Long-form RNA-control statistics and renderer-ready summaries."""

    per_pair_seed: pd.DataFrame
    per_seed: pd.DataFrame
    overall: pd.DataFrame
    per_query_retrieval: pd.DataFrame


def _float_array(
    values: object,
    *,
    name: str,
    ndim: int | tuple[int, ...],
) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric array") from error
    allowed = (ndim,) if isinstance(ndim, int) else ndim
    if array.ndim not in allowed:
        expected = " or ".join(str(value) for value in allowed)
        raise ValueError(f"{name} must have {expected} dimensions; got {array.ndim}")
    if array.shape[-1] == 0:
        raise ValueError(f"{name} must contain at least one feature")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def _same_shape(first: np.ndarray, second: np.ndarray, names: str) -> None:
    if first.shape != second.shape:
        raise ValueError(
            f"{names} must have identical shapes; got {first.shape} and "
            f"{second.shape}"
        )


def _validate_distance_name(distance: str) -> str:
    if distance not in DISTANCE_NAMES:
        allowed = ", ".join(DISTANCE_NAMES)
        raise ValueError(f"distance must be one of {{{allowed}}}; got {distance!r}")
    return distance


def row_cosine_similarity(first: object, second: object) -> np.ndarray:
    """Return cosine similarity for corresponding rows.

    A row involving a zero vector is reported as NaN because its cosine
    direction is undefined. Finite values are clipped to [-1, 1].
    """

    first_array = _float_array(first, name="first", ndim=2)
    second_array = _float_array(second, name="second", ndim=2)
    _same_shape(first_array, second_array, "first and second")
    numerator = np.sum(first_array * second_array, axis=1, dtype=np.float64)
    denominator = np.linalg.norm(first_array, axis=1) * np.linalg.norm(
        second_array, axis=1
    )
    result = np.full(first_array.shape[0], np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator > 0.0)
    finite = np.isfinite(result)
    result[finite] = np.clip(result[finite], -1.0, 1.0)
    return result


def row_cosine_distance(first: object, second: object) -> np.ndarray:
    """Return one minus cosine similarity for corresponding rows."""

    return 1.0 - row_cosine_similarity(first, second)


def row_smooth_l1_distance(
    first: object,
    second: object,
    *,
    beta: float = 1.0,
) -> np.ndarray:
    """Return mean-per-feature SmoothL1 distance for corresponding rows."""

    if not np.isscalar(beta) or not np.isfinite(beta) or float(beta) <= 0.0:
        raise ValueError("beta must be a positive finite scalar")
    beta = float(beta)
    first_array = _float_array(first, name="first", ndim=2)
    second_array = _float_array(second, name="second", ndim=2)
    _same_shape(first_array, second_array, "first and second")
    residual = np.abs(first_array - second_array)
    loss = np.where(
        residual < beta,
        0.5 * residual * residual / beta,
        residual - 0.5 * beta,
    )
    return np.mean(loss, axis=1, dtype=np.float64)


def _row_distance(
    first: object,
    second: object,
    *,
    distance: str,
    beta: float,
) -> np.ndarray:
    distance = _validate_distance_name(distance)
    if distance == PRIMARY_DISTANCE:
        return row_smooth_l1_distance(first, second, beta=beta)
    return row_cosine_distance(first, second)


def control_index(
    rna_effect: object,
    seed_effect: object,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return the signed RNA-over-seed control index.

    The index is ``(RNA - seed) / (RNA + seed + eps)``.  It is therefore in
    ``[-1, 1]`` for non-negative distances: positive values favour RNA
    control, zero means equal effects, and negative values indicate seed
    domination.  NaNs are propagated for sensitivity metrics that are
    undefined (for example cosine distance involving a zero vector).
    """

    if not np.isscalar(eps) or not np.isfinite(eps) or float(eps) <= 0.0:
        raise ValueError("eps must be a positive finite scalar")
    rna = np.asarray(rna_effect, dtype=np.float64)
    seed = np.asarray(seed_effect, dtype=np.float64)
    if rna.shape != seed.shape:
        raise ValueError(
            "rna_effect and seed_effect must have identical shapes; got "
            f"{rna.shape} and {seed.shape}"
        )
    if np.isinf(rna).any() or np.isinf(seed).any():
        raise ValueError("effects must not contain infinite values")
    if np.any(rna[np.isfinite(rna)] < 0.0) or np.any(seed[np.isfinite(seed)] < 0.0):
        raise ValueError("effects must be non-negative")
    return (rna - seed) / (rna + seed + float(eps))


def _tie_score(own: np.ndarray, alternative: np.ndarray) -> np.ndarray:
    """Score strict wins as one, losses as zero, and numerical ties as half."""

    score = np.full(own.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(own) & np.isfinite(alternative)
    tied = finite & np.isclose(own, alternative, rtol=1e-12, atol=1e-12)
    score[finite & ~tied & (own < alternative)] = 1.0
    score[finite & ~tied & (own > alternative)] = 0.0
    score[tied] = 0.5
    return score


def paired_ab_assignment(
    prediction_a: object,
    prediction_b: object,
    target_a: object,
    target_b: object,
    *,
    distance: str = PRIMARY_DISTANCE,
    beta: float = 1.0,
) -> pd.DataFrame:
    """Evaluate the paired A/B target assignment for corresponding rows.

    Each A prediction is compared with both A and B targets and vice versa.
    The returned ``assignment_accuracy`` is the mean of the two query credits;
    an exact distance tie receives half credit.  Positive margins mean that
    the correct target is closer.
    """

    pred_a = _float_array(prediction_a, name="prediction_a", ndim=2)
    pred_b = _float_array(prediction_b, name="prediction_b", ndim=2)
    tgt_a = _float_array(target_a, name="target_a", ndim=2)
    tgt_b = _float_array(target_b, name="target_b", ndim=2)
    _same_shape(pred_a, pred_b, "prediction_a and prediction_b")
    _same_shape(pred_a, tgt_a, "prediction_a and target_a")
    _same_shape(pred_a, tgt_b, "prediction_a and target_b")

    a_own = _row_distance(pred_a, tgt_a, distance=distance, beta=beta)
    a_swapped = _row_distance(pred_a, tgt_b, distance=distance, beta=beta)
    b_own = _row_distance(pred_b, tgt_b, distance=distance, beta=beta)
    b_swapped = _row_distance(pred_b, tgt_a, distance=distance, beta=beta)
    assignment_a = _tie_score(a_own, a_swapped)
    assignment_b = _tie_score(b_own, b_swapped)
    return pd.DataFrame(
        {
            "a_own_distance": a_own,
            "a_swapped_distance": a_swapped,
            "a_margin": a_swapped - a_own,
            "assignment_a": assignment_a,
            "b_own_distance": b_own,
            "b_swapped_distance": b_swapped,
            "b_margin": b_swapped - b_own,
            "assignment_b": assignment_b,
            "assignment_accuracy": (assignment_a + assignment_b) / 2.0,
            "assignment_margin": ((a_swapped - a_own) + (b_swapped - b_own))
            / 2.0,
        }
    )


def paired_assignment(*args: object, **kwargs: object) -> pd.DataFrame:
    """Alias for :func:`paired_ab_assignment`."""

    return paired_ab_assignment(*args, **kwargs)


def _query_candidate_distances(
    predictions: object,
    candidate_targets: object,
    *,
    distance: str,
    beta: float,
    candidate_count: int,
) -> np.ndarray:
    queries = _float_array(predictions, name="predictions", ndim=2)
    candidates = _float_array(
        candidate_targets, name="candidate_targets", ndim=(2, 3)
    )
    if queries.shape[0] == 0:
        raise ValueError("predictions must contain at least one query")
    if candidates.ndim == 2:
        if candidates.shape[0] != candidate_count:
            raise ValueError(
                f"candidate_targets must contain exactly {candidate_count} "
                f"candidates; got {candidates.shape[0]}"
            )
        if candidates.shape[1] != queries.shape[1]:
            raise ValueError("predictions and candidate_targets disagree on feature count")
        candidates = np.broadcast_to(
            candidates[None, :, :],
            (queries.shape[0], candidate_count, queries.shape[1]),
        )
    else:
        if candidates.shape[:2] != (queries.shape[0], candidate_count):
            raise ValueError(
                "row-specific candidate_targets must have shape "
                f"(N, {candidate_count}, G); got {candidates.shape}"
            )
        if candidates.shape[2] != queries.shape[1]:
            raise ValueError("predictions and candidate_targets disagree on feature count")

    repeated = np.repeat(queries, candidate_count, axis=0)
    flat_candidates = np.asarray(candidates).reshape(
        queries.shape[0] * candidate_count, queries.shape[1]
    )
    return _row_distance(
        repeated, flat_candidates, distance=distance, beta=beta
    ).reshape(queries.shape[0], candidate_count)


def eight_way_retrieval(
    predictions: object,
    candidate_targets: object,
    correct_candidate_index: object,
    *,
    distance: str = PRIMARY_DISTANCE,
    beta: float = 1.0,
) -> RetrievalResult:
    """Evaluate target retrieval against exactly eight candidates.

    Ties are handled as the expectation under uniformly random tie-breaking.
    If ``b`` candidates are strictly closer and ``t`` candidates (including
    the correct one) are tied, the reported rank is the mid-rank, Top-1 credit
    is ``1/t`` when ``b == 0``, and reciprocal-rank credit is the mean of
    ``1/r`` over ranks ``b+1, ..., b+t``.  A query with any undefined cosine
    distance is marked unevaluable rather than accidentally counted correct.
    """

    candidate_count = 8
    distances = _query_candidate_distances(
        predictions,
        candidate_targets,
        distance=distance,
        beta=beta,
        candidate_count=candidate_count,
    )
    n_queries = distances.shape[0]
    raw_indices = np.asarray(correct_candidate_index)
    if raw_indices.ndim == 0:
        raw_indices = np.repeat(raw_indices[None], n_queries)
    if raw_indices.ndim != 1 or raw_indices.shape[0] != n_queries:
        raise ValueError(
            "correct_candidate_index must be a scalar or one-dimensional array "
            f"of length {n_queries}"
        )
    try:
        indices = raw_indices.astype(np.int64)
    except (TypeError, ValueError) as error:
        raise ValueError("correct_candidate_index must contain integers") from error
    try:
        numeric_indices = raw_indices.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("correct_candidate_index must contain integers") from error
    if not np.isfinite(numeric_indices).all() or not np.array_equal(
        numeric_indices, indices.astype(np.float64)
    ):
        raise ValueError("correct_candidate_index must contain exact integers")
    if np.any(indices < 0) or np.any(indices >= candidate_count):
        raise ValueError("correct_candidate_index values must be in [0, 7]")

    correct_distance = distances[np.arange(n_queries), indices]
    evaluated = np.isfinite(distances).all(axis=1)
    ranks = np.full(n_queries, np.nan, dtype=np.float64)
    top1 = np.full(n_queries, np.nan, dtype=np.float64)
    reciprocal_rank = np.full(n_queries, np.nan, dtype=np.float64)
    better_count = np.full(n_queries, -1, dtype=np.int64)
    tie_count = np.full(n_queries, -1, dtype=np.int64)
    for query_index in np.flatnonzero(evaluated):
        row = distances[query_index]
        correct = correct_distance[query_index]
        tied = np.isclose(row, correct, rtol=1e-12, atol=1e-12)
        better = row < correct
        better &= ~tied
        b_count = int(np.sum(better))
        t_count = int(np.sum(tied))
        if t_count < 1:
            raise RuntimeError("correct candidate was not included in its own tie set")
        better_count[query_index] = b_count
        tie_count[query_index] = t_count
        ranks[query_index] = b_count + (t_count + 1.0) / 2.0
        top1[query_index] = 1.0 / t_count if b_count == 0 else 0.0
        possible_ranks = np.arange(
            b_count + 1, b_count + t_count + 1, dtype=np.float64
        )
        reciprocal_rank[query_index] = np.mean(1.0 / possible_ranks)

    per_query = pd.DataFrame(
        {
            "correct_candidate_index": indices,
            "correct_distance": correct_distance,
            "better_count": better_count,
            "tie_count": tie_count,
            "rank": ranks,
            "top1": top1,
            "reciprocal_rank": reciprocal_rank,
            "evaluated": evaluated,
        }
    )
    valid = evaluated
    evaluated_count = int(np.sum(valid))
    aggregate_top1 = float(np.mean(top1[valid])) if evaluated_count else float("nan")
    aggregate_mrr = (
        float(np.mean(reciprocal_rank[valid])) if evaluated_count else float("nan")
    )
    return RetrievalResult(
        per_query=per_query,
        evaluated_count=evaluated_count,
        top1=aggregate_top1,
        mrr=aggregate_mrr,
    )


def spatial_block_bootstrap_ci(
    values: object,
    spatial_blocks: object,
    *,
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 1701,
) -> BootstrapCI:
    """Return a percentile CI from a deterministic spatial-block bootstrap.

    Unique blocks, rather than rows or generation seeds, are sampled with
    replacement.  Repeatedly drawn blocks are duplicated in the bootstrap
    sample.  Block labels are put in a canonical order before sampling so row
    reordering does not change the result for permutation-invariant statistics.
    """

    array = np.asarray(values, dtype=np.float64)
    blocks = np.asarray(spatial_blocks, dtype=object)
    if array.ndim != 1 or blocks.ndim != 1:
        raise ValueError("values and spatial_blocks must be one-dimensional")
    if array.shape[0] != blocks.shape[0]:
        raise ValueError("values and spatial_blocks must have the same length")
    if array.size == 0:
        raise ValueError("values must not be empty")
    if not np.isfinite(array).all():
        raise ValueError("values contain NaN or infinite values")
    if pd.isna(pd.Series(blocks, dtype=object)).any():
        raise ValueError("spatial_blocks contains missing values")
    if not np.isscalar(confidence) or not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must be strictly between zero and one")
    if isinstance(n_resamples, (bool, np.bool_)) or int(n_resamples) != n_resamples:
        raise ValueError("n_resamples must be a positive integer")
    n_resamples = int(n_resamples)
    if n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if isinstance(seed, (bool, np.bool_)) or int(seed) != seed:
        raise ValueError("seed must be an integer")
    seed = int(seed)

    canonical_keys = np.asarray(
        [
            f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"
            for value in blocks
        ],
        dtype=object,
    )
    unique_keys = sorted(set(canonical_keys.tolist()))
    if len(unique_keys) < 2:
        raise ValueError("spatial-block bootstrap requires at least two blocks")
    members = [np.flatnonzero(canonical_keys == key) for key in unique_keys]

    estimate = float(statistic(array))
    if not np.isfinite(estimate):
        raise ValueError("statistic returned a non-finite point estimate")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(n_resamples, dtype=np.float64)
    for resample_index in range(n_resamples):
        selected = rng.integers(0, len(members), size=len(members))
        row_indices = np.concatenate([members[index] for index in selected])
        bootstrap[resample_index] = float(statistic(array[row_indices]))
    if not np.isfinite(bootstrap).all():
        raise ValueError("statistic returned a non-finite bootstrap estimate")
    alpha = (1.0 - float(confidence)) / 2.0
    ci_low, ci_high = np.quantile(bootstrap, [alpha, 1.0 - alpha])
    return BootstrapCI(
        estimate=estimate,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        confidence=float(confidence),
        n_rows=int(array.size),
        n_blocks=len(members),
        n_resamples=n_resamples,
        seed=seed,
    )


def holm_adjust(p_values: object) -> np.ndarray:
    """Return family-wise-error controlled Holm adjusted p-values."""

    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("p_values must be a non-empty one-dimensional array")
    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("p_values must be finite and lie in [0, 1]")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    multipliers = np.arange(values.size, 0, -1, dtype=np.float64)
    adjusted_sorted = np.minimum(
        1.0, np.maximum.accumulate(sorted_values * multipliers)
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def holm_correction(
    p_values: object,
    *,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(adjusted_p_values, reject)`` for Holm's step-down procedure."""

    if not np.isscalar(alpha) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    adjusted = holm_adjust(p_values)
    return adjusted, adjusted <= float(alpha)


def _stack_row_arrays(
    table: pd.DataFrame,
    supplied: object | None,
    *,
    column: str,
    name: str,
    ndim: int,
) -> np.ndarray:
    if supplied is None:
        if column not in table.columns:
            raise ValueError(
                f"{name} was not supplied and table has no {column!r} column"
            )
        try:
            supplied = np.stack(
                [np.asarray(value) for value in table[column].tolist()], axis=0
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"table column {column!r} contains ragged arrays") from error
    array = _float_array(supplied, name=name, ndim=ndim)
    if array.shape[0] != len(table):
        raise ValueError(
            f"{name} must have one row per table row; got {array.shape[0]} "
            f"for {len(table)} rows"
        )
    return array


def _correct_indices(
    table: pd.DataFrame,
    supplied: object | None,
) -> np.ndarray:
    if supplied is None:
        if "correct_candidate_index" not in table.columns:
            raise ValueError(
                "correct_candidate_index was not supplied and table has no "
                "'correct_candidate_index' column"
            )
        supplied = table["correct_candidate_index"].to_numpy()
    raw = np.asarray(supplied)
    if raw.ndim != 1 or raw.shape[0] != len(table):
        raise ValueError("correct_candidate_index must have one value per table row")
    try:
        numeric = raw.astype(np.float64)
        result = raw.astype(np.int64)
    except (TypeError, ValueError) as error:
        raise ValueError("correct_candidate_index must contain integers") from error
    if not np.isfinite(numeric).all() or not np.array_equal(
        numeric, result.astype(np.float64)
    ):
        raise ValueError("correct_candidate_index must contain exact integers")
    if np.any(result < 0) or np.any(result >= 8):
        raise ValueError("correct_candidate_index values must be in [0, 7]")
    return result


def _mean_if_complete(values: object) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        return float("nan")
    return float(np.mean(array))


def _metric_ci(
    frame: pd.DataFrame,
    column: str,
    *,
    confidence: float,
    n_resamples: int,
    seed: int,
) -> BootstrapCI | None:
    finite = np.isfinite(frame[column].to_numpy(dtype=np.float64))
    if not np.all(finite):
        return None
    return spatial_block_bootstrap_ci(
        frame[column].to_numpy(dtype=np.float64),
        frame["spatial_block"].to_numpy(dtype=object),
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
    )


def summarize_prediction_table(
    table: pd.DataFrame,
    *,
    prediction_z: object | None = None,
    target_z: object | None = None,
    candidate_target_z: object | None = None,
    correct_candidate_index: object | None = None,
    registered_seeds: Sequence[int] | None = None,
    beta: float = 1.0,
    eps: float = 1e-12,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    bootstrap_seed: int = 1701,
) -> PredictionTableSummary:
    """Summarize fixed-latent A/B predictions into renderer-ready tables.

    ``table`` is long-form with one row per method, pair, generation seed and
    condition.  Required metadata columns are ``method``, ``pair_id``,
    ``spatial_block``, ``generation_seed`` and ``condition`` (strictly ``A`` or
    ``B``); ``display_name`` is optional.  Standardized vectors can either be
    object-array columns named ``prediction_z``, ``target_z`` and
    ``candidate_target_z`` or row-aligned arrays supplied via keyword arguments
    with shapes ``(N,G)``, ``(N,G)`` and ``(N,8,G)``.  The statistic never
    re-standardizes these z-space vectors.

    For every pair and seed, RNA effect compares A and B predictions under the
    same latent.  Seed effect first compares each condition with all remaining
    registered seeds and then averages A and B.  ``registered_seeds=None``
    treats the globally observed seed set as the preregistered set; production
    callers should pass the protocol tuple explicitly.
    """

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame")
    if table.empty:
        raise ValueError("table must not be empty")
    required = [
        "method",
        "pair_id",
        "spatial_block",
        "generation_seed",
        "condition",
    ]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"table is missing required columns: {missing}")

    metadata = table[required].copy(deep=True).reset_index(drop=True)
    if "display_name" in table.columns:
        if table["display_name"].isna().any():
            raise ValueError("metadata column 'display_name' contains missing values")
        metadata.insert(
            1, "display_name", table["display_name"].astype(str).to_numpy()
        )
    else:
        metadata.insert(1, "display_name", table["method"].astype(str).to_numpy())
    for column in required + ["display_name"]:
        if metadata[column].isna().any():
            raise ValueError(f"metadata column {column!r} contains missing values")
    metadata["method"] = metadata["method"].astype(str)
    if (metadata["method"].str.len() == 0).any():
        raise ValueError("method values must not be empty")
    if (metadata["display_name"].str.len() == 0).any():
        raise ValueError("display_name values must not be empty")
    try:
        numeric_seed = pd.to_numeric(metadata["generation_seed"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("generation_seed must contain integers") from error
    if not np.isfinite(numeric_seed.to_numpy(dtype=np.float64)).all():
        raise ValueError("generation_seed must contain finite integers")
    integer_seed = numeric_seed.to_numpy(dtype=np.int64)
    if not np.array_equal(
        numeric_seed.to_numpy(dtype=np.float64), integer_seed.astype(np.float64)
    ):
        raise ValueError("generation_seed must contain exact integers")
    metadata["generation_seed"] = integer_seed
    if set(metadata["condition"].tolist()) != {"A", "B"}:
        raise ValueError("condition must use both and only the labels 'A' and 'B'")

    display_counts = metadata.groupby("method", sort=False)["display_name"].nunique()
    if np.any(display_counts.to_numpy() != 1):
        raise ValueError("each method must map to exactly one display_name")
    key_columns = ["method", "pair_id", "generation_seed", "condition"]
    if metadata.duplicated(key_columns).any():
        duplicate = metadata.loc[metadata.duplicated(key_columns, keep=False), key_columns]
        raise ValueError(
            "duplicate method/pair/seed/condition rows: "
            f"{duplicate.head(4).to_dict(orient='records')}"
        )

    if registered_seeds is None:
        seed_order = tuple(sorted(set(integer_seed.tolist())))
    else:
        if isinstance(registered_seeds, (str, bytes)):
            raise ValueError("registered_seeds must be a sequence of integers")
        try:
            raw_seed_order = tuple(registered_seeds)
            numeric_registered = np.asarray(raw_seed_order, dtype=np.float64)
            seed_order = tuple(int(value) for value in raw_seed_order)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("registered_seeds must contain integers") from error
        if (
            numeric_registered.ndim != 1
            or not np.isfinite(numeric_registered).all()
            or not np.array_equal(
                numeric_registered, np.asarray(seed_order, dtype=np.float64)
            )
            or any(isinstance(value, (bool, np.bool_)) for value in raw_seed_order)
        ):
            raise ValueError("registered_seeds must contain exact integers")
    if len(seed_order) < 2 or len(set(seed_order)) != len(seed_order):
        raise ValueError("registered_seeds must contain at least two unique seeds")
    observed_seeds = set(integer_seed.tolist())
    if observed_seeds != set(seed_order):
        raise ValueError(
            f"observed seeds {sorted(observed_seeds)} do not match registered "
            f"seeds {list(seed_order)}"
        )

    predictions = _stack_row_arrays(
        table, prediction_z, column="prediction_z", name="prediction_z", ndim=2
    )
    targets = _stack_row_arrays(
        table, target_z, column="target_z", name="target_z", ndim=2
    )
    candidates = _stack_row_arrays(
        table,
        candidate_target_z,
        column="candidate_target_z",
        name="candidate_target_z",
        ndim=3,
    )
    _same_shape(predictions, targets, "prediction_z and target_z")
    if candidates.shape[1] != 8:
        raise ValueError(
            f"candidate_target_z must contain exactly 8 candidates; got {candidates.shape[1]}"
        )
    if candidates.shape[2] != predictions.shape[1]:
        raise ValueError("candidate_target_z and prediction_z disagree on gene count")
    correct_indices = _correct_indices(table, correct_candidate_index)

    # Verify the complete Cartesian protocol and fixed targets/candidate pools.
    expected_seed_set = set(seed_order)
    for (method, pair_id, condition), positions in metadata.groupby(
        ["method", "pair_id", "condition"], sort=False
    ).indices.items():
        position_array = np.asarray(positions, dtype=np.int64)
        group_seeds = set(metadata.iloc[position_array]["generation_seed"].tolist())
        if group_seeds != expected_seed_set:
            raise ValueError(
                f"incomplete seed set for method={method!r}, pair={pair_id!r}, "
                f"condition={condition!r}: {sorted(group_seeds)}"
            )
        first = int(position_array[0])
        if not all(np.array_equal(targets[first], targets[index]) for index in position_array):
            raise ValueError("target_z must be invariant across generation seeds")
        if not all(
            np.array_equal(candidates[first], candidates[index])
            for index in position_array
        ):
            raise ValueError("candidate_target_z must be invariant across generation seeds")
        if not np.all(correct_indices[position_array] == correct_indices[first]):
            raise ValueError(
                "correct_candidate_index must be invariant across generation seeds"
            )
    for (method, pair_id), positions in metadata.groupby(
        ["method", "pair_id"], sort=False
    ).indices.items():
        position_array = np.asarray(positions, dtype=np.int64)
        if metadata.iloc[position_array]["spatial_block"].nunique(dropna=False) != 1:
            raise ValueError(
                f"spatial_block must be invariant for method={method!r}, pair={pair_id!r}"
            )
    for (method, pair_id, generation_seed), positions in metadata.groupby(
        ["method", "pair_id", "generation_seed"], sort=False
    ).indices.items():
        labels = metadata.iloc[np.asarray(positions, dtype=np.int64)]["condition"].tolist()
        if len(labels) != 2 or set(labels) != {"A", "B"}:
            raise ValueError(
                f"method={method!r}, pair={pair_id!r}, seed={generation_seed} "
                "must contain exactly one A and one B row"
            )

    # Targets, retrieval pools and block labels are evaluation inputs, so they
    # must be identical across methods as well as across generation seeds.
    for pair_id, positions in metadata.groupby("pair_id", sort=False).indices.items():
        position_array = np.asarray(positions, dtype=np.int64)
        if metadata.iloc[position_array]["spatial_block"].nunique(dropna=False) != 1:
            raise ValueError(
                f"spatial_block must be identical across methods for pair={pair_id!r}"
            )
        first = int(position_array[0])
        if not all(
            np.array_equal(candidates[first], candidates[index])
            for index in position_array
        ):
            raise ValueError(
                f"candidate_target_z must be identical across methods and "
                f"conditions for pair={pair_id!r}"
            )
    for (pair_id, condition), positions in metadata.groupby(
        ["pair_id", "condition"], sort=False
    ).indices.items():
        position_array = np.asarray(positions, dtype=np.int64)
        first = int(position_array[0])
        if not all(
            np.array_equal(targets[first], targets[index])
            for index in position_array
        ):
            raise ValueError(
                f"target_z must be identical across methods for pair={pair_id!r}, "
                f"condition={condition!r}"
            )
        if not np.all(correct_indices[position_array] == correct_indices[first]):
            raise ValueError(
                "correct_candidate_index must be identical across methods for "
                f"pair={pair_id!r}, condition={condition!r}"
            )

    # All methods must evaluate the same pair/seed/condition grid.
    method_values = sorted(metadata["method"].unique().tolist())
    reference_grid: set[tuple[object, int, str]] | None = None
    for method in method_values:
        current = metadata.loc[
            metadata["method"] == method,
            ["pair_id", "generation_seed", "condition"],
        ]
        grid = set(map(tuple, current.itertuples(index=False, name=None)))
        if reference_grid is None:
            reference_grid = grid
        elif grid != reference_grid:
            raise ValueError("all methods must evaluate the same pair/seed/condition grid")

    primary_retrieval = eight_way_retrieval(
        predictions,
        candidates,
        correct_indices,
        distance=PRIMARY_DISTANCE,
        beta=beta,
    )
    cosine_retrieval = eight_way_retrieval(
        predictions,
        candidates,
        correct_indices,
        distance=SENSITIVITY_DISTANCE,
        beta=beta,
    )
    query_columns = [
        "method",
        "display_name",
        "pair_id",
        "spatial_block",
        "generation_seed",
        "condition",
    ]
    per_query = metadata[query_columns].copy()
    per_query["correct_candidate_index"] = correct_indices
    primary_query = primary_retrieval.per_query
    per_query["retrieval_correct_distance"] = primary_query["correct_distance"]
    per_query["retrieval_better_count"] = primary_query["better_count"]
    per_query["retrieval_tie_count"] = primary_query["tie_count"]
    per_query["retrieval_rank"] = primary_query["rank"]
    per_query["retrieval_top1"] = primary_query["top1"]
    per_query["retrieval_mrr"] = primary_query["reciprocal_rank"]
    per_query["retrieval_evaluated"] = primary_query["evaluated"]
    cosine_query = cosine_retrieval.per_query
    per_query["cosine_retrieval_correct_distance"] = cosine_query[
        "correct_distance"
    ]
    per_query["cosine_retrieval_rank"] = cosine_query["rank"]
    per_query["cosine_retrieval_top1"] = cosine_query["top1"]
    per_query["cosine_retrieval_mrr"] = cosine_query["reciprocal_rank"]
    per_query["cosine_retrieval_evaluated"] = cosine_query["evaluated"]

    seed_effect_by_distance: dict[str, np.ndarray] = {
        name: np.full(len(metadata), np.nan, dtype=np.float64)
        for name in DISTANCE_NAMES
    }
    for positions in metadata.groupby(
        ["method", "pair_id", "condition"], sort=False
    ).indices.values():
        position_array = np.asarray(positions, dtype=np.int64)
        seed_to_position = {
            int(metadata.iloc[position]["generation_seed"]): int(position)
            for position in position_array
        }
        ordered_positions = [seed_to_position[seed_value] for seed_value in seed_order]
        for position in ordered_positions:
            other_positions = [
                other for other in ordered_positions if other != position
            ]
            repeated = np.repeat(
                predictions[position][None, :], len(other_positions), axis=0
            )
            for distance_name in DISTANCE_NAMES:
                distances = _row_distance(
                    repeated,
                    predictions[other_positions],
                    distance=distance_name,
                    beta=beta,
                )
                seed_effect_by_distance[distance_name][position] = float(
                    np.mean(distances)
                )

    pair_rows: list[dict[str, object]] = []
    for (_, _, _), positions in metadata.groupby(
        ["method", "pair_id", "generation_seed"], sort=False
    ).indices.items():
        position_array = np.asarray(positions, dtype=np.int64)
        condition_to_position = {
            str(metadata.iloc[position]["condition"]): int(position)
            for position in position_array
        }
        index_a = condition_to_position["A"]
        index_b = condition_to_position["B"]
        base = metadata.iloc[index_a]
        row: dict[str, object] = {
            "method": base["method"],
            "display_name": base["display_name"],
            "pair_id": base["pair_id"],
            "spatial_block": base["spatial_block"],
            "generation_seed": int(base["generation_seed"]),
            "n_queries": 2,
        }
        for distance_name, prefix in (
            (PRIMARY_DISTANCE, ""),
            (SENSITIVITY_DISTANCE, "cosine_"),
        ):
            rna_effect = float(
                _row_distance(
                    predictions[index_a][None, :],
                    predictions[index_b][None, :],
                    distance=distance_name,
                    beta=beta,
                )[0]
            )
            seed_effect = float(
                np.mean(
                    [
                        seed_effect_by_distance[distance_name][index_a],
                        seed_effect_by_distance[distance_name][index_b],
                    ]
                )
            )
            assignment = paired_ab_assignment(
                predictions[index_a][None, :],
                predictions[index_b][None, :],
                targets[index_a][None, :],
                targets[index_b][None, :],
                distance=distance_name,
                beta=beta,
            ).iloc[0]
            retrieval_frame = (
                primary_retrieval.per_query
                if distance_name == PRIMARY_DISTANCE
                else cosine_retrieval.per_query
            )
            row[f"{prefix}rna_effect"] = rna_effect
            row[f"{prefix}seed_effect"] = seed_effect
            row[f"{prefix}control_index"] = float(
                control_index(rna_effect, seed_effect, eps=eps)
            )
            row[f"{prefix}assignment_accuracy"] = float(
                assignment["assignment_accuracy"]
            )
            row[f"{prefix}assignment_margin"] = float(
                assignment["assignment_margin"]
            )
            row[f"{prefix}retrieval_top1"] = float(
                np.mean(retrieval_frame.iloc[[index_a, index_b]]["top1"])
            )
            row[f"{prefix}retrieval_mrr"] = float(
                np.mean(
                    retrieval_frame.iloc[[index_a, index_b]]["reciprocal_rank"]
                )
            )
        pair_rows.append(row)
    per_pair_seed = pd.DataFrame(pair_rows)

    primary_metrics = {
        "rna_effect": "rna_effect_mean",
        "seed_effect": "seed_effect_mean",
        "control_index": "control_index_mean",
        "assignment_accuracy": "assignment_accuracy",
        "retrieval_top1": "retrieval_top1",
        "retrieval_mrr": "retrieval_mrr",
    }
    sensitivity_metrics = {
        f"cosine_{source}": f"cosine_{target}"
        for source, target in primary_metrics.items()
    }
    all_metrics = {**primary_metrics, **sensitivity_metrics}

    per_seed_rows: list[dict[str, object]] = []
    for (method, display_name, generation_seed), group in per_pair_seed.groupby(
        ["method", "display_name", "generation_seed"], sort=False
    ):
        output: dict[str, object] = {
            "method": method,
            "display_name": display_name,
            "generation_seed": int(generation_seed),
            "n_pairs": int(group["pair_id"].nunique()),
            "n_spatial_blocks": int(group["spatial_block"].nunique()),
            "n_queries": int(group["n_queries"].sum()),
        }
        for source, target_name in all_metrics.items():
            output[target_name] = _mean_if_complete(group[source])
        per_seed_rows.append(output)
    per_seed = pd.DataFrame(per_seed_rows)

    overall_rows: list[dict[str, object]] = []
    for (method, display_name), group in per_pair_seed.groupby(
        ["method", "display_name"], sort=False
    ):
        output = {
            "method": method,
            "display_name": display_name,
            "n_pairs": int(group["pair_id"].nunique()),
            "n_generation_seeds": int(group["generation_seed"].nunique()),
            "n_pair_seed_rows": int(len(group)),
            "n_spatial_blocks": int(group["spatial_block"].nunique()),
            "n_queries": int(group["n_queries"].sum()),
        }
        for source, target_name in all_metrics.items():
            ci_stem = target_name.removesuffix("_mean")
            if ci_stem == "assignment_accuracy":
                ci_stem = "assignment"
            elif ci_stem == "cosine_assignment_accuracy":
                ci_stem = "cosine_assignment"
            interval = _metric_ci(
                group,
                source,
                confidence=confidence,
                n_resamples=n_resamples,
                seed=bootstrap_seed,
            )
            if interval is None:
                output[target_name] = float("nan")
                output[f"{ci_stem}_ci_low"] = float("nan")
                output[f"{ci_stem}_ci_high"] = float("nan")
            else:
                output[target_name] = interval.estimate
                output[f"{ci_stem}_ci_low"] = interval.ci_low
                output[f"{ci_stem}_ci_high"] = interval.ci_high
        overall_rows.append(output)
    overall = pd.DataFrame(overall_rows)

    method_order = {method: index for index, method in enumerate(method_values)}
    seed_rank = {value: index for index, value in enumerate(seed_order)}
    pair_order_values = sorted(
        metadata["pair_id"].unique().tolist(),
        key=lambda value: (type(value).__module__, type(value).__qualname__, repr(value)),
    )
    pair_rank = {value: index for index, value in enumerate(pair_order_values)}

    def _ordered(frame: pd.DataFrame, *, include_pair: bool, include_seed: bool) -> pd.DataFrame:
        ordered = frame.copy()
        ordered["__method_order"] = ordered["method"].map(method_order)
        sort_columns = ["__method_order"]
        if include_pair:
            ordered["__pair_order"] = ordered["pair_id"].map(pair_rank)
            sort_columns.append("__pair_order")
        if include_seed:
            ordered["__seed_order"] = ordered["generation_seed"].map(seed_rank)
            sort_columns.append("__seed_order")
        if "condition" in ordered.columns:
            ordered["__condition_order"] = ordered["condition"].map({"A": 0, "B": 1})
            sort_columns.append("__condition_order")
        ordered = ordered.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
        return ordered.drop(columns=sort_columns)

    per_pair_seed = _ordered(per_pair_seed, include_pair=True, include_seed=True)
    per_seed = _ordered(per_seed, include_pair=False, include_seed=True)
    overall = _ordered(overall, include_pair=False, include_seed=False)
    per_query = _ordered(per_query, include_pair=True, include_seed=True)
    return PredictionTableSummary(
        per_pair_seed=per_pair_seed,
        per_seed=per_seed,
        overall=overall,
        per_query_retrieval=per_query,
    )
