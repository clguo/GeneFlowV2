"""Reproducible utilities for paired generative-image evaluation.

The helpers in this module are intentionally model independent.  They provide
batch/order-invariant latent noise, paired image metrics, and dataset-level
feature-distribution metrics.  Keeping these operations separate from model
loading makes it possible to evaluate GeneFlow variants with exactly the same
cells, latents, and metric definitions.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


EVALUATION_UTILS_VERSION = 2


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA256 checksum for a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Hash a JSON-compatible payload independently of dictionary ordering."""

    encoded = json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash tensor values after canonical float32 CPU serialization."""

    array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def stable_sample_seed(base_seed: int, sample_id: str) -> int:
    """Derive a torch-compatible seed from a run seed and sample identifier."""

    payload = f"{int(base_seed)}\0{str(sample_id)}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value % (2**63 - 1)


def make_per_sample_noise(
    sample_ids: Sequence[str],
    channels: int,
    image_size: int,
    base_seed: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, list[int], list[str]]:
    """Create noise that is invariant to batching, ordering, GPU count, and DDP.

    Noise is sampled with a separate CPU generator for every sample and can
    therefore be reproduced by any model implementation on the same torch
    version.  The returned hashes are recorded in the evaluation manifest.
    """

    if channels < 1 or image_size < 1:
        raise ValueError("channels and image_size must be positive")
    noises: list[torch.Tensor] = []
    seeds: list[int] = []
    hashes: list[str] = []
    for sample_id in sample_ids:
        seed = stable_sample_seed(base_seed, str(sample_id))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(
            channels,
            image_size,
            image_size,
            generator=generator,
            dtype=dtype,
        )
        noises.append(noise)
        seeds.append(seed)
        hashes.append(tensor_sha256(noise))
    return torch.stack(noises), seeds, hashes


def deterministic_subset(
    sample_ids: Sequence[str], max_samples: int, seed: int
) -> list[str]:
    """Select a model-independent stable subset without using dataset positions."""

    ids = [str(sample_id) for sample_id in sample_ids]
    if max_samples < 0 or max_samples >= len(ids):
        return ids
    if max_samples == 0:
        raise ValueError("max_samples must be positive or -1 for all samples")

    def key(sample_id: str) -> tuple[str, str]:
        digest = hashlib.sha256(f"{int(seed)}\0{sample_id}".encode("utf-8")).hexdigest()
        return digest, sample_id

    chosen = sorted(ids, key=key)[:max_samples]
    # A canonical cell-ID order keeps DataLoader output independent of the
    # subset ranking used above.
    return sorted(chosen)


def safe_sample_filename(sample_id: str, max_prefix_length: int = 80) -> str:
    """Create a collision-resistant portable filename for a biological ID."""

    sample_id = str(sample_id)
    prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._-")
    prefix = (prefix or "sample")[:max_prefix_length]
    suffix = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}__{suffix}"


def quantize_unit_images(images: torch.Tensor) -> torch.Tensor:
    """Quantize [0, 1] image tensors to the exact values stored in 8-bit PNGs."""

    if not torch.isfinite(images).all():
        raise ValueError("image tensor contains NaN or infinite values")
    return torch.round(images.float().clamp(0.0, 1.0) * 255.0) / 255.0


@torch.inference_mode()
def fixed_step_integrate(
    velocity_fn: Callable[[torch.Tensor, float], torch.Tensor],
    initial_state: torch.Tensor,
    num_steps: int,
    method: str,
) -> tuple[torch.Tensor, int]:
    """Integrate a velocity field with deterministic Euler or classical RK4."""

    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if method not in {"euler", "rk4"}:
        raise ValueError(f"Unsupported fixed-step integration method: {method}")
    state = initial_state.clone()
    dt = 1.0 / num_steps
    nfe = 0
    for step in range(num_steps):
        time = step * dt
        if method == "euler":
            state = state + dt * velocity_fn(state, time)
            nfe += 1
            continue
        k1 = velocity_fn(state, time)
        k2 = velocity_fn(state + 0.5 * dt * k1, time + 0.5 * dt)
        k3 = velocity_fn(state + 0.5 * dt * k2, time + 0.5 * dt)
        k4 = velocity_fn(state + dt * k3, time + dt)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        nfe += 4
    return state, nfe


@torch.inference_mode()
def adaptive_dopri5_integrate(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    initial_state: torch.Tensor,
    max_steps: int,
    initial_dt: float,
    rtol: float,
    atol: float,
    safety: float = 0.9,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Integrate independent samples with an adaptive Dormand-Prince 5(4).

    ``velocity_fn`` receives active states, their individual times, and their
    original batch indices. Error scaling and accept/reject decisions are made
    per sample, so a trajectory does not depend on which other samples share a
    batch. ``max_steps`` limits accepted steps per sample; rejected attempts do
    not consume that scientific step budget.
    """

    if initial_state.ndim < 2 or initial_state.shape[0] < 1:
        raise ValueError("initial_state must have a non-empty batch dimension")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if initial_dt <= 0 or rtol <= 0 or atol <= 0 or not 0 < safety <= 1:
        raise ValueError("DOPRI5 dt/tolerances must be positive and safety in (0,1]")
    if not initial_state.is_floating_point():
        raise ValueError("DOPRI5 state must use a floating-point dtype")

    # Dormand-Prince tableau. The seventh state is the fifth-order solution;
    # k7 is evaluated there and contributes to the embedded fourth-order rule.
    a = (
        (),
        (1.0 / 5.0,),
        (3.0 / 40.0, 9.0 / 40.0),
        (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
        (
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
        ),
        (
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ),
    )
    c = (0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0)
    b5 = (
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    )
    b4 = (
        5179.0 / 57600.0,
        0.0,
        7571.0 / 16695.0,
        393.0 / 640.0,
        -92097.0 / 339200.0,
        187.0 / 2100.0,
        1.0 / 40.0,
    )

    state = initial_state.clone()
    batch_size = state.shape[0]
    device = state.device
    dtype = state.dtype
    times = torch.zeros(batch_size, device=device, dtype=dtype)
    step_sizes = torch.full(
        (batch_size,), min(float(initial_dt), 1.0), device=device, dtype=dtype
    )
    accepted_steps = torch.zeros(batch_size, device=device, dtype=torch.int64)
    rejected_steps = torch.zeros(batch_size, device=device, dtype=torch.int64)
    attempts = torch.zeros(batch_size, device=device, dtype=torch.int64)
    nfe = 0
    minimum_dt = max(float(torch.finfo(dtype).eps) * 16.0, 1e-12)
    max_attempts = max(max_steps * 20, max_steps + 20)
    reduction_dims = tuple(range(1, state.ndim))

    while True:
        unfinished = times < 1.0
        if not bool(unfinished.any()):
            break
        if bool((unfinished & (accepted_steps >= max_steps)).any()):
            minimum_time = float(times[unfinished].min().detach().cpu())
            raise RuntimeError(
                "DOPRI5 exhausted the maximum accepted-step budget before t=1 "
                f"(minimum final time={minimum_time:.8f}, max_steps={max_steps})"
            )
        if bool((unfinished & (attempts >= max_attempts)).any()):
            raise RuntimeError(
                "DOPRI5 exceeded its rejected-attempt safety limit; loosen "
                "tolerances or inspect the velocity field for non-finite values"
            )

        active_indices = torch.nonzero(unfinished, as_tuple=False).flatten()
        active_state = state.index_select(0, active_indices)
        active_time = times.index_select(0, active_indices)
        active_dt = torch.minimum(
            step_sizes.index_select(0, active_indices), 1.0 - active_time
        )
        if bool((active_dt < minimum_dt).any()):
            raise RuntimeError("DOPRI5 step size underflowed before reaching t=1")
        dt_view = active_dt.view(-1, *([1] * (state.ndim - 1)))

        stages: list[torch.Tensor] = []
        for stage_index in range(6):
            stage_state = active_state
            if stage_index:
                increment = sum(
                    coefficient * stages[previous]
                    for previous, coefficient in enumerate(a[stage_index])
                )
                stage_state = active_state + dt_view * increment
            stage_time = active_time + c[stage_index] * active_dt
            stage_velocity = velocity_fn(
                stage_state, stage_time, active_indices
            )
            if stage_velocity.shape != active_state.shape:
                raise ValueError(
                    "velocity_fn returned shape "
                    f"{tuple(stage_velocity.shape)}, expected {tuple(active_state.shape)}"
                )
            stages.append(stage_velocity)
            nfe += 1

        fifth_increment = sum(
            coefficient * stage for coefficient, stage in zip(b5, stages)
        )
        fifth_order = active_state + dt_view * fifth_increment
        seventh_velocity = velocity_fn(
            fifth_order, active_time + active_dt, active_indices
        )
        if seventh_velocity.shape != active_state.shape:
            raise ValueError(
                "velocity_fn returned an invalid seventh-stage tensor shape"
            )
        nfe += 1
        fourth_increment = sum(
            coefficient * stage
            for coefficient, stage in zip(b4, [*stages, seventh_velocity])
        )
        fourth_order = active_state + dt_view * fourth_increment

        scale = atol + rtol * torch.maximum(active_state.abs(), fifth_order.abs())
        scaled_error = (fifth_order - fourth_order) / scale
        error_ratio = torch.sqrt(torch.mean(scaled_error.square(), dim=reduction_dims))
        finite = (
            torch.isfinite(error_ratio)
            & torch.isfinite(fifth_order).flatten(1).all(dim=1)
        )
        accept = finite & (error_ratio <= 1.0)
        attempts[active_indices] += 1

        if bool(accept.any()):
            accepted_indices = active_indices[accept]
            state[accepted_indices] = fifth_order[accept]
            new_times = active_time[accept] + active_dt[accept]
            times[accepted_indices] = torch.minimum(
                new_times, torch.ones_like(new_times)
            )
            accepted_steps[accepted_indices] += 1
        if bool((~accept).any()):
            rejected_steps[active_indices[~accept]] += 1

        safe_error = torch.where(
            finite,
            error_ratio.clamp_min(torch.finfo(dtype).tiny),
            torch.full_like(error_ratio, float("inf")),
        )
        factor = safety * safe_error.pow(-1.0 / 5.0)
        factor = torch.where(
            error_ratio == 0,
            torch.full_like(factor, 5.0),
            factor,
        ).clamp(0.2, 5.0)
        step_sizes[active_indices] = active_dt * factor

    diagnostics: dict[str, float | int] = {
        "nfe": int(nfe),
        "accepted_steps_min": int(accepted_steps.min().detach().cpu()),
        "accepted_steps_max": int(accepted_steps.max().detach().cpu()),
        "rejected_steps_total": int(rejected_steps.sum().detach().cpu()),
        "attempts_max": int(attempts.max().detach().cpu()),
        "final_time_min": float(times.min().detach().cpu()),
    }
    return state, diagnostics


def paired_image_metrics(
    real_images: torch.Tensor, generated_images: torch.Tensor
) -> dict[str, np.ndarray]:
    """Calculate paired RGB SSIM and PSNR for equally ordered image batches."""

    if real_images.shape != generated_images.shape:
        raise ValueError(
            "real and generated image tensors must have identical shapes; "
            f"got {tuple(real_images.shape)} and {tuple(generated_images.shape)}"
        )
    if real_images.ndim != 4 or real_images.shape[1] < 3:
        raise ValueError("paired image metrics require tensors shaped [B, >=3, H, W]")
    if not torch.isfinite(real_images).all() or not torch.isfinite(
        generated_images
    ).all():
        raise ValueError("paired image tensors contain NaN or infinite values")

    real = real_images[:, :3].detach().float().clamp(0, 1).cpu().numpy()
    generated = generated_images[:, :3].detach().float().clamp(0, 1).cpu().numpy()
    ssim_values: list[float] = []
    psnr_values: list[float] = []
    for real_image, generated_image in zip(real, generated):
        real_hwc = np.moveaxis(real_image, 0, -1)
        generated_hwc = np.moveaxis(generated_image, 0, -1)
        ssim_values.append(
            float(
                structural_similarity(
                    real_hwc,
                    generated_hwc,
                    channel_axis=2,
                    data_range=1.0,
                )
            )
        )
        psnr_values.append(
            float(peak_signal_noise_ratio(real_hwc, generated_hwc, data_range=1.0))
        )
    return {
        "ssim": np.asarray(ssim_values, dtype=np.float64),
        "psnr": np.asarray(psnr_values, dtype=np.float64),
    }


def _validate_feature_pair(
    real_features: np.ndarray, generated_features: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.ndim != 2 or generated.ndim != 2:
        raise ValueError("feature arrays must both be two-dimensional")
    if real.shape[1] != generated.shape[1]:
        raise ValueError(
            f"feature dimensions differ: {real.shape[1]} versus {generated.shape[1]}"
        )
    if real.shape[0] < 2 or generated.shape[0] < 2:
        raise ValueError("distribution metrics require at least two samples per set")
    if not np.isfinite(real).all() or not np.isfinite(generated).all():
        raise ValueError("feature arrays contain NaN or infinite values")
    return real, generated


def paired_feature_l2(
    real_features: np.ndarray, generated_features: np.ndarray
) -> np.ndarray:
    """Return per-pair Euclidean distance in a shared feature space."""

    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.shape != generated.shape or real.ndim != 2:
        raise ValueError("paired feature arrays must have identical [N, D] shapes")
    return np.linalg.norm(real - generated, axis=1)


def paired_feature_cosine(
    real_features: np.ndarray,
    generated_features: np.ndarray,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Return per-pair cosine similarity in a shared feature space."""

    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.shape != generated.shape or real.ndim != 2:
        raise ValueError("paired feature arrays must have identical [N, D] shapes")
    numerator = np.sum(real * generated, axis=1)
    denominator = np.linalg.norm(real, axis=1) * np.linalg.norm(generated, axis=1)
    return numerator / np.maximum(denominator, epsilon)


def frechet_distance_from_features(
    real_features: np.ndarray,
    generated_features: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    """Calculate one global Fréchet distance from two feature distributions."""

    real, generated = _validate_feature_pair(real_features, generated_features)
    real_mean = real.mean(axis=0)
    generated_mean = generated.mean(axis=0)
    real_covariance = np.atleast_2d(np.cov(real, rowvar=False))
    generated_covariance = np.atleast_2d(np.cov(generated, rowvar=False))
    mean_difference = real_mean - generated_mean

    covariance_mean, _ = linalg.sqrtm(
        real_covariance @ generated_covariance, disp=False
    )
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(real_covariance.shape[0], dtype=np.float64) * epsilon
        covariance_mean = linalg.sqrtm(
            (real_covariance + offset) @ (generated_covariance + offset)
        )
    if np.iscomplexobj(covariance_mean):
        imaginary_max = float(np.max(np.abs(covariance_mean.imag)))
        if imaginary_max > 1e-3:
            raise ValueError(
                f"Fréchet covariance square root has large imaginary part {imaginary_max}"
            )
        covariance_mean = covariance_mean.real

    distance = (
        float(mean_difference @ mean_difference)
        + float(np.trace(real_covariance))
        + float(np.trace(generated_covariance))
        - 2.0 * float(np.trace(covariance_mean))
    )
    # Round-off can produce tiny negative values for identical distributions.
    return max(distance, 0.0)


def _polynomial_kernel(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dimension = first.shape[1]
    return (first @ second.T / float(dimension) + 1.0) ** 3


def _unbiased_mmd2(first: np.ndarray, second: np.ndarray) -> float:
    count = first.shape[0]
    if count != second.shape[0] or count < 2:
        raise ValueError("unbiased MMD requires equal subsets containing at least two samples")
    first_kernel = _polynomial_kernel(first, first)
    second_kernel = _polynomial_kernel(second, second)
    cross_kernel = _polynomial_kernel(first, second)
    first_term = (first_kernel.sum() - np.trace(first_kernel)) / (count * (count - 1))
    second_term = (second_kernel.sum() - np.trace(second_kernel)) / (
        count * (count - 1)
    )
    return float(first_term + second_term - 2.0 * cross_kernel.mean())


def kid_from_features(
    real_features: np.ndarray,
    generated_features: np.ndarray,
    subset_size: int = 1000,
    num_subsets: int = 100,
    seed: int = 42,
) -> dict[str, float | int]:
    """Calculate polynomial-kernel KID with deterministic repeated subsets."""

    real, generated = _validate_feature_pair(real_features, generated_features)
    if subset_size < 2 or num_subsets < 1:
        raise ValueError("KID subset_size must be >=2 and num_subsets must be positive")
    actual_subset_size = min(subset_size, real.shape[0], generated.shape[0])
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(num_subsets):
        real_indices = rng.choice(real.shape[0], actual_subset_size, replace=False)
        generated_indices = rng.choice(
            generated.shape[0], actual_subset_size, replace=False
        )
        estimates.append(
            _unbiased_mmd2(real[real_indices], generated[generated_indices])
        )
    values = np.asarray(estimates, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "num_subsets": int(num_subsets),
        "subset_size": int(actual_subset_size),
        "seed": int(seed),
    }


def finite_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    """Return JSON-safe descriptive statistics while accounting for non-finite values."""

    array = np.asarray(list(values), dtype=np.float64)
    finite = array[np.isfinite(array)]
    result: dict[str, float | int | None] = {
        "n": int(array.size),
        "finite_n": int(finite.size),
        "nonfinite_n": int(array.size - finite.size),
        "mean": None,
        "std": None,
        "median": None,
        "p2_5": None,
        "p97_5": None,
        "min": None,
        "max": None,
    }
    if finite.size == 0:
        return result
    result.update(
        {
            "mean": float(finite.mean()),
            "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
            "median": float(np.median(finite)),
            "p2_5": float(np.quantile(finite, 0.025)),
            "p97_5": float(np.quantile(finite, 0.975)),
            "min": float(finite.min()),
            "max": float(finite.max()),
        }
    )
    return result


def validate_protocol_payload(payload: Mapping[str, Any]) -> None:
    """Reject incomplete generation protocols before expensive inference starts."""

    required = {
        "version",
        "method",
        "checkpoint_sha256",
        "split_manifest_sha256",
        "evaluation_cell_id_sha256",
        "evaluation_cell_count",
        "generation_seeds",
        "solver",
        "generation_steps",
        "guidance_scale",
        "weights",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"generation protocol is missing required fields: {missing}")
    if int(payload["evaluation_cell_count"]) < 1:
        raise ValueError("generation protocol contains no evaluation cells")
    if not payload["generation_seeds"]:
        raise ValueError("generation protocol contains no generation seeds")
    if not math.isfinite(float(payload["guidance_scale"])):
        raise ValueError("generation guidance scale must be finite")
