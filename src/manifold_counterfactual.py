"""Dependency-light primitives for GeneFlowV2 manifold counterfactual evaluation."""

from __future__ import annotations

import numpy as np
import torch

from src.predictor_guidance import feathered_roi
from src.vce_evaluation import residual_artifact_metrics, vector_cosine


def global_ssim(first: torch.Tensor, second: torch.Tensor) -> float:
    """Channel-wise global SSIM without a scikit-image dependency."""
    first = first.float().flatten(1)
    second = second.float().flatten(1)
    mean_first = first.mean(dim=1)
    mean_second = second.mean(dim=1)
    centered_first = first - mean_first[:, None]
    centered_second = second - mean_second[:, None]
    var_first = centered_first.square().mean(dim=1)
    var_second = centered_second.square().mean(dim=1)
    covariance = (centered_first * centered_second).mean(dim=1)
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_first * mean_second + c1) * (2 * covariance + c2)) / (
        (mean_first.square() + mean_second.square() + c1)
        * (var_first + var_second + c2)
    )
    return float(score.mean())


def paired_latent_jitter(
    latent: torch.Tensor,
    roi: torch.Tensor,
    scale: float,
    seed: int,
    dilation: int,
    feather: int,
) -> torch.Tensor:
    """Jitter the inverted RGB latent locally; source/target reuse it exactly."""
    if scale == 0:
        return latent.clone()
    generator = torch.Generator(device=latent.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(
        latent[:, :3].shape,
        generator=generator,
        device=latent.device,
        dtype=latent.dtype,
    )
    blend = feathered_roi(roi.to(latent), dilation, feather)
    result = latent.clone()
    result[:, :3] = result[:, :3] + float(scale) * noise * blend
    return result


def predictor_metrics_from_z(
    baseline_z: torch.Tensor,
    generated_z: torch.Tensor,
    checkpoint: dict,
    source_expression: torch.Tensor,
    target_expression: torch.Tensor,
    target_program: str,
    indices_by_program: dict[str, list[int]],
    selected_indices: list[int],
    maximum_shift_z: float,
) -> dict[str, float | int]:
    gene_std = checkpoint["gene_std"].float().clamp_min(1e-6)
    intended_shift = (
        (target_expression.float() - source_expression.float()) / gene_std
    ).clamp(-maximum_shift_z, maximum_shift_z)
    predicted_delta = generated_z.float() - baseline_z.float()
    selected = torch.as_tensor(selected_indices, dtype=torch.long)
    intended = intended_shift[selected]
    observed = predicted_delta[selected]
    desired = baseline_z[selected] + intended
    baseline_distance = torch.linalg.vector_norm(intended)
    generated_distance = torch.linalg.vector_norm(
        generated_z[selected] - desired
    )
    norm_squared = intended.square().sum()
    projection = (
        float(torch.dot(observed, intended) / norm_squared)
        if float(norm_squared) > 0
        else 0.0
    )
    opposite = (
        "epithelial" if target_program == "melanoma" else "melanoma"
    )
    target_indices = torch.as_tensor(
        indices_by_program[target_program], dtype=torch.long
    )
    opposite_indices = torch.as_tensor(
        indices_by_program[opposite], dtype=torch.long
    )
    target_delta = float(predicted_delta[target_indices].mean())
    opposite_delta = float(predicted_delta[opposite_indices].mean())
    excluded = set(selected_indices)
    preserve = torch.as_tensor(
        [
            index
            for index in range(len(predicted_delta))
            if index not in excluded
        ],
        dtype=torch.long,
    )
    preservation = (
        float(predicted_delta[preserve].abs().mean())
        if len(preserve)
        else 0.0
    )
    return {
        "target_distance_gain_z": float(
            (baseline_distance - generated_distance)
            / np.sqrt(max(len(selected_indices), 1))
        ),
        "direction_cosine": vector_cosine(observed, intended),
        "projection_fraction": projection,
        "target_program_delta_z": target_delta,
        "opposite_program_delta_z": opposite_delta,
        "dual_margin_delta_z": target_delta - opposite_delta,
        "outside_intervention_abs_delta_z": preservation,
        "dual_sign_success": int(
            target_delta > 0 and opposite_delta < 0
        ),
    }


def image_change_metrics(
    source: torch.Tensor,
    generated: torch.Tensor,
    roi: torch.Tensor,
) -> dict[str, float]:
    residual = generated[:3].float() - source[:3].float()
    inside = (roi > 0.5).expand_as(residual)
    outside = ~inside
    roi_l1 = (
        float(residual.abs().masked_select(inside).mean())
        if bool(inside.any())
        else 0.0
    )
    background_l1 = (
        float(residual.abs().masked_select(outside).mean())
        if bool(outside.any())
        else 0.0
    )
    return {
        "ssim_to_real_source": global_ssim(
            generated[:3], source[:3]
        ),
        "rgb_l1_to_real_source": float(residual.abs().mean()),
        "roi_rgb_l1_to_real_source": roi_l1,
        "background_rgb_l1_to_real_source": background_l1,
        "roi_to_background_change_ratio": roi_l1
        / (background_l1 + 1e-12),
        **residual_artifact_metrics(source, generated, roi),
    }
