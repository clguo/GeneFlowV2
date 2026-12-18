"""Evaluation primitives for predictor-guided visual counterfactuals."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def select_preserve_indices(
    scope: str,
    target_program: str,
    indices_by_program: dict[str, list[int]],
    gene_count: int,
    intervention_indices: Sequence[int] | None = None,
) -> list[int]:
    target = set(indices_by_program[target_program])
    if scope == "none":
        return []
    if scope == "opposite_program":
        opposite = "epithelial" if target_program == "melanoma" else "melanoma"
        return list(indices_by_program[opposite])
    if scope == "all_non_target":
        return [index for index in range(gene_count) if index not in target]
    if scope == "outside_intervention":
        excluded = set(intervention_indices or indices_by_program[target_program])
        return [index for index in range(gene_count) if index not in excluded]
    raise ValueError(f"Unknown preserve scope: {scope}")


def select_guidance_indices(
    scope: str,
    variant: str,
    target_program: str,
    indices_by_program: dict[str, list[int]],
    gene_count: int,
) -> list[int]:
    """Select the RNA coordinates that the predictor gradient must change."""
    target = list(indices_by_program[target_program])
    if scope == "target_program":
        return target
    if scope != "intervention":
        raise ValueError(f"Unknown guidance gene scope: {scope}")
    if variant == "target_program":
        return target
    if variant == "dual_program":
        opposite = "epithelial" if target_program == "melanoma" else "melanoma"
        return sorted(set(target + list(indices_by_program[opposite])))
    if variant == "full_prototype":
        return list(range(gene_count))
    raise ValueError(f"Unknown intervention variant: {variant}")


def vector_cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
    if float(denominator) == 0:
        return 0.0
    return float(torch.dot(first.flatten(), second.flatten()) / denominator)


@torch.inference_mode()
def predictor_vce_metrics(
    model,
    checkpoint: dict,
    baseline: torch.Tensor,
    generated: torch.Tensor,
    roi: torch.Tensor,
    source_expression: torch.Tensor,
    target_expression: torch.Tensor,
    target_program: str,
    indices_by_program: dict[str, list[int]],
    intervention_indices: list[int],
    maximum_shift_z: float,
) -> dict[str, float | int]:
    """Measure target-model fidelity or cross-model transfer in program space.

    The desired endpoint is calibrated independently for each predictor as
    F(source) + clipped((target RNA - source RNA) / gene std).  Consequently,
    the guide result is a legitimate VCE target-model metric, while the same
    quantity from a separately trained predictor measures transfer.
    """
    device = next(model.parameters()).device
    images = torch.stack(
        [
            torch.cat([baseline[:3], roi], dim=0),
            torch.cat([generated[:3], roi], dim=0),
        ],
        dim=0,
    ).to(device)
    prediction_z = model(images).float().cpu()
    gene_std = checkpoint["gene_std"].float().clamp_min(1e-6)
    intended_shift = (
        (target_expression.float() - source_expression.float()) / gene_std
    ).clamp(min=-maximum_shift_z, max=maximum_shift_z)
    desired_prediction_z = prediction_z[0] + intended_shift
    predicted_delta = prediction_z[1] - prediction_z[0]

    selected = torch.as_tensor(intervention_indices, dtype=torch.long)
    selected_shift = intended_shift[selected]
    selected_delta = predicted_delta[selected]
    baseline_distance = torch.linalg.vector_norm(selected_shift)
    generated_distance = torch.linalg.vector_norm(
        prediction_z[1, selected] - desired_prediction_z[selected]
    )
    intended_norm_squared = selected_shift.square().sum()
    if float(intended_norm_squared) > 0:
        projection = float(
            torch.dot(selected_delta, selected_shift) / intended_norm_squared
        )
    else:
        projection = 0.0

    opposite_program = (
        "epithelial" if target_program == "melanoma" else "melanoma"
    )
    target_indices = torch.as_tensor(
        indices_by_program[target_program], dtype=torch.long
    )
    opposite_indices = torch.as_tensor(
        indices_by_program[opposite_program], dtype=torch.long
    )
    target_delta = float(predicted_delta[target_indices].mean())
    opposite_delta = float(predicted_delta[opposite_indices].mean())
    baseline_margin = float(
        prediction_z[0, target_indices].mean()
        - prediction_z[0, opposite_indices].mean()
    )
    generated_margin = float(
        prediction_z[1, target_indices].mean()
        - prediction_z[1, opposite_indices].mean()
    )
    return {
        "vce_intervention_gene_count": len(intervention_indices),
        "vce_calibrated_target_distance_gain_z": float(
            (baseline_distance - generated_distance)
            / np.sqrt(max(len(intervention_indices), 1))
        ),
        "vce_intervention_direction_cosine": vector_cosine(
            selected_delta, selected_shift
        ),
        "vce_intervention_projection_fraction": projection,
        "vce_target_program_delta_z": target_delta,
        "vce_opposite_program_delta_z": opposite_delta,
        "vce_dual_margin_delta_z": target_delta - opposite_delta,
        "vce_target_program_up_success": int(target_delta > 0),
        "vce_opposite_program_down_success": int(opposite_delta < 0),
        "vce_dual_sign_success": int(
            target_delta > 0 and opposite_delta < 0
        ),
        "vce_target_preference_margin_baseline_z": baseline_margin,
        "vce_target_preference_margin_generated_z": generated_margin,
        "vce_target_preference_margin_delta_z": (
            generated_margin - baseline_margin
        ),
        "vce_target_preference_flip": int(
            baseline_margin <= 0 < generated_margin
        ),
    }


def residual_artifact_metrics(
    baseline: torch.Tensor,
    generated: torch.Tensor,
    roi: torch.Tensor,
) -> dict[str, float]:
    """Quantify high-frequency residuals that often reveal predictor shortcuts."""
    residual = generated[:3].float() - baseline[:3].float()
    mask = (roi > 0.5).float()
    expanded = mask.expand_as(residual)
    denominator = expanded.sum().clamp_min(1.0)
    roi_l1 = (residual.abs() * expanded).sum() / denominator
    blurred = F.avg_pool2d(
        residual[None], kernel_size=5, stride=1, padding=2
    )[0]
    high_frequency = residual - blurred
    high_frequency_l1 = (
        high_frequency.abs() * expanded
    ).sum() / denominator

    horizontal_mask = mask[:, :, 1:] * mask[:, :, :-1]
    vertical_mask = mask[:, 1:, :] * mask[:, :-1, :]
    horizontal = (residual[:, :, 1:] - residual[:, :, :-1]).abs()
    vertical = (residual[:, 1:, :] - residual[:, :-1, :]).abs()
    horizontal_tv = (
        (horizontal * horizontal_mask).sum()
        / horizontal_mask.expand_as(horizontal).sum().clamp_min(1.0)
    )
    vertical_tv = (
        (vertical * vertical_mask).sum()
        / vertical_mask.expand_as(vertical).sum().clamp_min(1.0)
    )
    return {
        "residual_roi_high_frequency_l1": float(high_frequency_l1),
        "residual_roi_high_frequency_fraction": float(
            high_frequency_l1 / roi_l1.clamp_min(1e-12)
        ),
        "residual_roi_total_variation": float(
            0.5 * (horizontal_tv + vertical_tv)
        ),
    }
