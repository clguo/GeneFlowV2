"""Pure helpers for inference-only counterfactual ablations.

These functions deliberately do not depend on GeneFlow checkpoints.  They
construct matched SDEdit states and reconstruction-corrected output variants
that can be unit tested on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from src.predictor_guidance import feathered_roi


@dataclass(frozen=True)
class OutputSpecification:
    """One deterministic way to turn paired generations into an edit."""

    method: str
    dilation: int | None = None

    @property
    def label(self) -> str:
        if self.dilation is None:
            return self.method
        return f"{self.method}_d{self.dilation}"


def build_output_specifications(
    methods: list[str],
    dilations: list[int],
) -> list[OutputSpecification]:
    """Expand ROI methods over dilations without duplicating global methods."""
    allowed = {
        "raw_target",
        "global_residual",
        "roi_residual",
        "roi_replacement",
    }
    unknown = sorted(set(methods).difference(allowed))
    if unknown:
        raise ValueError(f"Unknown output methods: {unknown}")
    if any(value < 0 or (value != 0 and value % 2 == 0) for value in dilations):
        raise ValueError("ROI dilations must be zero or positive odd integers")

    result: list[OutputSpecification] = []
    for method in methods:
        if method.startswith("roi_"):
            result.extend(
                OutputSpecification(method, int(dilation))
                for dilation in dilations
            )
        else:
            result.append(OutputSpecification(method))
    return result


def matched_sdedit_state(
    real_images: torch.Tensor,
    time_value: float,
    seed: int,
    stochastic_path_noise: float = 0.05,
) -> torch.Tensor:
    """Sample the GeneFlowV2 training path at a fixed time using reproducible noise.

    The same returned state must be reused for the source-RNA and target-RNA
    trajectories.  In GeneFlowV2's convention t=0 is noise and t=1 is the image.
    """
    if real_images.ndim != 4:
        raise ValueError("real_images must have shape [B,C,H,W]")
    if not 0.0 < time_value < 1.0:
        raise ValueError("SDEdit time must lie strictly inside (0,1)")
    if stochastic_path_noise < 0:
        raise ValueError("stochastic_path_noise must be non-negative")

    generator = torch.Generator(device=real_images.device)
    generator.manual_seed(int(seed))
    start_noise = torch.randn(
        real_images.shape,
        generator=generator,
        device=real_images.device,
        dtype=real_images.dtype,
    )
    stochastic = torch.randn(
        real_images.shape,
        generator=generator,
        device=real_images.device,
        dtype=real_images.dtype,
    )
    coefficient = math.sin(float(time_value) * math.pi / 2.0)
    return (
        coefficient * real_images
        + (1.0 - coefficient) * start_noise
        + (1.0 - float(time_value))
        * float(stochastic_path_noise)
        * stochastic
    )


def apply_output_specification(
    source_real: torch.Tensor,
    source_generated: torch.Tensor,
    target_generated: torch.Tensor,
    roi: torch.Tensor,
    specification: OutputSpecification,
    feather: int,
) -> torch.Tensor:
    """Build one output; residual/replacement modes preserve auxiliary channels."""
    if source_real.ndim != 4:
        raise ValueError("source_real must have shape [B,C,H,W]")
    if source_generated.shape != source_real.shape:
        raise ValueError("source_generated shape differs from source_real")
    if target_generated.shape != source_real.shape:
        raise ValueError("target_generated shape differs from source_real")
    expected_roi = (
        source_real.shape[0],
        1,
        source_real.shape[2],
        source_real.shape[3],
    )
    if roi.shape != expected_roi:
        raise ValueError(f"roi must have shape {expected_roi}")
    if source_real.shape[1] < 3:
        raise ValueError("RGB channels are required")

    method = specification.method
    if method == "raw_target":
        return target_generated.clamp(0.0, 1.0)

    result = source_real.clone()
    if method == "global_residual":
        result[:, :3] = (
            source_real[:, :3]
            + target_generated[:, :3]
            - source_generated[:, :3]
        ).clamp(0.0, 1.0)
        return result

    if specification.dilation is None:
        raise ValueError(f"{method} requires a dilation")
    blend = feathered_roi(
        roi.to(source_real),
        dilation=int(specification.dilation),
        feather=int(feather),
    )
    if method == "roi_residual":
        residual = target_generated[:, :3] - source_generated[:, :3]
        result[:, :3] = (
            source_real[:, :3] + blend * residual
        ).clamp(0.0, 1.0)
        return result
    if method == "roi_replacement":
        result[:, :3] = (
            (1.0 - blend) * source_real[:, :3]
            + blend * target_generated[:, :3]
        ).clamp(0.0, 1.0)
        return result
    raise ValueError(f"Unknown output method: {method}")
