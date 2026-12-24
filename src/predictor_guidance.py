"""Predictor guidance for a frozen rectified-flow image generator.

This module is intentionally independent of GeneFlow model definitions.  A
caller supplies a velocity function and a frozen H&E->RNA predictor.  At every
Euler step, the predictor scores a first-order endpoint estimate

    x_1_hat = x_t + (1 - t) v_theta(x_t, t, y)

and its RNA loss gradient is added only inside a fixed target-cell ROI.
Generator and predictor parameters are never updated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn.functional as F


@dataclass
class PredictorGuidanceResult:
    image: torch.Tensor
    heatmap: torch.Tensor
    target_losses: list[float]
    preserve_losses: list[float]
    guidance_rms: list[float]


def dilate_roi(roi: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Return a binary [B,1,H,W] ROI, optionally dilated."""
    if roi.ndim != 4 or roi.shape[1] != 1:
        raise ValueError("roi must have shape [batch, 1, height, width]")
    if kernel_size < 0 or (
        kernel_size != 0 and kernel_size % 2 == 0
    ):
        raise ValueError("kernel_size must be zero or a positive odd integer")
    result = (roi > 0.5).to(dtype=torch.float32)
    if kernel_size > 1:
        result = F.max_pool2d(
            result,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
    return result


def late_cosine_schedule(
    time_value: float,
    start: float = 0.20,
) -> float:
    """Zero guidance for noisy early states, then a smooth late ramp."""
    if not 0.0 <= start < 1.0:
        raise ValueError("start must be in [0, 1)")
    if time_value <= start:
        return 0.0
    progress = min(max((time_value - start) / (1.0 - start), 0.0), 1.0)
    return float(0.5 - 0.5 * torch.cos(torch.tensor(torch.pi * progress)))


def calibrated_desired_prediction(
    source_prediction_z: torch.Tensor,
    source_expression: torch.Tensor,
    target_expression: torch.Tensor,
    gene_std: torch.Tensor,
    maximum_shift_z: float = 3.0,
) -> torch.Tensor:
    """Translate the predictor's source baseline by the intended RNA delta.

    Absolute H&E->RNA predictions are often biased.  Guiding toward
    ``F(source) + (target-source)/std`` asks for the intended change rather than
    forcing the predictor to reproduce an absolute expression value it may not
    be calibrated to estimate.
    """
    if maximum_shift_z <= 0:
        raise ValueError("maximum_shift_z must be positive")
    intended_shift = (target_expression - source_expression) / gene_std.clamp_min(
        1e-6
    )
    intended_shift = intended_shift.clamp(
        min=-maximum_shift_z, max=maximum_shift_z
    )
    return source_prediction_z + intended_shift


def predictor_rna_loss(
    prediction_z: torch.Tensor,
    desired_prediction_z: torch.Tensor,
    source_prediction_z: torch.Tensor,
    target_indices: Sequence[int],
    preserve_indices: Sequence[int] | None = None,
    preserve_weight: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target selected genes and weakly preserve the remaining RNA prediction."""
    if prediction_z.ndim != 2:
        raise ValueError("prediction_z must have shape [batch, genes]")
    if prediction_z.shape != desired_prediction_z.shape:
        raise ValueError("prediction and desired_prediction shapes differ")
    if prediction_z.shape != source_prediction_z.shape:
        raise ValueError("prediction and source_prediction shapes differ")
    if not target_indices:
        raise ValueError("target_indices cannot be empty")
    if preserve_weight < 0:
        raise ValueError("preserve_weight must be non-negative")

    target = torch.as_tensor(
        target_indices, dtype=torch.long, device=prediction_z.device
    )
    target_loss = F.smooth_l1_loss(
        prediction_z[:, target],
        desired_prediction_z[:, target],
    )
    if not preserve_indices or preserve_weight == 0:
        preserve_loss = prediction_z.new_zeros(())
    else:
        preserve = torch.as_tensor(
            preserve_indices, dtype=torch.long, device=prediction_z.device
        )
        preserve_loss = F.smooth_l1_loss(
            prediction_z[:, preserve],
            source_prediction_z[:, preserve],
        )
    return target_loss, preserve_weight * preserve_loss


def _predictor_input(endpoint: torch.Tensor, roi: torch.Tensor) -> torch.Tensor:
    if endpoint.shape[1] < 3:
        raise ValueError("The generated state must contain RGB channels")
    return torch.cat([endpoint[:, :3], roi.to(endpoint)], dim=1)


def _masked_rms(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.expand_as(tensor)
    count = expanded.sum().clamp_min(1.0)
    return torch.sqrt((tensor.square() * expanded).sum() / count + 1e-12)


def _gaussian_kernel(
    kernel_size: int,
    sigma: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if kernel_size <= 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer greater than one")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    coordinates = torch.arange(
        kernel_size, device=device, dtype=torch.float32
    ) - kernel_size // 2
    one_dimensional = torch.exp(
        -0.5 * coordinates.square() / float(sigma * sigma)
    )
    one_dimensional = one_dimensional / one_dimensional.sum()
    kernel = one_dimensional[:, None] * one_dimensional[None, :]
    return kernel.to(dtype=dtype)


def smooth_spatial_gradient(
    gradient: torch.Tensor,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Suppress isolated high-frequency predictor-gradient pixels."""
    if kernel_size in (0, 1):
        return gradient
    if gradient.ndim != 4:
        raise ValueError("gradient must have shape [batch, channels, height, width]")
    kernel = _gaussian_kernel(
        kernel_size,
        sigma,
        device=gradient.device,
        dtype=gradient.dtype,
    )
    weights = kernel[None, None].expand(
        gradient.shape[1], 1, kernel_size, kernel_size
    )
    return F.conv2d(
        gradient,
        weights,
        padding=kernel_size // 2,
        groups=gradient.shape[1],
    )


def _eot_predictor_input(
    endpoint: torch.Tensor,
    roi: torch.Tensor,
    sample_index: int,
    brightness: float,
    contrast: float,
    noise_std: float,
) -> torch.Tensor:
    """Mild differentiable stain perturbation for robust EOT gradients."""
    rgb = endpoint[:, :3]
    if sample_index > 0:
        batch_shape = (len(rgb), 1, 1, 1)
        if brightness > 0:
            factor = 1.0 + (
                2.0
                * torch.rand(batch_shape, device=rgb.device, dtype=rgb.dtype)
                - 1.0
            ) * brightness
            rgb = rgb * factor
        if contrast > 0:
            factor = 1.0 + (
                2.0
                * torch.rand(batch_shape, device=rgb.device, dtype=rgb.dtype)
                - 1.0
            ) * contrast
            mean = rgb.mean(dim=(2, 3), keepdim=True)
            rgb = (rgb - mean) * factor + mean
        if noise_std > 0:
            rgb = rgb + noise_std * torch.randn_like(rgb)
        rgb = rgb.clamp(0.0, 1.0)
    return torch.cat([rgb, roi.to(rgb)], dim=1)


def feathered_roi(
    roi: torch.Tensor,
    dilation: int = 7,
    feather: int = 5,
) -> torch.Tensor:
    """Create a soft target-cell blend mask for residual transport."""
    mask = dilate_roi(roi, dilation).to(roi)
    if feather in (0, 1):
        return mask
    if feather < 0 or feather % 2 == 0:
        raise ValueError("feather must be zero, one, or a positive odd integer")
    return F.avg_pool2d(
        mask,
        kernel_size=feather,
        stride=1,
        padding=feather // 2,
    ).clamp(0.0, 1.0)


def transport_counterfactual(
    source_real: torch.Tensor,
    source_reconstruction: torch.Tensor,
    target_generated: torch.Tensor,
    roi: torch.Tensor,
    dilation: int = 7,
    feather: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transport only the generated target-cell residual onto the real image."""
    if (
        source_real.ndim != 4
        or source_reconstruction.shape != source_real.shape
        or target_generated.shape != source_real.shape
    ):
        raise ValueError(
            "source, reconstruction, and generated must share [B,C,H,W]"
        )
    if source_real.shape[1] < 3:
        raise ValueError("counterfactual transport requires RGB channels")
    if roi.shape != (
        source_real.shape[0],
        1,
        source_real.shape[2],
        source_real.shape[3],
    ):
        raise ValueError("roi shape does not match the image batch")
    blend = feathered_roi(roi.to(source_real), dilation, feather)
    result = source_real.clone()
    residual = target_generated[:, :3] - source_reconstruction[:, :3]
    result[:, :3] = (
        source_real[:, :3] + blend * residual
    ).clamp(0.0, 1.0)
    # Auxiliary generator channels and the fixed target-cell mask are not
    # counterfactual morphology and therefore remain exactly source-valued.
    if result.shape[1] > 3:
        result[:, 3:] = source_real[:, 3:]
    return result, blend


def guided_euler_integrate(
    velocity_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None],
        torch.Tensor,
    ],
    predictor: torch.nn.Module,
    initial: torch.Tensor,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    source_expression: torch.Tensor,
    target_expression: torch.Tensor,
    source_prediction_z: torch.Tensor,
    gene_std: torch.Tensor,
    target_indices: Sequence[int],
    roi: torch.Tensor,
    num_steps: int = 50,
    guidance_scale: float = 0.25,
    guidance_start: float = 0.20,
    roi_dilation: int = 7,
    preserve_indices: Sequence[int] | None = None,
    preserve_weight: float = 0.05,
    maximum_shift_z: float = 3.0,
    velocity_rms_floor: float = 0.02,
    eot_samples: int = 1,
    eot_brightness: float = 0.0,
    eot_contrast: float = 0.0,
    eot_noise_std: float = 0.0,
    gradient_smoothing_kernel: int = 0,
    gradient_smoothing_sigma: float = 1.0,
    gradient_clip_rms: float = 0.0,
) -> PredictorGuidanceResult:
    """Integrate a frozen flow with ROI-restricted endpoint predictor guidance."""
    if initial.ndim != 4:
        raise ValueError("initial must have shape [batch, channels, height, width]")
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if guidance_scale < 0:
        raise ValueError("guidance_scale must be non-negative")
    if velocity_rms_floor <= 0:
        raise ValueError("velocity_rms_floor must be positive")
    if eot_samples < 1:
        raise ValueError("eot_samples must be positive")
    for name, value in (
        ("eot_brightness", eot_brightness),
        ("eot_contrast", eot_contrast),
        ("eot_noise_std", eot_noise_std),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if eot_brightness > 0.25 or eot_contrast > 0.25:
        raise ValueError("EOT brightness and contrast must not exceed 0.25")
    if gradient_smoothing_kernel not in (0, 1) and (
        gradient_smoothing_kernel < 3
        or gradient_smoothing_kernel % 2 == 0
    ):
        raise ValueError(
            "gradient_smoothing_kernel must be zero, one, or an odd integer >= 3"
        )
    if gradient_smoothing_sigma <= 0:
        raise ValueError("gradient_smoothing_sigma must be positive")
    if gradient_clip_rms < 0:
        raise ValueError("gradient_clip_rms must be non-negative")
    batch_size = initial.shape[0]
    if expression.shape[0] != batch_size:
        raise ValueError("expression batch size differs from initial")

    device = initial.device
    fixed_roi = dilate_roi(roi.to(device), roi_dilation).to(initial.dtype)
    if fixed_roi.shape[0] == 1 and batch_size > 1:
        fixed_roi = fixed_roi.expand(batch_size, -1, -1, -1)
    if fixed_roi.shape != (batch_size, 1, initial.shape[2], initial.shape[3]):
        raise ValueError("ROI shape does not match the generated image batch")

    desired_prediction_z = calibrated_desired_prediction(
        source_prediction_z.to(device),
        source_expression.to(device),
        target_expression.to(device),
        gene_std.to(device),
        maximum_shift_z=maximum_shift_z,
    )
    state = initial.detach().clone()
    heatmap = torch.zeros(
        batch_size,
        1,
        initial.shape[2],
        initial.shape[3],
        dtype=torch.float32,
        device=device,
    )
    target_losses: list[float] = []
    preserve_losses: list[float] = []
    guidance_rms_values: list[float] = []
    dt = 1.0 / num_steps

    for step in range(num_steps):
        time_value = step * dt
        times = torch.full(
            (batch_size,),
            time_value,
            dtype=state.dtype,
            device=device,
        )
        with torch.no_grad():
            base_velocity = velocity_fn(state, times, expression, gene_mask)

        schedule = late_cosine_schedule(time_value, start=guidance_start)
        if guidance_scale == 0 or schedule == 0:
            target_losses.append(0.0)
            preserve_losses.append(0.0)
            guidance_rms_values.append(0.0)
            state = (state + dt * base_velocity).detach()
            continue

        state_for_gradient = state.detach().requires_grad_(True)
        # Stop-gradient through the generator velocity keeps this a first-order
        # universal-guidance step and avoids retaining the large GeneFlowV2 graph.
        endpoint = (
            state_for_gradient
            + (1.0 - time_value) * base_velocity.detach()
        ).clamp(0.0, 1.0)
        eot_target_losses = []
        eot_preserve_losses = []
        for sample_index in range(eot_samples):
            prediction_z = predictor(
                _eot_predictor_input(
                    endpoint,
                    fixed_roi,
                    sample_index,
                    eot_brightness,
                    eot_contrast,
                    eot_noise_std,
                )
            )
            eot_target_loss, eot_preserve_loss = predictor_rna_loss(
                prediction_z,
                desired_prediction_z,
                source_prediction_z.to(device),
                target_indices,
                preserve_indices=preserve_indices,
                preserve_weight=preserve_weight,
            )
            eot_target_losses.append(eot_target_loss)
            eot_preserve_losses.append(eot_preserve_loss)
        target_loss = torch.stack(eot_target_losses).mean()
        preserve_loss = torch.stack(eot_preserve_losses).mean()
        total_loss = target_loss + preserve_loss
        gradient = torch.autograd.grad(
            total_loss, state_for_gradient, only_inputs=True
        )[0]

        channel_mask = torch.zeros_like(gradient)
        channel_mask[:, :3] = fixed_roi
        masked_gradient = gradient * channel_mask
        masked_gradient = smooth_spatial_gradient(
            masked_gradient,
            kernel_size=gradient_smoothing_kernel,
            sigma=gradient_smoothing_sigma,
        )
        # Smoothing must never leak gradient into the background or auxiliary
        # channels.
        masked_gradient = masked_gradient * channel_mask
        if gradient_clip_rms > 0:
            preclip_rms = _masked_rms(
                masked_gradient[:, :3], fixed_roi
            )
            limit = gradient_clip_rms * preclip_rms
            masked_gradient = masked_gradient.clamp(
                min=-limit, max=limit
            )
        gradient_rms = _masked_rms(masked_gradient[:, :3], fixed_roi)
        velocity_rms = _masked_rms(base_velocity[:, :3], fixed_roi)
        reference_rms = velocity_rms.clamp_min(velocity_rms_floor)
        normalized_gradient = (
            masked_gradient / gradient_rms.clamp_min(1e-8) * reference_rms
        )
        guidance_velocity = (
            guidance_scale * schedule * normalized_gradient
        )
        guided_velocity = base_velocity - guidance_velocity
        state = (state + dt * guided_velocity).detach()

        heatmap = heatmap + (
            masked_gradient[:, :3].detach().abs().mean(dim=1, keepdim=True)
            * schedule
        ).float()
        target_losses.append(float(target_loss.detach()))
        preserve_losses.append(float(preserve_loss.detach()))
        guidance_rms_values.append(
            float(_masked_rms(guidance_velocity[:, :3], fixed_roi).detach())
        )

    heatmap = heatmap / max(num_steps, 1)
    return PredictorGuidanceResult(
        image=state.clamp(0.0, 1.0),
        heatmap=heatmap,
        target_losses=target_losses,
        preserve_losses=preserve_losses,
        guidance_rms=guidance_rms_values,
    )
