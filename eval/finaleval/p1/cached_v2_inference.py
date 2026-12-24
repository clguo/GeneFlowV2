#!/usr/bin/env python3
"""Inference-only GeneFlowV2 helpers that cache fixed RNA conditioning."""

from __future__ import annotations

from typing import Any

import torch

from src.generation_evaluation import adaptive_dopri5_integrate, fixed_step_integrate


def supports_cached_v2(model: Any) -> bool:
    return hasattr(model, "rna_encoder") and hasattr(model, "unet")


def _select(conditioning: Any, indices: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "rna_embedding": conditioning.global_embedding.index_select(0, indices),
        "gene_tokens": conditioning.spatial_tokens.index_select(0, indices),
        "gene_token_mask": conditioning.spatial_token_mask.index_select(0, indices),
    }


def _time_tensor(state: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(time):
        result = time.to(device=state.device, dtype=state.dtype)
        if result.shape != (state.shape[0],):
            raise ValueError(f"invalid time shape {tuple(result.shape)}")
        return result
    return torch.full(
        (state.shape[0],), float(time), device=state.device, dtype=state.dtype
    )


@torch.inference_mode()
def precompute_conditioning(
    model: Any,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    guidance_scale: float,
) -> tuple[Any, Any | None]:
    batch_size = expression.shape[0]
    conditional = torch.ones(batch_size, dtype=torch.bool, device=expression.device)
    cond = model.rna_encoder.encode_conditioning(
        expression, gene_mask=gene_mask, condition_present=conditional,
        return_attention=False,
    )
    if float(guidance_scale) == 1.0:
        return cond, None
    unconditional = torch.zeros(batch_size, dtype=torch.bool, device=expression.device)
    uncond = model.rna_encoder.encode_conditioning(
        expression, gene_mask=gene_mask, condition_present=unconditional,
        return_attention=False,
    )
    return cond, uncond


def make_cached_velocity(
    model: Any,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    guidance_scale: float,
):
    cond, uncond = precompute_conditioning(model, expression, gene_mask, guidance_scale)

    def velocity(
        state: torch.Tensor,
        time: float | torch.Tensor,
        indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if indices is None:
            indices = torch.arange(state.shape[0], device=state.device)
        time_value = _time_tensor(state, time)
        conditional_value = model.unet(state, time_value, extra=_select(cond, indices))
        if uncond is None:
            return conditional_value
        unconditional_value = model.unet(state, time_value, extra=_select(uncond, indices))
        return unconditional_value + float(guidance_scale) * (
            conditional_value - unconditional_value
        )

    return velocity


@torch.inference_mode()
def generate_cached_v2_batch(
    model: Any,
    expression: torch.Tensor,
    gene_mask: torch.Tensor | None,
    initial_noise: torch.Tensor,
    args: Any,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    state = initial_noise.to(device=expression.device, dtype=expression.dtype).clone()
    velocity = make_cached_velocity(model, expression, gene_mask, float(args.guidance_scale))
    if args.solver in {"euler", "rk4"}:
        state, nfe = fixed_step_integrate(
            lambda current, time: velocity(current, time), state,
            args.gen_steps, args.solver,
        )
        diagnostics: dict[str, float | int] = {
            "nfe": nfe,
            "accepted_steps_min": args.gen_steps,
            "accepted_steps_max": args.gen_steps,
            "rejected_steps_total": 0,
            "attempts_max": args.gen_steps,
            "final_time_min": 1.0,
        }
    else:
        state, diagnostics = adaptive_dopri5_integrate(
            lambda current, times, indices: velocity(current, times, indices),
            state,
            max_steps=args.gen_steps,
            initial_dt=args.dopri5_initial_dt,
            rtol=args.dopri5_rtol,
            atol=args.dopri5_atol,
        )
    if not torch.isfinite(state).all():
        raise FloatingPointError("cached GeneFlowV2 integration returned NaN/Inf")
    diagnostics = dict(diagnostics)
    diagnostics["preclip_below_zero_fraction"] = float(
        (state < 0.0).float().mean().detach().cpu()
    )
    diagnostics["preclip_above_one_fraction"] = float(
        (state > 1.0).float().mean().detach().cpu()
    )
    return state.clamp(0.0, 1.0), diagnostics

