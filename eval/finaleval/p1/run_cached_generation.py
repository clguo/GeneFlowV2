#!/usr/bin/env python3
"""Run an existing P1 generator with fixed GeneFlowV4 conditioning cached."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.p1.cached_v4_inference import (  # noqa: E402
    generate_cached_v4_batch,
    make_cached_velocity,
    supports_cached_v4,
)


def run_control(arguments: list[str]) -> None:
    from eval.finaleval.p1.newrnacontrol import generate as module

    module.generate_v4_batch = generate_cached_v4_batch
    sys.argv = [str(Path(module.__file__).resolve()), *arguments]
    module.main()


def run_cf(arguments: list[str]) -> None:
    from eval.finaleval.p1.newcf import generate as module

    original_integrate = module.integrate_fixed

    class Field:
        def __init__(self, model, guidance_scale: float):
            self.model = model
            self.guidance_scale = float(guidance_scale)

        def __call__(self, state, time, expression, gene_mask):
            return self.model.forward_with_cfg(
                state, time, expression, gene_mask=gene_mask,
                guidance_scale=self.guidance_scale,
            )

    def field_factory(model, guidance_scale: float):
        return Field(model, guidance_scale)

    def integrate(field, state, expression, gene_mask, **kwargs):
        if isinstance(field, Field) and supports_cached_v4(field.model):
            cached = make_cached_velocity(
                field.model, expression, gene_mask, field.guidance_scale
            )

            def cached_field(current, time, _expression, _gene_mask):
                return cached(current, time)

            return original_integrate(
                cached_field, state, expression, gene_mask, **kwargs
            )
        return original_integrate(field, state, expression, gene_mask, **kwargs)

    module.velocity = field_factory
    module.integrate_fixed = integrate
    sys.argv = [str(Path(module.__file__).resolve()), *arguments]
    module.main()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=("control", "cf"))
    args, remainder = parser.parse_known_args()
    if args.study == "control":
        run_control(remainder)
    else:
        run_cf(remainder)


if __name__ == "__main__":
    main()

