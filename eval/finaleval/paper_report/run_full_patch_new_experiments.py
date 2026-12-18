#!/usr/bin/env python3
"""Launch the reassessment with idempotent runtime adapters."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.paper_report import full_patch_new_experiments as reassessment  # noqa: E402


def idempotent_loader_adapter(real_loader):
    if getattr(real_loader, "_full_patch_runtime_adapter", False):
        return real_loader

    def load(path, device):
        model, checkpoint = real_loader(path, device)
        copied = dict(checkpoint)
        config = dict(copied["model_config"])
        if config.get("preprocessing_mode") != "full_patch":
            raise ValueError("checkpoint is not full-patch")
        copied["model_config"] = {
            **config,
            "preprocessing_mode": "roi_crop",
            "context_fraction": 0.0,
        }
        return model, copied

    load._full_patch_runtime_adapter = True
    return load


def main() -> None:
    reassessment.fake_roi_config_loader = idempotent_loader_adapter
    reassessment.main()


if __name__ == "__main__":
    main()

