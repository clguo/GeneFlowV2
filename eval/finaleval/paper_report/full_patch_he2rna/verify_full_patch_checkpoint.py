#!/usr/bin/env python3
"""Verify the immutable input contract of a completed full-patch evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
EXPECTED_GENES = {"c1": 282, "c2": 382, "p1": 5006}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=tuple(EXPECTED_GENES))
    args = parser.parse_args()
    output = (
        PROJECT
        / f"eval/finaleval/{args.dataset}/he2rna/results"
        / "uni2h_last2_full_patch_spatial_block_v1_seed1701"
    )
    checkpoint_path = output / "best_he2rna_validator.pt"
    checkpoint = torch.load(
        str(checkpoint_path),
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    config = checkpoint.get("model_config") or {}
    training = checkpoint.get("training") or {}
    if checkpoint.get("training_variant") != "uni2h_last_2_blocks_v1":
        raise ValueError("Unexpected UNI2-h training variant")
    if config.get("backbone") != "uni2h":
        raise ValueError("Checkpoint does not use UNI2-h")
    if config.get("preprocessing_mode") != "full_patch":
        raise ValueError("Checkpoint is not an explicit full-patch evaluator")
    if int(config.get("num_genes", -1)) != EXPECTED_GENES[args.dataset]:
        raise ValueError("Unexpected gene count")
    if int(training.get("img_channels", -1)) != 3:
        raise ValueError("Training did not use RGB-only inputs")
    if training.get("preprocessing_mode") != "full_patch":
        raise ValueError("Training metadata does not record full_patch")
    complete = json.loads((output / "training_complete.json").read_text())
    protocol = json.loads((output / "training_protocol.json").read_text())
    if complete.get("complete") is not True:
        raise ValueError("Training is not marked complete")
    if complete.get("checkpoint_sha256") != protocol.get("checkpoint_sha256"):
        raise ValueError("Checkpoint hashes disagree")
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "checkpoint": str(checkpoint_path),
                "gene_count": len(checkpoint.get("gene_names") or ()),
                "best_epoch": checkpoint.get("best_epoch"),
                "preprocessing_mode": config.get("preprocessing_mode"),
                "training_img_channels": training.get("img_channels"),
                "checkpoint_sha256": complete.get("checkpoint_sha256"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
