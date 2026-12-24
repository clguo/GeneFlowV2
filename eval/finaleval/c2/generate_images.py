#!/usr/bin/env python3
"""Generate the frozen C2 validation corpus for the GeneFlow baseline."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval/c2"
MODEL = (
    PROJECT
    / "h100_results/geneflow_official_arch_v2_hparams_c2_spatial_80_20_seed42"
    / "checkpoints/best_checkpoint.pt"
)
ADATA = (
    PROJECT
    / "processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE"
    / "adata.h5ad"
)
IMAGE_PATHS = PROJECT / "processed_data/derived/c2_singlecell/cell_image_paths.json"
SPLIT = PROJECT / "processed_data/derived/c2_singlecell/split_manifest_seed42.json"
OUTPUT = (
    HERE
    / "results/geneflow_official_arch_v2_hparams/seed_1000_dopri5_conditional"
)


def main() -> None:
    # Keep task-specific settings here rather than accepting caller overrides.
    # This makes a resubmission address exactly the same authenticated corpus.
    sys.path.insert(0, str(PROJECT))
    from eval.geneflow_official_arch_v2_hparams_evaluate_image_quality import (
        main as evaluator_main,
    )

    sys.argv = [
        str(Path(__file__).resolve()),
        "--model_path",
        str(MODEL),
        "--adata",
        str(ADATA),
        "--image_paths",
        str(IMAGE_PATHS),
        "--split_manifest",
        str(SPLIT),
        "--output_dir",
        str(OUTPUT),
        "--stage",
        "generate",
        "--max_samples",
        "-1",
        "--selection_seed",
        "42",
        "--generation_seeds",
        "1000",
        "--solver",
        "dopri5",
        "--gen_steps",
        "50",
        "--dopri5_initial_dt",
        "0.01",
        "--dopri5_rtol",
        "0.001",
        "--dopri5_atol",
        "0.0001",
        "--guidance_scale",
        "1.0",
        "--batch_size",
        "4",
        "--metric_batch_size",
        "4",
        "--num_workers",
        "4",
        "--device",
        "cuda",
        "--skip_inception",
        "--skip_lpips",
        "--skip_uni2h",
    ]
    evaluator_main()


if __name__ == "__main__":
    main()
