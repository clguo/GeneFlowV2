#!/usr/bin/env python3
"""Generate one GeneFlowV2 CFG=1 intervention/seed shard."""
from __future__ import annotations
import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--intervention", choices=("target", "random_control"), required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    custom = importlib.import_module("eval.finaleval.c1.perturbation.best_program_protocol")
    experiment_root = HERE / "best_program_confirm_geneflowv2_cfg1_shards" / f"seed_{args.seed}_{args.intervention}"
    custom.EXPERIMENT_ROOT = experiment_root
    custom.RESULTS = experiment_root / "results"
    custom.DESIGN_DIR = HERE / "best_program_confirm" / "results" / "design"
    custom.GENERATION_DIR = custom.RESULTS / "generation"
    custom.EVALUATION_DIR = custom.RESULTS / "evaluation"
    custom.SUMMARY_DIR = custom.RESULTS / "summary"
    custom.PAPER_CONTENT_DIR = experiment_root / "paper_content"
    custom.DIRECTIONS = {"myeloid_to_epithelial": custom.DIRECTIONS["myeloid_to_epithelial"]}
    custom.SOURCE_COUNT_PER_DIRECTION = 16
    custom.GENERATION_SEEDS = (args.seed,)
    custom.DISPLAY_SEED = args.seed
    custom.PRIMARY_CFG = 1.0
    custom.DIAGNOSTIC_CFG = 1.0
    sys.modules["eval.finaleval.c1.perturbation.protocol"] = custom
    runner = importlib.import_module("eval.finaleval.c1.perturbation.run_experiment")
    runner.generation_settings = lambda: [{"cfg": 1.0, "seed": args.seed, "intervention": args.intervention}]
    try:
        runner.generate_images(args.device, False)
    except AssertionError as error:
        if "expected 240 images, got 80" not in str(error):
            raise
    generated = list(custom.GENERATION_DIR.glob("cfg_1/*/seed_*/*/*.png"))
    if len(generated) != 80:
        raise RuntimeError(f"expected 80 PNGs, found {len(generated)}")
    print(f"seed {args.seed} {args.intervention}: generated 80 GeneFlowV2 CFG=1 images")

if __name__ == "__main__":
    main()
