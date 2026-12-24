#!/usr/bin/env python3
"""Generate all guarded C2 validation images with GeneFlowV2 at CFG=2."""

from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval/c2"
TRAIN_ROOT = (
    PROJECT
    / "h100_results/geneflowv2_c2_expression_routed_spatial_80_20_seed42_v2"
)
MODEL = TRAIN_ROOT / "checkpoints/best_checkpoint.pt"
LATEST = TRAIN_ROOT / "checkpoints/latest_checkpoint.pt"
RUN_CONFIG = TRAIN_ROOT / "geneflowv2_config.json"
GENE_NAMES = TRAIN_ROOT / "gene_names.json"
ADATA = (
    PROJECT
    / "processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE"
    / "adata.h5ad"
)
IMAGE_PATHS = PROJECT / "processed_data/derived/c2_singlecell/cell_image_paths.json"
SPLIT = PROJECT / "processed_data/derived/c2_singlecell/split_manifest_seed42.json"
OUTPUT = HERE / "results/geneflowv2/seed_1000_dopri5_cfg2"

EXPECTED_CELL_COUNT = 12_607
EXPECTED_GENE_COUNT = 382

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def read_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def normalized(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): normalized(current) for key, current in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized(current) for current in value]
    return value


def require_same_path(observed: Any, expected: Path, label: str) -> None:
    if Path(str(observed)).resolve() != expected.resolve():
        raise ValueError(f"{label} differs: {observed!r} != {str(expected)!r}")


def checkpoint_metadata(path: Path, role: str) -> dict[str, Any]:
    import torch

    from src.geneflowv2_model import GENEFLOWV2_ARCHITECTURE, checkpoint_method

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"C2 {role} checkpoint is not a dictionary")
    if checkpoint_method(checkpoint) != "GeneFlowV2":
        raise ValueError(f"C2 {role} checkpoint is not GeneFlowV2")
    if checkpoint.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError(f"C2 {role} checkpoint architecture is incompatible")
    state = checkpoint.get("ema_model_state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"C2 {role} checkpoint has no EMA weights")
    result = {
        "epoch": int(checkpoint.get("epoch", -1)) + 1,
        "model_config": normalized(checkpoint.get("model_config", {})),
        "training_config": normalized(checkpoint.get("training_config", {})),
        "gene_names": [str(gene) for gene in checkpoint.get("gene_names", [])],
        "split_sha256": str(checkpoint.get("split_manifest_sha256", "")),
        "best_selection_score": float(checkpoint.get("best_selection_score", "nan")),
        "patience_counter": int(checkpoint.get("patience_counter", -1)),
        "val_selection_score": float(
            checkpoint.get("metrics", {}).get("val", {}).get("selection_score", "nan")
        ),
        "state_keys": sorted(str(key).removeprefix("module.") for key in state),
    }
    del checkpoint, state
    gc.collect()
    return result


def validate_c2_training_contract() -> None:
    """Validate this C2 run without using the C1-only checkpoint validator."""

    from src.geneflowv2_model import GENEFLOWV2_ARCHITECTURE

    for path in (MODEL, LATEST, RUN_CONFIG, GENE_NAMES, ADATA, IMAGE_PATHS, SPLIT):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty required file: {path}")

    run_config = read_json(RUN_CONFIG)
    split = read_json(SPLIT)
    gene_names = read_json(GENE_NAMES)
    if not isinstance(run_config, dict) or not isinstance(split, dict):
        raise TypeError("C2 config and split must be JSON objects")
    if not isinstance(gene_names, list) or not all(
        isinstance(gene, str) for gene in gene_names
    ):
        raise TypeError("C2 gene_names.json must be a JSON string list")

    config_args = run_config.get("args", {})
    model_config = run_config.get("model_config", {})
    training_config = run_config.get("training_config", {})
    if run_config.get("architecture") != GENEFLOWV2_ARCHITECTURE:
        raise ValueError("C2 run config has an incompatible architecture")
    if not all(
        isinstance(item, Mapping)
        for item in (config_args, model_config, training_config)
    ):
        raise ValueError("C2 run config is missing args/model/training metadata")

    require_same_path(config_args.get("adata"), ADATA, "training adata")
    require_same_path(config_args.get("image_paths"), IMAGE_PATHS, "training images")
    require_same_path(config_args.get("split_manifest"), SPLIT, "training split")
    require_same_path(config_args.get("output_dir"), TRAIN_ROOT, "training output")
    if config_args.get("ablation_variant") not in (None, ""):
        raise ValueError("C2 run unexpectedly declares a GeneFlowV2 ablation")
    if config_args.get("reference_v2_config") not in (None, ""):
        raise ValueError("C2 run unexpectedly declares a reference GeneFlowV2 config")

    if int(model_config.get("rna_dim", -1)) != EXPECTED_GENE_COUNT:
        raise ValueError("C2 model does not use 382 RNA genes")
    if int(model_config.get("img_size", -1)) != 256:
        raise ValueError("C2 model does not use 256-pixel images")
    if int(model_config.get("img_channels", -1)) != 4:
        raise ValueError("C2 model does not use four image channels")
    if model_config.get("routing_mode") != "hard":
        raise ValueError("C2 full GeneFlowV2 is not hard routed")
    if float(training_config.get("condition_dropout_prob", 0.0)) <= 0.0:
        raise ValueError("C2 model was not trained with the null branch required by CFG")
    if float(training_config.get("condition_ranking_weight", 0.0)) <= 0.0:
        raise ValueError("C2 full GeneFlowV2 lacks condition ranking")
    if float(training_config.get("selection_ranking_weight", 0.0)) <= 0.0:
        raise ValueError("C2 full GeneFlowV2 lacks selection ranking")

    if len(gene_names) != EXPECTED_GENE_COUNT or len(set(gene_names)) != len(gene_names):
        raise ValueError("C2 gene list must contain 382 unique genes")
    if split.get("strategy") != "spatial_contiguous_holdout_with_guard_band":
        raise ValueError("C2 evaluation split is not a guarded spatial holdout")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("C2 split does not certify zero train/validation overlap")
    if int(split.get("val_count", -1)) != EXPECTED_CELL_COUNT:
        raise ValueError("C2 split does not contain 12,607 validation cells")
    if len(split.get("val_cell_ids", [])) != EXPECTED_CELL_COUNT:
        raise ValueError("C2 val_cell_ids length differs from val_count")
    split_sha = str(split.get("manifest_sha256", ""))
    if run_config.get("split_manifest", {}).get("sha256") != split_sha:
        raise ValueError("C2 run config and evaluation split hashes differ")

    best = checkpoint_metadata(MODEL, "best")
    latest = checkpoint_metadata(LATEST, "latest")
    for role, checkpoint in (("best", best), ("latest", latest)):
        if checkpoint["split_sha256"] != split_sha:
            raise ValueError(f"C2 {role} checkpoint uses another split")
        if checkpoint["model_config"] != normalized(model_config):
            raise ValueError(f"C2 {role} model config differs from run config")
        if checkpoint["training_config"] != normalized(training_config):
            raise ValueError(f"C2 {role} training config differs from run config")
        if checkpoint["gene_names"] != gene_names:
            raise ValueError(f"C2 {role} gene order differs from gene_names.json")
    if best["state_keys"] != latest["state_keys"]:
        raise ValueError("C2 best/latest EMA state keys differ")
    if latest["epoch"] < best["epoch"]:
        raise ValueError("C2 latest checkpoint predates the best checkpoint")
    if not math.isclose(
        best["best_selection_score"], latest["best_selection_score"],
        rel_tol=1e-6, abs_tol=1e-8,
    ):
        raise ValueError("C2 best/latest checkpoints disagree on selection score")
    if not math.isclose(
        best["best_selection_score"], best["val_selection_score"],
        rel_tol=1e-6, abs_tol=1e-8,
    ):
        raise ValueError("C2 best checkpoint is inconsistent with its val score")

    planned_epochs = int(config_args.get("epochs", -1))
    patience = int(config_args.get("patience", -1))
    complete = (
        latest["epoch"] >= planned_epochs
        or latest["patience_counter"] >= patience > 0
    )
    if planned_epochs < 1 or not complete:
        raise RuntimeError(
            "C2 training is incomplete: "
            f"epoch={latest['epoch']}/{planned_epochs}, "
            f"patience={latest['patience_counter']}/{patience}"
        )
    print(
        "Authenticated completed C2 GeneFlowV2 training: "
        f"best_epoch={best['epoch']}, completed_epoch={latest['epoch']}, "
        f"patience={latest['patience_counter']}/{patience}, genes={len(gene_names)}"
    )


def main() -> None:
    # Keep task-specific settings fixed so resubmission addresses the same corpus.
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    validate_c2_training_contract()

    from rectified.geneflowv2_evaluate_image_quality import main as evaluator_main

    sys.argv = [
        str(Path(__file__).resolve()),
        "--model_path", str(MODEL),
        "--adata", str(ADATA),
        "--image_paths", str(IMAGE_PATHS),
        "--split_manifest", str(SPLIT),
        "--output_dir", str(OUTPUT),
        "--stage", "generate",
        "--max_samples", "-1",
        "--selection_seed", "42",
        "--generation_seeds", "1000",
        "--solver", "dopri5",
        "--gen_steps", "50",
        "--dopri5_initial_dt", "0.01",
        "--dopri5_rtol", "0.001",
        "--dopri5_atol", "0.0001",
        "--guidance_scale", "2.0",
        "--batch_size", "4",
        "--metric_batch_size", "4",
        "--num_workers", "4",
        "--device", "cuda",
        "--skip_inception",
        "--skip_lpips",
        "--skip_uni2h",
    ]
    evaluator_main()


if __name__ == "__main__":
    main()
