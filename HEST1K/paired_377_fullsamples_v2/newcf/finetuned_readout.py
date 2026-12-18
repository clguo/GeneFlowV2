"""Apply the independently fitted 377-gene UNI2-h evaluator to HEST CF images."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from protocol import TRAIN_ROWS, VAL_ROWS, read_json, sha256_file
from readout_runtime import smooth_l1
from src.he2rna_validator import gene_wise_pearson, load_he2rna_validator


def assert_independent_endpoints(
    endpoint_ids: set[str], reference_ids: set[str], split: dict[str, Any]
) -> None:
    for field in ("fit_cell_ids", "dev_cell_ids", "independent_outer_test_cell_ids"):
        overlap = (endpoint_ids | reference_ids) & set(split[field])
        if overlap:
            raise ValueError(f"CF endpoints or references overlap evaluator {field}: {len(overlap)}")


def authenticated_nested_split(split_path, expected_digest):
    split = read_json(split_path)
    payload = dict(split)
    digest = payload.pop("protocol_sha256")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != digest:
        raise ValueError("Fine-tuned UNI2-h nested split payload changed")
    if digest != expected_digest:
        raise ValueError("Fine-tuned UNI2-h nested split differs from training protocol")
    return split


def load_finetuned_readout(checkpoint_path, panel, directions, references, device):
    checkpoint_path = Path(checkpoint_path).resolve()
    training = read_json(checkpoint_path.parent / "training_protocol.json")
    if training.get("status") != "complete":
        raise ValueError("Fine-tuned UNI2-h training is incomplete")
    if Path(training["checkpoint"]).resolve() != checkpoint_path:
        raise ValueError("Fine-tuned UNI2-h checkpoint differs from training protocol")
    split = authenticated_nested_split(
        Path(training["nested_split_protocol"]), training["nested_split_protocol_sha256"]
    )
    digest = split["protocol_sha256"]
    for field, path in (("source_train_sha256", TRAIN_ROWS), ("source_val_sha256", VAL_ROWS)):
        if split[field] != sha256_file(path):
            raise ValueError("Fine-tuned UNI2-h used a different HEST split")
    assert_independent_endpoints(
        {row[field] for row in directions for field in ("rna_a_id", "rna_b_id")},
        {row["pair_id"] for row in references},
        split,
    )
    model, checkpoint = load_he2rna_validator(str(checkpoint_path), device)
    if checkpoint.get("training_variant") != "hest1k_uni2h_last2_full_panel_v2_c1c2_aligned":
        raise ValueError("Expected the HEST full-panel last-two-block UNI2-h evaluator")
    if checkpoint["nested_split_protocol_sha256"] != digest:
        raise ValueError("Fine-tuned UNI2-h checkpoint split differs from its protocol")
    if checkpoint["gene_names"] != panel["gene_names"] or len(checkpoint["gene_names"]) != 377:
        raise ValueError("Fine-tuned UNI2-h and CF panel gene orders differ")
    if checkpoint["model_config"].get("preprocessing_mode") != "full_patch":
        raise ValueError("Expected full-patch UNI2-h preprocessing")
    model.requires_grad_(False)
    readout = {
        "gene_names": checkpoint["gene_names"],
        "gene_mean": checkpoint["gene_mean"].float().numpy(),
        "gene_std": checkpoint["gene_std"].float().numpy(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_path": str(checkpoint_path),
        "kind": "uni2h_last_two_blocks_full_panel",
        "best_epoch": checkpoint["best_epoch"],
        "fit_cell_ids": split["fit_cell_ids"],
        "independent_test_cell_ids": split["independent_outer_test_cell_ids"],
    }
    if not np.isfinite(readout["gene_std"]).all() or np.any(readout["gene_std"] <= 0):
        raise ValueError("Invalid fitted RNA standardization")
    return model, readout


def reconstruction_control_metrics(reconstruction, edit, source_rna, target_rna):
    gain = smooth_l1(reconstruction, target_rna) - smooth_l1(edit, target_rna)
    observed = np.asarray(edit, dtype=np.float64) - np.asarray(reconstruction, dtype=np.float64)
    desired = np.asarray(target_rna, dtype=np.float64) - np.asarray(source_rna, dtype=np.float64)
    denominator = np.linalg.norm(observed, axis=-1) * np.linalg.norm(desired, axis=-1)
    direction_cosine = np.divide(
        np.sum(observed * desired, axis=-1), denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    return gain, np.clip(direction_cosine, -1.0, 1.0)


def cycle_metrics(prediction, target, labels, seed=1701):
    from eval.evaluate_generated_he2rna_cycle import make_retrieval_plan, retrieval_metrics

    plan = make_retrieval_plan(labels, pool_size=32, seed=seed)
    retrieval = retrieval_metrics(prediction, target, plan.global_blocks)
    within_organ = retrieval_metrics(prediction, target, plan.within_type_blocks)
    pearson = gene_wise_pearson(torch.from_numpy(prediction), torch.from_numpy(target))
    finite = pearson[torch.isfinite(pearson)]
    return {
        "cell_count": len(prediction),
        "top5_at_32": retrieval["top5"],
        "mrr_at_32": retrieval["mrr"],
        "mean_candidate_count": retrieval["mean_candidate_count"],
        "retrieval_evaluated_count": retrieval["evaluated_count"],
        "within_organ_top5_at_32": within_organ["top5"],
        "within_organ_mrr_at_32": within_organ["mrr"],
        "gene_pearson": float(finite.mean()) if len(finite) else float("nan"),
        "finite_pearson_genes": len(finite),
    }
