#!/usr/bin/env python3
"""Evaluate the completed re-split P1 GeneFlow corpus with nine frozen metrics.

Copy of ``evaluate_geneflow_multiblock_9metrics.py`` (2026-11-10) whose only
change is the frozen generation contract: it accepts the Table 1 protocol used
for GeneFlow on C1, C2 and the original P1 split (DOPRI5, conditional guidance
scale 1, seed 1000, batch 4) instead of the cfg=2 / Euler-50 corpus.  Split,
AnnData, UNI2-h H&E-to-RNA evaluator and all nine metric implementations are
unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import Dataset


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval/p1"
SOURCE = (
    PROJECT
    / "h100_results/geneflow_official_arch_v2_hparams_p1_multiblock_full_validation_seed1000_dopri5_conditional"
)
OUTPUT = (
    HERE
    / "results/geneflow_official_arch_v2_hparams_multiblock"
    / "seed_1000_dopri5_conditional_9metrics_fullpatch"
)
ADATA = (
    PROJECT
    / "processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad"
)
IMAGE_PATHS = PROJECT / "processed_data/derived/p1_singlecell/cell_image_paths.json"
SPLIT = HERE / "he2rna/splits/p1_he2rna_outer_multiblock_stratified_80_20_seed424242.json"
INNER_SPLIT = HERE / "he2rna/splits/p1_he2rna_inner_multiblock_stratified_90_10_seed31416.json"
HE2RNA_ROOT = (
    HERE
    / "he2rna/results/uni2h_last2_full_patch_multiblock_stratified_v1_seed1701"
)
HE2RNA = HE2RNA_ROOT / "best_he2rna_validator.pt"
HE2RNA_CERTIFICATION = HE2RNA_ROOT / "training_protocol.json"
HE2RNA_COMPLETE = HE2RNA_ROOT / "training_complete.json"
HE2RNA_INDEPENDENT_METRICS = HE2RNA_ROOT / "independent_test_metrics.json"

P1_SPLIT_SHA256 = "936c11ce218ce5c4aa5c0cbf1136a10d3b1f484d28c72433a4f49cb720462266"
P1_SPLIT_FILE_SHA256 = "8e06ef82baac2a8affb0628a95196ff4e76eb2444fee4c989a3ee4eb75a74843"
P1_INNER_SPLIT_SHA256 = "5403d0edbf4ff5fdd1a5afe60f0e17d4b70a898b7f498706a750d3ee21ac8863"
P1_INNER_SPLIT_FILE_SHA256 = "d674f936ba6b16951cc2b4af4725b81835432eff7ae8e3f6f385f9d47cdf6c85"
P1_HE2RNA_SHA256 = "125fa4b8116071dd5625a59ecf659343fb8cbaa8d633fbd10694a2552c0faaec"
P1_HE2RNA_CERTIFICATION_SHA256 = "d253e75a5028725d78846b2a3eac20b1bf616c0a8df448e43b133072afe0fd96"
P1_HE2RNA_COMPLETE_SHA256 = "97cc416fa394db22a51aee614bada7c9d03cfdb86423847a55c5c4cf54d0d837"
P1_HE2RNA_INDEPENDENT_METRICS_SHA256 = "13a65b71bc64381c9f43eec70267993b0d64b1393327a93471fdf10fc80d4b5b"
P1_CELL_COUNT = 18_548
P1_GENE_COUNT = 5_006
P1_FINITE_PEARSON_GENES = 5_001
P1_EVALUATION_ID = "p1_multiblock_geneflow_nine_metrics_v1_fullpatch_top5_at_32"

P1_GENERATION_CONTRACTS: Mapping[str, Mapping[str, Any]] = {
    "GeneFlowOfficialArchV2Hparams": {
        "protocol_sha256": "__PIN_AFTER_GENERATION_PROTOCOL_IS_WRITTEN__",
        "protocol": {
            "evaluation_utils_version": 2,
            "evaluation": "complete re-split P1 held-out validation generation",
            "method": "GeneFlowOfficialArchV2Hparams",
            "architecture": "official_geneflow_single_global_conditioning_v1",
            "training_variant": "official_architecture_loss_v2_hyperparameters_v1",
            "checkpoint_sha256": "6beebb4d9f4bbf5da6b693ca25889b738c617fa601ef4460639aaac9d872d401",
            "split_manifest_sha256": P1_SPLIT_SHA256,
            "split_strategy": "label_stratified_multiblock_spatial_holdout_with_real_coordinate_guard_band",
            "split_overlap_audit": 0,
            "full_validation_cell_count": P1_CELL_COUNT,
            "evaluation_cell_count": P1_CELL_COUNT,
            "gene_count": P1_GENE_COUNT,
            "image_size": 256,
            "image_channels": 4,
            "metric_image_channels": "RGB channels 0:3 only",
            "save_aux": False,
            "generation_seeds": [1000],
            "solver": "dopri5",
            "generation_steps": 50,
            "generation_batch_size": 4,
            "guidance_scale": 1.0,
        },
    },
    "GeneFlowV2": {
        "protocol_sha256": "e988d989787b1ab9da44805e35a4ad6380f2e333e4b939f7cff63cb40389e0b3",
        "protocol": {
            "evaluation_utils_version": 2,
            "method": "GeneFlowV2",
            "checkpoint_sha256": "1a1c669caaab4c2792df36505df7f8b00b40032974e84ef38d56af93fbcad841",
            "checkpoint_epoch": 16,
            "weights": "ema_model_state_dict",
            "split_manifest_sha256": P1_SPLIT_SHA256,
            "split_strategy": "label_stratified_multiblock_spatial_holdout_with_real_coordinate_guard_band",
            "split_overlap_audit": 0,
            "full_validation_cell_count": P1_CELL_COUNT,
            "evaluation_cell_count": P1_CELL_COUNT,
            "gene_count": P1_GENE_COUNT,
            "image_size": 256,
            "image_channels": 4,
            "metric_image_channels": "RGB channels 0:3 only",
            "save_aux": False,
            "generation_seeds": [1000],
            "solver": "dopri5",
            "generation_steps": 50,
            "generation_batch_size": 8,
            "guidance_scale": 2.0,
        },
    },
}

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.c1 import finaleval_core as core  # noqa: E402
from src.he2rna_validator import HE2RNA_VALIDATOR_FORMAT  # noqa: E402


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return json.load(handle)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _authenticate_multiblock_corpus(
    spec: core.EvaluationSpec,
    split_manifest: Path,
    adata_path: Path,
) -> core.AuthenticatedCorpus:
    root = spec.source_run.resolve()
    if root == spec.output_dir.resolve():
        raise ValueError("Source run and final-evaluation output must differ")
    if split_manifest.resolve() != SPLIT.resolve():
        raise ValueError("Evaluation must use the frozen P1 multiblock outer split")
    if adata_path.resolve() != ADATA.resolve():
        raise ValueError("Evaluation must use the P1 AnnData used for generation")

    required = {
        "protocol": root / "generation_protocol.json",
        "complete": root / "generation_complete.json",
        "batches": root / "generation_batches.csv",
        "cell_ids": root / "evaluation_cell_ids.json",
        "pairs": root / "pairs_manifest.csv",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete P1 generation: " + ", ".join(missing))

    protocol = _read_json(required["protocol"])
    completion = _read_json(required["complete"])
    protocol_hash = core._verify_protocol_self_hash(protocol, required["protocol"])
    contract = P1_GENERATION_CONTRACTS.get(spec.expected_source_method)
    if contract is None:
        raise ValueError(
            f"No frozen P1 multiblock generation contract for {spec.expected_source_method!r}"
        )
    if protocol_hash != contract["protocol_sha256"]:
        raise ValueError("P1 generation protocol differs from the frozen multiblock run")
    if completion.get("complete") is not True:
        raise ValueError("P1 multiblock generation is not marked complete")
    if completion.get("protocol_sha256") != protocol_hash:
        raise ValueError("P1 generation completion/protocol hash mismatch")
    if core.file_sha256(required["pairs"]) != core._require_sha256(
        completion.get("pairs_manifest_sha256"), "P1 generation pairs manifest"
    ):
        raise ValueError("Completed P1 pairs manifest changed")
    if core.file_sha256(required["batches"]) != core._require_sha256(
        completion.get("generation_batches_sha256"), "P1 generation batches"
    ):
        raise ValueError("Completed P1 generation batches changed")

    expected_protocol = contract["protocol"]
    observed_protocol = {key: protocol.get(key) for key in expected_protocol}
    if observed_protocol != expected_protocol:
        raise ValueError(
            "Source is not the frozen P1 multiblock DOPRI5 conditional corpus: "
            f"{observed_protocol}"
        )

    if core.file_sha256(split_manifest) != P1_SPLIT_FILE_SHA256:
        raise ValueError("P1 multiblock split file bytes changed")
    split = _read_json(split_manifest)
    if split.get("manifest_sha256") != P1_SPLIT_SHA256:
        raise ValueError("Unexpected P1 multiblock split payload")
    if int(split.get("val_count", -1)) != P1_CELL_COUNT:
        raise ValueError("P1 multiblock validation count changed")
    if int(split.get("overlap_audit_train_cells_with_val_overlap", -1)) != 0:
        raise ValueError("P1 multiblock split overlap audit is not zero")

    if core.file_sha256(adata_path) != core._require_sha256(
        protocol.get("adata_sha256"), "P1 generation AnnData"
    ):
        raise ValueError("P1 AnnData content differs from generation")
    if core.file_sha256(IMAGE_PATHS) != core._require_sha256(
        protocol.get("image_paths_manifest_sha256"), "P1 image-path manifest"
    ):
        raise ValueError("P1 image-path manifest differs from generation")

    cell_ids_payload = _read_json(required["cell_ids"])
    if not isinstance(cell_ids_payload, list):
        raise ValueError("evaluation_cell_ids.json must be a list")
    cell_ids = tuple(str(value) for value in cell_ids_payload)
    split_ids = tuple(str(value) for value in split.get("val_cell_ids", ()))
    if cell_ids != split_ids:
        raise ValueError("Generated P1 cell order differs from the multiblock split")
    if len(cell_ids) != P1_CELL_COUNT or len(set(cell_ids)) != P1_CELL_COUNT:
        raise ValueError("Generated P1 cell IDs are incomplete or duplicated")
    if core.cell_id_sha256(cell_ids) != protocol.get("evaluation_cell_id_sha256"):
        raise ValueError("Generated P1 cell-ID hash mismatch")

    expected_completion = {
        "cell_count": P1_CELL_COUNT,
        "generation_seed_count": 1,
        "generated_rgb_count": P1_CELL_COUNT,
        "generated_aux_count": 0,
    }
    if any(completion.get(key) != value for key, value in expected_completion.items()):
        raise ValueError("P1 generation completion counts are invalid")

    image_paths_payload = _read_json(IMAGE_PATHS)
    if not isinstance(image_paths_payload, Mapping):
        raise ValueError("P1 cell_image_paths.json must be a mapping")
    with required["pairs"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != P1_CELL_COUNT:
        raise ValueError("P1 pairs manifest does not cover all 18,548 cells")
    rows_by_cell = {str(row.get("cell_id", "")): row for row in rows}
    if len(rows_by_cell) != len(rows) or set(rows_by_cell) != set(cell_ids):
        raise ValueError("P1 pairs manifest cells are incomplete or duplicated")

    generated_root = (root / "generated_rgb" / f"seed_{core.GENERATION_SEED}").resolve()
    generated_paths: list[Path] = []
    generated_hashes: list[str] = []
    real_paths: list[Path] = []
    real_hashes: list[str] = []
    observed_generated_paths: set[Path] = set()
    observed_noise: set[tuple[int, str]] = set()
    for cell_id in cell_ids:
        row = rows_by_cell[cell_id]
        if int(row.get("generation_seed", -1)) != core.GENERATION_SEED:
            raise ValueError(f"Wrong generation seed for {cell_id}")
        generated_path = Path(str(row.get("generated_rgb_path", ""))).resolve()
        real_path = Path(str(row.get("real_image_path", ""))).resolve()
        try:
            generated_path.relative_to(generated_root)
        except ValueError as error:
            raise ValueError(f"Generated path escapes authenticated run: {generated_path}") from error
        expected_real = Path(str(image_paths_payload[cell_id])).resolve()
        if real_path != expected_real:
            raise ValueError(f"Paired real image differs from P1 manifest for {cell_id}")
        if not generated_path.is_file() or not real_path.is_file():
            raise FileNotFoundError(generated_path if not generated_path.is_file() else real_path)
        if generated_path in observed_generated_paths:
            raise ValueError(f"Duplicated generated image: {generated_path}")
        observed_generated_paths.add(generated_path)
        generated_hash = core._require_sha256(
            row.get("generated_rgb_sha256"), f"generated image/{cell_id}"
        )
        real_hash = core._require_sha256(
            row.get("real_image_sha256"), f"real image/{cell_id}"
        )
        noise = (
            int(row.get("noise_seed", -1)),
            core._require_sha256(row.get("noise_sha256"), f"latent/{cell_id}"),
        )
        if noise[0] < 0 or noise in observed_noise:
            raise ValueError(f"Invalid or duplicated latent for {cell_id}")
        observed_noise.add(noise)
        generated_paths.append(generated_path)
        generated_hashes.append(generated_hash)
        real_paths.append(real_path)
        real_hashes.append(real_hash)

    return core.AuthenticatedCorpus(
        root=root,
        cell_ids=cell_ids,
        generated_paths=tuple(generated_paths),
        generated_sha256=tuple(generated_hashes),
        real_paths=tuple(real_paths),
        real_sha256=tuple(real_hashes),
        generation_protocol=protocol,
        generation_complete=completion,
        generation_protocol_file_sha256=core.file_sha256(required["protocol"]),
        pairs_manifest_file_sha256=core.file_sha256(required["pairs"]),
    )


class FullPatchGeneratedHE2RNADataset(Dataset):
    """Feed generated RGB directly to the full-patch 3-channel evaluator."""

    def __init__(
        self,
        corpus: core.AuthenticatedCorpus,
        verify_hashes: bool = True,
    ) -> None:
        self.corpus = corpus
        self.verify_hashes = bool(verify_hashes)

    def __len__(self) -> int:
        return len(self.corpus.cell_ids)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        generated_path = self.corpus.generated_paths[index]
        real_path = self.corpus.real_paths[index]
        if self.verify_hashes:
            core._verify_image(
                generated_path,
                self.corpus.generated_sha256[index],
                "Generated RGB",
            )
            core._verify_image(
                real_path,
                self.corpus.real_sha256[index],
                "Paired real P1 TIFF",
            )
        generated = core.cycle.load_generated_rgb(generated_path, 256)
        return {"index": index, "images": generated.unsqueeze(0)}


def _validate_multiblock_he2rna_evaluator(
    checkpoint_path: Path,
    certification_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, Mapping[str, Any], str]:
    if checkpoint_path.resolve() != HE2RNA.resolve():
        raise ValueError("P1 multiblock evaluation must use its frozen full-patch checkpoint")
    if certification_path.resolve() != HE2RNA_CERTIFICATION.resolve():
        raise ValueError("P1 multiblock evaluation must use its training certification")
    pinned_files = {
        checkpoint_path: P1_HE2RNA_SHA256,
        certification_path: P1_HE2RNA_CERTIFICATION_SHA256,
        HE2RNA_COMPLETE: P1_HE2RNA_COMPLETE_SHA256,
        HE2RNA_INDEPENDENT_METRICS: P1_HE2RNA_INDEPENDENT_METRICS_SHA256,
        SPLIT: P1_SPLIT_FILE_SHA256,
        INNER_SPLIT: P1_INNER_SPLIT_FILE_SHA256,
    }
    for path, expected_sha in pinned_files.items():
        if not path.is_file() or core.file_sha256(path) != expected_sha:
            raise ValueError(f"Pinned P1 multiblock artifact changed: {path}")

    certification = _read_json(certification_path)
    completion = _read_json(HE2RNA_COMPLETE)
    independent_metrics = _read_json(HE2RNA_INDEPENDENT_METRICS)
    if completion.get("complete") is not True:
        raise ValueError("P1 multiblock UNI2-h training is not marked complete")
    if completion.get("checkpoint_sha256") != P1_HE2RNA_SHA256:
        raise ValueError("P1 multiblock UNI2-h completion/checkpoint mismatch")
    if certification.get("checkpoint_sha256") != P1_HE2RNA_SHA256:
        raise ValueError("P1 multiblock UNI2-h certification/checkpoint mismatch")
    if Path(str(certification.get("checkpoint", ""))).resolve() != checkpoint_path.resolve():
        raise ValueError("P1 multiblock UNI2-h certification points elsewhere")
    if certification.get("outer_split_manifest_sha256") != P1_SPLIT_SHA256:
        raise ValueError("P1 multiblock UNI2-h certification uses another outer split")
    if certification.get("selection_split_manifest_sha256") != P1_INNER_SPLIT_SHA256:
        raise ValueError("P1 multiblock UNI2-h certification uses another inner split")
    if int(certification.get("independent_outer_test_count", -1)) != P1_CELL_COUNT:
        raise ValueError("P1 multiblock UNI2-h certification has the wrong test count")
    if certification.get("independent_test_metrics") != independent_metrics:
        raise ValueError("P1 independent-test metrics file differs from certification")
    provenance = certification.get("backbone_provenance") or {}
    if provenance.get("initialization_sha256") != core.UNI2H_FOUNDATION_SHA256:
        raise ValueError("P1 multiblock evaluator used unexpected UNI2-h initialization")

    model, checkpoint = core.cycle.load_he2rna_validator(str(checkpoint_path), device)
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unexpected P1 multiblock H&E-to-RNA checkpoint format")
    if checkpoint.get("training_variant") != "uni2h_last_2_blocks_v1":
        raise ValueError("P1 evaluator is not the last-two-UNI2-h-blocks variant")
    if checkpoint.get("split_manifest_sha256") != P1_SPLIT_SHA256:
        raise ValueError("P1 evaluator outer split differs from generated corpus")
    if checkpoint.get("selection_split_manifest_sha256") != P1_INNER_SPLIT_SHA256:
        raise ValueError("P1 evaluator inner selection split changed")
    if checkpoint.get("outer_test_evaluated_during_selection") is not False:
        raise ValueError("P1 outer test was used during evaluator selection")
    if checkpoint.get("independent_test_role") != "outer_spatial_holdout":
        raise ValueError("P1 evaluator independent-test role changed")
    if int((checkpoint.get("split_counts") or {}).get("independent_outer_test", -1)) != P1_CELL_COUNT:
        raise ValueError("P1 evaluator records the wrong independent-test count")

    config = checkpoint.get("model_config") or {}
    training = checkpoint.get("training") or {}
    robust = (
        config.get("backbone") == "uni2h"
        and config.get("freeze_backbone") is False
        and config.get("preprocessing_mode") == "full_patch"
        and float(config.get("context_fraction", -1.0)) == 1.0
        and int(config.get("num_genes", -1)) == P1_GENE_COUNT
        and int(training.get("img_channels", -1)) == 3
        and training.get("backbone_train_mode") == "last_n"
        and int(training.get("trainable_backbone_blocks", -1)) == 2
    )
    if not robust:
        raise ValueError("P1 evaluator is not the frozen RGB full-patch UNI2-h model")
    if len(checkpoint.get("gene_names") or ()) != P1_GENE_COUNT:
        raise ValueError("P1 evaluator gene count mismatch")
    if checkpoint.get("backbone_provenance") != certification.get("backbone_provenance"):
        raise ValueError("P1 evaluator backbone provenance differs from certification")
    if checkpoint.get("independent_test_metrics") != independent_metrics:
        raise ValueError("P1 checkpoint/certification independent metrics differ")
    if (
        int(independent_metrics.get("finite_pearson_genes", -1))
        != P1_FINITE_PEARSON_GENES
        or int(independent_metrics.get("num_genes", -1)) != P1_GENE_COUNT
        or not math.isfinite(float(independent_metrics.get("mean_gene_pearson", float("nan"))))
    ):
        raise ValueError("P1 evaluator independent-test audit is incomplete")
    return model, checkpoint, P1_HE2RNA_SHA256


_shared_finalize_metrics = core.finalize_metrics


def _finalize_multiblock_metrics(
    spec: core.EvaluationSpec,
    corpus: core.AuthenticatedCorpus,
    entrypoint: Path,
) -> Mapping[str, Any]:
    """Finalize using the requested Top-5@32 column, expressed as percent."""
    shared_payload = _shared_finalize_metrics(spec, corpus, entrypoint)
    output = spec.output_dir
    rna_payload = _read_json(output / "rna_cycle_summary.json")
    rna_summary = rna_payload.get("summary") or {}
    top5_fraction = float(rna_summary["global_retrieval_top5"])
    top5_percent = 100.0 * top5_fraction
    if not math.isfinite(top5_percent):
        raise ValueError("P1 Top-5@32 is non-finite")

    metric_order = [
        "inception_fid",
        "uni2h_fid",
        "spatial_energy",
        "uni2h_cosine",
        "lpips",
        "featdist",
        "top5_at_32_percent",
        "mrr_at_32",
        "gene_pearson",
    ]
    row = {
        key: shared_payload[key]
        for key in ("method", "family", "cfg", "generation_seed", "sample_count")
    }
    for key in metric_order:
        row[key] = top5_percent if key == "top5_at_32_percent" else shared_payload[key]
    core._write_csv(output / "final_metrics.csv", [row])

    shared_definitions = dict(shared_payload.get("metrics") or {})
    shared_definitions.pop("smooth_l1_pair_accuracy", None)
    metric_definitions = {
        key: (
            {
                "value": top5_percent,
                "direction": "up",
                "unit": "percent",
                "definition": (
                    "Percentage of generated-image RNA predictions whose matched "
                    "true RNA ranks in the top five of deterministic candidate "
                    "pools of at most 32."
                ),
            }
            if key == "top5_at_32_percent"
            else shared_definitions[key]
        )
        for key in metric_order
    }
    payload = {
        **row,
        "metrics": metric_definitions,
        "rna_audit": {
            **dict(shared_payload.get("rna_audit") or {}),
            "top5_at_32_fraction": top5_fraction,
            "top5_at_32_percent": top5_percent,
        },
    }
    _write_json_atomic(output / "final_metrics.json", payload)

    latex_values = (
        f"{row['inception_fid']:.2f}",
        f"{row['uni2h_fid']:.2f}",
        f"{row['spatial_energy']:.3f}",
        f"{row['uni2h_cosine']:.3f}",
        f"{row['lpips']:.3f}",
        f"{row['featdist']:.2f}",
        f"{row['top5_at_32_percent']:.2f}",
        f"{row['mrr_at_32']:.3f}",
        f"{row['gene_pearson']:.3f}",
    )
    latex_path = output / "final_metrics_row.tex"
    temporary_latex = latex_path.with_suffix(".tex.tmp")
    temporary_latex.write_text(
        spec.display_name.replace("_", r"\_")
        + " & "
        + " & ".join(latex_values)
        + r" \\"
        + "\n"
    )
    temporary_latex.replace(latex_path)

    protocol_path = output / "evaluation_protocol.json"
    protocol = dict(_read_json(protocol_path))
    protocol["evaluation"] = P1_EVALUATION_ID
    protocol["dataset"] = "P1 multiblock split seed 424242"
    protocol["cell_count"] = P1_CELL_COUNT
    protocol["split_manifest_sha256"] = P1_SPLIT_SHA256
    protocol["metric_order"] = metric_order
    protocol["metric_definitions"] = {
        key: {
            field: value
            for field, value in metric_definitions[key].items()
            if field != "value"
        }
        for key in metric_order
    }
    protocol["rna_protocol"] = {
        **dict(protocol.get("rna_protocol") or {}),
        "target_space": "5006-gene checkpoint-standardized AnnData.X",
        "generated_input": "generated RGB full patch; no mask, ROI crop, or stencil",
        "evaluator_certification": str(HE2RNA_CERTIFICATION),
        "evaluator_certification_sha256": core.file_sha256(HE2RNA_CERTIFICATION),
        "evaluator_training_complete": str(HE2RNA_COMPLETE),
        "evaluator_training_complete_sha256": core.file_sha256(HE2RNA_COMPLETE),
        "top5_at_32_storage": "percent in final metrics; fraction retained in rna_audit",
    }
    protocol.pop("protocol_sha256", None)
    protocol["protocol_sha256"] = core.canonical_payload_sha256(protocol)
    _write_json_atomic(protocol_path, protocol)

    final_files = (
        "final_metrics.csv",
        "final_metrics.json",
        "final_metrics_row.tex",
        "evaluation_protocol.json",
        "image_metrics_complete.json",
        "rna_metrics_complete.json",
    )
    completion = {
        "complete": True,
        "evaluation": P1_EVALUATION_ID,
        "protocol_sha256": protocol["protocol_sha256"],
        "method": spec.key,
        "cfg": float(spec.cfg),
        "sample_count": P1_CELL_COUNT,
        "outputs": {
            name: {
                "sha256": core.file_sha256(output / name),
                "bytes": (output / name).stat().st_size,
            }
            for name in final_files
        },
    }
    _write_json_atomic(output / "evaluation_complete.json", completion)
    return payload


def configure_shared_core() -> None:
    core.EXPECTED_CELL_COUNT = P1_CELL_COUNT
    core.EXPECTED_GENERATION_BATCH_SIZES = (4,)
    core.C1_SPLIT_SHA256 = P1_SPLIT_SHA256
    core.DEFAULT_HE2RNA = HE2RNA
    core.DEFAULT_SANITY = HE2RNA_CERTIFICATION
    core.DEFAULT_ADATA = ADATA
    core.DEFAULT_SPLIT = SPLIT
    core.HE2RNA_LAST2_FINETUNED_SHA256 = P1_HE2RNA_SHA256
    core.GeneratedHE2RNADataset = FullPatchGeneratedHE2RNADataset
    core.authenticate_generation_corpus = _authenticate_multiblock_corpus
    core._validate_he2rna_evaluator = _validate_multiblock_he2rna_evaluator
    core.finalize_metrics = _finalize_multiblock_metrics


def main() -> None:
    configure_shared_core()
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the completed P1 multiblock GeneFlow DOPRI5 conditional corpus with "
            "the requested nine metrics."
        )
    )
    core.add_common_arguments(parser)
    parser.set_defaults(
        he2rna_checkpoint=str(HE2RNA),
        evaluator_sanity=str(HE2RNA_CERTIFICATION),
        adata=str(ADATA),
        split_manifest=str(SPLIT),
    )
    args = parser.parse_args()
    source = Path(args.source_run).resolve() if args.source_run else SOURCE.resolve()
    output = Path(args.output_dir).resolve() if args.output_dir else OUTPUT.resolve()
    spec = core.EvaluationSpec(
        key="geneflow_p1_multiblock",
        display_name="GeneFlow (P1 multiblock)",
        family="GeneFlow-OfficialArch-V2Hparams",
        cfg=1.0,
        source_run=source,
        output_dir=output,
        expected_source_method="GeneFlowOfficialArchV2Hparams",
        expected_report_method=None,
        expected_v2_variant=None,
    )
    core.run_final_evaluation(spec, args, Path(__file__))


if __name__ == "__main__":
    main()
