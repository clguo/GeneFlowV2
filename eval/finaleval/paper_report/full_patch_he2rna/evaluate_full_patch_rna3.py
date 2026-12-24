#!/usr/bin/env python3
"""Recompute the three Image-to-RNA cycle metrics with RGB full-patch evaluators."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import Dataset


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval"
CONTROL = HERE / "paper_report/full_patch_he2rna"
RESULTS = CONTROL / "results"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.c1 import finaleval_core as core  # noqa: E402
from src.he2rna_validator import HE2RNA_VALIDATOR_FORMAT  # noqa: E402


DATASETS: dict[str, dict[str, Any]] = {
    "c1": {
        "cell_count": 20_049,
        "gene_count": 282,
        "split": PROJECT / "h100_results/splits/c1_spatial_80_20_seed42.json",
        "split_sha256": "408703b437c75d504f9d5c50702c9f8240ebe02906e19a05715531a7545e4d20",
        "selection_split_sha256": "35356e9d09dcba3bdcf56a704d9b038ef66795c90027757f46013b26fd87f212",
        "adata": PROJECT / "processed_data/processed_data/Xenium_V1_hSkin_Melanoma_Base_FFPE/adata.h5ad",
        "checkpoint_sha256": "7a1760bda76b11ec5541a11da8d9c323ae648de2f0e2710bd7dff60850445a8d",
        "primary_pair_metric": "smooth_l1_pair_accuracy",
    },
    "c2": {
        "cell_count": 12_607,
        "gene_count": 382,
        "split": PROJECT / "processed_data/derived/c2_singlecell/split_manifest_seed42.json",
        "split_sha256": "abf55186768bc355a1c9e0bf781714afd869addd5a13d7c5351be5c5dd371154",
        "selection_split_sha256": "8da79b1c24608e31464c0b119dd9f17613e284956a12445247712e8f38b3bf1b",
        "adata": PROJECT / "processed_data/c2_clean/Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE/adata.h5ad",
        "checkpoint_sha256": "e26e2e74a2966174958cdc737401cf49566124318d8b622268742e3a0dbd663e",
        "primary_pair_metric": "cosine_pair_accuracy",
    },
    "p1": {
        "cell_count": 18_220,
        "gene_count": 5_006,
        "split": PROJECT / "processed_data/derived/p1_singlecell/split_manifest_seed42.json",
        "split_sha256": "081502d6e640826a1f98a37d027d457b3c7062642d7cd3d16780c9684b507d24",
        "selection_split_sha256": "0bd4584e0dde60544d3edb5b944de1358488412bd53239ea06088d553e981079",
        "adata": PROJECT / "processed_data/processed_data/Xenium_Prime_Human_Skin_FFPE/adata.h5ad",
        "checkpoint_sha256": "e43d6f94ab033408c6bd0c40553aa41e4837500cefa33406630b3f1d5d329889",
        "primary_pair_metric": "smooth_l1_pair_accuracy",
    },
}


TASKS: tuple[dict[str, Any], ...] = (
    {
        "dataset": "c1",
        "method": "geneflow",
        "display_name": "GeneFlow (C1)",
        "family": "GeneFlow-OfficialArch-V2Hparams",
        "cfg": 1.0,
        "source": PROJECT / "eval/results/c1_guarded_official_arch_v2_hparams_imgq_seed1000_v1/corpora/official_arch_v2_hparams/seed_1000_dopri5_conditional",
        "expected_source_method": "GeneFlow-OfficialArch-V2Hparams",
        "expected_report_method": None,
        "expected_v2_variant": None,
    },
    {
        "dataset": "c1",
        "method": "geneflowv2",
        "display_name": "GeneFlowV2 (C1, CFG=2)",
        "family": "GeneFlowV2",
        "cfg": 2.0,
        "source": PROJECT / "eval/CFG2/results/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": "GeneFlowV2",
        "expected_v2_variant": "full_v2",
    },
    {
        "dataset": "c2",
        "method": "geneflow",
        "display_name": "GeneFlow (C2)",
        "family": "GeneFlow-OfficialArch-V2Hparams",
        "cfg": 1.0,
        "source": HERE / "c2/results/geneflow_official_arch_v2_hparams/seed_1000_dopri5_conditional",
        "expected_source_method": "GeneFlow-OfficialArch-V2Hparams",
        "expected_report_method": None,
        "expected_v2_variant": None,
    },
    {
        "dataset": "c2",
        "method": "geneflowv2",
        "display_name": "GeneFlowV2 (C2, CFG=2)",
        "family": "GeneFlowV2",
        "cfg": 2.0,
        "source": HERE / "c2/results/geneflowv2/seed_1000_dopri5_cfg2",
        "expected_source_method": "GeneFlowV2",
        "expected_report_method": None,
        "expected_v2_variant": None,
    },
    {
        "dataset": "p1",
        "method": "geneflow",
        "display_name": "GeneFlow (P1)",
        "family": "GeneFlow-OfficialArch-V2Hparams",
        "cfg": 1.0,
        "source": HERE / "p1/results/geneflow_official_arch_v2_hparams/seed_1000_dopri5_conditional",
        "expected_source_method": "GeneFlow-OfficialArch-V2Hparams",
        "expected_report_method": None,
        "expected_v2_variant": None,
    },
)


class GeneratedRGBFullPatchDataset(Dataset):
    """Return the complete generated RGB patch without a paired-real mask."""

    def __init__(self, corpus: core.AuthenticatedCorpus, verify_hashes: bool = True) -> None:
        self.corpus = corpus
        self.verify_hashes = bool(verify_hashes)

    def __len__(self) -> int:
        return len(self.corpus.cell_ids)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        generated_path = self.corpus.generated_paths[index]
        real_path = self.corpus.real_paths[index]
        if self.verify_hashes:
            core._verify_image(generated_path, self.corpus.generated_sha256[index], "Generated RGB")
            core._verify_image(real_path, self.corpus.real_sha256[index], "Paired real TIFF")
        generated = core.cycle.load_generated_rgb(generated_path, 256)
        return {"index": index, "images": generated.unsqueeze(0)}


def read_json(path: Path) -> Mapping[str, Any]:
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def checkpoint_paths(dataset: str) -> tuple[Path, Path]:
    root = HERE / dataset / "he2rna/results/uni2h_last2_full_patch_spatial_block_v1_seed1701"
    return root / "best_he2rna_validator.pt", root / "training_protocol.json"


def make_validator(dataset: str):
    contract = DATASETS[dataset]

    def validate(
        checkpoint_path: Path,
        protocol_path: Path,
        device: torch.device,
    ) -> tuple[torch.nn.Module, Mapping[str, Any], str]:
        expected_checkpoint, expected_protocol = checkpoint_paths(dataset)
        if checkpoint_path.resolve() != expected_checkpoint.resolve():
            raise ValueError(f"{dataset}: unexpected full-patch checkpoint")
        if protocol_path.resolve() != expected_protocol.resolve():
            raise ValueError(f"{dataset}: unexpected training protocol")
        for required in (checkpoint_path, protocol_path):
            if not required.is_file():
                raise FileNotFoundError(required)
        checkpoint_sha = core.file_sha256(checkpoint_path)
        if checkpoint_sha != contract["checkpoint_sha256"]:
            raise ValueError(f"{dataset}: full-patch checkpoint SHA256 mismatch")
        model, checkpoint = core.cycle.load_he2rna_validator(str(checkpoint_path), device)
        config = checkpoint.get("model_config") or {}
        training = checkpoint.get("training") or {}
        if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
            raise ValueError(f"{dataset}: unexpected H&E-to-RNA checkpoint format")
        if checkpoint.get("training_variant") != "uni2h_last_2_blocks_v1":
            raise ValueError(f"{dataset}: unexpected training variant")
        if checkpoint.get("split_manifest_sha256") != contract["split_sha256"]:
            raise ValueError(f"{dataset}: outer split mismatch")
        if checkpoint.get("selection_split_manifest_sha256") != contract["selection_split_sha256"]:
            raise ValueError(f"{dataset}: selection split mismatch")
        if checkpoint.get("outer_test_evaluated_during_selection") is not False:
            raise ValueError(f"{dataset}: outer test was used during selection")
        if int((checkpoint.get("split_counts") or {}).get("independent_outer_test", -1)) != contract["cell_count"]:
            raise ValueError(f"{dataset}: independent-test count mismatch")
        valid_config = (
            config.get("backbone") == "uni2h"
            and config.get("freeze_backbone") is False
            and config.get("preprocessing_mode") == "full_patch"
            and int(config.get("num_genes", -1)) == contract["gene_count"]
            and len(checkpoint.get("gene_names") or ()) == contract["gene_count"]
            and int(training.get("img_channels", -1)) == 3
            and training.get("preprocessing_mode") == "full_patch"
        )
        if not valid_config:
            raise ValueError(f"{dataset}: checkpoint is not the required RGB full-patch evaluator")
        provenance = checkpoint.get("backbone_provenance") or {}
        if provenance.get("initialization_sha256") != core.UNI2H_FOUNDATION_SHA256:
            raise ValueError(f"{dataset}: unexpected UNI2-h initialization")
        protocol = read_json(protocol_path)
        completion = read_json(protocol_path.parent / "training_complete.json")
        if Path(str(protocol.get("checkpoint", ""))).resolve() != checkpoint_path.resolve():
            raise ValueError(f"{dataset}: training protocol points to another checkpoint")
        if protocol.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError(f"{dataset}: protocol checkpoint hash mismatch")
        if protocol.get("outer_split_manifest_sha256") != contract["split_sha256"]:
            raise ValueError(f"{dataset}: protocol outer split mismatch")
        if protocol.get("selection_split_manifest_sha256") != contract["selection_split_sha256"]:
            raise ValueError(f"{dataset}: protocol selection split mismatch")
        if int(protocol.get("independent_outer_test_count", -1)) != contract["cell_count"]:
            raise ValueError(f"{dataset}: protocol test count mismatch")
        if completion.get("complete") is not True or completion.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError(f"{dataset}: training completion marker is invalid")
        metrics = checkpoint.get("independent_test_metrics") or {}
        if not math.isfinite(float(metrics.get("mean_gene_pearson", float("nan")))):
            raise ValueError(f"{dataset}: independent-test audit is incomplete")
        return model, checkpoint, checkpoint_sha

    return validate


def configure(dataset: str) -> None:
    contract = DATASETS[dataset]
    checkpoint, protocol = checkpoint_paths(dataset)
    core.EXPECTED_CELL_COUNT = contract["cell_count"]
    core.C1_SPLIT_SHA256 = contract["split_sha256"]
    core.HE2RNA_LAST2_FINETUNED_SHA256 = contract["checkpoint_sha256"]
    core.DEFAULT_HE2RNA = checkpoint
    core.DEFAULT_SANITY = protocol
    core.DEFAULT_ADATA = contract["adata"]
    core.DEFAULT_SPLIT = contract["split"]
    core.GeneratedHE2RNADataset = GeneratedRGBFullPatchDataset
    core._validate_he2rna_evaluator = make_validator(dataset)


def output_dir(task: Mapping[str, Any]) -> Path:
    return RESULTS / f"{task['dataset']}_{task['method']}_fullpatch_rna3"


def run_task(task: Mapping[str, Any], batch_size: int, workers: int) -> dict[str, Any]:
    dataset = str(task["dataset"])
    configure(dataset)
    checkpoint, protocol = checkpoint_paths(dataset)
    output = output_dir(task)
    spec = core.EvaluationSpec(
        key=f"{task['method']}_{dataset}_fullpatch",
        display_name=str(task["display_name"]),
        family=str(task["family"]),
        cfg=float(task["cfg"]),
        source_run=Path(task["source"]).resolve(),
        output_dir=output.resolve(),
        expected_source_method=str(task["expected_source_method"]),
        expected_report_method=task["expected_report_method"],
        expected_v2_variant=task["expected_v2_variant"],
    )
    args = argparse.Namespace(
        source_run=None,
        output_dir=str(output),
        uni2h_model_path=str(core.DEFAULT_UNI2H),
        he2rna_checkpoint=str(checkpoint),
        evaluator_sanity=str(protocol),
        adata=str(DATASETS[dataset]["adata"]),
        split_manifest=str(DATASETS[dataset]["split"]),
        device="cuda",
        image_batch_size=1,
        rna_batch_size=batch_size,
        num_workers=workers,
        use_amp=True,
        save_predictions=False,
        save_embeddings=False,
        stage="rna",
        validate_only=False,
        overwrite=True,
    )
    core.run_final_evaluation(spec, args, Path(__file__).resolve())
    summary_path = output / "rna_cycle_summary.json"
    summary_payload = dict(read_json(summary_path))
    summary_payload["input_protocol"] = "generated RGB full patch only; no paired-real cell mask"
    summary_payload["evaluator_training_protocol"] = str(protocol)
    summary_payload["evaluator_training_protocol_sha256"] = core.file_sha256(protocol)
    summary_payload["full_patch_adapter"] = str(Path(__file__).resolve())
    summary_payload["full_patch_adapter_sha256"] = core.file_sha256(Path(__file__).resolve())
    core._write_json(summary_path, summary_payload)
    marker_path = output / "rna_metrics_complete.json"
    marker = dict(read_json(marker_path))
    marker["input_protocol"] = summary_payload["input_protocol"]
    marker["full_patch_adapter_sha256"] = summary_payload["full_patch_adapter_sha256"]
    for name in tuple((marker.get("outputs") or {}).keys()):
        path = output / name
        marker["outputs"][name] = {"sha256": core.file_sha256(path), "bytes": path.stat().st_size}
    core._write_json(marker_path, marker)
    summary = summary_payload["summary"]
    pair_name = DATASETS[dataset]["primary_pair_metric"]
    pair_value = (
        float(summary["global_smooth_l1_pair_accuracy"])
        if pair_name == "smooth_l1_pair_accuracy"
        else float(summary["global_true_beats_shuffled_fraction"])
    )
    result = {
        "dataset": dataset.upper(),
        "method": str(task["method"]),
        "display_name": str(task["display_name"]),
        "cfg": float(task["cfg"]),
        "sample_count": int(summary["sample_count"]),
        "pair_metric": pair_name,
        "pair_accuracy": pair_value,
        "smooth_l1_pair_accuracy": float(summary["global_smooth_l1_pair_accuracy"]),
        "cosine_pair_accuracy": float(summary["global_true_beats_shuffled_fraction"]),
        "mrr_at_32": float(summary["global_retrieval_mrr"]),
        "gene_pearson": float(summary["mean_gene_pearson"]),
        "finite_gene_pearson_count": int(summary["finite_gene_pearson_count"]),
        "checkpoint_sha256": str(summary_payload["he2rna_checkpoint_sha256"]),
        "output": str(output),
    }
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def write_summary(rows: list[dict[str, Any]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "complete": True,
        "evaluation": "uni2h_full_patch_image_to_rna_cycle_three_metrics_v1",
        "input_protocol": "generated RGB full patch only; no paired-real cell mask",
        "rows": rows,
    }
    core._write_json(RESULTS / "full_patch_rna3_summary.json", payload)
    csv_path = RESULTS / "full_patch_rna3_summary.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Invalid batch size or worker count")
    rows = [run_task(task, args.batch_size, args.num_workers) for task in TASKS]
    write_summary(rows)
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
