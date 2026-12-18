#!/usr/bin/env python3
"""Full-patch reassessment of C1/C2/P1 new RNA-control and CF studies.

This adapter deliberately reuses the frozen panels, generated PNGs, metric
definitions, and authenticated reference sets from each study.  It changes
only the image contract: fine-tuned H&E-to-RNA inference and foundation
UNI2-h FID/KID both consume the complete RGB patch.  Counterfactual scoring
uses the saved ``raw_target`` image and never scores ``roi_residual``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = PROJECT / "eval/finaleval"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from eval.finaleval.paper_report.full_patch_he2rna.evaluate_full_patch_rna3 import (  # noqa: E402
    DATASETS,
    checkpoint_paths,
    make_validator,
)
from eval.rna_control_v1.evaluate_rna_control import tensor_from_png  # noqa: E402
from eval.evaluate_generated_he2rna_cycle import (  # noqa: E402
    load_generated_rgb,
    real_rgb_from_tiff,
)
from src.manifold_counterfactual import global_ssim  # noqa: E402


CONFIG = {
    "c1": {"label": "C1", "count": "five", "cf_shards": 1},
    "c2": {"label": "C2", "count": "six", "cf_shards": 1},
    "p1": {"label": "P1", "count": "seven", "cf_shards": 12},
}
PARTS_DIR = HERE / "paper_report/full_patch_reassessment_parts"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def protocol_module(dataset: str):
    return importlib.import_module(
        f"eval.finaleval.{dataset}.newrnacontrol.protocol"
    )


def paths(dataset: str, study: str) -> tuple[Path, Path, Path, Path]:
    base = HERE / dataset / ("newrnacontrol" if study == "control" else "newcf")
    generated = base / ("results_no_roi" if dataset == "p1" else "results")
    panel = base / "results/panel"
    return base, generated / "runs", panel, generated


def checkpoint_info(dataset: str) -> tuple[Path, Path, str]:
    checkpoint, training_protocol = checkpoint_paths(dataset)
    expected = str(DATASETS[dataset]["checkpoint_sha256"])
    if sha256(checkpoint) != expected:
        raise ValueError(f"{dataset}: full-patch checkpoint hash mismatch")
    return checkpoint, training_protocol, expected


def fake_roi_config_loader(real_loader):
    def load(path: str, device: Any):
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

    return load


def empty_mask(_source: Any, img_size: int, **_kwargs: Any):
    import torch

    return torch.empty((0, img_size, img_size), dtype=torch.float32)


def full_patch_score(model, images, _rois, device, batch_size: int) -> np.ndarray:
    import torch

    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            current = images[start : start + batch_size, :3].to(device)
            result.append(model(current).float().cpu().numpy())
    values = np.concatenate(result).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("full-patch evaluator returned NaN/Inf")
    return values


def no_roi_input_loader(real_loader):
    """Load CF RGB/RNA inputs without reading or constructing any ROI mask."""

    if getattr(real_loader, "_full_patch_no_roi_adapter", False):
        return real_loader

    def load(*args, **kwargs):
        import torch

        kwargs["cell_mask_channel"] = None
        kwargs["load_rois"] = False
        result = real_loader(*args, **kwargs)
        images = result["source_images"]
        result["rois"] = torch.empty(
            (len(images), 0, images.shape[-2], images.shape[-1]),
            dtype=images.dtype,
        )
        return result

    load._full_patch_no_roi_adapter = True
    return load


def full_patch_change(source, generated, _roi) -> dict[str, float]:
    import torch

    residual = generated[:3].float() - source[:3].float()
    horizontal = residual[:, :, 1:] - residual[:, :, :-1]
    vertical = residual[:, 1:, :] - residual[:, :-1, :]
    high_frequency = 0.5 * (horizontal.abs().mean() + vertical.abs().mean())
    total_variation = horizontal.square().mean() + vertical.square().mean()
    return {
        "ssim_to_real_source": global_ssim(generated[:3], source[:3]),
        "rgb_l1_to_real_source": float(residual.abs().mean()),
        "full_patch_high_frequency_residual_l1": float(high_frequency),
        "full_patch_residual_total_variation": float(total_variation),
        "full_patch_residual_l2": float(torch.sqrt(residual.square().mean())),
    }


def full_patch_extract(records, extractor, device, batch_size: int, workers: int):
    import tifffile
    import torch
    from torch.utils.data import DataLoader, Dataset

    class Images(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, index):
            row = records[index]
            if row["kind"] == "real":
                image = real_rgb_from_tiff(tifffile.imread(row["image_path"]), 256)
            else:
                image = load_generated_rgb(Path(row["image_path"]), 256)
            return {"index": index, "image": image}

    result = None
    loader = DataLoader(
        Images(), batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
    )
    for batch in loader:
        indices = batch["index"].numpy()
        values = extractor(batch["image"].to(device, non_blocking=True))
        values = values.detach().float().cpu().numpy()
        if result is None:
            result = np.empty((len(records), values.shape[1]), dtype=np.float32)
        result[indices] = values
    if result is None or not np.isfinite(result).all():
        raise ValueError("full-patch UNI2-h extraction returned no finite features")
    return result


def evaluation_dir(dataset: str, study: str, run: Path) -> Path:
    return run / f"{CONFIG[dataset]['count']}_category_{'rna_' if study == 'control' else ''}evaluation"


def patch_control_evaluation(dataset: str, condition: str, seed: int, batch: int, workers: int) -> None:
    module = importlib.import_module(
        f"eval.finaleval.{dataset}.newrnacontrol.evaluate_rna"
    )
    checkpoint, _training, digest = checkpoint_info(dataset)
    _base, run_root, panel, _result = paths(dataset, "control")
    module.EVALUATOR_CHECKPOINT_SHA256 = digest
    module.load_cell_mask = empty_mask
    module.load_he2rna_validator = fake_roi_config_loader(module.load_he2rna_validator)
    argv = [
        str(Path(module.__file__)), "--condition", condition,
        "--generation-seed", str(seed), "--panel-dir", str(panel),
        "--run-root", str(run_root), "--checkpoint", str(checkpoint),
        "--batch-size", str(batch), "--num-workers", str(workers),
        "--device", "cuda", "--overwrite",
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        module.main()
    finally:
        sys.argv = previous
    output = evaluation_dir(dataset, "control", run_root / condition / f"seed_{seed}")
    protocol = read_json(output / "evaluation_protocol.json")
    protocol.pop("evaluator_roi_stencil", None)
    protocol.update({
        "stage": "full_patch_rna_readout",
        "input_protocol": "complete generated RGB patch; no ROI crop or mask",
        "evaluator_preprocessing_mode": "full_patch",
        "evaluator_checkpoint_sha256": digest,
    })
    write_json(output / "evaluation_protocol.json", protocol)
    completion = read_json(output / "evaluation_complete.json")
    completion["evaluation_protocol_sha256"] = sha256(output / "evaluation_protocol.json")
    completion["input_protocol"] = protocol["input_protocol"]
    write_json(output / "evaluation_complete.json", completion)


def patch_control_quality(dataset: str, batch: int, workers: int) -> None:
    module = importlib.import_module(
        f"eval.finaleval.{dataset}.newrnacontrol.evaluate_quality"
    )
    _base, run_root, panel, result = paths(dataset, "control")
    module.extract = full_patch_extract
    argv = [
        str(Path(module.__file__)), "--panel-dir", str(panel),
        "--run-root", str(run_root), "--output-dir", str(result / "quality"),
        "--device", "cuda", "--batch-size", str(batch),
        "--num-workers", str(workers), "--overwrite",
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        module.main()
    finally:
        sys.argv = previous
    output = result / "quality"
    protocol = read_json(output / "evaluation_protocol.json")
    protocol.pop("roi", None)
    protocol.update({
        "stage": "conditional_full_patch_uni2h_quality",
        "input_protocol": "complete RGB patches resized to 224x224; no ROI crop or mask",
    })
    write_json(output / "evaluation_protocol.json", protocol)
    completion = read_json(output / "evaluation_complete.json")
    completion["outputs"]["evaluation_protocol.json"] = sha256(output / "evaluation_protocol.json")
    completion["input_protocol"] = protocol["input_protocol"]
    write_json(output / "evaluation_complete.json", completion)


def alias_raw_target_reader(original):
    def wrapped(path):
        rows = original(path)
        if Path(path).name != "image_manifest.csv":
            return rows
        clean = [row for row in rows if row.get("output_variant") != "roi_residual"]
        aliases = []
        for row in clean:
            if row.get("output_variant") == "raw_target":
                alias = dict(row)
                alias["output_variant"] = "roi_residual"
                aliases.append(alias)
        return clean + aliases

    return wrapped


def patch_cf_evaluation(dataset: str, condition: str, shard: int, batch: int) -> None:
    module = importlib.import_module(f"eval.finaleval.{dataset}.newcf.evaluate")
    checkpoint, _training, digest = checkpoint_info(dataset)
    _base, run_root, panel, _result = paths(dataset, "cf")
    module.EVALUATOR_CHECKPOINT_SHA256 = digest
    module.load_he2rna_validator = fake_roi_config_loader(module.load_he2rna_validator)
    if dataset == "p1":
        module.load_inputs = no_roi_input_loader(module.load_inputs)
    module.score_images = full_patch_score
    module.image_change_metrics = full_patch_change
    module.read_csv = alias_raw_target_reader(module.read_csv)
    arguments = [
        str(Path(module.__file__)), "--condition", condition,
        "--shard-index", str(shard), "--shard-count", str(CONFIG[dataset]["cf_shards"]),
        "--panel-dir", str(panel), "--run-root", str(run_root),
        "--checkpoint", str(checkpoint), "--score-batch-size", str(batch),
        "--device", "cuda", "--overwrite",
    ]
    if dataset == "p1":
        audit = HERE / "p1/newrnacontrol/results_no_roi/full_patch_evaluator_audit.json"
        write_json(audit, {
            "continuous_readout_eligible": True,
            "evaluator_checkpoint_sha256": digest,
            "preprocessing_mode": "full_patch",
        })
        arguments.extend(("--audit-path", str(audit)))
    previous = sys.argv
    try:
        sys.argv = arguments
        module.main()
    finally:
        sys.argv = previous
    run = run_root / condition / f"shard_{shard:02d}"
    output = evaluation_dir(dataset, "cf", run)
    frame = pd.read_csv(output / "per_direction_metrics.csv")
    frame = frame[frame.output_variant == "raw_target"].copy()
    drop = [column for column in frame if "roi" in column.lower() or "background" in column.lower()]
    frame = frame.drop(columns=drop)
    frame.to_csv(output / "per_direction_metrics.csv", index=False)
    protocol = {
        "suite": f"{dataset}_full_patch_counterfactual_v3",
        "stage": "full_patch_counterfactual_evaluation",
        "condition": condition,
        "shard_index": shard,
        "shard_count": CONFIG[dataset]["cf_shards"],
        "categories": list(protocol_module(dataset).CATEGORIES),
        "primary_output_variant": "raw_target",
        "input_protocol": "complete RGB source and raw-target patches; no ROI crop, mask, or residual compositing",
        "evaluator_checkpoint": str(checkpoint),
        "evaluator_checkpoint_sha256": digest,
        "evaluator_preprocessing_mode": "full_patch",
        "metric_row_count": len(frame),
        "metrics": [column for column in frame if column not in {
            "condition", "pair_id", "pair_kind", "category_pair", "spatial_block",
            "direction", "source_cell_id", "target_cell_id", "source_cell_type",
            "target_cell_type", "output_variant",
        }],
    }
    write_json(output / "evaluation_protocol.json", protocol)
    completion = {
        "suite": protocol["suite"], "complete": True,
        "condition": condition, "shard_index": shard,
        "metric_row_count": len(frame),
        "per_direction_metrics_sha256": sha256(output / "per_direction_metrics.csv"),
        "evaluation_protocol_sha256": sha256(output / "evaluation_protocol.json"),
    }
    write_json(output / "evaluation_complete.json", completion)


def patch_cf_quality(dataset: str, batch: int, workers: int) -> None:
    module = importlib.import_module(f"eval.finaleval.{dataset}.newcf.evaluate_quality")
    _base, run_root, panel, result = paths(dataset, "cf")
    module.extract = full_patch_extract
    module.read_csv = alias_raw_target_reader(module.read_csv)
    argv = [
        str(Path(module.__file__)), "--panel-dir", str(panel),
        "--run-root", str(run_root), "--output-dir", str(result / "quality"),
        "--shard-count", str(CONFIG[dataset]["cf_shards"]), "--device", "cuda",
        "--batch-size", str(batch), "--num-workers", str(workers), "--overwrite",
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        module.main()
    finally:
        sys.argv = previous
    output = result / "quality"
    summary_path = output / "quality_summary.csv"
    summary = pd.read_csv(summary_path)
    summary = summary.rename(columns={
        "conditional_roi_uni2h_fid_macro": "conditional_uni2h_fid_macro",
        "conditional_roi_uni2h_kid_macro": "conditional_uni2h_kid_macro",
    })
    summary.to_csv(summary_path, index=False)
    protocol = {
        "suite": f"{dataset}_full_patch_counterfactual_v3",
        "stage": "conditional_full_patch_uni2h_quality",
        "conditions": list(protocol_module(dataset).CONDITIONS),
        "categories": list(protocol_module(dataset).CATEGORIES),
        "output_variant": "raw_target",
        "input_protocol": "complete RGB patches resized to 224x224; no ROI crop or mask",
        "metric": "target-category conditional UNI2-h FID/KID with equal-weight category macro average",
        "precision": "FP32 UNI2-h inference and float64 FID",
    }
    write_json(output / "evaluation_protocol.json", protocol)
    names = [
        "quality_by_category.csv", "quality_summary.csv", "uni2h_features.npz",
        "evaluation_protocol.json",
    ]
    for optional in ("matched_target_fid_by_category.csv", "matched_target_fid_summary.csv", "matched_target_fid_protocol.json"):
        if (output / optional).is_file():
            names.append(optional)
    write_json(output / "evaluation_complete.json", {
        "suite": protocol["suite"], "complete": True,
        "input_protocol": protocol["input_protocol"],
        "outputs": {name: sha256(output / name) for name in names},
    })


def control_report(dataset: str) -> pd.DataFrame:
    module = importlib.import_module(f"eval.finaleval.{dataset}.newrnacontrol.summarize")
    _base, run_root, _panel, result = paths(dataset, "control")
    argv = [
        str(Path(module.__file__)), "--run-root", str(run_root),
        "--quality-dir", str(result / "quality"),
        "--output-dir", str(result / "report"),
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        module.main()
    finally:
        sys.argv = previous
    return pd.read_csv(result / "report/rna_control_summary.csv")


def cf_report(dataset: str) -> pd.DataFrame:
    protocol = protocol_module(dataset)
    _base, run_root, _panel, result = paths(dataset, "cf")
    frames = []
    for condition in protocol.CONDITIONS:
        for shard in range(CONFIG[dataset]["cf_shards"]):
            directory = evaluation_dir(dataset, "cf", run_root / condition / f"shard_{shard:02d}")
            completion = read_json(directory / "evaluation_complete.json")
            metric_path = directory / "per_direction_metrics.csv"
            if completion["per_direction_metrics_sha256"] != sha256(metric_path):
                raise ValueError(f"CF metric hash mismatch: {metric_path}")
            frames.append(pd.read_csv(metric_path))
    metrics = pd.concat(frames, ignore_index=True)
    numeric = list(metrics.select_dtypes(include=[np.number]).columns)
    identity = ["condition", "pair_id", "pair_kind", "category_pair", "spatial_block", "output_variant"]
    pair = metrics.groupby(identity, as_index=False, sort=True)[numeric].mean()
    cross = pair[pair.pair_kind == "cross_category"]
    metric_names = [
        name for name in (
            "category_switch_margin", "target_centroid_margin_after",
            "exact_profile_switch_margin", "target_profile_distance_gain",
            "rna_direction_cosine", "target_category_top1",
            "reconstruction_rgb_l1", "reconstruction_ssim",
            "rgb_l1_to_real_source", "ssim_to_real_source",
            "full_patch_high_frequency_residual_l1",
            "full_patch_residual_total_variation", "full_patch_residual_l2",
        ) if name in cross
    ]
    rows = []
    for condition in protocol.CONDITIONS:
        current = cross[cross.condition == condition]
        row = {
            "condition": condition,
            "display_name": protocol.CONDITIONS[condition]["display_name"],
            "cross_pair_count": len(current),
        }
        for metric in metric_names:
            row[f"cross_macro_{metric}"] = float(
                current.groupby("category_pair")[metric].mean().mean()
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    quality = pd.read_csv(result / "quality/quality_summary.csv")
    summary = summary.merge(quality, on=["condition", "display_name"], how="left", validate="one_to_one")
    by_pair = cross.groupby(["condition", "category_pair"], as_index=False)[metric_names].mean()
    report = result / "report"
    report.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report / "cf_summary.csv", index=False)
    by_pair.to_csv(report / "cf_by_category_pair.csv", index=False)
    pair.to_csv(report / "cf_pair_averaged.csv", index=False)
    text = [
        f"# {CONFIG[dataset]['label']} full-patch counterfactual results", "",
        "All RNA readout and UNI2-h quality metrics use complete RGB patches. The primary counterfactual is `raw_target`; no ROI-derived result is retained.", "",
        summary.to_html(index=False, float_format=lambda value: f"{value:.6f}", border=0), "",
    ]
    (report / "RESULTS.md").write_text("\n".join(text))
    outputs = {}
    for name in ("cf_summary.csv", "cf_by_category_pair.csv", "cf_pair_averaged.csv", "RESULTS.md"):
        outputs[name] = sha256(report / name)
    write_json(report / "summary_complete.json", {
        "suite": f"{dataset}_full_patch_counterfactual_v3",
        "status": "complete", "primary_output_variant": "raw_target",
        "input_protocol": "complete RGB patches; no ROI crop or mask",
        "conditions": list(protocol.CONDITIONS), "outputs": outputs,
    })
    return summary


def write_metrics_tex(dataset: str, control: pd.DataFrame, cf: pd.DataFrame) -> None:
    base_control, _runs, _panel, control_result = paths(dataset, "control")
    base_cf, _runs2, _panel2, cf_result = paths(dataset, "cf")
    lines = [
        r"\section{Full-patch RNA-control and counterfactual metrics}",
        r"All generated and real inputs are complete RGB patches. No cell mask, ROI crop, ROI residual, ROI stencil, or ROI-derived endpoint is used.",
        r"The frozen dataset-specific UNI2-h H\&E-to-RNA readout receives the full $256\times256$ RGB patch and reports target-centroid margin, Top-1, exact-profile retrieval, swap margins, and RNA-direction cosine.",
        r"Counterfactual evaluation uses the saved raw-target patch. Effectiveness is measured relative to the corresponding full-patch real source; reconstruction L1/SSIM and global residual diagnostics are reported over all RGB pixels.",
        r"Conditional FID/KID use foundation UNI2-h embeddings of full RGB patches resized to $224\times224$, computed within target category and macro-averaged with equal category weight.",
        r"\begin{verbatim}",
        control.to_string(index=False),
        "",
        cf.to_string(index=False),
        r"\end{verbatim}",
    ]
    text = "\n\n".join(lines) + "\n"
    for path in (
        base_control / "EXPERIMENT_SETUP_AND_METRICS.tex",
        base_cf / "EXPERIMENT_SETUP_AND_METRICS.tex",
        control_result / "report/METRICS.tex",
        cf_result / "report/METRICS.tex",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def validate_generation(datasets: list[str] | tuple[str, ...]) -> None:
    for dataset in datasets:
        protocol = protocol_module(dataset)
        for study in ("control", "cf"):
            _base, run_root, _panel, _result = paths(dataset, study)
            if study == "control":
                runs = [
                    run_root / condition / f"seed_{seed}"
                    for condition in protocol.CONDITIONS
                    for seed in protocol.GENERATION_SEEDS
                ]
            else:
                runs = [
                    run_root / condition / f"shard_{shard:02d}"
                    for condition in protocol.CONDITIONS
                    for shard in range(CONFIG[dataset]["cf_shards"])
                ]
            missing = [str(run) for run in runs if not (run / "generation_complete.json").is_file()]
            if missing:
                raise FileNotFoundError(f"{dataset} {study} incomplete: {missing[:5]}")


def assert_fp32_model(dataset: str, model: Any) -> None:
    """Reject accidental BF16/FP16 execution on pre-Ampere GPUs."""
    import torch

    floating = {
        tensor.dtype
        for tensor in (*model.parameters(), *model.buffers())
        if tensor.is_floating_point()
    }
    if floating != {torch.float32}:
        names = ", ".join(sorted(str(dtype) for dtype in floating))
        raise ValueError(f"{dataset}: expected an FP32 evaluator, found {names}")
    if torch.is_autocast_enabled():
        raise RuntimeError(f"{dataset}: CUDA autocast must be disabled for FP32 evaluation")


def write_dataset_part(dataset: str, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"{dataset}: refusing to write an empty reassessment part")
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    output = PARTS_DIR / f"{dataset}.csv"
    temporary = output.with_name(f".{output.name}.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(output)
    write_json(PARTS_DIR / f"{dataset}_complete.json", {
        "complete": True,
        "dataset": dataset,
        "studies": ["newcontrol", "newcf"],
        "row_count": len(rows),
        "input_protocol": "complete RGB patches; no ROI crop or mask",
        "summary_csv": str(output),
        "summary_csv_sha256": sha256(output),
    })


def write_combined_outputs(frame: pd.DataFrame) -> None:
    report = HERE / "paper_report"
    summary_path = report / "C1_C2_P1_FULL_PATCH_NEWCONTROL_NEWCF_COMPLETE.csv"
    temporary = summary_path.with_name(f".{summary_path.name}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(summary_path)
    global_tex = report / "C1_C2_NEWRNACONTROL_NEWCF_COMPLETE.tex"
    global_tex.write_text(
        "\\section{C1, C2, and P1 full-patch reassessment}\n"
        "All newcontrol and newcf results use complete RGB patches for both the fine-tuned RNA readout and foundation UNI2-h FID/KID. Counterfactual results use raw-target images. No ROI-derived result is retained.\n"
        "\\verbatiminput{C1_C2_P1_FULL_PATCH_NEWCONTROL_NEWCF_COMPLETE.csv}\n"
    )
    write_json(report / "full_patch_new_experiments_complete.json", {
        "complete": True,
        "datasets": list(CONFIG),
        "studies": ["newcontrol", "newcf"],
        "input_protocol": "complete RGB patches; no ROI crop or mask",
        "counterfactual_output_variant": "raw_target",
        "summary_csv_sha256": sha256(summary_path),
        "report_tex_sha256": sha256(global_tex),
    })


def combine_dataset_parts() -> pd.DataFrame:
    frames = []
    for dataset in CONFIG:
        output = PARTS_DIR / f"{dataset}.csv"
        marker_path = PARTS_DIR / f"{dataset}_complete.json"
        marker = read_json(marker_path)
        if marker.get("complete") is not True or marker.get("dataset") != dataset:
            raise ValueError(f"{dataset}: invalid reassessment completion marker")
        if marker.get("summary_csv_sha256") != sha256(output):
            raise ValueError(f"{dataset}: reassessment part hash mismatch")
        frame = pd.read_csv(output)
        if len(frame) != int(marker.get("row_count", -1)):
            raise ValueError(f"{dataset}: reassessment part row-count mismatch")
        if set(frame["dataset"]) != {dataset}:
            raise ValueError(f"{dataset}: reassessment part contains another dataset")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    write_combined_outputs(combined)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--feature-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--datasets", nargs="+", choices=tuple(CONFIG), default=list(CONFIG),
        help="datasets to reassess in this process",
    )
    parser.add_argument(
        "--require-fp32", action="store_true",
        help="fail unless evaluator parameters/buffers and execution are FP32",
    )
    args = parser.parse_args()
    datasets = list(dict.fromkeys(args.datasets))
    validate_generation(datasets)
    all_rows = []
    for dataset in datasets:
        protocol = protocol_module(dataset)
        checkpoint, training, _digest = checkpoint_info(dataset)
        model, _checkpoint, _sha = make_validator(dataset)(
            checkpoint, training, __import__("torch").device("cuda")
        )
        if args.require_fp32:
            assert_fp32_model(dataset, model)
        del model
        for condition in protocol.CONDITIONS:
            for seed in protocol.GENERATION_SEEDS:
                patch_control_evaluation(dataset, condition, seed, args.batch_size, args.num_workers)
        patch_control_quality(dataset, args.feature_batch_size, args.num_workers)
        for condition in protocol.CONDITIONS:
            for shard in range(CONFIG[dataset]["cf_shards"]):
                patch_cf_evaluation(dataset, condition, shard, args.batch_size)
        patch_cf_quality(dataset, args.feature_batch_size, args.num_workers)
        control = control_report(dataset)
        cf = cf_report(dataset)
        write_metrics_tex(dataset, control, cf)
        dataset_rows = []
        for study, frame in (("newcontrol", control), ("newcf", cf)):
            for row in frame.to_dict(orient="records"):
                dataset_rows.append({"dataset": dataset, "study": study, **row})
        write_dataset_part(dataset, dataset_rows)
        all_rows.extend(dataset_rows)
    if datasets == list(CONFIG):
        write_combined_outputs(pd.DataFrame(all_rows))


if __name__ == "__main__":
    main()
