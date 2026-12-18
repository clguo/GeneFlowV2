#!/usr/bin/env python3
"""Evaluate the HEST-1K within-organ disease-state CF pilot."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = Path(__file__).resolve().parent
RNA_CONTROL = HERE.parent / "newrnacontrol"
for value in (PROJECT_ROOT, RNA_CONTROL):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))

from eval.finaleval.c1 import finaleval_core as image_core  # noqa: E402
from evaluate_quality import (  # noqa: E402
    extract,
    low_rank_fid,
    normalize,
    pixel_metrics,
    png_tensor,
)
from model_runtime import load_expression, load_sharded_rgb  # noqa: E402
from protocol import (  # noqa: E402
    TRAIN_ROWS,
    VAL_ROWS,
    UNI2H_ROOT,
    UNI2H_WEIGHTS_SHA256,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_file,
    stable_priority,
)
from readout_runtime import cosine, load_readout, predict, smooth_l1  # noqa: E402
from src.generation_evaluation import kid_from_features  # noqa: E402
from within_organ_conditions import CONDITIONS  # noqa: E402
from finetuned_readout import (
    load_finetuned_readout,
    reconstruction_control_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument(
        "--panel-dir", type=Path,
        default=HERE / "results_within_organ_pilot_v1/panel",
    )
    parser.add_argument(
        "--run-root", type=Path,
        default=HERE / "results_within_organ_pilot_v1/runs",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=HERE / "results_within_organ_pilot_v1/evaluation",
    )
    parser.add_argument(
        "--readout-dir", type=Path,
        default=RNA_CONTROL / "results/evaluator",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--he2rna-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fid-resamples", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--rna-centroid-cells-per-state", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def authenticated_panel(panel_dir: Path) -> dict[str, Any]:
    protocol_path = panel_dir / "pair_protocol.json"
    panel = read_json(protocol_path)
    payload = dict(panel)
    observed = payload.pop("protocol_sha256", None)
    if observed != canonical_json_sha256(payload):
        raise ValueError("pilot panel protocol digest changed")
    if panel.get("status") != "complete":
        raise ValueError("pilot panel is incomplete")
    if panel.get("pair_manifest_sha256") != sha256_file(
        panel_dir / "pair_manifest.csv"
    ):
        raise ValueError("pilot pair manifest changed")
    if panel.get("state_reference_manifest_sha256") != sha256_file(
        panel_dir / "state_reference_manifest.csv"
    ):
        raise ValueError("pilot state reference manifest changed")
    return panel


def load_generated(
    args: argparse.Namespace, expected_directions: int
) -> tuple[list[dict[str, str]], dict[tuple[str, str, str], dict[str, str]]]:
    directions: list[dict[str, str]] = []
    images: dict[tuple[str, str, str], dict[str, str]] = {}
    for shard_index in range(args.shard_count):
        shard = args.run_root / args.condition / f"shard_{shard_index:02d}"
        complete = read_json(shard / "generation_complete.json")
        protocol_path = shard / "generation_protocol.json"
        if complete.get("generation_protocol_sha256") != sha256_file(protocol_path):
            raise ValueError(f"generation protocol changed: {shard}")
        generation = read_json(protocol_path)
        panel = read_json(args.panel_dir / "pair_protocol.json")
        if generation["pair_protocol_sha256"] != panel["protocol_sha256"]:
            raise ValueError(f"generation used a different panel: {shard}")
        if generation["condition"] != args.condition:
            raise ValueError(f"generation condition differs: {shard}")
        direction_path = shard / "direction_manifest.csv"
        image_path = shard / "image_manifest.csv"
        if complete.get("direction_manifest_sha256") != sha256_file(direction_path):
            raise ValueError(f"direction manifest changed: {shard}")
        if complete.get("image_manifest_sha256") != sha256_file(image_path):
            raise ValueError(f"image manifest changed: {shard}")
        directions.extend(read_csv(direction_path))
        for row in read_csv(image_path):
            key = (row["pair_id"], row["direction"], row["output_variant"])
            if key in images:
                raise ValueError(f"duplicate generated image: {key}")
            if sha256_file(row["path"]) != row["sha256"]:
                raise ValueError(f"generated image changed: {row['path']}")
            images[key] = row
    directions.sort(key=lambda row: (int(row["pair_rank"]), row["direction"]))
    if len(directions) != expected_directions or len(images) != 2 * expected_directions:
        raise ValueError("incomplete within-organ CF corpus")
    return directions, images


def rna_state_centroids(
    panel: dict[str, Any], readout: dict[str, Any], count: int
) -> dict[tuple[str, str], np.ndarray]:
    columns = ["pair_id", "organ", "disease_state", "rna_row"]
    frame = pd.read_parquet(TRAIN_ROWS, columns=columns)
    if "fit_cell_ids" in readout:
        frame = frame[frame.pair_id.isin(readout["fit_cell_ids"])].copy()
    selected: list[pd.DataFrame] = []
    for organ, states in panel["state_pairs"].items():
        for state in states:
            current = frame[
                (frame.organ == organ) & (frame.disease_state == state)
            ].copy()
            current["priority"] = [
                stable_priority(261023, "rna_centroid", organ, state, value)
                for value in current.pair_id
            ]
            current = current.sort_values("priority", kind="stable")
            if "fit_cell_ids" not in readout:
                current = current.head(count)
            if current.empty or ("fit_cell_ids" not in readout and len(current) != count):
                raise ValueError(f"not enough RNA centroid cells for {organ}/{state}")
            selected.append(current)
    selected_frame = pd.concat(selected, ignore_index=True)
    expression, genes = load_expression(selected_frame.rna_row.astype(int).tolist())
    if genes != readout["gene_names"]:
        raise ValueError("RNA state centroid gene order differs from readout")
    target = ((expression - readout["gene_mean"]) / readout["gene_std"]).astype(
        np.float32
    )
    result: dict[tuple[str, str], np.ndarray] = {}
    offset = 0
    for current in selected:
        organ = str(current.organ.iloc[0])
        state = str(current.disease_state.iloc[0])
        result[(organ, state)] = target[offset : offset + len(current)].mean(0)
        offset += len(current)
    return result


def real_pair_label_audit(model, readout, panel, centroids, device, batch_size, workers):
    frame = pd.read_parquet(
        VAL_ROWS,
        columns=["pair_id", "organ", "disease_state", "rna_row", "image_shard", "shard_row"],
    )
    frame = frame[frame.pair_id.isin(readout["independent_test_cell_ids"])].copy()
    selections = []
    for organ, states in panel["state_pairs"].items():
        for state in states:
            current = frame[(frame.organ == organ) & (frame.disease_state == state)].copy()
            current["priority"] = [stable_priority(261102, "real_label_audit", value) for value in current.pair_id]
            current = current.sort_values("priority", kind="stable").head(128)
            if len(current) != 128:
                raise ValueError(f"Insufficient independent real audit cells: {organ}/{state}")
            selections.append(current)
    selected = pd.concat(selections, ignore_index=True)
    records = [{"kind": "real", "image_shard": row.image_shard, "shard_row": row.shard_row}
               for row in selected.itertuples(index=False)]
    import torch

    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        prediction = extract(records, model, device, batch_size, workers)
    expression, genes = load_expression(selected.rna_row.astype(int).tolist())
    if genes != readout["gene_names"]:
        raise ValueError("Independent audit gene order differs")
    target = (expression - readout["gene_mean"]) / readout["gene_std"]
    rows = []
    for organ, states in panel["state_pairs"].items():
        centers = np.stack([centroids[(organ, state)] for state in states])
        for state_index, state in enumerate(states):
            mask = ((selected.organ == organ) & (selected.disease_state == state)).to_numpy()
            predicted_labels = smooth_l1(prediction[mask, None, :], centers[None, :, :]).argmin(axis=1)
            true_rna_labels = smooth_l1(target[mask, None, :], centers[None, :, :]).argmin(axis=1)
            rows.append({
                "organ": organ, "state": state, "count": int(mask.sum()),
                "candidate_count": len(states),
                "true_rna_top1_percent": 100.0 * float(np.mean(true_rna_labels == state_index)),
                "real_image_rna_top1_percent": 100.0 * float(np.mean(predicted_labels == state_index)),
                "cell_ids_sha256": canonical_json_sha256(selected.loc[mask, "pair_id"].tolist()),
            })
    return rows


def binary_state_metrics(
    feature: np.ndarray,
    organ: str,
    source_state: str,
    target_state: str,
    centroids: dict[tuple[str, str], np.ndarray],
) -> tuple[float, float, int]:
    source_score = float(feature @ centroids[(organ, source_state)])
    target_score = float(feature @ centroids[(organ, target_state)])
    margin = target_score - source_score
    target_top1 = int(target_score >= source_score)
    return source_score, margin, target_top1


def main() -> None:
    args = parse_args()
    output = (args.output_dir / args.condition).resolve()
    complete_path = output / "evaluation_complete.json"
    if complete_path.is_file() and not args.overwrite:
        complete = read_json(complete_path)
        if args.he2rna_checkpoint is not None:
            protocol = read_json(output / "evaluation_protocol.json")
            if protocol["readout_checkpoint_sha256"] != sha256_file(args.he2rna_checkpoint):
                raise ValueError("Completed evaluation used a different RNA evaluator")
        for name, digest in complete["outputs"].items():
            if sha256_file(output / name) != digest:
                raise ValueError(f"completed pilot output changed: {name}")
        print(f"Authenticated completed within-organ pilot: {output}")
        return

    panel = authenticated_panel(args.panel_dir)
    directions, image_index = load_generated(args, int(panel["direction_count"]))
    references = read_csv(args.panel_dir / "state_reference_manifest.csv")
    reference_records = [
        {
            "kind": "real",
            "organ": row["organ"],
            "disease_state": row["disease_state"],
            "pair_id": row["pair_id"],
            "image_shard": row["image_shard"],
            "shard_row": row["shard_row"],
        }
        for row in references
    ]
    source_records = [
        {
            "kind": "real",
            "image_shard": row["source_a_image_shard"],
            "shard_row": row["source_a_shard_row"],
        }
        for row in directions
    ]
    reconstruction_records = [
        {
            "kind": "reconstruction",
            "image_path": image_index[
                (row["pair_id"], row["direction"], "reconstruction")
            ]["path"],
        }
        for row in directions
    ]
    edit_records = [
        {
            "kind": "raw_target",
            "image_path": image_index[
                (row["pair_id"], row["direction"], "raw_target")
            ]["path"],
        }
        for row in directions
    ]

    weights = UNI2H_ROOT / "pytorch_model.bin"
    if sha256_file(weights) != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")
    import torch

    device = torch.device(args.device)
    extractor = image_core.image_quality.UNI2HFeatureExtractor(device, str(UNI2H_ROOT))
    reference_features = extract(
        reference_records, extractor, device, args.batch_size, args.num_workers
    )
    source_features = extract(
        source_records, extractor, device, args.batch_size, args.num_workers
    )
    reconstruction_features = extract(
        reconstruction_records, extractor, device, args.batch_size, args.num_workers
    )
    edit_features = extract(
        edit_records, extractor, device, args.batch_size, args.num_workers
    )
    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    reference_normalized = normalize(reference_features)
    source_normalized = normalize(source_features)
    reconstruction_normalized = normalize(reconstruction_features)
    edit_normalized = normalize(edit_features)
    reference_organs = np.asarray([row["organ"] for row in reference_records])
    reference_states = np.asarray([row["disease_state"] for row in reference_records])
    image_centroids: dict[tuple[str, str], np.ndarray] = {}
    for organ, states in panel["state_pairs"].items():
        for state in states:
            mask = (reference_organs == organ) & (reference_states == state)
            center = reference_normalized[mask].mean(0, keepdims=True)
            image_centroids[(organ, state)] = normalize(center)[0]

    if args.he2rna_checkpoint is None:
        readout = load_readout(args.readout_dir)
        source_prediction = predict(source_features, readout)
        reconstruction_prediction = predict(reconstruction_features, readout)
        edit_prediction = predict(edit_features, readout)
        real_label_audit = []
    else:
        evaluator, readout = load_finetuned_readout(
            args.he2rna_checkpoint, panel, directions, references, device
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            predictions = [
                extract(records, evaluator, device, args.batch_size, args.num_workers)
                for records in (source_records, reconstruction_records, edit_records)
            ]
        source_prediction, reconstruction_prediction, edit_prediction = predictions
        audit_centroids = rna_state_centroids(panel, readout, args.rna_centroid_cells_per_state)
        real_label_audit = real_pair_label_audit(
            evaluator, readout, panel, audit_centroids, device, args.batch_size, args.num_workers
        )
        del evaluator
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    expression, genes = load_expression(
        [int(row["rna_a_row"]) for row in directions]
        + [int(row["rna_b_row"]) for row in directions]
    )
    if genes != readout["gene_names"]:
        raise ValueError("pilot target/readout gene order differs")
    split = len(directions)
    target_z = ((expression - readout["gene_mean"]) / readout["gene_std"]).astype(
        np.float32
    )
    source_target, edit_target = target_z[:split], target_z[split:]
    rna_centroids = (
        audit_centroids if args.he2rna_checkpoint is not None
        else rna_state_centroids(panel, readout, args.rna_centroid_cells_per_state)
    )
    reconstruction_gain, reconstruction_direction = reconstruction_control_metrics(
        reconstruction_prediction, edit_prediction, source_target, edit_target
    )

    metric_rows: list[dict[str, Any]] = []
    for index, row in enumerate(directions):
        organ = row["organ"]
        source_state = row["rna_a_disease_state"]
        target_state = row["rna_b_disease_state"]
        source_feature = source_normalized[index]
        edit_feature = edit_normalized[index]
        image_source_centroid = image_centroids[(organ, source_state)]
        image_target_centroid = image_centroids[(organ, target_state)]
        _, source_margin, source_target_top1 = binary_state_metrics(
            source_feature, organ, source_state, target_state, image_centroids
        )
        _, edit_margin, edit_target_top1 = binary_state_metrics(
            edit_feature, organ, source_state, target_state, image_centroids
        )
        state_direction = image_target_centroid - image_source_centroid
        observed_direction = edit_feature - source_feature
        state_denominator = float(
            np.linalg.norm(state_direction) * np.linalg.norm(observed_direction)
        )

        source = source_prediction[index]
        reconstruction = reconstruction_prediction[index]
        edit = edit_prediction[index]
        source_rna = source_target[index]
        target_rna = edit_target[index]
        d_source_source = float(smooth_l1(source[None], source_rna[None])[0])
        d_source_target = float(smooth_l1(source[None], target_rna[None])[0])
        d_edit_source = float(smooth_l1(edit[None], source_rna[None])[0])
        d_edit_target = float(smooth_l1(edit[None], target_rna[None])[0])
        source_rna_centroid_distance = {
            state: float(smooth_l1(source[None], rna_centroids[(organ, state)][None])[0])
            for state in panel["state_pairs"][organ]
        }
        edit_rna_centroid_distance = {
            state: float(smooth_l1(edit[None], rna_centroids[(organ, state)][None])[0])
            for state in panel["state_pairs"][organ]
        }
        reconstruction_rna_centroid_distance = {
            state: float(smooth_l1(reconstruction[None], rna_centroids[(organ, state)][None])[0])
            for state in panel["state_pairs"][organ]
        }
        source_rna_margin = (
            source_rna_centroid_distance[source_state]
            - source_rna_centroid_distance[target_state]
        )
        edit_rna_margin = (
            edit_rna_centroid_distance[source_state]
            - edit_rna_centroid_distance[target_state]
        )
        source_image = load_sharded_rgb(
            row["source_a_image_shard"], int(row["source_a_shard_row"])
        )
        reconstruction_image = png_tensor(
            image_index[(row["pair_id"], row["direction"], "reconstruction")]["path"]
        )
        edit_image = png_tensor(
            image_index[(row["pair_id"], row["direction"], "raw_target")]["path"]
        )
        metric_rows.append(
            {
                "condition": args.condition,
                "pair_id": row["pair_id"],
                "pair_kind": row["pair_kind"],
                "direction": row["direction"],
                "organ": organ,
                "source_state": source_state,
                "target_state": target_state,
                "source_state_top1": int(source_margin <= 0),
                "source_target_state_top1": source_target_top1,
                "edit_target_state_top1": edit_target_top1,
                "uni2h_target_state_margin_before": source_margin,
                "uni2h_target_state_margin_after": edit_margin,
                "uni2h_target_state_margin_gain": edit_margin - source_margin,
                "uni2h_target_state_cosine_gain": float(
                    edit_feature @ image_target_centroid
                    - source_feature @ image_target_centroid
                ),
                "uni2h_state_direction_cosine": (
                    float(np.dot(observed_direction, state_direction) / state_denominator)
                    if state_denominator else 0.0
                ),
                "edit_source_uni2h_distance": float(
                    np.linalg.norm(edit_feature - source_feature)
                ),
                "reconstruction_source_uni2h_distance": float(
                    np.linalg.norm(reconstruction_normalized[index] - source_feature)
                ),
                "source_exact_distance_before": d_source_source,
                "source_to_target_distance_before": d_source_target,
                "edit_to_source_distance_after": d_edit_source,
                "target_exact_distance_after": d_edit_target,
                "exact_profile_switch_margin": 0.5
                * (d_source_target + d_edit_source - d_source_source - d_edit_target),
                "target_profile_distance_gain": d_source_target - d_edit_target,
                "target_profile_distance_gain_vs_reconstruction": float(reconstruction_gain[index]),
                "rna_direction_cosine_vs_reconstruction": float(reconstruction_direction[index]),
                "rna_direction_cosine": cosine(edit - source, target_rna - source_rna),
                "rna_target_state_margin_before": source_rna_margin,
                "rna_target_state_margin_after": edit_rna_margin,
                "rna_target_state_margin_gain": edit_rna_margin - source_rna_margin,
                "rna_edit_target_state_top1": int(
                    min(edit_rna_centroid_distance, key=edit_rna_centroid_distance.get) == target_state
                ),
                "rna_source_target_state_top1": int(
                    min(source_rna_centroid_distance, key=source_rna_centroid_distance.get) == target_state
                ),
                "rna_reconstruction_target_state_top1": int(
                    min(reconstruction_rna_centroid_distance, key=reconstruction_rna_centroid_distance.get) == target_state
                ),
                "rna_reconstruction_alignment": cosine(reconstruction - source, target_rna - source_rna),
                "reconstruction_exact_source_distance": float(
                    smooth_l1(reconstruction[None], source_rna[None])[0]
                ),
                **pixel_metrics(source_image, reconstruction_image, "reconstruction"),
                **pixel_metrics(source_image, edit_image, "edit"),
            }
        )

    numeric = [
        key for key, value in metric_rows[0].items()
        if isinstance(value, (int, float, np.integer, np.floating))
    ]
    summary_rows: list[dict[str, Any]] = []
    for organ in panel["organs"]:
        for kind in ("cross_state", "within_state"):
            current = [
                row for row in metric_rows
                if row["organ"] == organ and row["pair_kind"] == kind
            ]
            summary_rows.append(
                {
                    "condition": args.condition,
                    "organ": organ,
                    "pair_kind": kind,
                    "direction_count": len(current),
                    **{
                        name: float(np.mean([row[name] for row in current]))
                        for name in numeric
                    },
                }
            )

    state_quality_rows: list[dict[str, Any]] = []
    control_quality_rows: list[dict[str, Any]] = []
    direction_organs = np.asarray([row["organ"] for row in directions])
    direction_targets = np.asarray(
        [row["rna_b_disease_state"] for row in directions]
    )
    cross_mask = np.asarray([row["pair_kind"] == "cross_state" for row in directions])
    for organ_index, organ in enumerate(panel["organs"]):
        for state_index, state in enumerate(panel["state_pairs"][organ]):
            real_mask = (reference_organs == organ) & (reference_states == state)
            generated_mask = (
                cross_mask & (direction_organs == organ) & (direction_targets == state)
            )
            real = reference_features[real_mask]
            generated = edit_features[generated_mask]
            balanced = min(len(real), len(generated))
            fid_values: list[float] = []
            source_fid_values: list[float] = []
            reconstruction_fid_values: list[float] = []
            real_ids = [
                row["pair_id"] for row in reference_records
                if row["organ"] == organ and row["disease_state"] == state
            ]
            for repeat in range(args.fid_resamples):
                order = sorted(
                    range(len(real)),
                    key=lambda index: stable_priority(
                        261024 + repeat, organ, state, real_ids[index]
                    ),
                )
                fid_values.append(low_rank_fid(real[order[:balanced]], generated))
                source_fid_values.append(low_rank_fid(real[order[:balanced]], source_features[generated_mask]))
                reconstruction_fid_values.append(low_rank_fid(real[order[:balanced]], reconstruction_features[generated_mask]))
            kid = kid_from_features(
                real, generated, subset_size=balanced,
                num_subsets=args.kid_subsets,
                seed=261124 + organ_index * 10 + state_index,
            )
            state_quality_rows.append(
                {
                    "condition": args.condition,
                    "organ": organ,
                    "target_state": state,
                    "real_count": len(real),
                    "generated_count": len(generated),
                    "balanced_count": balanced,
                    "conditional_uni2h_fid": float(np.mean(fid_values)),
                    "conditional_uni2h_fid_std": float(np.std(fid_values, ddof=1)),
                    "conditional_uni2h_kid": float(kid["mean"]),
                    "conditional_uni2h_kid_std": float(kid["std"]),
                }
            )
            for variant, values in (("no_edit", source_fid_values), ("reconstruction", reconstruction_fid_values)):
                control_quality_rows.append({
                    "condition": args.condition, "organ": organ, "target_state": state,
                    "variant": variant, "conditional_uni2h_fid": float(np.mean(values)),
                    "balanced_count": balanced,
                })

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "per_direction_metrics.csv", metric_rows)
    atomic_csv(output / "summary_by_organ.csv", summary_rows)
    atomic_csv(output / "state_quality.csv", state_quality_rows)
    atomic_csv(output / "control_state_quality.csv", control_quality_rows)
    if real_label_audit:
        atomic_csv(output / "real_pair_label_audit.csv", real_label_audit)
    np.savez_compressed(
        output / "uni2h_and_rna_predictions.npz",
        reference_features=reference_features,
        source_features=source_features,
        reconstruction_features=reconstruction_features,
        edit_features=edit_features,
        source_prediction_z=source_prediction,
        reconstruction_prediction_z=reconstruction_prediction,
        edit_prediction_z=edit_prediction,
        source_target_z=source_target,
        edit_target_z=edit_target,
    )
    atomic_json(
        output / "evaluation_protocol.json",
        {
            "suite": panel["suite"],
            "stage": "within_organ_disease_state_cf_pilot_evaluation",
            "condition": args.condition,
            "organs": panel["organs"],
            "state_pairs": panel["state_pairs"],
            "primary_endpoints": [
                "conditional UNI2-h FID",
                "RNA target-state Top-1 percentage from outer-training RNA centroids",
                "RNA direction cosine relative to the real source",
                "Source SSIM between edited image and real source",
            ],
            "controls": "within-organ within-state swaps and source reconstructions",
            "state_reference_count_per_state": panel["references_per_state"],
            "rna_centroid_selection": (
                "all evaluator-fit real RNA cells in each organ/state"
                if args.he2rna_checkpoint else f"{args.rna_centroid_cells_per_state} outer-training cells per state"
            ),
            "real_label_audit": real_label_audit,
            "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
            "readout_checkpoint_sha256": readout["checkpoint_sha256"],
            "readout_kind": readout.get("kind", "frozen_uni2h_ridge"),
            "pair_protocol_sha256": panel["protocol_sha256"],
            "claim_boundary": panel["claim_boundary"],
        },
    )
    names = (
        "per_direction_metrics.csv",
        "summary_by_organ.csv",
        "state_quality.csv",
        "control_state_quality.csv",
        "uni2h_and_rna_predictions.npz",
        "evaluation_protocol.json",
    )
    if real_label_audit:
        names += ("real_pair_label_audit.csv",)
    atomic_json(
        complete_path,
        {
            "suite": panel["suite"],
            "status": "complete",
            "condition": args.condition,
            "outputs": {name: sha256_file(output / name) for name in names},
        },
    )
    cross = [row for row in metric_rows if row["pair_kind"] == "cross_state"]
    print(
        {
            "condition": args.condition,
            "cross_direction_count": len(cross),
            "exact_profile_switch_margin": float(
                np.mean([row["exact_profile_switch_margin"] for row in cross])
            ),
            "target_profile_distance_gain": float(
                np.mean([row["target_profile_distance_gain"] for row in cross])
            ),
            "rna_direction_cosine": float(
                np.mean([row["rna_direction_cosine"] for row in cross])
            ),
            "uni2h_target_state_margin_gain": float(
                np.mean([row["uni2h_target_state_margin_gain"] for row in cross])
            ),
        }
    )


if __name__ == "__main__":
    main()
