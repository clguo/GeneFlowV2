#!/usr/bin/env python3
"""Score one condition of the four-stratum HEST fixed-latent RNA control.

RNA axis: the independent fine-tuned UNI2-h (last two blocks) 377-gene
evaluator decodes every complete generated RGB patch.  Image axis: frozen
foundation UNI2-h features for stratum-conditional FID/KID.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
HERE = Path(__file__).resolve().parent
NEWCF = HERE.parent / "newcf"
for value in (PROJECT_ROOT, HERE):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))
if str(NEWCF) not in sys.path:
    sys.path.append(str(NEWCF))

from disease_state_protocol import (  # noqa: E402
    CONDITIONS,
    GENERATION_SEEDS,
    HE2RNA_CHECKPOINT,
    HE2RNA_EPOCH,
    ORGANS,
    RESULTS,
    STRATA,
    STRATUM_NAMES,
    SUITE,
    pair_type,
)
from generate_disease_state import authenticated_panel  # noqa: E402
from model_runtime import load_expression, load_sharded_rgb  # noqa: E402
from protocol import (  # noqa: E402
    TRAIN_ROWS,
    UNI2H_ROOT,
    UNI2H_WEIGHTS_SHA256,
    atomic_csv,
    atomic_json,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
    stable_priority,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(GENERATION_SEEDS))
    parser.add_argument("--panel-dir", type=Path, default=RESULTS / "panel")
    parser.add_argument("--run-root", type=Path, default=RESULTS / "runs")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "evaluation")
    parser.add_argument("--he2rna-checkpoint", type=Path, default=HE2RNA_CHECKPOINT)
    parser.add_argument("--fid-resamples", type=int, default=100)
    parser.add_argument("--kid-subset-size", type=int, default=100)
    parser.add_argument("--kid-subsets", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-partial", action="store_true", help="smoke tests only")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


# ----------------------------------------------------------------- metrics
def smooth_l1(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    delta = np.abs(np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64))
    return np.mean(np.where(delta < 1.0, 0.5 * delta**2, delta - 0.5), axis=-1)


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 0 else 0.0


def paired_margin(pred_a, pred_b, target_a, target_b) -> float:
    own = smooth_l1(np.stack((pred_a, pred_b)), np.stack((target_a, target_b))).sum()
    swapped = smooth_l1(np.stack((pred_a, pred_b)), np.stack((target_b, target_a))).sum()
    return float(0.5 * (swapped - own))


def label_metrics(prediction: np.ndarray, target_index: int, centroids: np.ndarray) -> dict[str, Any]:
    """Four-way, organ-level and within-organ state-level centroid scores."""
    distances = smooth_l1(prediction[None, :], centroids)
    organ = STRATA[target_index][0]
    sibling = next(
        index for index, (other, _) in enumerate(STRATA) if other == organ and index != target_index
    )
    predicted = int(np.argmin(distances))
    nontarget = np.delete(distances, target_index)
    other_organ = [index for index, (other, _) in enumerate(STRATA) if other != organ]
    same_organ = [index for index, (other, _) in enumerate(STRATA) if other == organ]
    return {
        "target_centroid_distance": float(distances[target_index]),
        "target_centroid_margin": float(np.min(nontarget) - distances[target_index]),
        "target_top1": int(predicted == target_index),
        "predicted_category": STRATUM_NAMES[predicted],
        "organ_top1": int(STRATA[predicted][0] == organ),
        "organ_margin": float(np.min(distances[other_organ]) - np.min(distances[same_organ])),
        "state_top1_within_organ": int(distances[target_index] <= distances[sibling]),
        "state_margin_within_organ": float(distances[sibling] - distances[target_index]),
    }


def low_rank_fid(real_features: np.ndarray, generated_features: np.ndarray) -> float:
    real = np.asarray(real_features, dtype=np.float64)
    generated = np.asarray(generated_features, dtype=np.float64)
    if real.shape != generated.shape or real.ndim != 2 or len(real) < 2:
        raise ValueError("balanced FID requires equal [N,D] arrays")
    real_mean, generated_mean = real.mean(0), generated.mean(0)
    real_centered = (real - real_mean) / math.sqrt(len(real) - 1)
    generated_centered = (generated - generated_mean) / math.sqrt(len(generated) - 1)
    cross_trace = float(np.linalg.svd(real_centered @ generated_centered.T, compute_uv=False).sum())
    return max(
        float(np.sum((real_mean - generated_mean) ** 2))
        + float(np.sum(real_centered**2))
        + float(np.sum(generated_centered**2))
        - 2.0 * cross_trace,
        0.0,
    )


# --------------------------------------------------------------------- I/O
def png_tensor(path: str | Path):
    import torch
    from PIL import Image

    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    if array.shape != (256, 256, 3):
        raise ValueError(f"wrong generated image geometry: {path}")
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)


def extract(records: list[Mapping[str, Any]], model: Any, device: Any, batch_size: int, workers: int,
            autocast: bool = False) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader, Dataset

    class FullPatchDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int) -> Mapping[str, Any]:
            row = records[index]
            if "image_path" in row:
                rgb = png_tensor(row["image_path"])
            else:
                rgb = load_sharded_rgb(row["image_shard"], int(row["shard_row"]))
            return {"index": index, "image": rgb}

    loader = DataLoader(
        FullPatchDataset(), batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
    )
    result: np.ndarray | None = None
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=autocast and device.type == "cuda"
    ):
        for batch in loader:
            indices = batch["index"].numpy()
            values = model(batch["image"].to(device, non_blocking=True)).detach().float().cpu().numpy()
            if result is None:
                result = np.empty((len(records), values.shape[1]), dtype=np.float32)
            result[indices] = values
    if result is None or not np.isfinite(result).all():
        raise ValueError("feature extraction returned non-finite values")
    return result


def load_runs(args: argparse.Namespace, panel: dict[str, Any], panel_rows: list[dict[str, str]]):
    expected = [(row["panel_id"], row["category"], row["rna_cell_id"]) for row in panel_rows]
    generated: list[dict[str, str]] = []
    run_digests = {}
    for seed in args.seeds:
        run = args.run_root / args.condition / f"seed_{seed}"
        complete = read_json(run / "generation_complete.json")
        for field, name in (("generation_manifest_sha256", "generation_manifest.csv"),
                            ("generation_protocol_sha256", "generation_protocol.json")):
            if complete[field] != sha256_file(run / name):
                raise ValueError(f"generation output changed: {run / name}")
        protocol = read_json(run / "generation_protocol.json")
        if protocol["panel_protocol_sha256"] != panel["protocol_sha256"] or protocol["condition"] != args.condition:
            raise ValueError(f"run used another panel or condition: {run}")
        if complete.get("smoke_test") and not args.allow_partial:
            raise ValueError(f"refusing to score a smoke-test run: {run}")
        rows = read_csv(run / "generation_manifest.csv")
        rows.sort(key=lambda row: (row["panel_id"], int(row["category_index"])))
        observed = [(row["panel_id"], row["category"], row["rna_cell_id"]) for row in rows]
        if observed != expected[: len(observed)] or (len(observed) != len(expected) and not args.allow_partial):
            raise ValueError(f"run is not the complete ordered panel: {run}")
        for row in rows:
            if sha256_file(row["output_path"]) != row["output_sha256"]:
                raise ValueError(f"generated image changed: {row['output_path']}")
        generated.extend(rows)
        run_digests[str(seed)] = complete["generation_manifest_sha256"]
    return generated, run_digests


def state_centroids(readout: dict[str, Any]) -> np.ndarray:
    """Mean standardized RNA over all evaluator-fit cells of each stratum (as in newcf)."""
    frame = pd.read_parquet(TRAIN_ROWS, columns=["pair_id", "organ", "disease_state", "rna_row"])
    frame = frame[frame.pair_id.isin(readout["fit_cell_ids"])]
    centroids, counts = [], {}
    for (organ, state), name in zip(STRATA, STRATUM_NAMES):
        current = frame[(frame.organ == organ) & (frame.disease_state == state)]
        if len(current) < 100:
            raise ValueError(f"too few evaluator-fit centroid cells for {name}")
        expression, genes = load_expression(current.rna_row.astype(int).tolist())
        if genes != readout["gene_names"]:
            raise ValueError("centroid gene order differs from the evaluator")
        standardized = (expression - readout["gene_mean"]) / readout["gene_std"]
        centroids.append(standardized.mean(axis=0, dtype=np.float64))
        counts[name] = len(current)
    return np.asarray(centroids, dtype=np.float32), counts


def standardized_expression(rows: list[int], readout: dict[str, Any]) -> np.ndarray:
    expression, genes = load_expression(rows)
    if genes != readout["gene_names"]:
        raise ValueError("target expression gene order differs from the evaluator")
    return ((expression - readout["gene_mean"]) / readout["gene_std"]).astype(np.float32)


def main() -> None:
    args = parse_args()
    output = (args.output_dir / args.condition).resolve()
    complete_path = output / "evaluation_complete.json"
    if complete_path.is_file() and not args.overwrite:
        complete = read_json(complete_path)
        for name, digest in complete["outputs"].items():
            if sha256_file(output / name) != digest:
                raise ValueError(f"completed evaluation output changed: {name}")
        print(f"Authenticated completed evaluation: {output}", flush=True)
        return

    panel, panel_rows = authenticated_panel(args.panel_dir)
    references = read_csv(args.panel_dir / "real_reference_manifest.csv")
    audit = read_csv(args.panel_dir / "evaluator_audit_manifest.csv")
    for name, key in (("real_reference_manifest.csv", "real_reference_manifest_sha256"),
                      ("evaluator_audit_manifest.csv", "evaluator_audit_manifest_sha256")):
        if sha256_file(args.panel_dir / name) != panel[key]:
            raise ValueError(f"panel file changed: {name}")
    generated, run_digests = load_runs(args, panel, panel_rows)

    import torch
    from eval.finaleval.c1 import finaleval_core as image_core
    from finetuned_readout import load_finetuned_readout

    device = torch.device(args.device)
    if sha256_file(UNI2H_ROOT / "pytorch_model.bin") != UNI2H_WEIGHTS_SHA256:
        raise ValueError("UNI2-h foundation weights changed")

    generated_records = [{"image_path": row["output_path"]} for row in generated]
    reference_records = [{"image_shard": row["image_shard"], "shard_row": row["shard_row"]} for row in references]
    audit_records = [{"image_shard": row["image_shard"], "shard_row": row["shard_row"]} for row in audit]

    extractor = image_core.image_quality.UNI2HFeatureExtractor(device, str(UNI2H_ROOT))
    generated_features = extract(generated_records, extractor, device, args.batch_size, args.num_workers)
    reference_features = extract(reference_records, extractor, device, args.batch_size, args.num_workers)
    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    evaluator, readout = load_finetuned_readout(
        args.he2rna_checkpoint,
        panel,
        [{"rna_a_id": row["rna_cell_id"], "rna_b_id": row["rna_cell_id"]} for row in panel_rows],
        [{"pair_id": row["pair_id"]} for row in references],
        device,
    )
    if int(readout["best_epoch"]) != HE2RNA_EPOCH:
        raise ValueError("unexpected evaluator checkpoint epoch")
    generated_prediction = extract(generated_records, evaluator, device, args.batch_size, args.num_workers, autocast=True)
    reference_prediction = extract(reference_records, evaluator, device, args.batch_size, args.num_workers, autocast=True)
    audit_prediction = extract(audit_records, evaluator, device, args.batch_size, args.num_workers, autocast=True)
    del evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    centroids, centroid_counts = state_centroids(readout)
    donor_target = standardized_expression([int(row["rna_row"]) for row in panel_rows], readout)
    target_by_cell = {row["rna_cell_id"]: donor_target[index] for index, row in enumerate(panel_rows)}
    audit_target = standardized_expression([int(row["rna_row"]) for row in audit], readout)
    reference_target = standardized_expression([int(row["rna_row"]) for row in references], readout)

    # ------------------------------------------------ generated, per image
    k = len(STRATUM_NAMES)
    per_image: list[dict[str, Any]] = []
    per_pair: list[dict[str, Any]] = []
    for start in range(0, len(generated), k):
        block_rows = generated[start : start + k]
        if [row["category"] for row in block_rows] != list(STRATUM_NAMES):
            raise AssertionError("generated rows are not ordered four-way blocks")
        if len({row["noise_sha256"] for row in block_rows}) != 1:
            raise AssertionError("four-way block does not share one latent")
        prediction = generated_prediction[start : start + k]
        target = np.stack([target_by_cell[row["rna_cell_id"]] for row in block_rows])
        candidate = smooth_l1(prediction[:, None, :], target[None, :, :])
        for index, row in enumerate(block_rows):
            other = np.delete(candidate[index], index)
            per_image.append(
                {
                    "condition": args.condition,
                    "generation_seed": int(row["generation_seed"]),
                    "panel_id": row["panel_id"],
                    "category": row["category"],
                    "organ": STRATA[index][0],
                    "disease_state": STRATA[index][1],
                    "rna_cell_id": row["rna_cell_id"],
                    **label_metrics(prediction[index], index, centroids),
                    "exact_target_distance": float(candidate[index, index]),
                    "block_retrieval_margin": float(np.min(other) - candidate[index, index]),
                    "block_retrieval_top1": int(np.argmin(candidate[index]) == index),
                }
            )
        for first, second in itertools.combinations(range(k), 2):
            per_pair.append(
                {
                    "condition": args.condition,
                    "generation_seed": int(block_rows[0]["generation_seed"]),
                    "panel_id": block_rows[0]["panel_id"],
                    "category_a": STRATUM_NAMES[first],
                    "category_b": STRATUM_NAMES[second],
                    "category_pair": f"{STRATUM_NAMES[first]} vs {STRATUM_NAMES[second]}",
                    "pair_type": pair_type(first, second),
                    "category_centroid_swap_margin": paired_margin(
                        prediction[first], prediction[second], centroids[first], centroids[second]
                    ),
                    "exact_rna_swap_margin": paired_margin(
                        prediction[first], prediction[second], target[first], target[second]
                    ),
                    "exact_rna_direction_cosine": cosine(
                        prediction[second] - prediction[first], target[second] - target[first]
                    ),
                    "category_direction_cosine": cosine(
                        prediction[second] - prediction[first], centroids[second] - centroids[first]
                    ),
                }
            )

    # ------------------------------------- real references and label audit
    real_rows: list[dict[str, Any]] = []
    for kind, rows, prediction, target in (
        ("real_reference", references, reference_prediction, reference_target),
        ("independent_audit", audit, audit_prediction, audit_target),
    ):
        for index, row in enumerate(rows):
            stratum = STRATUM_NAMES.index(row["stratum"])
            image = label_metrics(prediction[index], stratum, centroids)
            observed = label_metrics(target[index], stratum, centroids)
            real_rows.append(
                {
                    "kind": kind,
                    "category": row["stratum"],
                    "pair_id": row["pair_id"],
                    **{f"image_{key}": value for key, value in image.items()},
                    **{f"observed_rna_{key}": value for key, value in observed.items()},
                }
            )

    # ------------------------------------------------ conditional FID/KID
    from src.generation_evaluation import kid_from_features

    gen_category = np.asarray([row["category"] for row in generated])
    gen_cell = np.asarray([row["rna_cell_id"] for row in generated])
    gen_seed = np.asarray([int(row["generation_seed"]) for row in generated])
    ref_category = np.asarray([row["stratum"] for row in references])
    ref_ids = np.asarray([row["pair_id"] for row in references])
    quality_rows = []
    for name in STRATUM_NAMES:
        real = reference_features[ref_category == name]
        real_id = ref_ids[ref_category == name]
        mask = np.flatnonzero(gen_category == name)
        donors = sorted(set(gen_cell[mask]))
        seeds_available = len(set(gen_seed[mask]))
        per_donor = max(1, min(seeds_available, len(real) // len(donors)))
        balanced = per_donor * len(donors)
        fids = []
        for repeat in range(args.fid_resamples):
            chosen = []
            for donor in donors:
                donor_index = mask[gen_cell[mask] == donor]
                donor_index = sorted(
                    donor_index,
                    key=lambda index: stable_priority(261106 + repeat, "balanced_fid", name, donor, int(gen_seed[index])),
                )
                chosen.extend(donor_index[:per_donor])
            real_order = sorted(range(len(real)), key=lambda index: stable_priority(261106 + repeat, "real_fid", name, real_id[index]))
            fids.append(low_rank_fid(real[real_order[:balanced]], generated_features[np.asarray(chosen)]))
        kid = kid_from_features(
            real, generated_features[mask],
            subset_size=min(args.kid_subset_size, len(real), len(mask)),
            num_subsets=args.kid_subsets,
        )
        quality_rows.append(
            {
                "condition": args.condition,
                "category": name,
                "real_reference_count": len(real),
                "generated_count": len(mask),
                "fid_balanced_count": balanced,
                "fid_generated_seeds_per_donor": per_donor,
                "conditional_uni2h_fid": float(np.mean(fids)),
                "conditional_uni2h_fid_resample_std": float(np.std(fids, ddof=1)) if len(fids) > 1 else 0.0,
                "conditional_uni2h_kid": float(kid["mean"]),
                "conditional_uni2h_kid_subset_std": float(kid["std"]),
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "per_image_metrics.csv", per_image)
    atomic_csv(output / "per_pair_metrics.csv", per_pair)
    atomic_csv(output / "real_label_metrics.csv", real_rows)
    atomic_csv(output / "quality_by_category.csv", quality_rows)
    temporary = output / ".predictions.tmp.npz"
    np.savez_compressed(
        temporary,
        generated_prediction_z=generated_prediction,
        generated_uni2h=generated_features,
        reference_prediction_z=reference_prediction,
        reference_uni2h=reference_features,
        audit_prediction_z=audit_prediction,
        centroids_z=centroids,
        category_names=np.asarray(STRATUM_NAMES),
    )
    temporary.replace(output / "predictions.npz")
    atomic_json(
        output / "evaluation_protocol.json",
        {
            "suite": SUITE,
            "stage": "four_stratum_rna_control_evaluation",
            "condition": args.condition,
            **CONDITIONS[args.condition],
            "seeds": list(args.seeds),
            "partial_smoke_test": bool(args.allow_partial),
            "generated_image_count": len(generated),
            "panel_protocol_sha256": panel["protocol_sha256"],
            "generation_manifest_sha256_by_seed": run_digests,
            "readout_checkpoint": readout["checkpoint_path"],
            "readout_checkpoint_sha256": readout["checkpoint_sha256"],
            "readout_best_epoch": int(readout["best_epoch"]),
            "readout_precision": "bfloat16 autocast (same as newcf)",
            "readout_input": "complete 256x256 RGB patch; no ROI crop, mask or stencil",
            "centroid_source": "all evaluator-fit outer-train cells per stratum (as newcf RNA Top-1)",
            "centroid_cell_counts": centroid_counts,
            "centroids_sha256": sha256_array(centroids),
            "distance": "mean SmoothL1 (beta=1) in evaluator-standardized 377-gene space",
            "fid": f"frozen UNI2-h; per stratum, {args.fid_resamples} balanced resamples of real references vs the same number of generated images (equal seeds per donor)",
            "kid": f"frozen UNI2-h polynomial KID, {args.kid_subsets} subsets",
            "uni2h_weights_sha256": UNI2H_WEIGHTS_SHA256,
        },
    )
    outputs = {
        name: sha256_file(output / name)
        for name in (
            "per_image_metrics.csv", "per_pair_metrics.csv", "real_label_metrics.csv",
            "quality_by_category.csv", "predictions.npz", "evaluation_protocol.json",
        )
    }
    atomic_json(complete_path, {"suite": SUITE, "condition": args.condition, "outputs": outputs})
    print(f"Completed disease-state RNA-control evaluation: {output}", flush=True)


if __name__ == "__main__":
    main()
