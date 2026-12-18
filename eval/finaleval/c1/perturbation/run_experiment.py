#!/usr/bin/env python3
"""Run the frozen C1 fixed-noise gene-program dose-response experiment."""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.finaleval.c1.perturbation.protocol import (  # noqa: E402
    ADATA,
    DESIGN_DIR,
    DIAGNOSTIC_CFG,
    DIRECTIONS,
    DISPLAY_SEED,
    DOSES,
    EVALUATION_DIR,
    EVALUATOR_CHECKPOINT,
    EVALUATOR_METRICS,
    GENERATION_DIR,
    GENERATION_SEEDS,
    GENERATOR_CHECKPOINT,
    OUTER_SPLIT,
    PAPER_CONTENT_DIR,
    PRIMARY_CFG,
    PROGRAMS,
    RNA_PANEL,
    RNA_PANEL_PROTOCOL,
    SELECTION_SEED,
    SOURCE_COUNT_PER_DIRECTION,
    SUMMARY_DIR,
    TARGET_QUANTILE,
    atomic_csv,
    atomic_json,
    canonical_json_sha256,
    read_csv,
    read_json,
    sha256_array,
    sha256_file,
    stable_int_seed,
    write_npz,
)
from eval.rna_control_v1.evaluate_rna_control import (  # noqa: E402
    infer,
    tensor_from_png,
)
from eval.rna_control_v1.model_runtime import load_generator  # noqa: E402
from rectified.geneflowv4_evaluate_image_quality import (  # noqa: E402
    generate_v4_batch,
    save_rgb_png,
)
from src.generation_evaluation import make_per_sample_noise  # noqa: E402
from src.he2rna_validator import load_he2rna_validator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "generate", "evaluate", "summarize", "all"),
        default="all",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluator-batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.evaluator_batch_size < 1 or args.num_workers < 0:
        parser.error("evaluator-batch-size must be positive and num-workers non-negative")
    return args


def dense_float32(matrix: Any) -> np.ndarray:
    import scipy.sparse

    if scipy.sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


def checkpoint_genes(path: Path) -> list[str]:
    import torch

    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": False}
    try:
        payload = torch.load(str(path), mmap=True, **kwargs)
    except TypeError:
        payload = torch.load(str(path), **kwargs)
    genes = [str(value) for value in payload.get("gene_names", ())]
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("generator checkpoint has no unique saved gene order")
    return genes


def require_files(paths: Sequence[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required files are missing: {missing}")


def validate_protocol_file(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    digest = payload.pop("protocol_sha256", None)
    observed = canonical_json_sha256(payload)
    if digest != observed:
        raise ValueError(f"protocol digest mismatch: {path}")
    payload["protocol_sha256"] = digest
    return payload


def authenticate_design() -> tuple[list[dict[str, str]], dict[str, Any]]:
    completion_path = DESIGN_DIR / "design_complete.json"
    manifest_path = DESIGN_DIR / "design_manifest.csv"
    expression_path = DESIGN_DIR / "expressions.npz"
    protocol_path = DESIGN_DIR / "design_protocol.json"
    require_files((completion_path, manifest_path, expression_path, protocol_path))
    completion = validate_protocol_file(completion_path)
    protocol = validate_protocol_file(protocol_path)
    checks = {
        "design_manifest_sha256": manifest_path,
        "expressions_sha256": expression_path,
        "design_protocol_sha256": protocol_path,
    }
    for field, path in checks.items():
        if completion.get(field) != sha256_file(path):
            raise ValueError(f"design artifact changed: {path}")
    rows = read_csv(manifest_path)
    if len(rows) != SOURCE_COUNT_PER_DIRECTION * len(DIRECTIONS):
        raise ValueError("design manifest has the wrong source count")
    return rows, protocol


def choose_matched_controls(
    direction: str,
    program_genes: Sequence[str],
    genes: Sequence[str],
    train_mean: np.ndarray,
    train_std: np.ndarray,
) -> list[str]:
    """Randomly choose unique non-program genes from expression-matched pools."""

    all_program_genes = {gene for values in PROGRAMS.values() for gene in values}
    eligible = [
        index
        for index, gene in enumerate(genes)
        if gene not in all_program_genes and float(train_std[index]) > 1e-6
    ]
    index_by_gene = {gene: index for index, gene in enumerate(genes)}
    rng = np.random.default_rng(stable_int_seed(SELECTION_SEED, direction, "sham"))
    chosen: list[int] = []
    for program_gene in program_genes:
        source = index_by_gene[program_gene]
        candidates = [index for index in eligible if index not in chosen]
        distance = np.asarray(
            [
                (
                    math.log1p(max(float(train_mean[index]), 0.0))
                    - math.log1p(max(float(train_mean[source]), 0.0))
                )
                ** 2
                + (
                    math.log1p(max(float(train_std[index]), 0.0))
                    - math.log1p(max(float(train_std[source]), 0.0))
                )
                ** 2
                for index in candidates
            ],
            dtype=np.float64,
        )
        pool_size = min(20, len(candidates))
        pool = np.asarray(candidates, dtype=np.int64)[np.argsort(distance)[:pool_size]]
        chosen.append(int(rng.choice(pool)))
    return [str(genes[index]) for index in chosen]


def prepare_design(overwrite: bool) -> None:
    completion_path = DESIGN_DIR / "design_complete.json"
    if completion_path.is_file() and not overwrite:
        authenticate_design()
        print(f"Authenticated existing frozen design: {DESIGN_DIR}")
        return
    require_files(
        (
            ADATA,
            OUTER_SPLIT,
            RNA_PANEL,
            RNA_PANEL_PROTOCOL,
            GENERATOR_CHECKPOINT,
            EVALUATOR_CHECKPOINT,
            EVALUATOR_METRICS,
        )
    )
    genes = checkpoint_genes(GENERATOR_CHECKPOINT)
    panel_protocol = validate_protocol_file(RNA_PANEL_PROTOCOL)
    if panel_protocol.get("gene_names") != genes:
        raise ValueError("frozen RNA panel and generator gene orders differ")
    if panel_protocol.get("rna_panel_manifest_sha256") != sha256_file(RNA_PANEL):
        raise ValueError("frozen RNA panel manifest changed")
    split = read_json(OUTER_SPLIT)
    panel_rows = read_csv(RNA_PANEL)
    selected_rows: dict[str, list[dict[str, str]]] = {}
    for direction, specification in DIRECTIONS.items():
        candidates = [
            row
            for row in panel_rows
            if row["category"] == specification["source_category"]
        ]
        candidates.sort(key=lambda row: int(row["panel_rank"]))
        selected_rows[direction] = candidates[:SOURCE_COUNT_PER_DIRECTION]
        if len(selected_rows[direction]) != SOURCE_COUNT_PER_DIRECTION:
            raise ValueError(f"not enough frozen source RNAs for {direction}")

    import anndata as ad

    adata = ad.read_h5ad(ADATA, backed="r")
    obs_ids = {str(value) for value in adata.obs_names}
    if set(genes).difference(str(value) for value in adata.var_names):
        raise ValueError("C1 AnnData is missing checkpoint genes")
    train_ids = [str(value) for value in split["train_cell_ids"] if str(value) in obs_ids]
    train = adata[train_ids, genes].to_memory()
    train_expression = dense_float32(train.X)
    train_labels = np.asarray(train.obs["cell_type"].astype(str), dtype=object)
    train_mean = train_expression.mean(axis=0, dtype=np.float64).astype(np.float32)
    train_std = train_expression.std(axis=0, dtype=np.float64).astype(np.float32)
    if np.any(train_std <= 0):
        raise ValueError("training expression contains constant genes")
    gene_index = {gene: index for index, gene in enumerate(genes)}

    base_values: list[np.ndarray] = []
    target_values: list[np.ndarray] = []
    sham_values: list[np.ndarray] = []
    source_ids: list[str] = []
    direction_names: list[str] = []
    manifest_rows: list[dict[str, Any]] = []
    direction_metadata: dict[str, Any] = {}
    validation_ids = {str(value) for value in split["val_cell_ids"]}
    design_index = 0
    for direction, specification in DIRECTIONS.items():
        target_program = specification["target_program"]
        program_genes = [gene for gene in PROGRAMS[target_program] if gene in gene_index]
        if not program_genes:
            raise ValueError(f"no {target_program} genes are in the C1 panel")
        target_rows = train_expression[train_labels == specification["target_category"]]
        if len(target_rows) < 100:
            raise ValueError(f"too few train cells for {specification['target_category']}")
        target_quantile = np.quantile(target_rows, TARGET_QUANTILE, axis=0).astype(np.float32)
        control_genes = choose_matched_controls(
            direction, program_genes, genes, train_mean, train_std
        )
        direction_metadata[direction] = {
            **specification,
            "program_genes_present": program_genes,
            "expression_matched_random_control_genes": control_genes,
        }
        requested_ids = [row["rna_cell_id"] for row in selected_rows[direction]]
        if not set(requested_ids).issubset(validation_ids):
            raise ValueError(f"{direction} contains a non-held-out RNA source")
        source_view = adata[requested_ids, genes].to_memory()
        source_matrix = dense_float32(source_view.X)
        for rank, (panel_row, base) in enumerate(
            zip(selected_rows[direction], source_matrix), start=1
        ):
            endpoint = base.copy()
            sham_endpoint = base.copy()
            standardized_deltas: list[float] = []
            for program_gene, control_gene in zip(program_genes, control_genes):
                program_idx = gene_index[program_gene]
                control_idx = gene_index[control_gene]
                delta = max(float(target_quantile[program_idx] - base[program_idx]), 0.0)
                endpoint[program_idx] = float(base[program_idx]) + delta
                delta_z = delta / float(train_std[program_idx])
                sham_endpoint[control_idx] = (
                    float(base[control_idx]) + delta_z * float(train_std[control_idx])
                )
                standardized_deltas.append(delta_z)
            if not any(value > 0 for value in standardized_deltas):
                raise ValueError(f"zero perturbation for {panel_row['rna_cell_id']}")
            target_delta_z = (endpoint - base) / train_std
            sham_delta_z = (sham_endpoint - base) / train_std
            if not np.isclose(
                np.linalg.norm(target_delta_z),
                np.linalg.norm(sham_delta_z),
                rtol=1e-5,
                atol=1e-6,
            ):
                raise AssertionError("target and random-control standardized doses differ")
            base_values.append(base.astype(np.float32, copy=True))
            target_values.append(endpoint.astype(np.float32, copy=True))
            sham_values.append(sham_endpoint.astype(np.float32, copy=True))
            source_ids.append(panel_row["rna_cell_id"])
            direction_names.append(direction)
            manifest_rows.append(
                {
                    "design_index": design_index,
                    "direction": direction,
                    "source_rank": rank,
                    "source_cell_id": panel_row["rna_cell_id"],
                    "source_category": specification["source_category"],
                    "target_category": specification["target_category"],
                    "target_program": target_program,
                    "target_program_genes": ";".join(program_genes),
                    "random_control_genes": ";".join(control_genes),
                    "spatial_block": panel_row["rna_spatial_block"],
                    "base_expression_sha256": sha256_array(base),
                    "target_endpoint_sha256": sha256_array(endpoint),
                    "random_endpoint_sha256": sha256_array(sham_endpoint),
                    "standardized_endpoint_l2": float(np.linalg.norm(target_delta_z)),
                }
            )
            design_index += 1
    adata.file.close()

    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_csv(DESIGN_DIR / "design_manifest.csv", manifest_rows)
    write_npz(
        DESIGN_DIR / "expressions.npz",
        genes=np.asarray(genes),
        source_cell_ids=np.asarray(source_ids),
        directions=np.asarray(direction_names),
        base=np.stack(base_values).astype(np.float32),
        target=np.stack(target_values).astype(np.float32),
        random_control=np.stack(sham_values).astype(np.float32),
        train_mean=train_mean,
        train_std=train_std,
    )
    design_protocol = {
        "suite": "c1_fixed_noise_gene_program_dose_response_v1",
        "stage": "frozen_design",
        "source_count_per_direction": SOURCE_COUNT_PER_DIRECTION,
        "source_selection": (
            "first 12 spatially stratified held-out RNA donors in the pre-existing "
            "frozen C1 panel; selection is independent of generated images"
        ),
        "directions": direction_metadata,
        "target_definition": (
            f"increase only target-program genes toward their outer-train target-cell "
            f"type q{int(100 * TARGET_QUANTILE)}; all other genes unchanged"
        ),
        "random_control_definition": (
            "replace target-program identities with prespecified random non-program genes "
            "drawn from expression-matched pools; preserve standardized dose L2 exactly"
        ),
        "doses": list(DOSES),
        "generation_seeds": list(GENERATION_SEEDS),
        "primary_cfg": PRIMARY_CFG,
        "diagnostic_cfg": DIAGNOSTIC_CFG,
        "diagnostic_contract": "CFG=1 uses only the display seed and targeted intervention",
        "display_seed": DISPLAY_SEED,
        "selection_seed": SELECTION_SEED,
        "whole_image_contract": "all visual and learned readouts use complete RGB patches",
        "gene_names": genes,
        "adata_path": str(ADATA.resolve()),
        "adata_sha256": sha256_file(ADATA),
        "outer_split_path": str(OUTER_SPLIT.resolve()),
        "outer_split_sha256": sha256_file(OUTER_SPLIT),
        "rna_panel_path": str(RNA_PANEL.resolve()),
        "rna_panel_sha256": sha256_file(RNA_PANEL),
        "generator_checkpoint": str(GENERATOR_CHECKPOINT.resolve()),
        "generator_checkpoint_sha256": sha256_file(GENERATOR_CHECKPOINT),
        "evaluator_checkpoint": str(EVALUATOR_CHECKPOINT.resolve()),
        "evaluator_checkpoint_sha256": sha256_file(EVALUATOR_CHECKPOINT),
        "evaluator_independent_metrics": read_json(EVALUATOR_METRICS),
    }
    atomic_json(DESIGN_DIR / "design_protocol.json", design_protocol)
    completion = {
        "suite": design_protocol["suite"],
        "stage": "design_complete",
        "source_count": len(manifest_rows),
        "design_manifest_sha256": sha256_file(DESIGN_DIR / "design_manifest.csv"),
        "expressions_sha256": sha256_file(DESIGN_DIR / "expressions.npz"),
        "design_protocol_sha256": sha256_file(DESIGN_DIR / "design_protocol.json"),
    }
    atomic_json(completion_path, completion)
    print(f"Prepared frozen design with {len(manifest_rows)} biological sources")


def generation_settings() -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    for seed in GENERATION_SEEDS:
        for intervention in ("target", "random_control"):
            settings.append(
                {"cfg": PRIMARY_CFG, "seed": seed, "intervention": intervention}
            )
    settings.append(
        {"cfg": DIAGNOSTIC_CFG, "seed": DISPLAY_SEED, "intervention": "target"}
    )
    return settings


def write_or_validate_protocol(path: Path, payload: Mapping[str, Any]) -> None:
    expected = dict(payload)
    expected.pop("protocol_sha256", None)
    if path.is_file():
        observed = validate_protocol_file(path)
        observed.pop("protocol_sha256", None)
        if observed != expected:
            raise ValueError(f"refusing to mix outputs from another protocol: {path}")
        return
    atomic_json(path, expected)


def generate_images(device_name: str, overwrite: bool) -> None:
    import torch

    design_rows, design_protocol = authenticate_design()
    expressions = np.load(DESIGN_DIR / "expressions.npz")
    genes = [str(value) for value in expressions["genes"]]
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("generation requires a CUDA GPU")
    if torch.cuda.get_device_capability(device)[0] > 7:
        print("Warning: requested V100 protocol is running on a newer CUDA capability")
    model, loaded_genes, model_metadata = load_generator(
        "full_v4",
        device,
        checkpoint_path=GENERATOR_CHECKPOINT,
        split_manifest=OUTER_SPLIT,
    )
    if loaded_genes != genes:
        raise ValueError("loaded generator and frozen design gene orders differ")
    model.eval().requires_grad_(False)
    parameter_dtypes = {str(parameter.dtype) for parameter in model.parameters()}
    if parameter_dtypes != {"torch.float32"}:
        raise ValueError(f"V100 protocol requires FP32 model weights, got {parameter_dtypes}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    solver = SimpleNamespace(
        solver="dopri5",
        gen_steps=50,
        dopri5_initial_dt=0.01,
        dopri5_rtol=1e-3,
        dopri5_atol=1e-4,
        guidance_scale=PRIMARY_CFG,
    )
    protocol_payload = {
        "suite": "c1_fixed_noise_gene_program_dose_response_v1",
        "stage": "fixed_noise_generation",
        "design_protocol_sha256": design_protocol["protocol_sha256"],
        "design_manifest_sha256": sha256_file(DESIGN_DIR / "design_manifest.csv"),
        "expressions_sha256": sha256_file(DESIGN_DIR / "expressions.npz"),
        "settings": generation_settings(),
        "doses": list(DOSES),
        "same_noise_contract": (
            "within source and generation seed, all doses, interventions, and CFG values "
            "start from a bitwise-identical float32 Gaussian tensor"
        ),
        "solver": "adaptive_dopri5",
        "max_steps": solver.gen_steps,
        "initial_dt": solver.dopri5_initial_dt,
        "rtol": solver.dopri5_rtol,
        "atol": solver.dopri5_atol,
        "generation_precision": "FP32 only; autocast and bfloat16 disabled for V100",
        "model": model_metadata,
    }
    GENERATION_DIR.mkdir(parents=True, exist_ok=True)
    write_or_validate_protocol(
        GENERATION_DIR / "generation_protocol.json", protocol_payload
    )

    output_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    base_array = expressions["base"].astype(np.float32)
    endpoint_arrays = {
        "target": expressions["target"].astype(np.float32),
        "random_control": expressions["random_control"].astype(np.float32),
    }
    for setting in generation_settings():
        cfg = float(setting["cfg"])
        seed = int(setting["seed"])
        intervention = str(setting["intervention"])
        solver.guidance_scale = cfg
        for design_index, design_row in enumerate(design_rows):
            base = base_array[design_index]
            endpoint = endpoint_arrays[intervention][design_index]
            condition = np.stack(
                [base + float(dose) * (endpoint - base) for dose in DOSES]
            ).astype(np.float32)
            noise_key = f"c1_perturbation::{design_row['direction']}::{design_row['source_cell_id']}"
            noise, noise_seeds, noise_hashes = make_per_sample_noise(
                [noise_key],
                int(model.img_channels),
                int(model.img_size),
                seed,
                dtype=torch.float32,
            )
            paths = [
                GENERATION_DIR
                / f"cfg_{cfg:g}"
                / intervention
                / f"seed_{seed}"
                / design_row["direction"]
                / f"{design_row['source_cell_id']}__dose_{dose:.2f}.png"
                for dose in DOSES
            ]
            should_generate = overwrite or any(not path.is_file() for path in paths)
            if should_generate:
                current_expression = torch.from_numpy(condition).to(
                    device=device, dtype=torch.float32
                )
                gene_mask = torch.ones_like(current_expression)
                shared_noise = noise.repeat(len(DOSES), 1, 1, 1).to(
                    device=device, dtype=torch.float32
                )
                if any(
                    not torch.equal(shared_noise[0], shared_noise[index])
                    for index in range(1, len(DOSES))
                ):
                    raise AssertionError("dose sweep did not receive identical noise")
                generated, diagnostics = generate_v4_batch(
                    model, current_expression, gene_mask, shared_noise, solver
                )
                for image, path in zip(generated.cpu(), paths):
                    save_rgb_png(image, path)
                diagnostic_rows.append(
                    {
                        "cfg": cfg,
                        "intervention": intervention,
                        "generation_seed": seed,
                        "direction": design_row["direction"],
                        "source_cell_id": design_row["source_cell_id"],
                        **diagnostics,
                    }
                )
                del current_expression, gene_mask, shared_noise, generated
                torch.cuda.empty_cache()
            for dose, path, expression_row in zip(DOSES, paths, condition):
                if not path.is_file():
                    raise FileNotFoundError(path)
                output_rows.append(
                    {
                        "cfg": cfg,
                        "intervention": intervention,
                        "generation_seed": seed,
                        "design_index": design_index,
                        "direction": design_row["direction"],
                        "source_cell_id": design_row["source_cell_id"],
                        "source_rank": design_row["source_rank"],
                        "target_program": design_row["target_program"],
                        "dose": dose,
                        "noise_key": noise_key,
                        "noise_seed": noise_seeds[0],
                        "noise_sha256": noise_hashes[0],
                        "condition_expression_sha256": sha256_array(expression_row),
                        "output_path": str(path.resolve()),
                        "output_sha256": sha256_file(path),
                    }
                )
    expected_images = (
        len(design_rows) * len(DOSES) * (len(GENERATION_SEEDS) * 2 + 1)
    )
    if len(output_rows) != expected_images:
        raise AssertionError(f"expected {expected_images} images, got {len(output_rows)}")
    baseline_hash: dict[tuple[str, int, str], str] = {}
    for row in output_rows:
        if float(row["cfg"]) != PRIMARY_CFG or float(row["dose"]) != 0.0:
            continue
        key = (str(row["source_cell_id"]), int(row["generation_seed"]), str(row["direction"]))
        previous = baseline_hash.setdefault(key, str(row["output_sha256"]))
        if previous != row["output_sha256"]:
            raise AssertionError("target and random-control dose-zero images differ")
    atomic_csv(GENERATION_DIR / "generation_manifest.csv", output_rows)
    if diagnostic_rows:
        atomic_csv(GENERATION_DIR / "batch_diagnostics.csv", diagnostic_rows)
    completion = {
        "suite": protocol_payload["suite"],
        "stage": "generation_complete",
        "image_count": len(output_rows),
        "generation_manifest_sha256": sha256_file(
            GENERATION_DIR / "generation_manifest.csv"
        ),
        "generation_protocol_sha256": sha256_file(
            GENERATION_DIR / "generation_protocol.json"
        ),
        "all_primary_target_control_baselines_identical": True,
        "precision": "FP32",
        "bfloat16_used": False,
    }
    atomic_json(GENERATION_DIR / "generation_complete.json", completion)
    print(f"Generated and authenticated {len(output_rows)} RGB images")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def authenticate_generation() -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest_path = GENERATION_DIR / "generation_manifest.csv"
    protocol_path = GENERATION_DIR / "generation_protocol.json"
    completion_path = GENERATION_DIR / "generation_complete.json"
    require_files((manifest_path, protocol_path, completion_path))
    protocol = validate_protocol_file(protocol_path)
    completion = validate_protocol_file(completion_path)
    if completion.get("generation_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("generation manifest changed")
    if completion.get("generation_protocol_sha256") != sha256_file(protocol_path):
        raise ValueError("generation protocol changed")
    rows = read_csv(manifest_path)
    if len(rows) != int(completion.get("image_count", -1)):
        raise ValueError("generation completion has the wrong image count")
    for row in rows:
        path = Path(row["output_path"])
        if not path.is_file() or sha256_file(path) != row["output_sha256"]:
            raise ValueError(f"generated image changed: {path}")
    return rows, protocol


def global_rgb_ssim(first: np.ndarray, second: np.ndarray) -> float:
    """Small whole-image SSIM diagnostic, averaged over RGB channels."""

    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    values: list[float] = []
    for channel in range(3):
        x = left[..., channel]
        y = right[..., channel]
        mean_x, mean_y = float(x.mean()), float(y.mean())
        var_x, var_y = float(x.var()), float(y.var())
        covariance = float(((x - mean_x) * (y - mean_y)).mean())
        numerator = (2 * mean_x * mean_y + 0.01**2) * (
            2 * covariance + 0.03**2
        )
        denominator = (mean_x**2 + mean_y**2 + 0.01**2) * (
            var_x + var_y + 0.03**2
        )
        values.append(numerator / denominator if denominator > 0 else 0.0)
    return float(np.mean(values))


def load_rgb(path: str | Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    left = np.asarray(first, dtype=np.float64).reshape(-1)
    right = np.asarray(second, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 0 else 0.0


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    result = float(spearmanr(np.asarray(x), np.asarray(y)).statistic)
    return result if np.isfinite(result) else 0.0


def evaluate_images(device_name: str, batch_size: int, workers: int) -> None:
    import torch
    from torch.utils.data import Dataset

    generation_rows, generation_protocol = authenticate_generation()
    design_rows, design_protocol = authenticate_design()
    arrays = np.load(DESIGN_DIR / "expressions.npz")
    genes = [str(value) for value in arrays["genes"]]
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("evaluation requires a CUDA GPU")

    class GeneratedDataset(Dataset):
        def __len__(self) -> int:
            return len(generation_rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return {
                "index": index,
                "image": tensor_from_png(Path(generation_rows[index]["output_path"]), 256),
            }

    validator, checkpoint = load_he2rna_validator(str(EVALUATOR_CHECKPOINT), device)
    validator.eval().requires_grad_(False)
    config = dict(checkpoint["model_config"])
    if int(checkpoint.get("training", {}).get("img_channels", -1)) != 3:
        raise ValueError("the independent evaluator is not RGB-only")
    if config.get("preprocessing_mode") != "full_patch":
        raise ValueError("the independent evaluator is not a complete-patch model")
    if float(config.get("context_fraction", -1)) != 1.0:
        raise ValueError("the independent evaluator does not retain the complete patch")
    checkpoint_genes_list = [str(value) for value in checkpoint["gene_names"]]
    if checkpoint_genes_list != genes:
        raise ValueError("evaluator and generator gene orders differ")
    predictions = infer(
        validator,
        GeneratedDataset(),
        device,
        batch_size,
        workers,
        False,
        len(genes),
    ).astype(np.float32)
    gene_std = checkpoint["gene_std"].float().cpu().numpy().astype(np.float32)
    if np.any(gene_std <= 0):
        raise ValueError("evaluator contains a non-positive gene standard deviation")
    gene_index = {gene: index for index, gene in enumerate(genes)}
    base = arrays["base"].astype(np.float32)
    target = arrays["target"].astype(np.float32)
    random_control = arrays["random_control"].astype(np.float32)

    key_to_index = {
        (
            float(row["cfg"]),
            row["intervention"],
            int(row["generation_seed"]),
            row["direction"],
            row["source_cell_id"],
            float(row["dose"]),
        ): index
        for index, row in enumerate(generation_rows)
    }
    rgb_cache: dict[str, np.ndarray] = {}

    def rgb(path: str) -> np.ndarray:
        if path not in rgb_cache:
            rgb_cache[path] = load_rgb(path)
        return rgb_cache[path]

    per_image: list[dict[str, Any]] = []
    for index, row in enumerate(generation_rows):
        design_index = int(row["design_index"])
        cfg = float(row["cfg"])
        seed = int(row["generation_seed"])
        dose = float(row["dose"])
        intervention = row["intervention"]
        baseline_key = (
            cfg,
            intervention,
            seed,
            row["direction"],
            row["source_cell_id"],
            0.0,
        )
        baseline_index = key_to_index[baseline_key]
        predicted_delta = predictions[index] - predictions[baseline_index]
        biological_delta_z = (target[design_index] - base[design_index]) / gene_std
        own_endpoint = target if intervention == "target" else random_control
        own_delta_z = (own_endpoint[design_index] - base[design_index]) / gene_std
        biological_norm = float(np.linalg.norm(biological_delta_z))
        own_norm = float(np.linalg.norm(own_delta_z))
        program_name = design_rows[design_index]["target_program"]
        program_indices = [
            gene_index[gene] for gene in PROGRAMS[program_name] if gene in gene_index
        ]
        baseline_rgb = rgb(generation_rows[baseline_index]["output_path"])
        current_rgb = rgb(row["output_path"])
        delta_rgb = current_rgb - baseline_rgb
        per_image.append(
            {
                "cfg": cfg,
                "intervention": intervention,
                "generation_seed": seed,
                "design_index": design_index,
                "direction": row["direction"],
                "source_cell_id": row["source_cell_id"],
                "target_program": program_name,
                "dose": dose,
                "predicted_target_program_mean_z": float(
                    predictions[index, program_indices].mean()
                ),
                "predicted_target_program_delta_z": float(
                    predicted_delta[program_indices].mean()
                ),
                "biological_direction_projection_z": float(
                    np.dot(predicted_delta, biological_delta_z)
                    / max(biological_norm, 1e-12)
                ),
                "own_direction_projection_z": float(
                    np.dot(predicted_delta, own_delta_z) / max(own_norm, 1e-12)
                ),
                "predicted_delta_l2_z": float(np.linalg.norm(predicted_delta)),
                "rgb_l1_from_dose0": float(np.mean(np.abs(delta_rgb))),
                "rgb_rmse_from_dose0": float(np.sqrt(np.mean(delta_rgb**2))),
                "whole_image_ssim_to_dose0": global_rgb_ssim(
                    baseline_rgb, current_rgb
                ),
                "rgb_saturation_fraction": float(
                    np.mean((current_rgb <= 1.0 / 255.0) | (current_rgb >= 254.0 / 255.0))
                ),
                "output_path": row["output_path"],
                "output_sha256": row["output_sha256"],
            }
        )


    grouped: dict[tuple[float, str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_image:
        key = (
            float(row["cfg"]),
            str(row["intervention"]),
            int(row["generation_seed"]),
            str(row["direction"]),
            str(row["source_cell_id"]),
        )
        grouped[key].append(row)
    group_metrics: list[dict[str, Any]] = []
    for key, current in sorted(grouped.items()):
        current.sort(key=lambda row: float(row["dose"]))
        if [float(row["dose"]) for row in current] != list(DOSES):
            raise ValueError(f"incomplete dose grid for {key}")
        endpoint = current[-1]
        design_index = int(endpoint["design_index"])
        predicted_delta = predictions[
            key_to_index[(key[0], key[1], key[2], key[3], key[4], 1.0)]
        ] - predictions[key_to_index[(key[0], key[1], key[2], key[3], key[4], 0.0)]]
        biological_delta_z = (target[design_index] - base[design_index]) / gene_std
        own_endpoint = target if key[1] == "target" else random_control
        own_delta_z = (own_endpoint[design_index] - base[design_index]) / gene_std
        doses = [float(row["dose"]) for row in current]
        group_metrics.append(
            {
                "cfg": key[0],
                "intervention": key[1],
                "generation_seed": key[2],
                "direction": key[3],
                "source_cell_id": key[4],
                "design_index": design_index,
                "target_program": endpoint["target_program"],
                "dose_biological_projection_spearman": spearman(
                    doses,
                    [float(row["biological_direction_projection_z"]) for row in current],
                ),
                "dose_target_program_spearman": spearman(
                    doses,
                    [float(row["predicted_target_program_delta_z"]) for row in current],
                ),
                "dose_visual_change_spearman": spearman(
                    doses, [float(row["rgb_l1_from_dose0"]) for row in current]
                ),
                "endpoint_biological_projection_z": endpoint[
                    "biological_direction_projection_z"
                ],
                "endpoint_target_program_delta_z": endpoint[
                    "predicted_target_program_delta_z"
                ],
                "endpoint_biological_direction_cosine": cosine(
                    predicted_delta, biological_delta_z
                ),
                "endpoint_own_direction_cosine": cosine(predicted_delta, own_delta_z),
                "endpoint_rgb_l1": endpoint["rgb_l1_from_dose0"],
                "endpoint_whole_image_ssim": endpoint["whole_image_ssim_to_dose0"],
                "endpoint_saturation_change": float(
                    endpoint["rgb_saturation_fraction"]
                    - current[0]["rgb_saturation_fraction"]
                ),
            }
        )

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    atomic_csv(EVALUATION_DIR / "per_image_metrics.csv", per_image)
    atomic_csv(EVALUATION_DIR / "per_trajectory_metrics.csv", group_metrics)
    write_npz(
        EVALUATION_DIR / "predictions.npz",
        prediction_z=predictions,
        gene_names=np.asarray(genes),
    )
    evaluation_protocol = {
        "suite": "c1_fixed_noise_gene_program_dose_response_v1",
        "stage": "independent_whole_image_evaluation",
        "generation_protocol_sha256": generation_protocol["protocol_sha256"],
        "generation_manifest_sha256": sha256_file(
            GENERATION_DIR / "generation_manifest.csv"
        ),
        "design_protocol_sha256": design_protocol["protocol_sha256"],
        "evaluator_checkpoint": str(EVALUATOR_CHECKPOINT.resolve()),
        "evaluator_checkpoint_sha256": sha256_file(EVALUATOR_CHECKPOINT),
        "evaluator_input": "complete 256x256 RGB patch",
        "evaluator_precision": "FP32; autocast disabled",
        "evaluator_batch_size": batch_size,
        "metrics": {
            "primary": [
                "dose_biological_projection_spearman",
                "endpoint_biological_projection_z",
                "endpoint_target_program_delta_z",
            ],
            "supporting": [
                "endpoint_biological_direction_cosine",
                "dose_visual_change_spearman",
                "endpoint_rgb_l1",
                "endpoint_whole_image_ssim",
            ],
        },
        "biological_unit": "held-out RNA source; technical seeds are averaged before inference",
    }
    atomic_json(EVALUATION_DIR / "evaluation_protocol.json", evaluation_protocol)
    completion = {
        "suite": evaluation_protocol["suite"],
        "stage": "evaluation_complete",
        "image_count": len(per_image),
        "trajectory_count": len(group_metrics),
        "per_image_metrics_sha256": sha256_file(
            EVALUATION_DIR / "per_image_metrics.csv"
        ),
        "per_trajectory_metrics_sha256": sha256_file(
            EVALUATION_DIR / "per_trajectory_metrics.csv"
        ),
        "predictions_sha256": sha256_file(EVALUATION_DIR / "predictions.npz"),
        "evaluation_protocol_sha256": sha256_file(
            EVALUATION_DIR / "evaluation_protocol.json"
        ),
        "bfloat16_used": False,
    }
    atomic_json(EVALUATION_DIR / "evaluation_complete.json", completion)
    print(
        f"Evaluated {len(per_image)} images as {len(group_metrics)} dose trajectories"
    )
    del validator
    gc.collect()
    torch.cuda.empty_cache()


def authenticate_evaluation() -> list[dict[str, str]]:
    completion_path = EVALUATION_DIR / "evaluation_complete.json"
    protocol_path = EVALUATION_DIR / "evaluation_protocol.json"
    per_image_path = EVALUATION_DIR / "per_image_metrics.csv"
    trajectory_path = EVALUATION_DIR / "per_trajectory_metrics.csv"
    prediction_path = EVALUATION_DIR / "predictions.npz"
    require_files(
        (completion_path, protocol_path, per_image_path, trajectory_path, prediction_path)
    )
    completion = validate_protocol_file(completion_path)
    validate_protocol_file(protocol_path)
    checks = {
        "per_image_metrics_sha256": per_image_path,
        "per_trajectory_metrics_sha256": trajectory_path,
        "predictions_sha256": prediction_path,
        "evaluation_protocol_sha256": protocol_path,
    }
    for field, path in checks.items():
        if completion.get(field) != sha256_file(path):
            raise ValueError(f"evaluation artifact changed: {path}")
    return read_csv(trajectory_path)


def bootstrap_mean_ci(
    values: Sequence[float], seed: int, repetitions: int = 20000
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(repetitions, len(array)))
    draws = array[indices].mean(axis=1)
    low, high = np.quantile(draws, (0.025, 0.975))
    return float(low), float(high)


def sign_flip_pvalue(differences: Sequence[float], seed: int) -> float:
    values = np.asarray(differences, dtype=np.float64)
    observed = float(values.mean())
    if len(values) <= 16:
        masks = np.arange(2 ** len(values), dtype=np.uint64)[:, None]
        bits = ((masks >> np.arange(len(values), dtype=np.uint64)) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        null = (signs * values[None]).mean(axis=1)
        return float(np.mean(null >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(100000, len(values)))
    null = (signs * values[None]).mean(axis=1)
    return float((1 + np.sum(null >= observed)) / (len(null) + 1))


def numeric_mean(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def average_technical_seeds(
    rows: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    metric_fields = (
        "dose_biological_projection_spearman",
        "dose_target_program_spearman",
        "dose_visual_change_spearman",
        "endpoint_biological_projection_z",
        "endpoint_target_program_delta_z",
        "endpoint_biological_direction_cosine",
        "endpoint_own_direction_cosine",
        "endpoint_rgb_l1",
        "endpoint_whole_image_ssim",
        "endpoint_saturation_change",
    )
    groups: dict[tuple[str, str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        if float(row["cfg"]) == PRIMARY_CFG:
            groups[(row["direction"], row["source_cell_id"], row["intervention"])].append(row)
    averaged: list[dict[str, Any]] = []
    for (direction, source_cell_id, intervention), current in sorted(groups.items()):
        if len(current) != len(GENERATION_SEEDS):
            raise ValueError("primary trajectory lacks all technical seeds")
        output: dict[str, Any] = {
            "direction": direction,
            "source_cell_id": source_cell_id,
            "intervention": intervention,
            "technical_seed_count": len(current),
        }
        output.update({field: numeric_mean(current, field) for field in metric_fields})
        averaged.append(output)
    return averaged


def trajectory_sort_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        -float(row["dose_biological_projection_spearman"]),
        -float(row["endpoint_biological_direction_cosine"]),
        -float(row["endpoint_biological_projection_z"]),
        -float(row["dose_visual_change_spearman"]),
        abs(float(row["endpoint_saturation_change"])),
        str(row["source_cell_id"]),
    )


def select_display_trajectories(
    rows: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        candidates = [
            dict(row)
            for row in rows
            if float(row["cfg"]) == PRIMARY_CFG
            and row["intervention"] == "target"
            and int(row["generation_seed"]) == DISPLAY_SEED
            and row["direction"] == direction
        ]
        candidates.sort(key=trajectory_sort_key)
        if len(candidates) != SOURCE_COUNT_PER_DIRECTION:
            raise ValueError(f"wrong display candidate count for {direction}")
        for role, index in (("prespecified_best", 0), ("median_ranked", len(candidates) // 2)):
            row = candidates[index]
            selected.append(
                {
                    "role": role,
                    "selection_rank": index + 1,
                    "candidate_count": len(candidates),
                    "selection_rule": (
                        "lexicographic: dose projection Spearman, endpoint direction cosine, "
                        "endpoint projection, visual-change Spearman, saturation-change penalty"
                    ),
                    **row,
                }
            )
    return selected


def generation_lookup(
    rows: Sequence[Mapping[str, str]],
) -> dict[tuple[float, str, int, str, str, float], Mapping[str, str]]:
    return {
        (
            float(row["cfg"]),
            row["intervention"],
            int(row["generation_seed"]),
            row["direction"],
            row["source_cell_id"],
            float(row["dose"]),
        ): row
        for row in rows
    }


def make_paper_figure(
    selected: Sequence[Mapping[str, Any]],
    generation_rows: Sequence[Mapping[str, str]],
    role: str,
    output_stem: str,
) -> None:
    import matplotlib.pyplot as plt

    chosen = [row for row in selected if row["role"] == role]
    lookup = generation_lookup(generation_rows)
    row_specs: list[tuple[Mapping[str, Any], str]] = []
    for direction in DIRECTIONS:
        item = next(row for row in chosen if row["direction"] == direction)
        row_specs.extend(((item, "target"), (item, "random_control")))
    fig, axes = plt.subplots(
        len(row_specs),
        len(DOSES),
        figsize=(2.25 * len(DOSES), 2.05 * len(row_specs)),
        squeeze=False,
    )
    display_direction = {
        "epithelial_to_melanoma": "Epithelial source to melanoma program",
        "melanoma_to_epithelial": "Melanoma source to epithelial program",
    }
    for row_index, (item, intervention) in enumerate(row_specs):
        direction = str(item["direction"])
        source = str(item["source_cell_id"])
        label = "Target program" if intervention == "target" else "Matched random genes"
        for column, dose in enumerate(DOSES):
            record = lookup[
                (PRIMARY_CFG, intervention, DISPLAY_SEED, direction, source, dose)
            ]
            axes[row_index, column].imshow(load_rgb(record["output_path"]))
            axes[row_index, column].axis("off")
            if row_index == 0:
                axes[row_index, column].set_title(f"dose={dose:g}")
        axes[row_index, 0].set_ylabel(
            f"{display_direction[direction]}\n{label}",
            fontsize=9,
        )
    fig.suptitle(f"GeneFlowV4 fixed-noise dose response (CFG={PRIMARY_CFG:g})")
    fig.tight_layout()
    PAPER_CONTENT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_CONTENT_DIR / f"{output_stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PAPER_CONTENT_DIR / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)

    asset_root = PAPER_CONTENT_DIR / "assets" / role
    for item in chosen:
        direction = str(item["direction"])
        source = str(item["source_cell_id"])
        for intervention in ("target", "random_control"):
            for dose in DOSES:
                record = lookup[
                    (PRIMARY_CFG, intervention, DISPLAY_SEED, direction, source, dose)
                ]
                destination = (
                    asset_root
                    / direction
                    / intervention
                    / f"{source}__dose_{dose:.2f}.png"
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(record["output_path"], destination)


def summarize_results() -> None:
    trajectory_rows = authenticate_evaluation()
    generation_rows, _ = authenticate_generation()
    averaged = average_technical_seeds(trajectory_rows)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_CONTENT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_csv(SUMMARY_DIR / "source_averaged_metrics.csv", averaged)

    primary_metrics = (
        "dose_biological_projection_spearman",
        "endpoint_biological_projection_z",
        "endpoint_target_program_delta_z",
        "endpoint_biological_direction_cosine",
        "dose_visual_change_spearman",
        "endpoint_rgb_l1",
    )
    summary_rows: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        for intervention in ("target", "random_control"):
            current = [
                row
                for row in averaged
                if row["direction"] == direction and row["intervention"] == intervention
            ]
            if len(current) != SOURCE_COUNT_PER_DIRECTION:
                raise ValueError("source-averaged summary has the wrong biological n")
            for metric in primary_metrics:
                values = [float(row[metric]) for row in current]
                low, high = bootstrap_mean_ci(
                    values, stable_int_seed(SELECTION_SEED, direction, intervention, metric)
                )
                summary_rows.append(
                    {
                        "cfg": PRIMARY_CFG,
                        "direction": direction,
                        "intervention": intervention,
                        "metric": metric,
                        "biological_n": len(values),
                        "technical_seeds_averaged": len(GENERATION_SEEDS),
                        "mean": float(np.mean(values)),
                        "bootstrap_ci95_low": low,
                        "bootstrap_ci95_high": high,
                    }
                )
    atomic_csv(SUMMARY_DIR / "summary_metrics.csv", summary_rows)

    paired_tests: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        target_by_source = {
            row["source_cell_id"]: row
            for row in averaged
            if row["direction"] == direction and row["intervention"] == "target"
        }
        control_by_source = {
            row["source_cell_id"]: row
            for row in averaged
            if row["direction"] == direction
            and row["intervention"] == "random_control"
        }
        if set(target_by_source) != set(control_by_source):
            raise ValueError("target and random-control sources differ")
        source_ids = sorted(target_by_source)
        for metric in (
            "dose_biological_projection_spearman",
            "endpoint_biological_projection_z",
            "endpoint_target_program_delta_z",
        ):
            target_values = np.asarray(
                [float(target_by_source[source][metric]) for source in source_ids]
            )
            control_values = np.asarray(
                [float(control_by_source[source][metric]) for source in source_ids]
            )
            differences = target_values - control_values
            low, high = bootstrap_mean_ci(
                differences, stable_int_seed(SELECTION_SEED, direction, metric, "paired")
            )
            paired_tests.append(
                {
                    "cfg": PRIMARY_CFG,
                    "direction": direction,
                    "metric": metric,
                    "biological_n": len(source_ids),
                    "target_mean": float(target_values.mean()),
                    "random_control_mean": float(control_values.mean()),
                    "paired_mean_difference": float(differences.mean()),
                    "paired_bootstrap_ci95_low": low,
                    "paired_bootstrap_ci95_high": high,
                    "one_sided_exact_sign_flip_p": sign_flip_pvalue(
                        differences,
                        stable_int_seed(SELECTION_SEED, direction, metric, "signflip"),
                    ),
                }
            )
    atomic_csv(SUMMARY_DIR / "paired_target_vs_random_tests.csv", paired_tests)

    cfg_rows: list[dict[str, Any]] = []
    for direction in DIRECTIONS:
        for cfg in (DIAGNOSTIC_CFG, PRIMARY_CFG):
            current = [
                row
                for row in trajectory_rows
                if float(row["cfg"]) == cfg
                and row["intervention"] == "target"
                and int(row["generation_seed"]) == DISPLAY_SEED
                and row["direction"] == direction
            ]
            if len(current) != SOURCE_COUNT_PER_DIRECTION:
                raise ValueError("CFG diagnostic does not cover all biological sources")
            for metric in (
                "dose_biological_projection_spearman",
                "endpoint_biological_projection_z",
                "endpoint_target_program_delta_z",
            ):
                values = [float(row[metric]) for row in current]
                low, high = bootstrap_mean_ci(
                    values, stable_int_seed(SELECTION_SEED, direction, cfg, metric)
                )
                cfg_rows.append(
                    {
                        "cfg": cfg,
                        "direction": direction,
                        "metric": metric,
                        "biological_n": len(values),
                        "generation_seed": DISPLAY_SEED,
                        "mean": float(np.mean(values)),
                        "bootstrap_ci95_low": low,
                        "bootstrap_ci95_high": high,
                    }
                )
    atomic_csv(SUMMARY_DIR / "cfg1_cfg2_diagnostic.csv", cfg_rows)

    selected = select_display_trajectories(trajectory_rows)
    atomic_csv(PAPER_CONTENT_DIR / "selection_manifest.csv", selected)
    make_paper_figure(
        selected,
        generation_rows,
        "prespecified_best",
        "figure_perturbation_best",
    )
    make_paper_figure(
        selected,
        generation_rows,
        "median_ranked",
        "figure_perturbation_median",
    )


    design_protocol = validate_protocol_file(DESIGN_DIR / "design_protocol.json")

    def paired(direction: str, metric: str) -> dict[str, Any]:
        return next(
            row
            for row in paired_tests
            if row["direction"] == direction and row["metric"] == metric
        )

    direction_labels = {
        "epithelial_to_melanoma": "epithelial-to-melanoma",
        "melanoma_to_epithelial": "melanoma-to-epithelial",
    }
    results_lines = [
        "# Paper-ready C1 perturbation content",
        "",
        "## Methods",
        "",
        (
            "We evaluated dose-dependent RNA control on 24 held-out C1 RNA profiles "
            "(12 epithelial/keratinocyte and 12 melanoma profiles). For each profile, "
            "we increased the target marker program toward the 90th percentile of the "
            "corresponding outer-training cell type at doses 0, 0.25, 0.5, 0.75, and "
            "1.0. Initial Gaussian noise was held fixed within every dose trajectory. "
            "The primary CFG=2 experiment used three prespecified noise seeds and an "
            "expression-matched random-gene intervention with identical standardized "
            "dose magnitude. Technical seeds were averaged before source-level "
            "inference. Generated complete RGB patches were scored by a frozen, "
            "independently trained H&E-to-RNA model."
        ),
        "",
        "## Results draft",
        "",
    ]
    for direction in DIRECTIONS:
        dose_test = paired(direction, "dose_biological_projection_spearman")
        endpoint_test = paired(direction, "endpoint_biological_projection_z")
        results_lines.append(
            (
                f"For the {direction_labels[direction]} intervention, the mean "
                f"dose-response Spearman correlation along the intended RNA direction "
                f"was {dose_test['target_mean']:.3f}, compared with "
                f"{dose_test['random_control_mean']:.3f} for the expression-matched "
                f"random-gene control (paired difference "
                f"{dose_test['paired_mean_difference']:.3f}, 95% bootstrap CI "
                f"[{dose_test['paired_bootstrap_ci95_low']:.3f}, "
                f"{dose_test['paired_bootstrap_ci95_high']:.3f}], one-sided exact "
                f"sign-flip p={dose_test['one_sided_exact_sign_flip_p']:.4g}). "
                f"The full-dose intended-direction projection was "
                f"{endpoint_test['target_mean']:.3f} versus "
                f"{endpoint_test['random_control_mean']:.3f}."
            )
        )
        results_lines.append("")
    results_lines.extend(
        [
            (
                "These model-level interventions demonstrate controlled, dose-dependent "
                "RNA-guided image generation under matched stochastic initialization; "
                "they do not establish the causal effect of a biological perturbation."
            ),
            "",
            "## Figure selection and caption",
            "",
            (
                f"The main figure uses the fixed display seed {DISPLAY_SEED}. Within each "
                "direction, the displayed case is selected by a frozen lexicographic rule: "
                "dose-response direction Spearman, endpoint direction cosine, endpoint "
                "projection, monotonic whole-image change, and saturation-change penalty. "
                "The median-ranked cases are exported as a representativeness check."
            ),
            "",
            (
                "**Caption draft.** Dose-dependent GeneFlowV4 perturbations on C1. "
                "Each row holds the initial Gaussian noise fixed while increasing the "
                "RNA-program dose from 0 to 1. Target-program trajectories are paired "
                "with expression-matched random-gene controls of equal standardized "
                "dose magnitude. Images show complete generated RGB patches at CFG=2."
            ),
            "",
            "## Files",
            "",
            "- Main selected panel: figure_perturbation_best.pdf / .png",
            "- Median-ranked panel: figure_perturbation_median.pdf / .png",
            "- Frozen selection record: selection_manifest.csv",
            "- Source-level table: metrics_table.tex",
        ]
    )
    (PAPER_CONTENT_DIR / "PAPER_CONTENT.md").write_text(
        "\n".join(results_lines) + "\n", encoding="utf-8"
    )

    slash = chr(92)
    table_lines = [
        f"{slash}begin{{table}}[t]",
        f"{slash}centering",
        f"{slash}small",
        f"{slash}begin{{tabular}}{{llrrrr}}",
        f"{slash}toprule",
        f"Direction & Metric & Target & Random & Difference & p-value {slash}{slash}",
        f"{slash}midrule",
    ]
    metric_labels = {
        "dose_biological_projection_spearman": "Dose Spearman",
        "endpoint_biological_projection_z": "Endpoint projection",
        "endpoint_target_program_delta_z": "Endpoint program change",
    }
    for direction in DIRECTIONS:
        for metric, label in metric_labels.items():
            row = paired(direction, metric)
            table_lines.append(
                f"{direction_labels[direction]} & {label} & "
                f"{row['target_mean']:.3f} & {row['random_control_mean']:.3f} & "
                f"{row['paired_mean_difference']:.3f} & "
                f"{row['one_sided_exact_sign_flip_p']:.4g} {slash}{slash}"
            )
    table_lines.extend(
        [
            f"{slash}bottomrule",
            f"{slash}end{{tabular}}",
            (
                f"{slash}caption{{C1 fixed-noise RNA-program dose response at CFG=2. "
                "Values average three technical seeds within each of 12 held-out RNA "
                "sources per direction before paired inference.}}"
            ),
            f"{slash}label{{tab:c1_perturbation}}",
            f"{slash}end{{table}}",
        ]
    )
    (PAPER_CONTENT_DIR / "metrics_table.tex").write_text(
        "\n".join(table_lines) + "\n", encoding="utf-8"
    )

    summary_payload = {
        "suite": "c1_fixed_noise_gene_program_dose_response_v1",
        "primary_cfg": PRIMARY_CFG,
        "diagnostic_cfg": DIAGNOSTIC_CFG,
        "biological_sources_per_direction": SOURCE_COUNT_PER_DIRECTION,
        "primary_generation_seeds": list(GENERATION_SEEDS),
        "doses": list(DOSES),
        "summary_metrics": summary_rows,
        "paired_target_vs_random_tests": paired_tests,
        "cfg_diagnostic": cfg_rows,
        "paper_selection": selected,
        "interpretation_boundary": (
            "model-level dose-dependent controllability under matched noise; "
            "not a causal claim about biological intervention"
        ),
        "design_protocol_sha256": design_protocol["protocol_sha256"],
    }
    atomic_json(SUMMARY_DIR / "summary.json", summary_payload)
    completion = {
        "suite": summary_payload["suite"],
        "stage": "summary_complete",
        "summary_json_sha256": sha256_file(SUMMARY_DIR / "summary.json"),
        "summary_metrics_sha256": sha256_file(SUMMARY_DIR / "summary_metrics.csv"),
        "paired_tests_sha256": sha256_file(
            SUMMARY_DIR / "paired_target_vs_random_tests.csv"
        ),
        "cfg_diagnostic_sha256": sha256_file(
            SUMMARY_DIR / "cfg1_cfg2_diagnostic.csv"
        ),
        "selection_manifest_sha256": sha256_file(
            PAPER_CONTENT_DIR / "selection_manifest.csv"
        ),
        "paper_content_sha256": sha256_file(PAPER_CONTENT_DIR / "PAPER_CONTENT.md"),
        "best_figure_png_sha256": sha256_file(
            PAPER_CONTENT_DIR / "figure_perturbation_best.png"
        ),
        "median_figure_png_sha256": sha256_file(
            PAPER_CONTENT_DIR / "figure_perturbation_median.png"
        ),
    }
    atomic_json(SUMMARY_DIR / "summary_complete.json", completion)
    print(f"Completed summary and paper export: {PAPER_CONTENT_DIR}")


def main() -> None:
    args = parse_args()
    stages = (
        ("prepare", prepare_design),
        ("generate", generate_images),
        ("evaluate", evaluate_images),
        ("summarize", summarize_results),
    )
    requested = {name for name, _ in stages} if args.stage == "all" else {args.stage}
    for name, function in stages:
        if name not in requested:
            continue
        if name == "prepare":
            function(args.overwrite)
        elif name == "generate":
            function(args.device, args.overwrite)
        elif name == "evaluate":
            function(args.device, args.evaluator_batch_size, args.num_workers)
        else:
            function()


if __name__ == "__main__":
    main()
