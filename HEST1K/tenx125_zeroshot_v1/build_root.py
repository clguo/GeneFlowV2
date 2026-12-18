#!/usr/bin/env python3
"""Build the TENX125 unseen-slide / unseen-patient zero-shot evaluation root.

TENX125 (tonsil, "patient 1") is absent from paired_377_fullsamples_v2, so no
generator or evaluator ever saw it. Its crops were already exported by
paired_1m_377_v1 with the identical 377-gene file and identical RNA/image QC.
This script only writes small metadata files and a symlink to those shards;
it never copies or modifies source data.
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HEST = HERE.parent
OLD = HEST / "paired_1m_377_v1"
LATEST = HEST / "paired_377_fullsamples_v2"
SAMPLE = "TENX125"
PANEL_SIZE = 8192
PANEL_SEED = 125125


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ids(ids) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main() -> None:
    genes = (LATEST / "genes.txt").read_bytes()
    assert genes == (OLD / "genes.txt").read_bytes(), "gene files differ"
    gene_sha = hashlib.sha256(genes).hexdigest()
    old_cfg = json.loads((OLD / "build_config.json").read_text())
    new_cfg = json.loads((LATEST / "build_config.json").read_text())
    for key in ("min_core_counts", "min_core_genes", "qv_min", "image_qc", "image_format", "physical_field_um"):
        assert old_cfg.get(key) == new_cfg.get(key), f"QC setting differs: {key}"

    rows = pd.read_parquet(OLD / "manifest.parquet")
    rows = rows[rows.sample_id == SAMPLE].reset_index(drop=True)
    latest = pd.read_parquet(LATEST / "manifest.parquet", columns=["pair_id", "sample_id", "image_sha256"])
    assert int((latest.sample_id == SAMPLE).sum()) == 0, "TENX125 is in the latest dataset"
    pair_overlap = len(set(rows.pair_id) & set(latest.pair_id))
    image_overlap = len(set(rows.image_sha256) & set(latest.image_sha256))
    assert pair_overlap == 0 and image_overlap == 0, (pair_overlap, image_overlap)

    (HERE / "genes.txt").write_bytes(genes)
    link = HERE / "shards" / SAMPLE
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        os.symlink(os.path.relpath(OLD / "shards" / SAMPLE, link.parent), link)
    rows.to_parquet(HERE / "manifest.parquet", index=False)
    manifest_sha = sha_file(HERE / "manifest.parquet")

    rng = np.random.default_rng(PANEL_SEED)
    pick = np.sort(rng.choice(len(rows), size=PANEL_SIZE, replace=False))
    panel_ids = rows.pair_id.iloc[pick].astype(str).tolist()
    panel = {
        "version": 1,
        "strategy": "external_unseen_slide_zero_shot",
        "split_scope": "unseen_slide_unseen_patient",
        "sample_id": SAMPLE,
        "organ": "Lymphoid (tonsil)",
        "patient_as_recorded": str(rows.patient_as_recorded.iloc[0]),
        "training_counterpart": "TENX124 (tonsil, patient 2) is in the training split",
        "selection": f"uniform random {PANEL_SIZE} of {len(rows)} QC-passing TENX125 cells, numpy default_rng({PANEL_SEED}), sorted by manifest row",
        "dataset_cell_count": int(len(rows)),
        "val_cell_ids": panel_ids,
        "val_cell_id_sha256": sha_ids(panel_ids),
        "train_cell_ids_from_this_slide": 0,
        "overlap_audit_train_cells_with_val_overlap": 0,
        "overlap_rule": "different slide and patient from every training cell, so no crop can overlap",
        "latest_dataset_pair_id_overlap": pair_overlap,
        "latest_dataset_identical_image_hashes": image_overlap,
    }
    panel["manifest_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in panel.items()}, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    dump(HERE / "panel" / "panel_manifest.json", panel)

    dump(HERE / "dataset_summary.json", {
        "status": "complete_validated",
        "pairs": int(len(rows)),
        "genes": 377,
        "gene_file_sha256": gene_sha,
        "manifest": "manifest.parquet",
        "samples": 1,
        "source": "paired_1m_377_v1 TENX125 rows and shards (identical genes and QC as paired_377_fullsamples_v2)",
    })
    dump(HERE / "splits" / "audit.json", {
        "status": "passed",
        "audit_kind": "external zero-shot slide: no training cells from this slide or patient",
        "train_val_pair_id_overlap": pair_overlap,
        "train_val_identical_image_hashes": image_overlap,
        "train_cells_with_overlapping_val_crop_boxes": 0,
        "source_manifest_file_sha256": manifest_sha,
        "split_manifest_sha256": panel["manifest_sha256"],
    })
    print(json.dumps({"rows": len(rows), "panel": len(panel_ids), "panel_sha": panel["val_cell_id_sha256"],
                      "pair_overlap": pair_overlap, "image_overlap": image_overlap}, indent=1))


if __name__ == "__main__":
    main()
