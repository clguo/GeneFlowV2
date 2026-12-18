"""Load and apply the authenticated new-split UNI2-h RNA readout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from protocol import OUTER_SPLIT_MANIFEST_SHA256, sha256_file


def normalize_features(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


def load_readout(root: Path) -> dict[str, Any]:
    root = root.resolve()
    complete_path = root / "training_complete.json"
    protocol_path = root / "training_protocol.json"
    metrics_path = root / "audit_metrics.json"
    checkpoint_path = root / "uni2h_ridge_readout.npz"
    for path in (complete_path, protocol_path, metrics_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    complete = json.loads(complete_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    metrics = json.loads(metrics_path.read_text())
    if complete.get("status") != "complete":
        raise ValueError("UNI2-h RNA readout is not complete")
    for payload in (complete, protocol, metrics):
        if payload.get("outer_split_manifest_sha256") != OUTER_SPLIT_MANIFEST_SHA256:
            raise ValueError("RNA readout was trained or audited on a different split")
    if not bool(complete.get("outer_test_signal_direction_passed")):
        raise ValueError("RNA readout failed its reserved outer-test signal audit")
    if protocol.get("readout_sha256") != sha256_file(checkpoint_path):
        raise ValueError("RNA readout checkpoint changed")
    archive = np.load(checkpoint_path, allow_pickle=False)
    return {
        "weight": archive["weight"].astype(np.float32),
        "intercept": archive["intercept"].astype(np.float32),
        "gene_mean": archive["gene_mean"].astype(np.float32),
        "gene_std": archive["gene_std"].astype(np.float32),
        "gene_names": [str(value) for value in archive["gene_names"]],
        "alpha": float(archive["alpha"]),
        "feature_dim": int(archive["feature_dim"]),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_protocol_sha256": sha256_file(protocol_path),
        "audit_metrics_sha256": sha256_file(metrics_path),
        "audit_metrics": metrics,
    }


def predict(features: np.ndarray, readout: dict[str, Any]) -> np.ndarray:
    values = normalize_features(features)
    if values.shape[1] != int(readout["feature_dim"]):
        raise ValueError("UNI2-h feature dimension differs from RNA readout")
    prediction = values @ readout["weight"] + readout["intercept"]
    if not np.isfinite(prediction).all():
        raise ValueError("RNA readout returned non-finite predictions")
    return prediction.astype(np.float32)


def smooth_l1(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    delta = np.abs(np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64))
    return np.mean(np.where(delta < 1.0, 0.5 * delta**2, delta - 0.5), axis=-1)


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0
