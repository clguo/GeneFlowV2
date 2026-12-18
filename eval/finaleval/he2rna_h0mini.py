"""H0-mini support for the audited H&E-to-RNA evaluator workflows.

The project core predates H0-mini and only exposes ``uni2h`` through the
frozen, provenance-audited trainer.  This module adds a checkpoint-compatible
H0-mini regressor without changing that historical trainer.  Training entry
points install a narrow alias so the frozen CLI can still parse its legacy
``uni2h`` choice, then rewrite the emitted metadata to the actual H0-mini
identity before any downstream stage can consume the checkpoint.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


PROJECT = Path("/work3/chagu/extraspace/iclr2027/PerturbFlow")
MODEL_ID = "bioptimus/H0-mini"
BACKBONE_NAME = "h0-mini"
TIMM_MODEL_NAME = "vit_base_patch14_reg4_dinov2"
FEATURE_DIM = 768
WEIGHTS = PROJECT / "pretrained/H0-mini/pytorch_model.bin"
CONFIG = PROJECT / "pretrained/H0-mini/config.json"
WEIGHTS_SHA256 = "39bf4bcc791036011cee29fd0513a8fee6f240c8c650a865d9a363b1c5231b56"
CONFIG_SHA256 = "a751dea94178b055fc16027b57d45ad99037dae4ef9bc79672eb74d700baab8a"
NORMALIZATION_MEAN = (0.707223, 0.578729, 0.703617)
NORMALIZATION_STD = (0.211883, 0.230117, 0.177517)
BASE_TRAINING_VARIANT = "h0mini_last_2_blocks_v1"
FROZEN_TRAINER_SHA256 = "26b47f13a2776264239d4f2bcd3aed726b65c7ece73a16ad3a948d36e6943a54"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_local_artifacts() -> dict[str, Any]:
    for path in (WEIGHTS, CONFIG):
        if not path.is_file():
            raise FileNotFoundError(path)
    weight_digest = file_sha256(WEIGHTS)
    config_digest = file_sha256(CONFIG)
    if weight_digest != WEIGHTS_SHA256:
        raise ValueError(
            f"H0-mini weight SHA256 mismatch: expected {WEIGHTS_SHA256}, "
            f"got {weight_digest}"
        )
    if config_digest != CONFIG_SHA256:
        raise ValueError(
            f"H0-mini config SHA256 mismatch: expected {CONFIG_SHA256}, "
            f"got {config_digest}"
        )
    config = json.loads(CONFIG.read_text())
    if config.get("architecture") != TIMM_MODEL_NAME:
        raise ValueError(f"Unexpected H0-mini architecture: {config.get('architecture')}")
    if int(config.get("num_features", -1)) != FEATURE_DIM:
        raise ValueError(f"Unexpected H0-mini feature dimension: {config.get('num_features')}")
    pretrained = config.get("pretrained_cfg") or {}
    if tuple(pretrained.get("mean", ())) != NORMALIZATION_MEAN:
        raise ValueError("H0-mini normalization mean differs from the pinned config")
    if tuple(pretrained.get("std", ())) != NORMALIZATION_STD:
        raise ValueError("H0-mini normalization std differs from the pinned config")
    return {
        "model_id": MODEL_ID,
        "architecture": TIMM_MODEL_NAME,
        "feature_readout": "cls_token",
        "feature_dimension": FEATURE_DIM,
        "local_initialization_path": str(WEIGHTS.resolve()),
        "initialization_sha256": weight_digest,
        "initialization_size_bytes": WEIGHTS.stat().st_size,
        "config_path": str(CONFIG.resolve()),
        "config_sha256": config_digest,
        "normalization_mean": list(NORMALIZATION_MEAN),
        "normalization_std": list(NORMALIZATION_STD),
        "license": "CC-BY-NC-ND-4.0",
        "implicit_downloads_disabled": True,
    }


def _load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    source = str(Path(path))
    try:
        state = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    except TypeError:  # pragma: no cover - compatibility with older torch.
        state = torch.load(source, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError("H0-mini checkpoint is not a state dictionary")
    return state


class H0MiniCLSBackbone(nn.Module):
    """Expose H0-mini's recommended CLS token as a 768-d feature vector."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    @property
    def blocks(self):
        return self.encoder.blocks

    @property
    def norm(self):
        return self.encoder.norm

    @property
    def fc_norm(self):
        return self.encoder.fc_norm

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(images)
        if isinstance(tokens, dict):
            for key in ("x_norm_clstoken", "cls_token", "last_hidden_state"):
                if key in tokens:
                    tokens = tokens[key]
                    break
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(f"Unexpected H0-mini output type: {type(tokens)!r}")
        if tokens.ndim == 3:
            tokens = tokens[:, 0]
        if tokens.ndim != 2 or tokens.shape[-1] != FEATURE_DIM:
            raise ValueError(f"Unexpected H0-mini CLS shape: {tuple(tokens.shape)}")
        return tokens


def build_h0mini_backbone(
    pretrained: bool = False,
    checkpoint_path: str | Path | None = None,
) -> nn.Module:
    try:
        import timm
    except ImportError as error:  # pragma: no cover - deployment guard.
        raise ImportError("H0-mini requires the pinned timm environment") from error

    encoder = timm.create_model(
        TIMM_MODEL_NAME,
        pretrained=False,
        img_size=224,
        init_values=1e-5,
        num_classes=0,
        reg_tokens=4,
        mlp_ratio=5.33334,
        global_pool="",
        dynamic_img_size=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
    )
    if pretrained:
        if checkpoint_path is None:
            raise ValueError("pretrained H0-mini requires an explicit local checkpoint")
        source = Path(checkpoint_path)
        if source.is_dir():
            source = source / "pytorch_model.bin"
        if not source.is_file():
            raise FileNotFoundError(f"H0-mini checkpoint not found: {source}")
        encoder.load_state_dict(_load_state_dict(source), strict=True)
    return H0MiniCLSBackbone(encoder)


def install_h0mini_support():
    """Teach the existing self-contained validator loader about H0-mini."""
    from src import he2rna_validator as validator

    current = validator.ROIHE2RNARegressor
    if getattr(current, "_supports_h0mini", False):
        return current

    original = current

    class H0MiniCompatibleRegressor(original):
        _supports_h0mini = True

        def __init__(
            self,
            num_genes: int,
            backbone: str = "resnet50",
            pretrained_backbone: bool = False,
            backbone_checkpoint: str | None = None,
            freeze_backbone: bool = True,
            mask_threshold: float = 0.5,
            mask_dilation: int = 7,
            context_fraction: float = 0.15,
            preprocessing_mode: str = "masked_full_patch",
            crop_padding: int = 4,
        ):
            if backbone != BACKBONE_NAME:
                super().__init__(
                    num_genes=num_genes,
                    backbone=backbone,
                    pretrained_backbone=pretrained_backbone,
                    backbone_checkpoint=backbone_checkpoint,
                    freeze_backbone=freeze_backbone,
                    mask_threshold=mask_threshold,
                    mask_dilation=mask_dilation,
                    context_fraction=context_fraction,
                    preprocessing_mode=preprocessing_mode,
                    crop_padding=crop_padding,
                )
                return

            previous_builder = validator.build_uni2h_backbone
            previous_dimension = validator.UNI2H_FEATURE_DIM
            validator.build_uni2h_backbone = build_h0mini_backbone
            validator.UNI2H_FEATURE_DIM = FEATURE_DIM
            try:
                super().__init__(
                    num_genes=num_genes,
                    backbone="uni2h",
                    pretrained_backbone=pretrained_backbone,
                    backbone_checkpoint=backbone_checkpoint,
                    freeze_backbone=freeze_backbone,
                    mask_threshold=mask_threshold,
                    mask_dilation=mask_dilation,
                    context_fraction=context_fraction,
                    preprocessing_mode=preprocessing_mode,
                    crop_padding=crop_padding,
                )
            finally:
                validator.build_uni2h_backbone = previous_builder
                validator.UNI2H_FEATURE_DIM = previous_dimension
            self.backbone_name = BACKBONE_NAME
            self.imagenet_mean.copy_(
                torch.tensor(NORMALIZATION_MEAN).view(1, 3, 1, 1)
            )
            self.imagenet_std.copy_(
                torch.tensor(NORMALIZATION_STD).view(1, 3, 1, 1)
            )

    H0MiniCompatibleRegressor.__name__ = "ROIHE2RNARegressor"
    H0MiniCompatibleRegressor.__qualname__ = "ROIHE2RNARegressor"
    H0MiniCompatibleRegressor.__module__ = validator.__name__
    validator.ROIHE2RNARegressor = H0MiniCompatibleRegressor
    return H0MiniCompatibleRegressor


def install_frozen_trainer_alias(trainer) -> None:
    """Map the frozen trainer's parsed ``uni2h`` value to H0-mini construction."""
    compatible = install_h0mini_support()

    class H0MiniTrainingAlias(compatible):
        def __init__(self, *args, backbone: str = "resnet50", **kwargs):
            if backbone == "uni2h":
                backbone = BACKBONE_NAME
            super().__init__(*args, backbone=backbone, **kwargs)

    trainer.ROIHE2RNARegressor = H0MiniTrainingAlias


def load_frozen_trainer(path: str | Path, module_name: str):
    """Load and authenticate the Python 3.11 trainer used by new UNI2-h runs."""
    source = Path(path)
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("The frozen audited trainer requires Python 3.11")
    digest = file_sha256(source)
    if digest != FROZEN_TRAINER_SHA256:
        raise RuntimeError(
            f"Frozen trainer SHA256 mismatch: expected {FROZEN_TRAINER_SHA256}, "
            f"got {digest}"
        )
    install_h0mini_support()
    loader = importlib.machinery.SourcelessFileLoader(module_name, str(source))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise RuntimeError("Could not construct the frozen trainer module spec")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    install_frozen_trainer_alias(module)
    return module


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def normalize_base_training_artifacts(output_dir: str | Path) -> dict[str, Any]:
    """Replace the frozen trainer's UNI2-h compatibility labels with H0-mini."""
    output = Path(output_dir)
    checkpoint_path = output / "best_he2rna_validator.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    provenance = validate_local_artifacts()
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", mmap=True, weights_only=False
    )
    state = checkpoint.get("model_state_dict") or {}
    if not any(str(key).startswith("backbone.encoder.") for key in state):
        raise ValueError("Training output does not contain an H0-mini backbone")
    checkpoint["training_variant"] = BASE_TRAINING_VARIANT
    checkpoint["model_config"]["backbone"] = BACKBONE_NAME
    checkpoint["backbone_provenance"] = provenance
    if isinstance(checkpoint.get("training"), dict):
        checkpoint["training"]["backbone"] = BACKBONE_NAME
        checkpoint["training"]["backbone_model_id"] = MODEL_ID
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, checkpoint_path)
    checkpoint_digest = file_sha256(checkpoint_path)

    protocol_path = output / "training_protocol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text())
        protocol["checkpoint_sha256"] = checkpoint_digest
        protocol["training_variant"] = BASE_TRAINING_VARIANT
        protocol["backbone"] = BACKBONE_NAME
        protocol["backbone_provenance"] = provenance
        _atomic_json(protocol_path, protocol)

    complete_path = output / "training_complete.json"
    if complete_path.is_file():
        complete = json.loads(complete_path.read_text())
        complete["checkpoint_sha256"] = checkpoint_digest
        if protocol_path.is_file() and "training_protocol_sha256" in complete:
            complete["training_protocol_sha256"] = file_sha256(protocol_path)
        _atomic_json(complete_path, complete)

    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_digest,
        "training_variant": BASE_TRAINING_VARIANT,
        "backbone": BACKBONE_NAME,
        "backbone_provenance": provenance,
    }


def load_h0mini_validator(checkpoint_path: str | Path, device: torch.device):
    """Load an H0-mini validator without requiring changes to project core."""
    install_h0mini_support()
    from src.he2rna_validator import load_he2rna_validator

    model, checkpoint = load_he2rna_validator(str(checkpoint_path), device)
    if (checkpoint.get("model_config") or {}).get("backbone") != BACKBONE_NAME:
        raise ValueError("Checkpoint is not an H0-mini H&E-to-RNA evaluator")
    return model, checkpoint

