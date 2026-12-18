"""Independent, ROI-aware H&E-to-RNA validator for paired image studies.

The validator deliberately consumes only RGB morphology inside (and just
around) the target-cell mask.  It never sees the generator's RNA condition.
Its output space is the exact Xenium panel used by this study, which makes it
more useful here than a public model trained for another tissue or gene panel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tifffile
from torch.utils.data import Dataset
from torchvision import models


HE2RNA_VALIDATOR_FORMAT = "geneflow_roi_he2rna_validator_v1"

UNI2H_MODEL_ID = "MahmoodLab/UNI2-h"
UNI2H_TIMM_MODEL_NAME = "vit_giant_patch14_224"
UNI2H_FEATURE_DIM = 1536

BIOLOGICAL_PROGRAMS = {
    "melanoma": ("MITF", "MLANA", "PMEL", "TYR", "DCT"),
    "epithelial": ("KRT5", "KRT14", "KRT17", "KRT19", "EPCAM"),
}


def build_uni2h_backbone(
    pretrained: bool = False,
    checkpoint_path: str | Path | None = None,
) -> nn.Module:
    """Construct official UNI2-h, optionally loading explicit local weights.

    Gated weights are never downloaded implicitly. A fitted validator can
    reconstruct this architecture without the base file before loading its
    self-contained state dictionary.
    """
    try:
        import timm
    except ImportError as error:  # pragma: no cover - deployment guard
        raise ImportError(
            "UNI2-h requires timm; install the pinned requirements"
        ) from error

    network = timm.create_model(
        UNI2H_TIMM_MODEL_NAME,
        pretrained=False,
        img_size=224,
        patch_size=14,
        depth=24,
        num_heads=24,
        init_values=1e-5,
        embed_dim=UNI2H_FEATURE_DIM,
        mlp_ratio=2.66667 * 2,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        reg_tokens=8,
        dynamic_img_size=True,
    )
    if not pretrained:
        return network
    if checkpoint_path is None:
        raise ValueError(
            "pretrained UNI2-h requires an explicit local "
            "backbone_checkpoint; implicit downloads are disabled"
        )
    source = Path(checkpoint_path)
    if source.is_dir():
        source = source / "pytorch_model.bin"
    if not source.is_file():
        raise FileNotFoundError(f"UNI2-h checkpoint not found: {source}")
    source_path = str(source)
    try:
        state = torch.load(
            source_path, map_location="cpu", mmap=True, weights_only=True
        )
    except TypeError:  # Older supported PyTorch releases.
        state = torch.load(source_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    network.load_state_dict(state, strict=True)
    return network


def load_cell_mask(
    image_source,
    img_size: int,
    cell_mask_channel: int = -2,
) -> torch.Tensor:
    """Load the appended target-cell polygon mask from an unsliced TIFF.

    Xenium preprocessing appends ``cell_mask`` and then ``nucleus_mask`` to the
    source image, so the robust default is channel ``-2``.  This must happen
    before ``CellImageGeneDataset`` slices the image to the model's four input
    channels.
    """
    array = (
        np.asarray(image_source)
        if isinstance(image_source, np.ndarray)
        else tifffile.imread(str(image_source))
    )
    if array.ndim != 3:
        raise ValueError(f"Expected HWC TIFF, got shape {array.shape}")
    resolved = (
        cell_mask_channel
        if cell_mask_channel >= 0
        else array.shape[-1] + cell_mask_channel
    )
    if resolved < 0 or resolved >= array.shape[-1]:
        raise ValueError(
            f"cell_mask_channel={cell_mask_channel} is invalid for "
            f"{array.shape[-1]}-channel image"
        )
    raw = np.asarray(array[..., resolved], dtype=np.float32)
    minimum, maximum = float(raw.min()), float(raw.max())
    if maximum <= minimum:
        raise ValueError(
            f"Cell-mask channel {resolved} is constant ({minimum}); "
            "select the appended polygon-mask channel, normally -2"
        )
    span = maximum - minimum
    near_binary = np.mean(
        (raw <= minimum + 0.05 * span) | (raw >= maximum - 0.05 * span)
    )
    if near_binary < 0.98:
        raise ValueError(
            f"Cell-mask channel {resolved} is not binary-like "
            f"(near-binary fraction={near_binary:.3f}, range={minimum:g}..{maximum:g}). "
            "The model's fourth input channel may be another modality; use the "
            "appended target-cell polygon channel, normally -2."
        )
    mask = torch.from_numpy(
        (raw > minimum + 0.5 * span).astype(np.float32)
    )[None, None]
    mask = F.interpolate(mask, size=(img_size, img_size), mode="nearest")[0]
    coverage = float(mask.mean())
    if coverage <= 0.0 or coverage >= 1.0:
        raise ValueError(
            f"Resolved cell mask has invalid foreground coverage {coverage:.4f}"
        )
    return mask


class CellMaskDatasetView(Dataset):
    """Expose RGB plus the true appended cell mask for H&E->RNA training."""

    def __init__(
        self,
        base_dataset,
        image_sources: dict[str, object],
        cell_mask_channel: int = -2,
    ):
        self.base_dataset = base_dataset
        self.image_sources = image_sources
        self.cell_mask_channel = int(cell_mask_channel)
        self.cell_ids = list(base_dataset.cell_ids)
        self._base_index = {
            str(cell_id): index
            for index, cell_id in enumerate(base_dataset.cell_ids)
        }
        self.expr_df = base_dataset.expr_df

    def __len__(self):
        return len(self.cell_ids)

    def __getitem__(self, index):
        cell_id = str(self.cell_ids[index])
        base_index = self._base_index[cell_id]
        item = dict(self.base_dataset[base_index])
        mask = load_cell_mask(
            self.image_sources[cell_id],
            img_size=item["image"].shape[-1],
            cell_mask_channel=self.cell_mask_channel,
        )
        item["image"] = torch.cat([item["image"][:3], mask], dim=0)
        return item


def prepare_roi_rgb(
    images: torch.Tensor,
    mask_threshold: float = 0.5,
    mask_dilation: int = 7,
    context_fraction: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask RGB to the fixed target-cell ROI while retaining a little context."""
    if images.ndim != 4 or images.shape[1] < 3:
        raise ValueError("images must have shape [batch, channels>=3, height, width]")
    if not 0.0 <= context_fraction <= 1.0:
        raise ValueError("context_fraction must be in [0, 1]")
    if mask_dilation < 0 or (
        mask_dilation != 0 and mask_dilation % 2 == 0
    ):
        raise ValueError("mask_dilation must be zero or a positive odd integer")

    rgb = images[:, :3].float().clamp(0.0, 1.0)
    if images.shape[1] >= 4:
        roi = (images[:, 3:4].float() > mask_threshold).to(rgb.dtype)
        if mask_dilation > 1:
            roi = F.max_pool2d(
                roi,
                kernel_size=mask_dilation,
                stride=1,
                padding=mask_dilation // 2,
            )
        # Corrupt or empty masks should not silently turn the image white.
        empty = roi.flatten(1).sum(dim=1) == 0
        if bool(empty.any()):
            roi[empty] = 1.0
    else:
        roi = torch.ones_like(rgb[:, :1])

    outside = context_fraction * rgb + (1.0 - context_fraction)
    return rgb * roi + outside * (1.0 - roi), roi


def prepare_roi_crop_rgb(
    images: torch.Tensor,
    mask_threshold: float = 0.5,
    mask_dilation: int = 7,
    context_fraction: float = 0.0,
    crop_padding: int = 4,
    output_size: tuple[int, int] = (224, 224),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a square, resized crop around each target-cell ROI.

    Pixels outside the (optionally dilated) target-cell support are attenuated
    exactly as in :func:`prepare_roi_rgb` before cropping.  With
    ``context_fraction=0`` the evaluator is structurally unable to use the
    rest of the 256x256 patch, while the crop makes the target cell large
    enough for an ImageNet backbone to resolve.
    """
    if crop_padding < 0:
        raise ValueError("crop_padding must be non-negative")
    if (
        len(output_size) != 2
        or int(output_size[0]) < 1
        or int(output_size[1]) < 1
    ):
        raise ValueError("output_size must contain two positive integers")
    masked, roi = prepare_roi_rgb(
        images,
        mask_threshold=mask_threshold,
        mask_dilation=mask_dilation,
        context_fraction=context_fraction,
    )
    binary = roi[:, 0] > 0.5
    row_present = binary.any(dim=2)
    column_present = binary.any(dim=1)
    row_indices = torch.arange(
        masked.shape[-2], device=roi.device, dtype=torch.long
    )[None]
    column_indices = torch.arange(
        masked.shape[-1], device=roi.device, dtype=torch.long
    )[None]
    y0 = torch.where(
        row_present, row_indices, torch.full_like(row_indices, masked.shape[-2])
    ).amin(dim=1)
    y1 = torch.where(row_present, row_indices, torch.zeros_like(row_indices)).amax(
        dim=1
    ) + 1
    x0 = torch.where(
        column_present,
        column_indices,
        torch.full_like(column_indices, masked.shape[-1]),
    ).amin(dim=1)
    x1 = torch.where(
        column_present, column_indices, torch.zeros_like(column_indices)
    ).amax(dim=1) + 1
    # One device synchronization per batch instead of four synchronizations
    # per sample; subsequent tensor slicing remains differentiable for RGB.
    bounds = torch.stack((y0, y1, x0, x1), dim=1).cpu().tolist()
    crops = []
    for index, (raw_y0, raw_y1, raw_x0, raw_x1) in enumerate(bounds):
        current_y0 = max(int(raw_y0) - int(crop_padding), 0)
        current_y1 = min(
            int(raw_y1) + int(crop_padding), masked.shape[-2]
        )
        current_x0 = max(int(raw_x0) - int(crop_padding), 0)
        current_x1 = min(
            int(raw_x1) + int(crop_padding), masked.shape[-1]
        )
        crop = masked[
            index : index + 1,
            :,
            current_y0:current_y1,
            current_x0:current_x1,
        ]
        height, width = crop.shape[-2:]
        side = max(height, width)
        pad_y = side - height
        pad_x = side - width
        crop = F.pad(
            crop,
            (
                pad_x // 2,
                pad_x - pad_x // 2,
                pad_y // 2,
                pad_y - pad_y // 2,
            ),
            value=1.0,
        )
        crops.append(
            F.interpolate(
                crop,
                size=(int(output_size[0]), int(output_size[1])),
                mode="bilinear",
                align_corners=False,
            )[0]
        )
    return torch.stack(crops), roi


def prepare_evaluator_rgb(
    images: torch.Tensor,
    preprocessing_mode: str,
    mask_threshold: float,
    mask_dilation: int,
    context_fraction: float,
    crop_padding: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch explicit full-patch or target-cell-ROI preprocessing."""
    if preprocessing_mode == "full_patch":
        if images.ndim != 4 or images.shape[1] < 3:
            raise ValueError(
                "images must have shape [batch, channels>=3, height, width]"
            )
        # Deliberately ignore every non-RGB channel. A caller may pass a
        # six-channel Xenium tensor, but this evaluator must never use its mask.
        rgb = images[:, :3].float().clamp(0.0, 1.0)
        roi = torch.ones_like(rgb[:, :1])
        return (
            F.interpolate(
                rgb, size=(224, 224), mode="bilinear", align_corners=False
            ),
            roi,
        )
    if preprocessing_mode == "masked_full_patch":
        rgb, roi = prepare_roi_rgb(
            images,
            mask_threshold=mask_threshold,
            mask_dilation=mask_dilation,
            context_fraction=context_fraction,
        )
        return (
            F.interpolate(
                rgb, size=(224, 224), mode="bilinear", align_corners=False
            ),
            roi,
        )
    if preprocessing_mode == "roi_crop":
        return prepare_roi_crop_rgb(
            images,
            mask_threshold=mask_threshold,
            mask_dilation=mask_dilation,
            context_fraction=context_fraction,
            crop_padding=crop_padding,
            output_size=(224, 224),
        )
    raise ValueError(
        "preprocessing_mode must be 'full_patch', "
        "'masked_full_patch', or 'roi_crop'"
    )


class ROIHE2RNARegressor(nn.Module):
    """Histology encoder plus a gene-wise standardized regression head."""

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
        super().__init__()
        if num_genes <= 0:
            raise ValueError("num_genes must be positive")
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
            network = models.resnet18(weights=weights)
            feature_dim = int(network.fc.in_features)
            network.fc = nn.Identity()
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
            network = models.resnet50(weights=weights)
            feature_dim = int(network.fc.in_features)
            network.fc = nn.Identity()
        elif backbone == "uni2h":
            network = build_uni2h_backbone(
                pretrained=pretrained_backbone,
                checkpoint_path=backbone_checkpoint,
            )
            feature_dim = UNI2H_FEATURE_DIM
        else:
            raise ValueError(
                "backbone must be 'resnet18', 'resnet50', or 'uni2h'"
            )
        self.backbone = network
        self.head = nn.Linear(feature_dim, int(num_genes))
        self.num_genes = int(num_genes)
        self.backbone_name = backbone
        self.freeze_backbone = bool(freeze_backbone)
        self.mask_threshold = float(mask_threshold)
        self.backbone_checkpoint = (
            str(backbone_checkpoint) if backbone_checkpoint is not None else None
        )
        self.mask_dilation = int(mask_dilation)
        self.context_fraction = float(context_fraction)
        if preprocessing_mode not in (
            "full_patch",
            "masked_full_patch",
            "roi_crop",
        ):
            raise ValueError(
                "preprocessing_mode must be 'full_patch', "
                "'masked_full_patch', or 'roi_crop'"
            )
        if crop_padding < 0:
            raise ValueError("crop_padding must be non-negative")
        self.preprocessing_mode = str(preprocessing_mode)
        self.crop_padding = int(crop_padding)
        self.register_buffer(
            "imagenet_mean",
            torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1),
        )
        if self.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rgb, _ = prepare_evaluator_rgb(
            images,
            preprocessing_mode=self.preprocessing_mode,
            mask_threshold=self.mask_threshold,
            mask_dilation=self.mask_dilation,
            context_fraction=self.context_fraction,
            crop_padding=self.crop_padding,
        )
        normalized = (rgb - self.imagenet_mean.to(rgb.dtype)) / self.imagenet_std.to(
            rgb.dtype
        )
        features = self.backbone(normalized)
        return self.head(features)


def expression_standardization(
    expression_rows: torch.Tensor,
    min_std: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    expression_rows = expression_rows.float()
    mean = expression_rows.mean(dim=0)
    std = expression_rows.std(dim=0, unbiased=False).clamp_min(min_std)
    return mean, std


def unstandardize_expression(
    standardized: torch.Tensor,
    gene_mean: torch.Tensor,
    gene_std: torch.Tensor,
) -> torch.Tensor:
    return standardized * gene_std.to(standardized) + gene_mean.to(standardized)


def program_indices(
    gene_names: Iterable[str],
    programs: dict[str, Iterable[str]] | None = None,
) -> dict[str, list[int]]:
    gene_to_index = {str(gene): index for index, gene in enumerate(gene_names)}
    return {
        name: [gene_to_index[gene] for gene in genes if gene in gene_to_index]
        for name, genes in (programs or BIOLOGICAL_PROGRAMS).items()
    }


def gene_wise_pearson(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Pearson correlation across cells for every gene; constants become NaN."""
    prediction = prediction.float()
    target = target.float()
    pred_centered = prediction - prediction.mean(dim=0)
    target_centered = target - target.mean(dim=0)
    numerator = (pred_centered * target_centered).sum(dim=0)
    denominator = torch.sqrt(
        pred_centered.square().sum(dim=0) * target_centered.square().sum(dim=0)
    )
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1e-12),
        torch.full_like(numerator, float("nan")),
    )


def load_he2rna_validator(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[ROIHE2RNARegressor, dict]:
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    if checkpoint.get("format") != HE2RNA_VALIDATOR_FORMAT:
        raise ValueError("Unsupported H&E-to-RNA validator checkpoint")
    config = dict(checkpoint["model_config"])
    # Never download external weights when restoring: the complete fitted
    # backbone is already part of the validator checkpoint.
    config["pretrained_backbone"] = False
    config["backbone_checkpoint"] = None
    model = ROIHE2RNARegressor(**config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint
