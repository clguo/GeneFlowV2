#!/usr/bin/env python3
"""Download and resolve the official GeneFlow C1_single checkpoint.

The Hugging Face directory can contain auxiliary files and its checkpoint name
is deliberately not hard-coded here.  After downloading only ``C1_single``,
the script inspects every PyTorch checkpoint and selects a state dict that
contains the original GeneFlow RNA encoder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the official wangmengbo/GeneFlow C1_single weights."
    )
    parser.add_argument("--repo_id", default="wangmengbo/GeneFlow")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--subfolder", default="C1_single")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_workers", type=int, default=4)
    return parser.parse_args()


def checkpoint_priority(path: Path) -> tuple[int, int, str]:
    """Prefer explicitly named best checkpoints, then larger model files."""
    name = path.name.lower()
    if "best_checkpoint" in name:
        rank = 0
    elif "best_model" in name or name.startswith("best"):
        rank = 1
    elif "checkpoint" in name:
        rank = 2
    elif "model" in name:
        rank = 3
    else:
        rank = 4
    return rank, -path.stat().st_size, str(path)


def checkpoint_state(checkpoint: object) -> dict[str, torch.Tensor]:
    """Extract a state dict without importing the data/generation stack."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary")
    for container_name in ("model_state_dict", "model"):
        candidate = checkpoint.get(container_name)
        if isinstance(candidate, dict):
            state = candidate
            break
    else:
        if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
            state = checkpoint
        else:
            raise ValueError("Could not find a model state_dict in checkpoint")
    return {
        key.removeprefix("module.") if key.startswith("module.") else key: value
        for key, value in state.items()
    }


def validate_geneflow_checkpoint(path: Path) -> dict[str, object] | None:
    """Return lightweight checkpoint facts when ``path`` is original GeneFlow."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint_state(checkpoint)
    except Exception as error:
        print(f"Skipping non-loadable checkpoint {path}: {error}")
        return None

    keys = list(state)
    rna_keys = [key for key in keys if key.startswith("rna_encoder.")]
    image_keys = [
        key
        for key in keys
        if key.startswith("unet.")
        or key.startswith("image_model.")
        or key.startswith("diffusion_model.")
    ]
    if not rna_keys:
        print(f"Skipping checkpoint without GeneFlow rna_encoder: {path}")
        return None
    tensor_count = sum(torch.is_tensor(value) for value in state.values())
    del state, checkpoint
    return {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "state_tensor_count": int(tensor_count),
        "rna_encoder_key_count": len(rna_keys),
        "image_model_key_count": len(image_keys),
    }


def main() -> None:
    args = parse_args()
    if args.max_workers < 1:
        raise ValueError("--max_workers must be positive")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub is required. Install it once with: "
            "python -m pip install -U huggingface_hub"
        ) from error

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    subfolder = args.subfolder.strip("/")
    print(
        f"Downloading hf://{args.repo_id}/{subfolder} at revision "
        f"{args.revision} into {output_dir}"
    )
    snapshot_path = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=str(output_dir),
        allow_patterns=[f"{subfolder}/*", f"{subfolder}/**"],
        max_workers=args.max_workers,
    )

    search_root = Path(snapshot_path) / subfolder
    if not search_root.is_dir():
        raise FileNotFoundError(
            f"Downloaded snapshot does not contain expected directory: {search_root}"
        )
    candidates = sorted(
        (
            path
            for path in search_root.rglob("*")
            if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES
        ),
        key=checkpoint_priority,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No .pt/.pth/.ckpt file was downloaded from {args.repo_id}/{subfolder}"
        )

    valid = []
    for candidate in candidates:
        facts = validate_geneflow_checkpoint(candidate)
        if facts is not None:
            valid.append(facts)
    if not valid:
        raise RuntimeError(
            "Downloaded checkpoint files exist, but none contains an original "
            "GeneFlow rna_encoder state dict."
        )

    selected = valid[0]
    manifest = {
        "source": "official Hugging Face model repository",
        "repo_id": args.repo_id,
        "revision": args.revision,
        "subfolder": subfolder,
        "snapshot_path": str(Path(snapshot_path).resolve()),
        "selected_checkpoint": selected,
        "valid_checkpoint_candidates": valid,
    }
    manifest_path = output_dir / "official_c1_single_download_manifest.json"
    checkpoint_path_file = output_dir / "official_c1_single_checkpoint_path.txt"
    with manifest_path.open("w") as handle:
        json.dump(manifest, handle, indent=2)
    checkpoint_path_file.write_text(str(selected["path"]) + "\n")

    print(json.dumps(manifest, indent=2))
    print(f"Official GeneFlow checkpoint: {selected['path']}")
    print(f"Path file: {checkpoint_path_file}")


if __name__ == "__main__":
    main()
