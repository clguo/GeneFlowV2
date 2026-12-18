#!/usr/bin/env python
"""Rebuild a fine-tuned UNI2-h H&E-to-RNA evaluator from its released part and UNI2-h.

The released part holds only the weights trained for GeneFlowV2: the last two UNI2-h
transformer blocks after fine-tuning, the per-dataset linear head and all checkpoint
metadata. The other UNI2-h weights are taken from the official MahmoodLab/UNI2-h file,
which you download yourself after accepting its terms on HuggingFace.

    python scripts/build_he2rna_evaluator.py --dataset C1 --output evaluators/C1/best_he2rna_validator.pt

The output loads with src.he2rna_validator.load_he2rna_validator and holds the same
weights and metadata as the evaluator used for the paper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

REPO_ID = "ChangluGuo/GeneFlowV2"
PART_NAME = "he2rna_evaluator_finetuned_part.pt"
DATASETS = ("C1", "C2", "P1", "HEST1K")
UNI2H_REPO = "MahmoodLab/UNI2-h"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, help="evaluator to rebuild; downloads its part from HuggingFace")
    parser.add_argument("--part", type=Path, help=f"local {PART_NAME} instead of downloading it")
    parser.add_argument("--uni2h", type=Path,
                        help="local UNI2-h pytorch_model.bin or its folder; default: download from MahmoodLab/UNI2-h "
                             "(needs an approved access request and `huggingface-cli login`)")
    parser.add_argument("--output", type=Path, required=True, help="where to write best_he2rna_validator.pt")
    args = parser.parse_args()
    if args.part is None and args.dataset is None:
        parser.error("give --dataset or --part")
    return args


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.part is not None:
        part = args.part
    else:
        from huggingface_hub import hf_hub_download
        part = Path(hf_hub_download(REPO_ID, f"evaluators/{args.dataset}/{PART_NAME}"))
    if args.uni2h is not None:
        uni2h = args.uni2h / "pytorch_model.bin" if args.uni2h.is_dir() else args.uni2h
    else:
        from huggingface_hub import hf_hub_download
        uni2h = Path(hf_hub_download(UNI2H_REPO, "pytorch_model.bin"))
    for path in (part, uni2h):
        if not path.is_file():
            raise FileNotFoundError(path)
    return part, uni2h


def rebuild(part_path: Path, uni2h_path: Path) -> dict:
    checkpoint = torch.load(str(part_path), map_location="cpu", weights_only=False)
    info = checkpoint.pop("uni2h_base", None)
    if info is None:
        raise ValueError(f"{part_path} is not a released evaluator part")
    base = torch.load(str(uni2h_path), map_location="cpu", mmap=True, weights_only=True)
    if isinstance(base, dict) and "state_dict" in base:
        base = base["state_dict"]
    trained = checkpoint["model_state_dict"]
    state = type(trained)()
    for key in info["state_key_order"]:
        if key in info["from_uni2h"]:
            base_key = info["from_uni2h"][key]
            if base_key not in base:
                raise ValueError(f"UNI2-h file has no tensor {base_key}: is it MahmoodLab/UNI2-h pytorch_model.bin?")
            tensor = base[base_key]
            probe = info["probe"][key]
            if tensor.dtype != probe.dtype or not torch.equal(tensor.reshape(-1)[: probe.numel()], probe):
                raise ValueError(f"UNI2-h tensor {base_key} differs from the one the evaluator was trained from")
            state[key] = tensor.clone()
        else:
            state[key] = trained[key]
    if hasattr(trained, "_metadata"):
        state._metadata = trained._metadata
    checkpoint["model_state_dict"] = state
    return checkpoint


def main() -> None:
    args = parse_args()
    part, uni2h = resolve_inputs(args)
    checkpoint = rebuild(part, uni2h)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    genes = len(checkpoint.get("gene_names", []))
    print(f"wrote {args.output} ({genes} genes); load it with src.he2rna_validator.load_he2rna_validator")


if __name__ == "__main__":
    main()
