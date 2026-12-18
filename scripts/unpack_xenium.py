#!/usr/bin/env python3
"""Unpack one C1/C2/P1 folder of the HuggingFace dataset ChangluGuo/GeneFlowV2-Xenium-Melanoma.

The crops are stored byte-for-byte in cell_images/*.tar. This script extracts them to
<dataset>/cell_images/ and writes <dataset>/cell_image_paths_local.json (cell ID -> absolute
path), which is the --image_paths file the training and generation scripts expect.

    python scripts/unpack_xenium.py data/xenium/C1
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir", type=Path, help="e.g. data/xenium/C1")
    ap.add_argument("--delete_tars", action="store_true", help="remove each tar after it is extracted")
    opts = ap.parse_args()
    root = opts.dataset_dir.resolve()

    tars = sorted((root / "cell_images").glob("*.tar"))
    for tar_path in tars:
        with tarfile.open(tar_path) as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.startswith("cell_images/") or ".." in member.name:
                    raise ValueError(f"Unexpected tar member {member.name!r} in {tar_path}")
            tf.extractall(root)
        print(f"extracted {tar_path.name}", flush=True)
        if opts.delete_tars:
            tar_path.unlink()

    relative = json.loads((root / "cell_image_paths.json").read_text())
    missing = [cell for cell, rel in relative.items() if not (root / rel).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} crops are missing, e.g. {missing[:3]}")

    local = {cell: str(root / rel) for cell, rel in relative.items()}
    (root / "cell_image_paths_local.json").write_text(json.dumps(local, indent=0, sort_keys=True))
    print(f"wrote {root / 'cell_image_paths_local.json'} ({len(local)} cells)")


if __name__ == "__main__":
    main()
