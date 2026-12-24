#!/usr/bin/env python3
"""Retrain GeneFlowV2 with exactly the arguments of a released run.

Every training argument is read from the run's ``geneflowv2_config.json`` (shipped
next to each checkpoint on https://huggingface.co/ChangluGuo/GeneFlowV2). Only the
data locations and the output directory are replaced. Before training starts, the
command line is parsed with the trainer's own argument parser and compared with the
stored config; any difference stops the run.

Examples
--------
C1, C2 or P1 (Xenium):
    python scripts/train_from_config.py --config weights/C1/geneflowv2_config.json \
        --adata data/xenium/C1/adata.h5ad \
        --image_paths data/xenium/C1/cell_image_paths_local.json \
        --split_manifest data/xenium/C1/c1_spatial_80_20_seed42.json \
        --output_dir runs/c1

HEST-1K:
    python scripts/train_from_config.py --config weights/HEST1K/geneflowv2_config.json \
        --hest_root HEST1K/paired_377_fullsamples_v2 \
        --split_manifest HEST1K/paired_377_fullsamples_v2/split_manifest_seed42.json \
        --output_dir runs/hest1k

Add ``--dry_run`` to print the command without training.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRAINER = REPO / "rectified" / "geneflowv2_train.py"
PATH_ARGS = ("adata", "image_paths", "hest_root", "split_manifest", "output_dir")


class _Captured(Exception):
    pass


def trainer_parser() -> argparse.ArgumentParser:
    """Return the ArgumentParser built by rectified/geneflowv2_train.py:parse_args."""
    sys.path.insert(0, str(REPO))
    import rectified.geneflowv2_train as trainer

    captured: dict[str, argparse.ArgumentParser] = {}
    original = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        captured["parser"] = self
        raise _Captured

    argparse.ArgumentParser.parse_args = capture
    try:
        trainer.parse_args()
    except _Captured:
        pass
    finally:
        argparse.ArgumentParser.parse_args = original
    return captured["parser"]


def as_token(value) -> str:
    if isinstance(value, float):
        return "inf" if math.isinf(value) and value > 0 else repr(value)
    return str(value)


def build_argv(parser: argparse.ArgumentParser, stored: dict) -> list[str]:
    argv: list[str] = []
    for action in parser._actions:
        if not action.option_strings or action.dest == "help":
            continue
        dest = action.dest
        value = stored[dest]
        flag = action.option_strings[0]
        if isinstance(action, argparse._StoreFalseAction):
            if not value:
                argv.append(flag)
            continue
        if isinstance(action, argparse._StoreTrueAction):
            if bool(value) != bool(action.default):
                if not value:
                    raise ValueError(f"{flag} is stored as False but cannot be disabled on the command line")
                argv.append(flag)
            elif value:
                argv.append(flag)  # explicit, harmless
            continue
        if value is None:
            if action.default is not None:
                raise ValueError(f"{flag} is stored as None but defaults to {action.default!r}")
            continue
        if isinstance(value, list):
            argv += [flag] + [as_token(v) for v in value]
        else:
            argv += [flag, as_token(value)]
    return argv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="geneflowv2_config.json of a released run")
    for name in PATH_ARGS:
        ap.add_argument(f"--{name}", default=None)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="Change one more argument (reported, excluded from the check); for smoke tests only")
    ap.add_argument("--dry_run", action="store_true")
    opts = ap.parse_args()

    stored = dict(json.loads(opts.config.read_text())["args"])
    if opts.output_dir is None:
        ap.error("--output_dir is required")
    for name in PATH_ARGS:
        if stored.get(name) is not None and getattr(opts, name) is None:
            ap.error(f"--{name} is required for this run (the server value was {stored[name]})")
        if getattr(opts, name) is not None:
            stored[name] = str(Path(getattr(opts, name)).resolve())

    parser = trainer_parser()
    # Options added to the trainer after an older run was trained are absent from its
    # config; they take the trainer default, which is the behaviour the run had.
    filled = {}
    for action in parser._actions:
        if action.option_strings and action.dest != "help" and action.dest not in stored:
            stored[action.dest] = filled[action.dest] = action.default
    if filled:
        print(f"[train_from_config] not in this config, trainer defaults used: {filled}", flush=True)
    overrides = {}
    for item in opts.override:
        key, _, raw = item.partition("=")
        action = next((a for a in parser._actions if a.dest == key), None)
        if action is None:
            ap.error(f"Unknown trainer argument in --override: {key}")
        overrides[key] = action.type(raw) if action.type else raw
    stored.update(overrides)

    argv = build_argv(parser, stored)
    parsed = vars(parser.parse_args(argv))
    mismatches = {k: (parsed.get(k), v) for k, v in stored.items() if k in parsed and parsed[k] != v}
    if mismatches:
        raise SystemExit(f"Rebuilt arguments differ from the config: {mismatches}")
    if overrides:
        print(f"[train_from_config] overrides (not from the config): {overrides}", flush=True)

    cmd = [sys.executable, str(TRAINER), *argv]
    print("[train_from_config] " + " ".join(cmd), flush=True)
    if opts.dry_run:
        return 0
    return subprocess.call(cmd, cwd=str(REPO))


if __name__ == "__main__":
    raise SystemExit(main())
