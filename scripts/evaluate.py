# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluate a checkpoint on a window set (paper protocol: per-slot median cSDR).

    python scripts/evaluate.py --checkpoint deformer_m.pt --set moisesdb_test_windows --output results.json

`--set` is the bundled `moisesdb_test_windows`, a name from the `eval_sets` block of env.yaml,
or a path to a set JSON (audio under `data_root`).
`--checkpoint` accepts a release checkpoint or a training checkpoint (best.pt / checkpoint.pt).
"""
import argparse
import typing as tp
from pathlib import Path

import torch

from deformer.config import load_env, resolve_eval_set
from deformer.evaluate import evaluate, write_results
from deformer.model import DeFormer, DeFormerConfig
from deformer.separators import add_separator_args, build_separator
from deformer.utils.device import resolve_device


def load_any(path: str, device: tp.Union[str, torch.device]) -> DeFormer:
    """Load a release checkpoint, or the model of a training checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"] if "format_version" in state else state["config"]["model"]
    model = DeFormer(DeFormerConfig(**config))
    model.load_state_dict({k: v.float() for k, v in state["model"].items()})
    return model.eval().to(device)


def main() -> None:
    """Evaluate one checkpoint and write the results JSON."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--set", default="moisesdb_test_windows")
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=32, help="CPU processes for cSDR")
    p.add_argument("--limit", type=int, default=None, help="score only the first N windows")
    p.add_argument("--device", default="auto", help="cuda, mps, cpu or auto (default: best available)")
    add_separator_args(p)
    args = p.parse_args()
    eval_set, root = resolve_eval_set(load_env(), args.set)
    model = load_any(args.checkpoint, resolve_device(args.device))
    results = evaluate(model, eval_set, root, args.workers, limit=args.limit, separator=build_separator(args, model))
    write_results(results | {"checkpoint": str(Path(args.checkpoint).resolve()), "set": str(eval_set)}, args.output)
    print({k: round(v, 2) for k, v in results["summary"].items()})


if __name__ == "__main__":
    main()
