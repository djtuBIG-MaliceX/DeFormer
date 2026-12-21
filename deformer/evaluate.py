# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Test-set evaluation with the paper's protocol.

For every (window, scored slot) pair: separate the window (one forward for 4 s
windows, overlap-add for longer ones), compute cSDR, and drop pairs whose
reference dominates its mixture (target-to-interference ratio > `max_tir_db`,
i.e. near-solo passages). Each slot's score is the median over its pairs;
`All` is the mean over slots and `no-VDB` the mean without vocals, drums, bass.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import typing as tp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import EvalWindows
from .inference import Separator
from .metrics import csdr, target_to_interference_db
from .model import DeFormer

VDB = ("vocals", "drums", "bass")


def _score(job: tp.Tuple[str, dict, dict, np.ndarray, int, float]) -> tp.List[dict]:
    """cSDR for one window's scored slots (runs in a worker process)."""
    name, refs, ests, mix, sample_rate, max_tir_db = job
    scores = csdr(refs, ests, sample_rate)
    rows = []
    for slot, value in scores.items():
        tir = target_to_interference_db(refs[slot], mix)
        if math.isfinite(value) and tir <= max_tir_db:
            rows.append({"item": name, "slot": slot, "csdr": value, "tir_db": tir})
    return rows


def summarize(pairs: tp.List[dict], slots: tp.Sequence[str]) -> tp.Dict[str, float]:
    """Per-slot median cSDR, their mean (`All`) and the mean without vocals/drums/bass (`no_vdb`)."""
    med = {s: float(np.median([p["csdr"] for p in pairs if p["slot"] == s]))
           for s in slots if any(p["slot"] == s for p in pairs)}
    summary = {f"csdr_{s}": v for s, v in med.items()}
    summary["csdr_all"] = float(np.mean(list(med.values())))
    summary["csdr_no_vdb"] = float(np.mean([v for s, v in med.items() if s not in VDB]))
    return summary


@torch.no_grad()
def evaluate(model: DeFormer, eval_set: str, root: str, workers: int = 16, max_tir_db: float = 20.0,
             limit: tp.Optional[int] = None, batch_size: int = 1, separator: tp.Optional[Separator] = None) -> dict:
    """Score a model on a window set; returns {"summary": {...}, "pairs": [...]}.

    `separator` (for example from `deformer.separators.build_separator`) runs the model; by default a
    `Separator` with overlap 0.5 and `batch_size` windows per forward pass.
    """
    cfg = model.cfg
    dataset = EvalWindows(eval_set, root, cfg.sources, cfg.sample_rate)
    if limit:
        dataset.items = dataset.items[:limit]
    if separator is None:
        separator = Separator(model, overlap=0.5, batch_size=batch_size)
    loader = DataLoader(dataset, batch_size=None, num_workers=min(8, workers), prefetch_factor=4,
                        multiprocessing_context="spawn")
    pairs, futures = [], []
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"            # inherited by the scoring workers: one BLAS thread each, no oversubscription
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for item in loader:
            est = separator.separate_tensor(item["mix"])                         # [K, C, L]
            keys = [k for k, s in zip(cfg.sources, item["scored"]) if s]
            idx = [cfg.sources.index(k) for k in keys]
            refs = {k: item["targets"][i].T.numpy() for k, i in zip(keys, idx)}
            ests = {k: est[i].T.numpy() for k, i in zip(keys, idx)}
            futures.append(pool.submit(_score, (item["name"], refs, ests, item["mix"].T.numpy(),
                                                cfg.sample_rate, max_tir_db)))
        for f in futures:
            pairs.extend(f.result())
    return {"summary": summarize(pairs, cfg.sources) | {"n_pairs": len(pairs)}, "pairs": pairs}


def write_results(results: dict, path: tp.Union[str, Path]) -> None:
    """Atomic JSON write (the trainer polls this directory)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1))
    os.replace(tmp, path)
