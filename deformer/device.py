# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Device selection shared by inference, evaluation and training."""
from __future__ import annotations

import typing as tp

import torch


def default_device() -> torch.device:
    """Best available compute device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_device(device: tp.Union[str, torch.device, None] = None) -> torch.device:
    """Resolve a device spec; None or "auto" picks `default_device()`."""
    if device is None or str(device) == "auto":
        return default_device()
    return torch.device(device)


def release_cache(device: tp.Union[str, torch.device, None] = None) -> None:
    """Return cached device memory to the OS on MPS.

    Synchronises first so no command buffer still references memory being freed. The MPS caching
    allocator holds freed blocks indefinitely and does not reuse them across differently shaped
    intermediates, so long inference forwards otherwise reserve tens of GiB of unused pool.
    """
    if device is None or torch.device(device).type != "mps" or torch.compiler.is_compiling():
        return
    torch.mps.synchronize()
    torch.mps.empty_cache()
