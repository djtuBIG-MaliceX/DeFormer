# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shared helpers that are not part of the model, training or evaluation code."""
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
