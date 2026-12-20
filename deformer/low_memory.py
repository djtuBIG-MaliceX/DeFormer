# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Inference with bounded activation memory, without changing the model code.

Attention and fusion treat the rows of their batch axis independently, and the MLPs every token,
but the model runs all K slots and frequency rows at once, which takes most of its memory.
`low_memory` runs them in slices of at most `max_elements` values and concatenates the results.
`LowMemorySeparator` is a `Separator` that separates inside this context.
"""
from __future__ import annotations

import contextlib
import typing as tp

import torch

from .inference import Separator
from .model import DeFormer
from .model.blocks import JointFusionLayer
from .model.layers import ResidualAttention, ResidualMLP

MAX_ELEMENTS = 2 ** 26


def _sliced(forward: tp.Callable, max_elements: int, dim: int = 0, streams: int = 1) -> tp.Callable:
    """Wrap `forward` to run on slices of its inputs along `dim`; a layer stacks `streams` inputs of that size."""
    def run(*inputs: torch.Tensor) -> torch.Tensor:
        n_rows = inputs[0].shape[dim]
        step = max(1, max_elements * n_rows // (streams * inputs[0].numel()))
        if step >= n_rows:
            return forward(*inputs)
        return torch.cat([forward(*rows) for rows in zip(*(x.split(step, dim) for x in inputs))], dim)
    return run


@contextlib.contextmanager
def low_memory(model: DeFormer, max_elements: int = MAX_ELEMENTS) -> tp.Iterator[DeFormer]:
    """Run the large layers of `model` in slices inside the context; the model is restored on exit."""
    patched = []
    try:
        for module in model.modules():
            if isinstance(module, ResidualAttention):
                module.forward = _sliced(module.forward, max_elements)
            elif isinstance(module, ResidualMLP):
                module.forward = _sliced(module.forward, max_elements, dim=-2)
            elif isinstance(module, JointFusionLayer):
                module.forward = _sliced(module.forward, max_elements, streams=2)
            else:
                continue
            patched.append(module)
        yield model
    finally:
        for module in patched:
            del module.forward


class LowMemorySeparator(Separator):
    """`Separator` that runs the large layers in slices (see `low_memory`); outputs match up to bf16 rounding."""

    def separate_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """[C, N] at the model rate -> [K, C, N] (on CPU), under `low_memory`."""
        with low_memory(self.model):
            return super().separate_tensor(wav)
