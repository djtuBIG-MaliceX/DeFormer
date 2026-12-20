# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Sliced inference matches the plain forward pass and leaves the model as it was."""
import pytest
import torch

from deformer.inference import Separator
from deformer.low_memory import LowMemorySeparator, low_memory
from deformer.model import DeFormer, DeFormerConfig

SMALL = dict(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = DeFormer(DeFormerConfig(**SMALL)).eval()
    with torch.no_grad():
        for p in model.parameters():          # the residual branches start at zero
            if not p.any():
                p.normal_(std=0.02)
    return model


def is_patched(model):
    return any("forward" in vars(m) for m in model.modules())


@pytest.mark.parametrize("max_elements", [1, 20000, 2 ** 26])
def test_matches_plain_forward(model, max_elements):
    mix = torch.randn(2, 2, 44100) * 0.1
    with torch.no_grad():
        expected = model(mix)
        with low_memory(model, max_elements):
            assert is_patched(model)
            out = model(mix)
    assert not is_patched(model)
    assert torch.allclose(out, expected, atol=1e-5)


def test_model_is_restored_after_an_error(model):
    with pytest.raises(AssertionError), low_memory(model):
        model(torch.zeros(1, 2, 1000))
    assert not is_patched(model)


def test_separator_option(model):
    wav = torch.randn(2, 60000) * 0.1
    expected = Separator(model).separate_tensor(wav)
    out = LowMemorySeparator(model).separate_tensor(wav)
    assert not is_patched(model)
    assert torch.allclose(out, expected, atol=1e-5)
