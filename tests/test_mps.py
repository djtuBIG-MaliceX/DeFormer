# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""MPS inference helpers: device resolution, tiled attention and the context manager's cleanup."""
import pytest
import torch
import torch.nn.functional as F

import deformer.mps as mps
from deformer.inference import Separator
from deformer.utils.device import default_device, resolve_device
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


def is_hooked(model):
    return any(m._forward_hooks for m in model.modules())


def test_resolve_device():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cuda:1")
    assert resolve_device("auto") == default_device()
    assert resolve_device() == default_device()


def test_tiled_attention_matches_sdpa(monkeypatch):
    torch.manual_seed(0)
    q = torch.randn(3, 4, 64, 16)
    k = torch.randn(3, 4, 64, 16)
    v = torch.randn(3, 4, 64, 16)
    monkeypatch.setattr(mps, "MPS_ATTN_SCORE_BYTES", 1)      # force multiple tiles
    got = mps.tiled_attention(q, k, v)
    expected = F.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(got, expected, atol=1e-5, rtol=1e-4)


def test_mps_context_matches_plain_forward_and_restores_on_cpu(model):
    mix = torch.randn(2, 2, 44100) * 0.1
    with torch.no_grad():
        expected = model(mix)
        with mps.mps_inference(model):
            assert is_patched(model) and is_hooked(model)
            out = model(mix)
    assert not is_patched(model) and not is_hooked(model)
    assert "_body_autocast" not in model.__dict__
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)


def test_mps_context_restores_model_after_error(model):
    with pytest.raises(AssertionError), mps.mps_inference(model):
        model(torch.zeros(1, 2, 1000))
    assert not is_patched(model) and not is_hooked(model)
    assert "_body_autocast" not in model.__dict__


def test_mps_separator_matches_plain_and_restores(model):
    wav = torch.randn(2, 60000) * 0.1
    expected = Separator(model).separate_tensor(wav)
    out = mps.MPSSeparator(model).separate_tensor(wav)
    assert not is_patched(model) and not is_hooked(model)
    assert "_body_autocast" not in model.__dict__
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)


def test_mps_low_memory_separator_matches_plain_and_restores(model):
    wav = torch.randn(2, 60000) * 0.1
    expected = Separator(model).separate_tensor(wav)
    out = mps.MPSLowMemorySeparator(model).separate_tensor(wav)
    assert not is_patched(model) and not is_hooked(model)
    assert "_body_autocast" not in model.__dict__
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)
