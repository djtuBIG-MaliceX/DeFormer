# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""MPS support helpers: device resolution, and the MPS wrapper's hook cleanup and output parity."""
import pytest
import torch
import torch.nn.functional as F

import deformer.mps as mps
from deformer.device import default_device, resolve_device
from deformer.inference import Separator
from deformer.model import DeFormer, DeFormerConfig
from deformer.model.layers import JointAttention
from deformer.mps import MPSSeparator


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


def test_mps_wrapper_matches_separator_and_removes_hooks_on_cpu():
    torch.manual_seed(0)
    cfg = DeFormerConfig(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1,
                         nfft=1024, hop_size=256)
    model = DeFormer(cfg).eval()
    wav = torch.randn(2, 44100) * 0.1
    plain = Separator(model)
    wrapped = MPSSeparator(model)
    assert isinstance(plain, Separator) and isinstance(wrapped, MPSSeparator)

    expected = plain.separate_tensor(wav)
    got = wrapped.separate_tensor(wav)
    assert torch.allclose(got, expected, atol=1e-4, rtol=1e-4)
    # The wrapper's temporary forward hooks, attention swap and autocast override are gone.
    assert all(not module._forward_hooks for module in model.modules())
    assert all(module.attention is F.scaled_dot_product_attention
               for module in model.modules() if isinstance(module, JointAttention))
    assert "_body_autocast" not in model.__dict__
