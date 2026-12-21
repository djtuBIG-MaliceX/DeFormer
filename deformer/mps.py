# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Apple MPS inference path: tiled attention, per-slot decoding, stream sync and bf16.

Runs inside the `mps_inference` context: the model code is unchanged, and every temporary patch is
removed when the context exits. MPS runs the model under bf16 autocast where supported (fp32
otherwise), matching the precision the checkpoints were trained in without fp16's small dynamic
range. PyTorch's MPS attention fallback materialises the full query x key matrix, so attention is
tiled over the batch axis and installed by swapping `JointAttention.forward`. The slots of the
shared decoder do not interact, so they are decoded one at a time. Forward hooks synchronise the
MPS stream after each attention/MLP/fusion/upsampler so the caching allocator can reclaim pending
blocks, and the cache is emptied once per window after the forward pass.
"""
from __future__ import annotations

import contextlib
import functools
import typing as tp

import torch
import torch.nn.functional as F

from .inference import Separator
from .low_memory import LowMemorySeparator
from .model import DeFormer
from .model.blocks import JointFusionLayer, PerSlotReadout, ResidualAttention, ResidualMLP
from .model.layers import JointAttention
from .model.sparse import BandSplitUp

# Cap on the attention-score block (bytes) when tiling attention on MPS.
MPS_ATTN_SCORE_BYTES = 64 * 1024 ** 2


def tiled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Scaled dot-product attention tiled over the batch axis so MPS never materialises full scores."""
    B, H, L, D = q.shape
    scale = D ** -0.5
    row_bytes = H * L * L * 4                                    # fp32 softmax scores per batch row
    step = max(1, MPS_ATTN_SCORE_BYTES // row_bytes)
    outs = []
    for i in range(0, B, step):
        qi, ki, vi = q[i:i + step], k[i:i + step], v[i:i + step]
        scores = torch.matmul(qi, ki.transpose(-2, -1)) * scale
        probs = torch.softmax(scores.float(), dim=-1).to(qi.dtype)
        outs.append(torch.matmul(probs, vi))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)


def _attention_forward(self: JointAttention, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """`JointAttention.forward` with the tiled attention kernel."""
    B, L, C = x.shape
    q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    cos, sin = self.rope(ids)
    q = self.rope.rotate(self.q_norm(q), cos, sin)
    k = self.rope.rotate(self.k_norm(k), cos, sin)
    o = tiled_attention(q, k, v)                                 # [B, H, L, head_dim]
    return self.out(o.transpose(1, 2).reshape(B, L, C))


def _release_cache(device: torch.device) -> None:
    """Empty cached MPS blocks (no-op on other devices). Call between forwards, never inside hooks."""
    if device.type != "mps":
        return
    torch.mps.synchronize()              # no command buffer may still reference the freed blocks
    torch.mps.empty_cache()


def _bf16_autocast_supported(device: torch.device) -> bool:
    """Whether this MPS device runs bfloat16 ops; feature-detected once to allow an fp32 fallback."""
    if device.type != "mps":
        return False
    try:
        a = torch.ones(2, 2, device=device, dtype=torch.bfloat16)
        return bool(torch.isfinite((a @ a).float()).all())
    except Exception:
        return False


_HOOKED_LAYERS = (ResidualAttention, ResidualMLP, JointFusionLayer, BandSplitUp)


def _slotwise_forward(model: DeFormer, original: tp.Callable, device: torch.device) -> tp.Callable:
    """`DeFormer.forward` that decodes the K slots one at a time through the shared decoder."""
    def forward(mix: torch.Tensor, additivity_mask: tp.Optional[torch.Tensor] = None):
        if additivity_mask is not None:          # training-only probe; keep the plain forward
            return original(mix, additivity_mask)
        B, _, L = mix.shape
        assert L == model.cfg.segment_samples, f"expected {model.cfg.segment_samples} samples, got {L}"
        pad = model.cfg.stft_padding()
        spec = model._stft(F.pad(mix, (0, pad)))
        with model._body_autocast(spec):
            latent, levels = model._encode(spec)
            slots = model.bottleneck(latent)                             # [B, K, Fr, T, C]
            outputs = []
            for k in range(model.n_slots):
                x = slots[:, k].permute(0, 3, 1, 2)                     # [B, C, Fr, T]
                for fusion, upsample, (skip, sizes, sizes_in) in zip(
                        model.fusions, model.upsamplers, reversed(levels)):
                    x = fusion(x, skip)
                    if isinstance(upsample, PerSlotReadout):
                        x = upsample.slots[k](x, sizes, sizes_in)
                    else:
                        x = upsample(x, sizes, sizes_in)
                outputs.append(x)
            stems_spec = torch.stack(outputs, dim=1).flatten(0, 1)      # [B*K, 2C, F, T]
        out = model._istft(stems_spec, B)[..., :L]
        _release_cache(device)
        return out
    return forward


@contextlib.contextmanager
def mps_inference(model: DeFormer) -> tp.Iterator[DeFormer]:
    """Enable the MPS inference path on `model` inside the context; restore the model on exit."""
    device = next(model.parameters()).device
    layers = [m for m in model.modules() if isinstance(m, JointAttention)]
    previous = [(module, vars(module).get("forward")) for module in (model, *layers)]
    had_autocast_override = "_body_autocast" in model.__dict__
    previous_autocast = model.__dict__.get("_body_autocast")
    bf16 = _bf16_autocast_supported(device)
    handles = []

    def sync_hook(module, inputs, output):
        # Synchronise so pending-free blocks can be reused. Emptying the allocator cache here
        # (inside the forward pass) triggers Metal command-buffer address faults on deformer_m.
        if device.type == "mps":
            torch.mps.synchronize()

    try:
        model.forward = _slotwise_forward(model, model.forward, device)
        for layer in layers:
            layer.forward = functools.partial(_attention_forward, layer)
        for module in model.modules():
            if isinstance(module, _HOOKED_LAYERS):
                handles.append(module.register_forward_hook(sync_hook))
        if bf16:
            model._body_autocast = lambda x: torch.autocast("mps", dtype=torch.bfloat16)
        yield model
    finally:
        for handle in handles:
            handle.remove()
        for module, previous_forward in previous:
            if previous_forward is None:
                vars(module).pop("forward", None)
            else:
                module.forward = previous_forward
        if had_autocast_override:
            model._body_autocast = previous_autocast
        else:
            model.__dict__.pop("_body_autocast", None)


class MPSSeparator(Separator):
    """`Separator` for Apple MPS: runs `separate_tensor` inside `mps_inference`."""

    def separate_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """[C, N] at the model rate -> [K, C, N] (on CPU), under `mps_inference`."""
        with mps_inference(self.model):
            return super().separate_tensor(wav)


class MPSLowMemorySeparator(MPSSeparator, LowMemorySeparator):
    """`Separator` combining the MPS inference path with sliced low-memory inference."""
