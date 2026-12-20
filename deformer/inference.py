# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Whole-song inference: checkpoint loading, overlap-add and audio I/O.

The network only accepts its native window (`segment_samples`, 4 s), so a song
is cut into windows with a configurable overlap, each window is separated,
weighted by a floored Hann window, and the sum is divided by the realised sum
of window weights. Dividing by what was actually accumulated makes the first
and last half-window exact (no fade-in/out), whatever the overlap.
"""
from __future__ import annotations

import dataclasses
import typing as tp
import warnings
from pathlib import Path

import numpy as np
import torch

from .device import resolve_device
from .model import DeFormer, DeFormerConfig

CHECKPOINT_FORMAT_VERSION = 1
# DeFormerConfig fields that only trade memory for compute in training (activation checkpointing):
# they do not change the weights or the outputs, so release checkpoints leave them out.
TRAINING_ONLY_FIELDS = ("n_checkpointed", "checkpoint_fusion")


def read_audio(path: tp.Union[str, Path]) -> tp.Tuple[torch.Tensor, int]:
    """Read an audio file -> ([channels, samples] float32, sample_rate)."""
    import soundfile as sf
    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(data.T)), int(sample_rate)


def write_audio(path: tp.Union[str, Path], wav: torch.Tensor, sample_rate: int,
                subtype: str = "FLOAT") -> None:
    """Write [channels, samples] to `path`, creating parent directories."""
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.detach().float().cpu().numpy().T, int(sample_rate), subtype=subtype)


def export_checkpoint(model: DeFormer, path: tp.Union[str, Path], dtype: torch.dtype = torch.float32) -> None:
    """Save weights + architecture in the release format read by `load_model`."""
    state = {k: v.to(dtype) for k, v in model.state_dict().items()}
    config = {k: v for k, v in dataclasses.asdict(model.cfg).items() if k not in TRAINING_ONLY_FIELDS}
    torch.save({"format_version": CHECKPOINT_FORMAT_VERSION, "config": config, "model": state}, str(path))


def load_model(checkpoint: tp.Union[str, Path], device: tp.Union[str, torch.device] = "cpu") -> DeFormer:
    """Build a DeFormer from a release checkpoint (local path or http(s) URL); `device="auto"` picks the best available."""
    checkpoint = str(checkpoint)
    if checkpoint.startswith(("http://", "https://")):
        state = torch.hub.load_state_dict_from_url(checkpoint, map_location="cpu", weights_only=True)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if int(state.get("format_version", 0)) > CHECKPOINT_FORMAT_VERSION:
        raise ValueError("checkpoint is newer than this package; upgrade `deformer`")
    model = DeFormer(DeFormerConfig(**state["config"]))
    model.load_state_dict({k: v.float() for k, v in state["model"].items()})
    return model.eval().to(resolve_device(device))


class Separator:
    """Run a DeFormer over audio of any length with overlap-add.

    Args:
        model: a DeFormer (eval mode is set here).
        overlap: fraction of a window shared with the next one, in [0, 1).
        batch_size: windows per forward pass (memory/speed trade-off).
    """

    def __new__(cls, model: DeFormer, overlap: float = 0.5, batch_size: int = 1):
        param = next(model.parameters(), None)
        if cls is Separator and param is not None and param.device.type == "mps":
            from .mps import MPSSeparator
            return super().__new__(MPSSeparator)
        return super().__new__(cls)

    def __init__(self, model: DeFormer, overlap: float = 0.5, batch_size: int = 1):
        assert 0.0 <= overlap < 1.0, overlap
        self.model = model.eval()
        self.cfg = model.cfg
        self.overlap = overlap
        self.batch_size = batch_size

    @property
    def device(self) -> torch.device:
        """Device the model weights live on."""
        return next(self.model.parameters()).device

    def _forward(self, chunks: torch.Tensor) -> torch.Tensor:
        """Run the model on one batch of windows [b, C, seg] -> [b, K, C, seg] on its device."""
        return self.model(chunks)

    def _window_starts(self, n_samples: int) -> tp.List[int]:
        """Start offsets of the windows covering [0, n_samples); the last one is flush with the end."""
        seg = self.cfg.segment_samples
        hop = max(1, int(round(seg * (1 - self.overlap))))
        starts = list(range(0, max(n_samples - seg, 0) + 1, hop))
        if starts[-1] + seg < n_samples:
            starts.append(n_samples - seg)
        return starts

    @torch.no_grad()
    def separate_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """[C, N] at the model rate -> [K, C, N] (on CPU)."""
        seg = self.cfg.segment_samples
        n = wav.shape[-1]
        # Inputs shorter than one window are zero-padded to a full window.
        wav = torch.nn.functional.pad(wav.float().cpu(), (0, max(0, seg - n)))
        starts = self._window_starts(wav.shape[-1])
        # Overlap-add weight: a Hann window floored at 1e-2, so the first and last samples of the
        # song (covered by a single window edge) still get a non-zero weight.
        weight = torch.hann_window(seg, periodic=True).clamp_min(1e-2)        # [seg]
        acc = torch.zeros(len(self.cfg.sources), wav.shape[0], wav.shape[-1])  # weighted sum of stems
        norm = torch.zeros(wav.shape[-1])                                      # sum of weights per sample
        # Separate the windows `batch_size` at a time and accumulate their weighted outputs.
        for i in range(0, len(starts), self.batch_size):
            batch = starts[i:i + self.batch_size]
            chunks = torch.stack([wav[:, s:s + seg] for s in batch]).to(self.device)  # [b, C, seg]
            out = self._forward(chunks).float().cpu()                            # [b, K, C, seg]
            for s, stems in zip(batch, out):
                acc[..., s:s + seg] += stems * weight
                norm[s:s + seg] += weight
        # Dividing by the realised weight sum makes the result exact for any overlap; drop the padding.
        return (acc / norm.clamp_min(1e-8))[..., :n]

    def separate(self, wav: torch.Tensor, sample_rate: tp.Optional[int] = None,
                 stems: tp.Optional[tp.Sequence[str]] = None) -> tp.Dict[str, torch.Tensor]:
        """[C, N] (or [N]) at `sample_rate` -> {slot name: [C, N]} at the same rate."""
        import torchaudio
        sample_rate = int(sample_rate or self.cfg.sample_rate)
        # Bring the input to the model's format: [channels, samples], stereo, model sample rate.
        wav = wav.float().reshape(-1, wav.shape[-1])
        if wav.shape[0] == 1 and self.cfg.audio_channels == 2:
            warnings.warn("mono input duplicated to stereo; the model was trained on stereo")
            wav = wav.repeat(2, 1)
        n_in = wav.shape[-1]
        if sample_rate != self.cfg.sample_rate:
            wav = torchaudio.functional.resample(wav, sample_rate, self.cfg.sample_rate)
        # Separate the whole signal with overlap-add.
        out = self.separate_tensor(wav)                                       # [K, C, N']
        # Keep the requested stems, resampled back to the input rate and trimmed to its length,
        # so they line up sample for sample with the input.
        names = list(stems or self.cfg.sources)
        result = {}
        for name in names:
            sig = out[self.cfg.sources.index(name)]
            if sample_rate != self.cfg.sample_rate:
                sig = torchaudio.functional.resample(sig, self.cfg.sample_rate, sample_rate)
            result[name] = sig[..., :n_in].contiguous()
        return result
