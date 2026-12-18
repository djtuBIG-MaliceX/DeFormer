# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""DeFormer: latent-based music source separation beyond four stems.

    from deformer import Separator, load_model, read_audio, write_audio

    separator = Separator(load_model("deformer_m.pt", device="auto"))
    wav, sr = read_audio("song.wav")
    for name, stem in separator.separate(wav, sr).items():
        write_audio(f"separated/{name}.wav", stem, sr)

Set ``DEFORMER_DISABLE_CUDNN=1`` to turn cuDNN off at import time (see the FAQ in the README).
"""
import os

import torch

if os.environ.get("DEFORMER_DISABLE_CUDNN", "").strip().lower() in ("1", "true", "yes"):
    torch.backends.cudnn.enabled = False

from .device import default_device, resolve_device
from .inference import Separator, export_checkpoint, load_model, read_audio, write_audio
from .model import SLOT_NAMES, DeFormer, DeFormerConfig

__version__ = "1.0.0"
__all__ = ["SLOT_NAMES", "DeFormer", "DeFormerConfig", "Separator", "default_device", "export_checkpoint",
           "load_model", "read_audio", "resolve_device", "write_audio"]
