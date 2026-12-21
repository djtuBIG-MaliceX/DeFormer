# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shared helpers that are not part of the model, training or evaluation code."""
from .device import default_device, resolve_device

__all__ = ["default_device", "resolve_device"]
