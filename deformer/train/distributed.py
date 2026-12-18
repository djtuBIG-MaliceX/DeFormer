# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Process-group setup and small collective helpers (single-device runs work without torchrun)."""
from __future__ import annotations

import os

import torch
import torch.distributed as dist

from ..device import default_device


def _env_from_slurm() -> None:
    """Map srun's per-task variables onto torchrun's (one srun task per GPU; MASTER_ADDR/PORT set by the launcher)."""
    if "RANK" not in os.environ and int(os.environ.get("SLURM_NTASKS", 1)) > 1:
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
        os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]


def setup() -> torch.device:
    """Initialise the process group (torchrun or srun launch) if distributed; return this process's device.

    Single-process runs use the best available device (CUDA, then Apple MPS, then CPU). Distributed
    runs use NCCL on one CUDA device per process, or Gloo on CPU when CUDA is unavailable.
    """
    _env_from_slurm()
    if "RANK" not in os.environ:
        return default_device()
    if not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def rank() -> int:
    """Global rank of this process (0 if not distributed)."""
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    """Number of processes (1 if not distributed)."""
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main() -> bool:
    """Whether this is the rank-0 process."""
    return rank() == 0


def all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum a tensor over processes (identity when not distributed)."""
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def barrier() -> None:
    """Wait for all processes (no-op if not distributed)."""
    if dist.is_initialized():
        dist.barrier()


def shutdown() -> None:
    """Tear down the process group if one exists."""
    if dist.is_initialized():
        dist.destroy_process_group()
