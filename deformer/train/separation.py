# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Supervised separation training: DeFormer + the balanced reconstruction objective."""
from __future__ import annotations

import typing as tp

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Sampler

from ..data import AugmentConfig, MixtureDataset
from ..losses import Balancer, SeparationObjective
from ..metrics import si_sdr
from ..model import DeFormer, DeFormerConfig, compile_attention_blocks
from . import distributed as dist
from .trainer import Trainer


class StreamSampler(Sampler):
    """Infinite, never-repeating index stream for this process, starting at `start`."""

    def __init__(self, start: int):
        self.start, self.rank, self.world = start, dist.rank(), dist.world_size()

    def __iter__(self):
        i = self.start
        while True:
            yield i * self.world + self.rank
            i += 1


class SeparationTrainer(Trainer):
    """Trains DeFormer on random mixtures with the balanced separation objective."""

    def build_model(self) -> DeFormer:
        """DeFormer from cfg.model (attention blocks compiled in place), plus objective and balancer."""
        self.objective = SeparationObjective(self.cfg.model.sample_rate, **self.tcfg.objective).to(self.device)
        self.balancer = Balancer(dict(self.tcfg.loss_weights), ema_decay=self.tcfg.balancer_ema)
        model = DeFormer(DeFormerConfig(**OmegaConf.to_container(self.cfg.model)))
        if self.tcfg.compile:
            compile_attention_blocks(model)
        return model

    def state_dict(self) -> dict:
        """Training state plus balancer statistics."""
        return super().state_dict() | {"balancer": self.balancer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        """Restore training state and balancer statistics."""
        super().load_state_dict(state)
        self.balancer.load_state_dict(state.get("balancer", {}))

    # ------------------------------------------------------------------ data
    def _dataset(self, split: str, augment: tp.Optional[AugmentConfig], num_samples: int, seed: int) -> MixtureDataset:
        """MixtureDataset for the "train" or "valid" manifest of cfg.data."""
        d, m = self.cfg.data, self.cfg.model
        return MixtureDataset(d[f"{split}_manifest"], d.root, m.sources, m.segment_samples, m.sample_rate,
                              num_samples, augment, seed)

    def train_batches(self) -> tp.Iterator[dict]:
        """Infinite stream of this process's training micro-batches on the device."""
        augment = AugmentConfig(**OmegaConf.to_container(self.cfg.data.augment))
        dataset = self._dataset("train", augment, 0, self.tcfg.seed)
        start = self.step * self.grad_accum * self.tcfg.batch_size
        # pin_memory is CUDA-only; on MPS/CPU it raises, and non_blocking has nothing to overlap.
        pin = self.device.type == "cuda"
        loader = DataLoader(dataset, self.tcfg.batch_size, sampler=StreamSampler(start),
                            num_workers=self.cfg.data.num_workers, pin_memory=pin, persistent_workers=True,
                            prefetch_factor=4, multiprocessing_context="spawn")  # fork + OpenMP can deadlock
        for batch in loader:
            yield {k: v.to(self.device, non_blocking=pin) for k, v in batch.items()}

    # ------------------------------------------------------------------ steps
    def forward(self, batch: dict) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """Run the model with the latent-additivity probe; returns y = [stems | probe] as [B, K+1, C, L]."""
        stems, probe = self.ddp(batch["mix"], additivity_mask=batch["present"])
        return torch.cat([stems, probe[:, None]], dim=1)

    def losses(self, y: torch.Tensor, batch: dict) -> tp.Dict[str, torch.Tensor]:
        """Objective buckets for model output y = [stems | probe]."""
        return self.objective(y[:, :-1], batch["targets"], batch["mix"], batch["present"], probe=y[:, -1])

    def train_step(self, batch: dict, scale: float) -> tp.Dict[str, float]:
        """Forward, losses, balanced backward of one micro-batch."""
        y = self.forward(batch)
        losses = self.losses(y, batch)
        stats = self.balancer.backward(losses, y, scale)
        return {k: v.item() for k, v in losses.items()} | stats

    @torch.no_grad()
    def _valid_worker_kwargs(self) -> dict:
        """DataLoader workers for validation. Spawning workers costs ~20 s per validation, far more than
        loading a few examples per process (~0.3 s), so the default (`valid_workers: 0`) loads in the main
        process; with workers they are kept alive between validations."""
        n = self.tcfg.get("valid_workers", 0)
        if n == 0:
            return {"num_workers": 0}
        return {"num_workers": n, "multiprocessing_context": "spawn", "persistent_workers": True}

    @torch.no_grad()
    def validate(self) -> tp.Dict[str, float]:
        """Mean SI-SDR (dB) over present, non-silent slots of a fixed validation set.

        Runs without autograd: in eval mode no block is activation-checkpointed, so a forward that
        records a graph would hold every activation and push memory use to the device limit."""
        # Built once: a fixed set of validation mixtures (fixed seed, no augmentation), split
        # round-robin across processes so every process scores a different part of it.
        if not hasattr(self, "_valid_loader"):
            dataset = self._dataset("valid", None, self.tcfg.valid_samples, seed=12345)
            indices = list(range(dist.rank(), len(dataset), dist.world_size()))
            self._valid_loader = DataLoader(torch.utils.data.Subset(dataset, indices), self.tcfg.batch_size,
                                            **self._valid_worker_kwargs())
        self.model.eval()
        totals = torch.zeros(2, device=self.device)                     # (sum of SI-SDR, number of stems)
        for batch in self._valid_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            stems = self.model(batch["mix"])
            # Score only the slots present in the mixture and not (near) silent.
            keep = batch["present"] & (batch["targets"].abs().mean(dim=(-1, -2)) > 1e-4)
            totals += torch.stack([si_sdr(stems[keep], batch["targets"][keep]).sum(), keep.sum().float()])
        self.model.train()
        # Mean over all scored stems of all processes.
        totals = dist.all_reduce_sum(totals)
        return {"si_sdr": (totals[0] / totals[1].clamp_min(1)).item()}
