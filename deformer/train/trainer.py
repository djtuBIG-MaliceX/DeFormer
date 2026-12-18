# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Generic training loop: optimisation, logging, checkpoint/resume, best tracking,
termination handling and asynchronous evaluation. Task logic lives in subclasses
(`SeparationTrainer`, `AdversarialTrainer`), which implement `build_model`,
`train_step` and `validate`.
"""
from __future__ import annotations

import math
import os
import signal
import time
import typing as tp
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel

from . import distributed as dist
from .async_eval import AsyncEvaluator
from .logger import Logger
from .schedule import lr_at


class Trainer:
    """Base trainer. Subclasses provide the model, one micro-batch step and validation."""

    def __init__(self, cfg: DictConfig):
        self.cfg, self.tcfg = cfg, cfg.train
        # Processes and devices (one process per GPU under torchrun / slurm); a different seed per process.
        self.device = dist.setup()
        torch.manual_seed(self.tcfg.seed + dist.rank())
        self.run_dir = Path(cfg.env.runs_dir) / cfg.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Model, its DDP wrapper (gradient all-reduce) when there is more than one process, optimizer.
        self.model = self.build_model().to(self.device)
        if dist.world_size() > 1:
            # DDP only accepts device_ids for CUDA devices; CPU/Gloo runs omit them.
            ids = {"device_ids": [self.device]} if self.device.type == "cuda" else {}
            self.ddp = DistributedDataParallel(self.model, **ids)
        else:
            self.ddp = self.model
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.tcfg.lr,
                                           betas=tuple(self.tcfg.betas), weight_decay=self.tcfg.weight_decay)
        # The global batch is fixed; gradient accumulation covers what the GPUs do not, so any GPU
        # count trains the same recipe.
        per_step = self.tcfg.batch_size * dist.world_size()
        assert self.tcfg.global_batch_size % per_step == 0, "global batch must be a multiple of batch_size * GPUs"
        self.grad_accum = self.tcfg.global_batch_size // per_step
        self.step, self.best = 0, -math.inf
        # Logging (main process only) and asynchronous test evaluation.
        self.stop_reason: tp.Optional[str] = None
        self.logger = Logger(cfg, self.run_dir) if dist.is_main() else None
        self.evaluator = AsyncEvaluator(
            self.run_dir, cfg.eval.get("async_command") if cfg.eval.get("async_eval", False) else None)
        self.evaluator.check()                                          # fail now, not at the first evaluation
        # Termination hooks: the launcher's stop file before the time limit, SIGTERM on preemption.
        self.stop_file = os.environ.get("DEFORMER_STOP_FILE")
        signal.signal(signal.SIGTERM, lambda *_: self._request_stop("terminate"))

    # ------------------------------------------------------------------ to implement
    def build_model(self) -> torch.nn.Module:
        """Return the model (moved to the device by the base class)."""
        raise NotImplementedError

    def train_step(self, batch: dict, scale: float) -> tp.Dict[str, float]:
        """Forward + backward of one micro-batch, gradients scaled by `scale`; returns metrics."""
        raise NotImplementedError

    def validate(self) -> tp.Dict[str, float]:
        """Validation metrics; must include `self.tcfg.best_metric`."""
        raise NotImplementedError

    def train_batches(self) -> tp.Iterator[dict]:
        """Infinite iterator of micro-batches for this process, starting after `self.step`."""
        raise NotImplementedError

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> dict:
        """Everything needed to resume: weights, optimizer, step, best score, config."""
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "step": self.step, "best": self.best, "config": OmegaConf.to_container(self.cfg)}

    def load_state_dict(self, state: dict) -> None:
        """Restore a state written by `state_dict`."""
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step, self.best = state["step"], state["best"]

    def save(self, name: str = "checkpoint.pt") -> None:
        """Atomically write the full training state (main process only)."""
        if dist.is_main():
            tmp = self.run_dir / f".{name}.tmp"
            torch.save(self.state_dict(), tmp)
            os.replace(tmp, self.run_dir / name)
        dist.barrier()

    def resume_or_init(self) -> None:
        """Resume from run_dir/checkpoint.pt if it exists, else optionally load `train.init_from` weights."""
        ckpt = self.run_dir / "checkpoint.pt"
        if ckpt.exists():
            self.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=False))
            self.log_text(f"resumed from {ckpt} at step {self.step}")
        elif self.tcfg.get("init_from"):
            state = torch.load(self.tcfg.init_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state["model"])
            self.log_text(f"initialised weights from {self.tcfg.init_from}")

    # ------------------------------------------------------------------ termination
    def _request_stop(self, reason: str) -> None:
        """Remember that a stop was requested (signal handler)."""
        self.stop_reason = reason

    def _should_stop(self) -> bool:
        """Agree across processes on whether a stop was requested (SIGTERM or the launcher's stop file)."""
        if self.stop_file and os.path.exists(self.stop_file):
            self._request_stop("time limit")
        flag = torch.tensor([float(self.stop_reason is not None)], device=self.device)
        return bool(dist.all_reduce_sum(flag).item() > 0)

    def _stop(self) -> None:
        """Dump a checkpoint so that the requeued job resumes from here."""
        self.save()
        self.log_text(f"stopping at step {self.step} ({self.stop_reason})")

    # ------------------------------------------------------------------ loop
    def optimizer_step(self, batches: tp.Iterator[dict]) -> tp.Dict[str, float]:
        """Accumulate `self.grad_accum` micro-batches, clip, and step the optimizer."""
        # Learning rate of this step from the schedule (warmup, then constant / cosine / wsd).
        lr = lr_at(self.step, self.tcfg.lr, self.tcfg.warmup, self.tcfg.total_steps,
                   self.tcfg.decay, self.tcfg.get("min_lr", 0.0), self.tcfg.get("decay_steps", 0))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        # Accumulate gradients over `grad_accum` micro-batches, each scaled by 1/n. Processes
        # exchange gradients (DDP all-reduce) only on the last micro-batch.
        metrics: tp.Dict[str, float] = {}
        n = self.grad_accum
        for i in range(n):
            sync = i == n - 1 or not isinstance(self.ddp, DistributedDataParallel)
            with (self.ddp.no_sync() if not sync else torch.enable_grad()):
                for k, v in self.train_step(next(batches), scale=1 / n).items():
                    metrics[k] = metrics.get(k, 0.0) + v / n
        # Clip the global gradient norm, step, and clear the gradients for the next step.
        metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.clip_grad).item()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        metrics["lr"] = lr
        return metrics

    def maybe_validate(self) -> None:
        """Validate, log, and keep the best checkpoint by `best_metric` (higher is better)."""
        metrics = self.validate()
        score = metrics[self.tcfg.best_metric]
        if score > self.best:
            self.best = score
            self.save("best.pt")
        self.log({f"valid/{k}": v for k, v in metrics.items()} | {"valid/best": self.best})

    def fit(self) -> None:
        """Train until `total_steps`, a stop request, or the end of time."""
        # Continue from run_dir/checkpoint.pt if there is one (else start from `init_from` or scratch).
        self.resume_or_init()
        batches = self.train_batches()                                  # resumes after `self.step`
        t0 = time.time()
        while self.step < self.tcfg.total_steps:
            metrics = self.optimizer_step(batches)
            self.step += 1
            # Periodic work, each on its own interval: logs, validation (keeps best.pt), checkpoint,
            # and a snapshot for the asynchronous test evaluation.
            if self.step % self.tcfg.log_every == 0:
                metrics["sec_per_step"] = (time.time() - t0) / self.tcfg.log_every
                self.log({f"train/{k}": v for k, v in metrics.items()})
                t0 = time.time()
            if self.step % self.tcfg.valid_every == 0:
                self.maybe_validate()
            if self.step % self.tcfg.save_every == 0 or self.step == self.tcfg.total_steps:
                self.save()
            if self.step % self.cfg.eval.every == 0 and dist.is_main():
                self.evaluator.submit(self.model, self.step)
            # Time limit or preemption: save and exit; the requeued job resumes from here.
            if self._should_stop():
                self._stop()
                break
        else:
            self.log_text("training finished")
        dist.shutdown()

    # ------------------------------------------------------------------ logging
    def log(self, metrics: tp.Dict[str, float]) -> None:
        """Log metrics (main process) and any evaluation results that arrived."""
        if self.logger is not None:
            self.logger.log(metrics, self.step)
            for step, summary in self.evaluator.poll():
                self.logger.log({f"eval/{k}": v for k, v in summary.items()} | {"eval/step": step}, self.step)
            for message in self.evaluator.launch_errors():
                self.logger.text(message)

    def log_text(self, text: str) -> None:
        """Log a message (main process)."""
        if self.logger is not None:
            self.logger.text(text)
