"""Shared parts of the training loops: worker processes, optimizer and gathering across workers."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel


def launch(worker: Callable[..., None], settings: Any, workers: int) -> None:
    """Runs worker(rank, workers, settings) in `workers` processes that share gradients through gloo."""
    # Idle OpenMP threads must sleep, not spin: on a busy machine spinning costs more than it saves.
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(_start, args=(worker, settings, workers, Path(folder, "rendezvous").as_uri()), nprocs=workers)


def _start(rank: int, worker: Callable[..., None], settings: Any, workers: int, rendezvous: str) -> None:
    torch.set_num_threads(settings.threads)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=workers)
    try:
        worker(rank, workers, settings)
    finally:
        dist.destroy_process_group()


def precision(mixed: bool) -> torch.autocast:
    """Matrix products in bfloat16 where the processor supports it well, such as recent ARM servers. Weights stay float32.

    Open this around a forward pass, never around a training loop. Inside one block PyTorch keeps the bfloat16 copies of
    the weights, so later passes would not see what the optimizer has changed.
    """
    return torch.autocast("cpu", torch.bfloat16, enabled=mixed)


def gather(local: Tensor) -> Tensor:
    """Rows of all workers. Gradients flow only into this worker's own rows; summed over workers they are complete."""
    parts = [torch.zeros_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local.detach().contiguous())
    parts[dist.get_rank()] = local
    return torch.cat(parts)


class Optimizer:
    """AdamW with a linear warm-up, a linear decay and gradient clipping, for a model shared by all workers."""

    def __init__(self, model: nn.Module, rate: float, steps: int, mixed: bool = False, warmup: float = 0.1) -> None:
        self.model, self.mixed = DistributedDataParallel(model), mixed
        decayed = [p for p in model.parameters() if p.ndim > 1]
        plain = [p for p in model.parameters() if p.ndim <= 1]
        self.adam = torch.optim.AdamW([{"params": decayed, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}], lr=rate)
        first = max(1, int(steps * warmup))
        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.adam, lambda s: min((s + 1) / first, max(0.0, (steps - s) / max(1, steps - first))))

    def forward(self, *inputs: Tensor) -> Tensor:
        with precision(self.mixed):
            return self.model(*inputs)

    def step(self, loss: Tensor) -> None:
        self.adam.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.adam.step()
        self.schedule.step()


class Log:
    """Writes one JSON line per event on the first worker, and prints progress."""

    def __init__(self, path: Path, rank: int, settings: Any) -> None:
        self.path, self.rank, self.start = path, rank, time.time()
        if rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        self({"settings": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(settings).items()}, "workers": dist.get_world_size()})

    def __call__(self, event: dict[str, Any]) -> None:
        if self.rank:
            return
        event = {"seconds": round(time.time() - self.start), **event}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)


def trimmed(ids: Tensor) -> tuple[Tensor, Tensor]:
    """Drops columns that only hold padding, and returns the ids with their mask."""
    mask = ids != 0
    width = max(1, int(mask.any(0).sum()))
    return ids[:, :width], mask[:, :width]


def share(n: int, rank: int, workers: int) -> slice:
    """This worker's part of a batch of n rows. n must be a multiple of the number of workers."""
    size = n // workers
    return slice(rank * size, (rank + 1) * size)
