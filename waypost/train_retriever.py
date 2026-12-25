"""Trains the retriever: questions and the posts that answer them should get similar vectors.

The loss is contrastive. Within a batch, every question must pick its own original among all the documents of all
workers, plus one hard negative per question that BM25 ranked high. All questions of a batch come from one community, so
even the random negatives are about the same subject.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from torch.nn import functional as F

from .metrics import ndcg
from .model import CLS, SEP, Retriever, load, save
from .pairs import Pairs
from .training import Log, Optimizer, gather, launch, precision, share, trimmed


@dataclass
class Settings:
    data: Path
    development: Path
    base: Path
    output: Path
    batch: int = 256
    epochs: float = 1.0
    rate: float = 6e-5
    temperature: float = 0.05
    document_tokens: int = 94
    threads: int = 2
    mixed: bool = False
    seed: int = 0


def with_markers(ids: NDArray[np.uint16], limit: int | None = None) -> torch.Tensor:
    """[CLS] tokens [SEP], padded with 0."""
    ids = ids[:, :limit]
    out = np.zeros((len(ids), ids.shape[1] + 2), np.int64)
    out[:, 0] = CLS
    out[:, 1:-1] = ids
    out[np.arange(len(ids)), 1 + (ids != 0).sum(1)] = SEP
    return torch.from_numpy(out)


def batches(p: Pairs, size: int, epochs: float, seed: int) -> list[NDArray[np.int64]]:
    """Batches of questions from one community each, in random order."""
    random = np.random.default_rng(seed)
    out: list[NDArray[np.int64]] = []
    full = 0
    for _ in range(int(np.ceil(epochs))):
        epoch = []
        for community in np.unique(p.communities):
            rows = random.permutation(np.flatnonzero(p.communities == community))
            epoch += [rows[i : i + size] for i in range(0, len(rows) - size + 1, size)]
        full = len(epoch)
        out += [epoch[i] for i in random.permutation(full)]
    return out[: round(full * epochs)]


@torch.no_grad()
def embed(model: Retriever, ids: NDArray[np.uint16], limit: int | None = None, mixed: bool = False, batch: int = 64) -> torch.Tensor:
    """Vectors of tokenized texts, split over the workers. Texts of similar length are embedded together."""
    was_training = model.training
    model.eval()
    rank, workers = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    order = np.argsort((ids != 0).sum(1), kind="stable")
    out = torch.zeros(len(ids), model.encoder.config.hidden_size)
    for number, i in enumerate(range(0, len(ids), batch)):
        if number % workers == rank:
            rows = order[i : i + batch]
            with precision(mixed):
                out[torch.from_numpy(rows)] = model(*trimmed(with_markers(ids[rows], limit)))
    if workers > 1:
        dist.all_reduce(out)
    model.train(was_training)
    return out


def evaluate(model: Retriever, p: Pairs, limit: int | None = None, mixed: bool = False, questions: int = 1200) -> dict[str, float]:
    """nDCG@10 on held-out communities, over the originals and hard negatives of a fixed sample of questions.

    The average similarity of random documents shows whether the vectors still spread out. Close to 1 they have collapsed,
    which the ranking metric alone can hide.
    """
    rows = np.random.default_rng(1).permutation(len(p.queries))[:questions]
    used, position = np.unique(np.concatenate([p.positives[rows], p.negatives[rows].ravel()]), return_inverse=True)
    q, d = embed(model, p.queries[rows], mixed=mixed), embed(model, p.documents[used], limit, mixed)
    top = (q @ d.T).topk(10).indices.tolist()
    scores = [ndcg(ranking, {int(original): 1}) for ranking, original in zip(top, position[: len(rows)], strict=True)]
    return {"development_ndcg": float(np.mean(scores)), "random_similarity": float((d[:-1] * d[1:]).sum(1).mean())}


def contrastive_loss(q: torch.Tensor, d: torch.Tensor, q_groups: torch.Tensor, d_groups: torch.Tensor, temperature: float) -> torch.Tensor:
    """Cross-entropy of picking document i for question i. Other documents that also answer the question do not count."""
    logits = q @ d.T / temperature
    same = q_groups[:, None] == d_groups[None]
    same[torch.arange(len(q)), torch.arange(len(q))] = False
    return F.cross_entropy(logits.masked_fill(same, -torch.inf), torch.arange(len(q)))


def _train(rank: int, workers: int, s: Settings) -> None:
    torch.manual_seed(s.seed + rank)
    p, development = Pairs.load(s.data), Pairs.load(s.development)
    plan = batches(p, s.batch, s.epochs, s.seed)
    model = load(Retriever, s.base).train()
    optimizer, log = Optimizer(model, s.rate, len(plan), s.mixed), Log(s.output / "log.jsonl", rank, s)
    log({"steps": len(plan), "pairs": len(p.queries), **evaluate(model, development, s.document_tokens, s.mixed)})
    random = np.random.default_rng(s.seed)
    average = 0.0
    for step, rows in enumerate(plan, 1):
        negatives = p.negatives[rows, random.integers(p.negatives.shape[1], size=len(rows))]
        mine = share(len(rows), rank, workers)
        q = optimizer.forward(*trimmed(with_markers(p.queries[rows[mine]])))
        d = optimizer.forward(*trimmed(with_markers(p.documents[np.concatenate([p.positives[rows[mine]], negatives[mine]])], s.document_tokens)))
        half = len(d) // 2
        everything = torch.cat([gather(d[:half]), gather(d[half:])])
        groups = torch.from_numpy(p.document_groups[np.concatenate([p.positives[rows], negatives])])
        loss = contrastive_loss(gather(q), everything, torch.from_numpy(p.query_groups[rows]), groups, s.temperature)
        optimizer.step(loss * workers)  # DDP averages over workers, but each one holds a part of the sum.
        average = loss.item() if step == 1 else 0.9 * average + 0.1 * loss.item()
        if step % 10 == 0 or step == len(plan):
            log({"step": step, "loss": round(average, 4)})
        if step == len(plan) // 2 or step == len(plan):
            log({"step": step, **evaluate(model, development, s.document_tokens, s.mixed)})
            if rank == 0:
                save(model, s.output)


def train(settings: Settings, workers: int) -> None:
    launch(_train, settings, workers)
