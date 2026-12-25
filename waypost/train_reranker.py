"""Trains the reranker, a cross-encoder that reads a question and a candidate post together.

Each question comes with its original and several wrong posts, most of them mistakes of the trained retriever (see
pairs.with_own_mistakes). The model has to give the original the highest score of the group (a listwise softmax loss).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from .metrics import ndcg
from .model import CLS, SEP, Reranker, load, save
from .pairs import Pairs
from .training import Log, Optimizer, launch, precision, share, trimmed


@dataclass
class Settings:
    data: Path
    development: Path
    base: Path
    output: Path
    batch: int = 32
    negatives: int = 5
    questions: int = 20_000
    rate: float = 3e-5
    document_tokens: int = 94
    threads: int = 2
    mixed: bool = False
    seed: int = 0


def join(questions: NDArray[np.integer], documents: NDArray[np.integer]) -> tuple[Tensor, Tensor, Tensor]:
    """[CLS] question [SEP] document [SEP] for each row, with its mask and segment ids."""
    rows = len(questions)
    q, d = (questions != 0).sum(1), (documents != 0).sum(1)
    ids = np.zeros((rows, questions.shape[1] + documents.shape[1] + 3), np.int64)
    column = np.arange(ids.shape[1])[None]
    ids[:, 0] = CLS
    in_question = (column >= 1) & (column <= q[:, None])
    ids[in_question] = questions[questions != 0]
    ids[np.arange(rows), q + 1] = SEP
    in_document = (column >= q[:, None] + 2) & (column < (q + d)[:, None] + 2)
    ids[in_document] = documents[documents != 0]
    ids[np.arange(rows), q + d + 2] = SEP
    tokens, mask = trimmed(torch.from_numpy(ids))
    types = torch.from_numpy(((column >= q[:, None] + 2) & (column < (q + d)[:, None] + 3)).astype(np.int64))
    return tokens, mask, types[:, : tokens.shape[1]]


@torch.no_grad()
def score(model: Reranker, questions: NDArray[np.integer], documents: NDArray[np.integer], mixed: bool = False, batch: int = 64) -> Tensor:
    """Relevance of document i to question i, split over the workers."""
    was_training = model.training
    model.eval()
    rank, workers = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    order = np.argsort((questions != 0).sum(1) + (documents != 0).sum(1), kind="stable")
    out = torch.zeros(len(questions))
    for number, i in enumerate(range(0, len(questions), batch)):
        if number % workers == rank:
            rows = order[i : i + batch]
            with precision(mixed):
                out[torch.from_numpy(rows)] = model(*join(questions[rows], documents[rows]))[:, 0]
    if workers > 1:
        dist.all_reduce(out)
    model.train(was_training)
    return out


def evaluate(model: Reranker, p: Pairs, limit: int, mixed: bool = False, questions: int = 1200) -> float:
    """nDCG@10 on held-out communities when ordering each original among its hard negatives."""
    rows = np.random.default_rng(1).permutation(len(p.queries))[:questions]
    candidates = np.concatenate([p.positives[rows, None], p.negatives[rows]], axis=1)
    width = candidates.shape[1]
    scores = score(model, np.repeat(p.queries[rows], width, axis=0), p.documents[candidates.ravel(), :limit], mixed).view(-1, width)
    return float(np.mean([ndcg(order, {0: 1}) for order in scores.argsort(1, descending=True).tolist()]))


def _train(rank: int, workers: int, s: Settings) -> None:
    torch.manual_seed(s.seed + rank)
    p, development = Pairs.load(s.data), Pairs.load(s.development)
    random = np.random.default_rng(s.seed)
    order = random.permutation(len(p.queries))[: s.questions]
    plan = [order[i : i + s.batch] for i in range(0, len(order) - s.batch + 1, s.batch)]
    model = load(Reranker, s.base).train()
    optimizer, log = Optimizer(model, s.rate, len(plan), s.mixed), Log(s.output / "log.jsonl", rank, s)
    log({"steps": len(plan), "questions": len(order), "development_ndcg": evaluate(model, development, s.document_tokens, s.mixed)})
    average = 0.0
    for step, rows in enumerate(plan, 1):
        chosen = np.stack([random.choice(p.negatives.shape[1], s.negatives, replace=False) for _ in rows])
        mine = share(len(rows), rank, workers)
        group = np.concatenate([p.positives[rows[mine], None], np.take_along_axis(p.negatives[rows[mine]], chosen[mine], 1)], axis=1)
        width = group.shape[1]
        logits = optimizer.forward(*join(np.repeat(p.queries[rows[mine]], width, axis=0), p.documents[group.ravel(), : s.document_tokens]))
        loss = F.cross_entropy(logits.view(-1, width), torch.zeros(len(group), dtype=torch.long))
        optimizer.step(loss)
        average = loss.item() if step == 1 else 0.98 * average + 0.02 * loss.item()
        if step % 25 == 0 or step == len(plan):
            log({"step": step, "loss": round(average, 4)})
        if step % max(1, len(plan) // 4) == 0 or step == len(plan):
            log({"step": step, "development_ndcg": evaluate(model, development, s.document_tokens, s.mixed)})
            if rank == 0:
                save(model, s.output)


def train(settings: Settings, workers: int) -> None:
    launch(_train, settings, workers)
