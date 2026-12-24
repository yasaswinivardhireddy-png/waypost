"""Trains the sentiment model, with or without bias mitigation, and measures its accuracy and its bias."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from . import sentiment as data
from .audit import audit
from .engine import Tokenizer
from .model import Classifier, load, save
from .train_retriever import with_markers
from .training import Log, Optimizer, launch, precision, share, trimmed

TOKENS = 94


@dataclass
class Settings:
    data: Path
    base: Path
    output: Path
    fair: bool = True
    batch: int = 32
    epochs: int = 3
    rate: float = 5e-5
    consistency: float = 2.0  # Weight of the demand that both versions of a text get the same answer.
    statements: int = 3000
    threads: int = 2
    mixed: bool = False
    seed: int = 0


@torch.no_grad()
def predict(model: Classifier, tokenizer: Tokenizer, texts: Sequence[str], batch: int = 128) -> NDArray[np.floating]:
    """P(negative), P(neutral) and P(positive) for each text, split over the workers."""
    was_training = model.training
    model.eval()
    rank, workers = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    ids, lengths = tokenizer.encode(texts, TOKENS, threads=1)
    order = np.argsort(lengths, kind="stable")
    out = torch.zeros(len(texts), 3)
    for number, i in enumerate(range(0, len(texts), batch)):
        if number % workers == rank:
            rows = order[i : i + batch]
            out[torch.from_numpy(rows)] = model(*trimmed(with_markers(ids[rows].astype(np.uint16)))).softmax(-1)
    if workers > 1:
        dist.all_reduce(out)
    model.train(was_training)
    return out.numpy()


def evaluate(model: Classifier, tokenizer: Tokenizer, folder: Path, split: str) -> dict[str, float]:
    tweets = data.load_tweets(folder, split)
    result = {"tweets_macro_recall": data.macro_recall(tweets.labels, predict(model, tokenizer, tweets.texts).argmax(1))}
    if split == "test":
        posts = data.load_stack_overflow(folder, "test")
        result["stack_overflow_macro_f1"] = data.macro_f1(posts.labels, predict(model, tokenizer, posts.texts).argmax(1))
    return result


def disagreement(a: Tensor, b: Tensor) -> Tensor:
    """Symmetric KL divergence between the answers to two versions of the same texts."""
    p, q = a.log_softmax(-1), b.log_softmax(-1)
    return (F.kl_div(p, q, reduction="batchmean", log_target=True) + F.kl_div(q, p, reduction="batchmean", log_target=True)) / 2


def _train(rank: int, workers: int, s: Settings) -> None:
    with precision(s.mixed):
        _train_model(rank, workers, s)


def _train_model(rank: int, workers: int, s: Settings) -> None:
    torch.manual_seed(s.seed + rank)
    rng = random.Random(s.seed)
    examples = data.load_tweets(s.data, "train") + data.load_stack_overflow(s.data, "train")
    if s.fair:
        examples = examples + data.statements(s.statements, s.seed)
    model, tokenizer = load(Classifier, s.base, outputs=3).train(), Tokenizer(s.base / "vocab.txt")
    steps = len(examples.texts) // s.batch
    optimizer, log = Optimizer(model, s.rate, steps * s.epochs), Log(s.output / "log.jsonl", rank, s)
    log({"steps": steps * s.epochs, "examples": len(examples.texts)})

    average = 0.0
    for epoch in range(s.epochs):
        order = np.random.default_rng(s.seed * 100 + epoch).permutation(len(examples.texts))
        for step in range(steps):
            rows = order[step * s.batch : (step + 1) * s.batch]
            texts = [data.with_names(examples.texts[i], rng) if s.fair else examples.texts[i] for i in rows]
            others = [data.counterfactual(t, rng) if s.fair else None for t in texts]
            mine = range(*share(s.batch, rank, workers).indices(s.batch))
            paired = [i for i in mine if others[i] is not None]
            batch = [texts[i] for i in mine] + [others[i] or "" for i in paired]
            ids, _ = tokenizer.encode(batch, TOKENS, threads=1)
            logits = optimizer.model(*trimmed(with_markers(ids.astype(np.uint16))))
            labels = torch.from_numpy(examples.labels[rows[[*mine, *paired]]])
            loss = F.cross_entropy(logits, labels)
            if paired:
                loss = loss + s.consistency * disagreement(logits[[i - mine.start for i in paired]], logits[len(mine) :])
            optimizer.step(loss)
            average = loss.item() if epoch == step == 0 else 0.98 * average + 0.02 * loss.item()
            if (step + 1) % 200 == 0:
                log({"epoch": epoch + 1, "step": step + 1, "loss": round(average, 4)})
        log({"epoch": epoch + 1, **evaluate(model, tokenizer, s.data, "val")})

    result = evaluate(model, tokenizer, s.data, "test") | audit(lambda texts: predict(model, tokenizer, texts), s.data)
    log({"test": {k: round(v, 5) for k, v in result.items()}})
    if rank == 0:
        save(model, s.output)
        (s.output / "result.json").write_text(json.dumps({"fair": s.fair, "seed": s.seed, **result}, indent=2) + "\n", encoding="utf-8")


def train(settings: Settings, workers: int) -> None:
    if settings.batch % workers:
        raise ValueError("the batch size must be a multiple of the number of workers")
    launch(_train, settings, workers)
