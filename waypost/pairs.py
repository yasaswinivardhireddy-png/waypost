"""Training pairs for retrieval: questions that users marked as duplicates, with hard negatives from BM25.

The benchmark forums are never used here. Any question whose title also appears in the benchmark is dropped as well,
because people sometimes ask the same thing in two communities.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from . import benchmark
from .community import Community
from .engine import TextIndex, Tokenizer
from .text import title_key

DEVELOPMENT = ("dba", "travel")  # Held out for choosing settings.
QUERY_TOKENS, DOCUMENT_TOKENS, NEGATIVES = 30, 126, 8


@dataclass
class Pairs:
    """Query i matches document positives[i] and does not match documents negatives[i]."""

    queries: NDArray[np.uint16]  # Token ids, padded with 0.
    documents: NDArray[np.uint16]
    positives: NDArray[np.int32]
    negatives: NDArray[np.int32]
    query_groups: NDArray[np.int64]  # Questions in the same group ask the same thing.
    document_groups: NDArray[np.int64]
    communities: NDArray[np.int16]
    names: NDArray[np.str_]

    def save(self, path: Path) -> None:
        np.savez(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> Pairs:
        with np.load(path) as arrays:
            return cls(**{f.name: arrays[f.name] for f in fields(cls)})


def benchmark_titles(folder: Path) -> set[str]:
    """Keys of every question title in the benchmark, queries included."""
    keys: set[str] = set()
    for forum in benchmark.FORUMS:
        titles, queries = benchmark.titles(folder, forum)
        keys.update(map(title_key, titles), map(title_key, queries))
    return keys


def groups(c: Community) -> NDArray[np.int64]:
    """Connected components of the duplicate links."""
    n, d = len(c.titles), c.duplicates()
    return connected_components(coo_array((np.ones(len(d)), (d[:, 0], d[:, 1])), shape=(n, n)), directed=False)[1].astype(np.int64)


def mine(c: Community, banned: set[str], limit: int, seed: int = 0) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Up to `limit` duplicates with their originals and negatives, as question positions."""
    random = np.random.default_rng(seed)
    allowed = np.array([bool(k := title_key(t)) and k not in banned for t in c.titles])
    pairs = c.duplicates()
    pairs = pairs[allowed[pairs[:, 0]] & allowed[pairs[:, 1]]]
    pairs = pairs[np.sort(np.unique(pairs[:, 0], return_index=True)[1])]  # One original per duplicate.
    if len(pairs) > limit:
        pairs = pairs[np.sort(random.choice(len(pairs), limit, replace=False))]

    component = groups(c)
    linked: dict[int, set[int]] = {}
    for a, b, _ in c.links.tolist():
        linked.setdefault(a, set()).add(b)
        linked.setdefault(b, set()).add(a)
    index = TextIndex.build([c.document(i) for i in range(len(c.titles))])
    found = index.search([c.titles[i] for i in pairs[:, 0]], 60)

    kept, negatives = [], []
    for row, (question, original) in enumerate(pairs.tolist()):
        related = linked.get(question, set()) | linked.get(original, set())
        candidates = [
            d for d in found.ids[row, : found.counts[row]].tolist()
            if component[d] != component[question] and d not in related and d != question and allowed[d]
        ]  # fmt: skip
        # The very first results are often duplicates that nobody marked, so skip two of them.
        candidates = candidates[2:42]
        if len(candidates) >= NEGATIVES:
            kept.append(row)
            negatives.append(random.choice(candidates, NEGATIVES, replace=False))
    return pairs[kept, 0].astype(np.int64), pairs[kept, 1].astype(np.int64), np.array(negatives, np.int64).reshape(-1, NEGATIVES)


def build(folders: list[Path], banned: set[str], tokenizer: Tokenizer, limit: int) -> Pairs:
    parts: list[Pairs] = []
    documents = group_base = 0
    for number, folder in enumerate(folders):
        c = Community.open(folder)
        questions, originals, negatives = mine(c, banned, limit)
        used, position = np.unique(np.concatenate([originals, negatives.ravel()]), return_inverse=True)
        component = groups(c) + group_base
        q, _ = tokenizer.encode([c.titles[i] for i in questions], QUERY_TOKENS)
        d, _ = tokenizer.encode([c.document(i) for i in used], DOCUMENT_TOKENS)
        parts.append(Pairs(
            q.astype(np.uint16), d.astype(np.uint16), (position[: len(originals)] + documents).astype(np.int32),
            (position[len(originals) :].reshape(-1, NEGATIVES) + documents).astype(np.int32),
            component[questions], component[used], np.full(len(questions), number, np.int16), np.array([c.name]),
        ))  # fmt: skip
        documents += len(used)
        group_base = int(component.max()) + 1
        print(f"{c.name:14s} {len(questions):6d} pairs, {len(used):7d} documents", flush=True)
    return Pairs(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Pairs)})
