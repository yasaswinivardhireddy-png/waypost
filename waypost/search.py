"""Search in three stages: find candidates by words and by meaning, blend the two, and let the reranker read the best."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .encoders import QUERY_TOKENS, Models, Tokens
from .engine import U32_MAX, TextIndex, VectorIndex


@dataclass(frozen=True)
class Blend:
    """How the stages are combined. Chosen on two communities that are neither in the training data nor in the benchmark."""

    candidates: int = 100  # Taken from each of the two indexes.
    meaning: float = 0.8  # Share of the vector similarity in the first ranking; the rest is BM25.
    reread: int = 20  # Candidates that the reranker reads.
    reranker: float = 0.9  # Share of the reranker in the final ranking of those candidates.


@dataclass
class Ranking:
    """Documents, best first, with the evidence behind their positions."""

    ids: NDArray[np.int64]
    scores: NDArray[np.floating]
    words: NDArray[np.floating]  # BM25
    meaning: NDArray[np.floating]  # Cosine similarity
    relevance: NDArray[np.floating] = field(default_factory=lambda: np.zeros(0))  # Reranker, for the first results only


def scaled(scores: NDArray[np.floating], lowest: float) -> NDArray[np.floating]:
    """Maps the lowest possible score to 0 and the highest one found to 1, so that different scores can be added."""
    highest = scores.max(initial=lowest)
    return (scores - lowest) / (highest - lowest) if highest > lowest else np.zeros_like(scores)


def blend(ids: NDArray[np.integer], words: NDArray[np.floating], meaning: NDArray[np.floating], share: float) -> Ranking:
    """Orders candidates by a weighted sum of vector similarity (`share`) and BM25."""
    scores = share * scaled(meaning, -1) + (1 - share) * scaled(words, 0)
    order = np.argsort(-scores, kind="stable")
    return Ranking(ids[order].astype(np.int64), scores[order], words[order], meaning[order])


def mix(r: Ranking, relevance: NDArray[np.floating], share: float) -> Ranking:
    """Reorders the first candidates by a weighted sum of the reranker's opinion (`share`) and their first score."""
    n = len(relevance)
    # For the usual low scores the sigmoid is close to exp(), as in the softmax of the training: it stretches the
    # differences between good candidates and shrinks those between bad ones.
    scores = share / (1 + np.exp(-relevance)) + (1 - share) * r.scores[:n]
    top = np.argsort(-scores, kind="stable")
    order = np.concatenate([top, np.arange(n, len(r.ids))])
    # Candidates that were not read keep their order below the others.
    return Ranking(r.ids[order], np.concatenate([scores[top], r.scores[n:] - 1]), r.words[order], r.meaning[order], relevance[top])


class Searcher:
    """Ranks the documents of one collection. `tokens` holds the first word pieces of every document."""

    def __init__(self, text: TextIndex, vectors: VectorIndex, tokens: Tokens, models: Models, blend: Blend | None = None) -> None:
        self.text, self.vectors, self.tokens, self.models, self.blend = text, vectors, tokens, models, blend or Blend()

    def candidates(self, question: str, vector: NDArray[np.floating], low: int = 0, high: int = U32_MAX) -> Ranking:
        """First stage: the union of both indexes' best documents, scored by both."""
        b = self.blend
        by_words = self.text.search([question], b.candidates, low, high, threads=1)
        everything = low == 0 and high == U32_MAX
        query = vector[None]
        by_meaning = (
            self.vectors.search(query, b.candidates, 2 * b.candidates, 1) if everything else self.vectors.scan(query, b.candidates, low, high, 1)
        )
        ids = np.union1d(by_words.ids[0, : by_words.counts[0]], by_meaning.ids[0, : by_meaning.counts[0]])
        return blend(ids, self.text.score(question, ids), self.vectors.score(vector, ids), b.meaning)

    def rerank(self, question: Tokens, r: Ranking) -> Ranking:
        """Second stage: the reranker reads the question together with each of the best candidates."""
        first = r.ids[: self.blend.reread]
        return mix(r, self.models.relevance(question, self.tokens[first]), self.blend.reranker) if len(first) else r

    def search(self, question: str, k: int = 10, low: int = 0, high: int = U32_MAX, *, rerank: bool = True) -> Ranking:
        tokens = self.models.tokens([question], QUERY_TOKENS)
        found = self.candidates(question, self.models.vectors(tokens)[0], low, high)
        if rerank:
            found = self.rerank(tokens[0], found)
        return Ranking(found.ids[:k], found.scores[:k], found.words[:k], found.meaning[:k], found.relevance[:k])
