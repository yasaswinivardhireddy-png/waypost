"""Ranking metrics and significance tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray


def ndcg(ranking: Sequence[int], relevant: Mapping[int, int], k: int = 10) -> float:
    """Normalized discounted cumulative gain with linear gains, as in trec_eval."""
    discounts = 1 / np.log2(np.arange(2, k + 2))
    gains = np.array([relevant.get(d, 0) for d in ranking[:k]], float)
    ideal = np.array(sorted(relevant.values(), reverse=True)[:k], float)
    best = float(ideal @ discounts[: len(ideal)])
    return float(gains @ discounts[: len(gains)]) / best if best else 0.0


def recall(ranking: Sequence[int], relevant: Mapping[int, int], k: int = 100) -> float:
    wanted = {d for d, grade in relevant.items() if grade > 0}
    return len(wanted.intersection(ranking[:k])) / len(wanted) if wanted else 0.0


def reciprocal_rank(ranking: Sequence[int], relevant: Mapping[int, int], k: int = 10) -> float:
    return next((1 / rank for rank, d in enumerate(ranking[:k], 1) if relevant.get(d, 0) > 0), 0.0)


def hit(ranking: Sequence[int], relevant: Mapping[int, int], k: int = 10) -> float:
    return float(any(relevant.get(d, 0) > 0 for d in ranking[:k]))


def paired_bootstrap(a: NDArray[np.float64], b: NDArray[np.float64], rounds: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """95% confidence interval of mean(b - a) and the two-sided p-value of a sign-flip permutation test."""
    difference = np.asarray(b, float) - np.asarray(a, float)
    random = np.random.default_rng(seed)
    means, flipped = np.empty(rounds), np.empty(rounds)
    for i in range(0, rounds, 100):
        n = min(100, rounds - i)
        means[i : i + n] = difference[random.integers(0, len(difference), (n, len(difference)))].mean(axis=1)
        flipped[i : i + n] = (difference * random.choice((-1.0, 1.0), (n, len(difference)))).mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    p = (np.sum(np.abs(flipped) >= abs(difference.mean()) - 1e-15) + 1) / (rounds + 1)
    return float(low), float(high), float(p)
