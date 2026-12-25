"""The learned part of people search, and its evaluation.

The model is a logistic regression over the features in people.FEATURES. Its weights fit in a small JSON file, and each
suggestion can be explained by them. It is trained and tested on the past: for every month, the graph is built from what
was known when the month began, and the people who then answered that month's questions are the right answers.

Every community has its own model. One model for all was tried, and did not carry over: in a community where a few members
answer almost everything, activity matters more than knowledge of the subject.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import metrics
from .community import Community
from .encoders import QUERY_TOKENS
from .people import FEATURES, Options, People
from .search import Searcher

DAYS = 30.4  # Per month.
# Finds similar questions among the first `n` of a community: positions and similarities, best first.
Similar = Callable[[int, int], tuple[NDArray[np.int64], NDArray[np.floating]]]


@dataclass
class Ranker:
    """Standardized logistic regression."""

    mean: NDArray[np.floating]
    scale: NDArray[np.floating]
    weights: NDArray[np.floating]
    bias: float

    @classmethod
    def fit(cls, features: NDArray[np.floating], answered: NDArray[np.bool_]) -> Ranker:
        from sklearn.linear_model import LogisticRegression

        mean, scale = features.mean(0), features.std(0) + 1e-9
        model = LogisticRegression(max_iter=1000).fit((features - mean) / scale, answered)
        return cls(mean, scale, model.coef_[0], float(model.intercept_[0]))

    @classmethod
    def learn(cls, months: Sequence[Month]) -> Ranker:
        """Fits the model to the past. A community with too little of it gets a simple rule: who knows the tags and is near."""
        if sum(len(m.questions) for m in months) < 100:
            weights = np.array([float(f in ("walk", "knows the tags")) for f in FEATURES])
            return cls(np.zeros(len(FEATURES)), np.ones(len(FEATURES)), weights, 0.0)
        return cls.fit(*examples(months))

    def predict_proba(self, features: NDArray[np.floating]) -> NDArray[np.floating]:
        p = 1 / (1 + np.exp(-((features - self.mean) / self.scale @ self.weights + self.bias)))
        return np.stack([1 - p, p], axis=1)

    def describe(self) -> dict[str, float]:
        """The weight of each feature, largest first. Features are standardized, so weights can be compared."""
        order = np.argsort(-np.abs(self.weights))
        return {FEATURES[i]: round(float(self.weights[i]), 3) for i in order}

    def save(self, path: Path) -> None:
        rows = {f: [round(float(x), 6) for x in r] for f, *r in zip(FEATURES, self.mean, self.scale, self.weights, strict=True)}
        path.write_text(json.dumps({"bias": self.bias, "mean, scale and weight": rows}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Ranker:
        found = json.loads(path.read_text(encoding="utf-8"))
        table = np.array([found["mean, scale and weight"][f] for f in FEATURES])
        return cls(table[:, 0], table[:, 1], table[:, 2], found["bias"])


@dataclass
class Month:
    """The questions of one month, and what was known when it began."""

    people: People
    questions: list[int]
    truth: list[set[int]]  # Accounts that answered, among those already known.
    similar: list[tuple[NDArray[np.int64], NDArray[np.floating]]]
    candidates: list[tuple[NDArray[np.int64], NDArray[np.floating]]]


def similar_questions(c: Community, searcher: Searcher) -> Similar:
    """Looks for similar questions by title, the way a person would type them."""

    def similar(question: int, before: int) -> tuple[NDArray[np.int64], NDArray[np.floating]]:
        tokens = searcher.models.tokens([c.titles[question]], QUERY_TOKENS)
        found = searcher.candidates(c.titles[question], searcher.models.vectors(tokens)[0], 0, before)
        return found.ids[:50], found.scores[:50]

    return similar


def replay(c: Community, similar: Similar, oldest: int, newest: int, per_month: int, seed: int, options: Options | None = None) -> Iterator[Month]:
    """Goes through the months from `oldest` to `newest` months before the end of the data."""
    end = int(c.question_days.max())
    with ThreadPoolExecutor() as pool:
        for month in range(oldest, newest, -1):
            start, stop = end - int(DAYS * month), end - int(DAYS * (month - 1))
            people = People(c, start, options)
            low, high = np.searchsorted(c.question_days, (start, stop))
            inside = (c.answer_questions >= low) & (c.answer_questions < high) & np.isin(c.answer_users, people.users)
            answered: dict[int, set[int]] = {}
            for q, u in zip(c.answer_questions[inside].tolist(), c.answer_users[inside].tolist(), strict=True):
                if u != c.question_users[q]:  # Answering one's own question does not count.
                    answered.setdefault(q, set()).add(u)
            chosen = sorted(np.random.default_rng(seed + month).permutation(sorted(answered))[:per_month].tolist())
            found = list(pool.map(lambda q, people=people: similar(q, people.questions), chosen))
            candidates = list(pool.map(lambda q, s, people=people: people.candidates(*s, c.tags[q].split()), chosen, found))
            yield Month(people, chosen, [answered[q] for q in chosen], found, candidates)


def examples(months: Sequence[Month]) -> tuple[NDArray[np.floating], NDArray[np.bool_]]:
    features = [f for m in months for _, f in m.candidates]
    answered = [np.isin(m.people.users[p], list(t)) for m in months for t, (p, _) in zip(m.truth, m.candidates, strict=True)]
    return np.concatenate(features), np.concatenate(answered)


def judge(months: Sequence[Month], rank: Callable[[Month, int], list[int]], k: int = 10) -> dict[str, Any]:
    """How often a suggestion is right, and how the suggestions are spread over the members."""
    hits, ranks, gains = [], [], []
    shown: set[int] = set()
    busy = places = 0
    for m in months:
        limit = np.partition(m.people.recent[2], -max(1, len(m.people.users) // 100))[-max(1, len(m.people.users) // 100)]
        busiest = set(m.people.users[m.people.recent[2] >= limit].tolist())
        for i, truth in enumerate(m.truth):
            chosen, right = rank(m, i)[:k], dict.fromkeys(truth, 1)
            hits.append(metrics.hit(chosen, right, k))
            ranks.append(metrics.reciprocal_rank(chosen, right, k))
            gains.append(metrics.ndcg(chosen, right, k))
            shown.update(chosen)
            busy, places = busy + len(busiest.intersection(chosen)), places + len(chosen)
    return {
        "hit@10": float(np.mean(hits)), "mrr@10": float(np.mean(ranks)), "ndcg@10": float(np.mean(gains)),
        "people_shown": len(shown), "places_for_busiest_1%": busy / max(1, places), "per_question_hit": hits,
    }  # fmt: skip


def compare(c: Community, months: Sequence[Month], ranker: Ranker) -> dict[str, dict[str, Any]]:
    """The ranker, with and without places for newcomers, against simple ways to choose people."""

    def best(score: Callable[[Month, int], NDArray[np.floating]]) -> Callable[[Month, int], list[int]]:
        return lambda m, i: m.people.users[np.argsort(-score(m, i), kind="stable")[:10]].tolist()

    def ranked(newcomers: int) -> Callable[[Month, int], list[int]]:
        return lambda m, i: [u for u, _ in m.people.rank(ranker, *m.similar[i], c.tags[m.questions[i]].split(), 10, newcomers)]

    ways: dict[str, Callable[[Month, int], list[int]]] = {
        "most active in the last year": best(lambda m, _: m.people.recent[2].astype(float)),
        "most active in the last 90 days": best(lambda m, _: m.people.recent[1].astype(float)),
        "most active on the question's tags": best(lambda m, i: m.people.by_tags(c.tags[m.questions[i]].split())),
        "answered similar questions": best(lambda m, i: m.people.by_votes(*m.similar[i])),
        "random walk": lambda m, i: m.people.users[m.people.walk(*m.similar[i], 10)[0]].tolist(),
        "walk and ranker": ranked(0),
        "walk and ranker, 1 place for newcomers": ranked(1),
        "walk and ranker, 2 places for newcomers": ranked(2),
        "walk and ranker, 3 places for newcomers": ranked(3),
    }
    result = {name: judge(months, rank) for name, rank in ways.items()}
    before = np.array(result["most active in the last year"]["per_question_hit"])
    after = np.array(result["walk and ranker"]["per_question_hit"])
    low, high, p = metrics.paired_bootstrap(before, after)
    result["gain in hit@10 over most active"] = {"gain": float((after - before).mean()), "ci95": [low, high], "p": p, "questions": len(after)}
    for r in result.values():
        r.pop("per_question_hit", None)
    return result
