"""People search: who in the community can answer this question?

It works like a recommender system, in two stages.

  1. Candidates. Questions, tags and answerers form a graph. A random walk starts at the most similar old questions and
     keeps returning to them (personalized PageRank). It reaches people through the answers they gave there, and through
     questions with the same tags. The people who answered most lately are added.
  2. Ranking. A small model scores each candidate from a dozen facts, such as how many similar questions they answered and
     how recently they were active. It is trained on who answered past questions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array

from .community import Community
from .engine import Graph

FEATURES = (
    "walk", "votes", "similar questions answered", "knows the tags", "share of answers on the tags", "knows the topic",
    "answers in 30 days", "answers in 90 days", "answers in a year", "answers in total", "days since last answer", "votes per answer",
)  # fmt: skip


@dataclass(frozen=True)
class Options:
    half_life: float = 540  # Days after which an answer counts half.
    tag_weight: float = 0.3  # Strength of the link between a question and its tags, next to 1 for a fresh answer.
    restart: float = 0.15  # Chance of returning to the similar questions at each step.
    seeds: int = 50  # Similar questions to start from.
    walkers: int = 100  # Candidates from the walk.
    regulars: int = 50  # Candidates from recent activity.
    experts: int = 50  # Candidates from activity on the question's tags.


class People:
    """The graph for one community and what is known about its members, from everything before a given day."""

    def __init__(self, c: Community, until: int | None = None, options: Options | None = None) -> None:
        self.options = o = options or Options()
        until = until if until is not None else int(max(c.question_days.max(initial=0), c.answer_days.max(initial=0))) + 1
        self.questions = q = int(np.searchsorted(c.question_days, until))
        known = (c.answer_days < until) & (c.answer_users >= 0) & (c.answer_questions < q)
        question, votes, age = c.answer_questions[known], c.answer_scores[known], until - c.answer_days[known]
        self.users, person = np.unique(c.answer_users[known], return_inverse=True)
        n = len(self.users)

        # An answer below zero votes says little about its author. A popular one says more, with diminishing returns.
        weight = np.log2(2 + np.clip(votes, -1, None)) * 0.5 ** (age / o.half_life)
        self.recent = np.stack([np.bincount(person[age <= days], minlength=n) for days in (30, 90, 365, 1_000_000)])
        self.idle = np.full(n, 1_000_000)
        np.minimum.at(self.idle, person, age)
        self.votes = np.bincount(person, np.clip(votes, 0, None), n) / np.maximum(1, self.recent[3])
        self.answered = csr_array((weight, (question, person)), shape=(q, n))
        self.answered.sum_duplicates()

        tag_ids: dict[str, int] = {}
        links = [(i, tag_ids.setdefault(t, len(tag_ids))) for i in range(q) for t in c.tags[i].split()]
        tagged = np.array(links, np.int64).reshape(-1, 2)
        self.tag_ids = tag_ids
        self.tagged = csr_array((np.ones(len(tagged)), (tagged[:, 0], tagged[:, 1])), shape=(q, len(tag_ids)))
        self.knowledge = csr_array(self.answered.T @ self.tagged)  # People by tags.
        self.activity = np.asarray(self.answered.sum(axis=0)).ravel()

        self.first_user = q + len(tag_ids)
        self.graph = Graph(
            self.first_user + n,
            np.concatenate([question, tagged[:, 0]]),
            np.concatenate([person + self.first_user, tagged[:, 1] + q]),
            np.concatenate([np.maximum(weight, 1e-6), np.full(len(tagged), o.tag_weight)]),
        )

    def walk(self, similar: NDArray[np.integer], scores: NDArray[np.floating], k: int) -> tuple[NDArray[np.int64], NDArray[np.floating]]:
        """The k people that a random walk from the similar questions visits most, by position in `users`."""
        known = similar < self.questions
        seeds, weights = similar[known][: self.options.seeds], scores[known][: self.options.seeds]
        ids, visits = self.graph.personalized(seeds.astype(np.uint32), weights.astype(np.float32), k, self.first_user, restart=self.options.restart)
        return ids.astype(np.int64) - self.first_user, visits

    def topic(self, similar: NDArray[np.integer], scores: NDArray[np.floating]) -> NDArray[np.floating]:
        """How strongly each tag is present among the similar questions."""
        known = similar < self.questions
        tags = self.tagged[similar[known]].T @ scores[known]
        return np.asarray(tags / max(tags.max(initial=0), 1e-9))

    def candidates(
        self, similar: NDArray[np.integer], scores: NDArray[np.floating], tags: Sequence[str] = ()
    ) -> tuple[NDArray[np.int64], NDArray[np.floating]]:
        """Positions of people worth ranking, and their features: one row each, columns as in FEATURES.

        Tags are optional. Without them, those of the similar questions stand in.
        """
        o = self.options
        known = similar < self.questions
        similar, scores = similar[known][: o.seeds].astype(np.int64), scores[known][: o.seeds].astype(float)
        walked, visits = self.walk(similar, scores, o.walkers)
        regulars = np.argsort(-self.recent[1], kind="stable")[: o.regulars]
        topic = self.topic(similar, scores)
        own = self.by_tags(tags) if any(t in self.tag_ids for t in tags) else np.asarray(self.knowledge @ topic)
        experts = np.argsort(-own, kind="stable")[: o.experts]
        people = np.unique(np.concatenate([walked, regulars[self.recent[1][regulars] > 0], experts[own[experts] > 0]]))
        score = np.zeros(len(self.users))
        score[walked] = visits
        rows = self.answered[similar][:, people]
        columns = [
            np.log(score[people] + 1e-7),
            np.log1p(rows.T @ scores),
            np.diff(csr_array(rows.T).indptr),
            np.log1p(own[people]),
            own[people] / np.maximum(self.activity[people], 1e-9),
            np.log1p(self.knowledge[people] @ topic),
            *np.log1p(self.recent[:, people]),
            np.log1p(self.idle[people]),
            np.log1p(self.votes[people]),
        ]
        return people, np.stack(columns, axis=1)

    def rank(
        self, model: Any, similar: NDArray[np.integer], scores: NDArray[np.floating], tags: Sequence[str] = (), k: int = 10, newcomers: int = 0
    ) -> list[tuple[int, float]]:
        """The k accounts most likely to answer, each with its probability.

        A model that learns from the past keeps suggesting the people who always answer. `newcomers` places are therefore
        kept for the best candidates outside the most active 1%.
        """
        people, features = self.candidates(similar, scores, tags)
        if not len(people):
            return []
        chance = model.predict_proba(features)[:, 1]
        order = np.argsort(-chance, kind="stable")
        chosen = list(order[: k - newcomers])
        busy = np.partition(self.recent[2], -max(1, len(self.users) // 100))[-max(1, len(self.users) // 100)]
        others = [i for i in order[k - newcomers :] if self.recent[2][people[i]] < busy][:newcomers]
        chosen += others
        chosen += [i for i in order if i not in set(chosen)][: k - len(chosen)]
        return [(int(self.users[people[i]]), float(chance[i])) for i in chosen]

    def evidence(self, user: int, similar: NDArray[np.integer]) -> list[int]:
        """Which of the similar questions this account has answered."""
        position = int(np.searchsorted(self.users, user))
        known = similar[similar < self.questions].astype(np.int64)
        return known[np.asarray(self.answered[known][:, [position]].todense()).ravel() > 0].tolist()

    # Baselines for the evaluation.

    def most_active(self) -> NDArray[np.floating]:
        return self.recent[2].astype(float)

    def by_votes(self, similar: NDArray[np.integer], scores: NDArray[np.floating]) -> NDArray[np.floating]:
        """Every similar question votes for the people who answered it."""
        known = similar < self.questions
        return np.asarray(self.answered[similar[known].astype(np.int64)].T @ scores[known].astype(float))

    def by_tags(self, tags: Sequence[str]) -> NDArray[np.floating]:
        """The most active people on the question's tags."""
        topic = np.zeros(len(self.tag_ids))
        topic[[self.tag_ids[t] for t in tags if t in self.tag_ids]] = 1
        return np.asarray(self.knowledge @ topic)
