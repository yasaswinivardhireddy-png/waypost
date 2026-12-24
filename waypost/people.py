"""People search: who in the community can answer this question?

Questions, tags and answerers form a graph. An answer connects a question to its author; the edge is stronger when
the answer is recent and well received. To rank people for a new question, a random walk starts at the most similar old
questions and keeps returning to them (personalized PageRank). It reaches people directly, through the answers they
gave to those questions, and indirectly, through questions with the same tags.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .community import Community
from .engine import Graph


@dataclass(frozen=True)
class Options:
    half_life: float = 540  # Days after which an answer counts half.
    tag_weight: float = 0.3  # Strength of the link between a question and its tags, next to 1 for a fresh answer.
    restart: float = 0.3  # Chance of returning to the similar questions at each step.
    balance: float = 0.0  # 0 ranks by the walk alone. Higher values favor people who are asked less often.
    seeds: int = 50  # Similar questions to start from.


class People:
    """The graph for one community, built from everything before a given day."""

    def __init__(self, c: Community, until: int | None = None, options: Options | None = None) -> None:
        self.options = o = options or Options()
        until = until if until is not None else int(max(c.question_days.max(initial=0), c.answer_days.max(initial=0))) + 1
        self.questions = int(np.searchsorted(c.question_days, until)) if len(c.question_days) else 0
        known = (c.answer_days < until) & (c.answer_users >= 0) & (c.answer_questions < self.questions)
        question, user = c.answer_questions[known], c.answer_users[known]
        self.users, person = np.unique(user, return_inverse=True)

        # An answer below zero votes says little about its author; a popular one says more, with diminishing returns.
        quality = np.log2(2 + np.clip(c.answer_scores[known], -1, None))
        weight = quality * 0.5 ** ((until - c.answer_days[known]) / o.half_life)
        self.activity = np.bincount(person, weight, len(self.users))
        self.answers = np.bincount(person, minlength=len(self.users))
        self._answer_order = np.argsort(question, kind="stable")
        self._answered, self._answerer, self._weight = question[self._answer_order], person[self._answer_order], weight[self._answer_order]

        tag_ids: dict[str, int] = {}
        links = [(q, tag_ids.setdefault(t, len(tag_ids))) for q in range(self.questions) for t in c.tags[q].split()]
        tagged = np.array(links, np.int64).reshape(-1, 2)
        self.tags = tag_ids
        self.first_tag, self.first_user = self.questions, self.questions + len(tag_ids)
        self.graph = Graph(
            self.first_user + len(self.users),
            np.concatenate([question, tagged[:, 0]]).astype(np.uint32),
            np.concatenate([person + self.first_user, tagged[:, 1] + self.first_tag]).astype(np.uint32),
            np.concatenate([np.maximum(weight, 1e-6), np.full(len(tagged), o.tag_weight)]).astype(np.float32),
        )

    def rank(self, similar: NDArray[np.integer], scores: NDArray[np.floating], k: int = 10) -> tuple[NDArray[np.int64], NDArray[np.floating]]:
        """Accounts of the k best people for a question, given similar old questions and how similar they are."""
        positions, walk = self.walk(similar, scores, max(200, 10 * k))
        if self.options.balance:
            # A walk favors whoever answers most. Dividing by a power of that activity evens it out.
            walk = walk / np.maximum(self.activity[positions], 1e-3) ** self.options.balance
        best = np.argsort(-walk, kind="stable")[:k]
        return self.users[positions[best]], walk[best]

    def walk(self, similar: NDArray[np.integer], scores: NDArray[np.floating], k: int) -> tuple[NDArray[np.int64], NDArray[np.floating]]:
        known = similar < self.questions
        seeds, weights = similar[known][: self.options.seeds], scores[known][: self.options.seeds]
        ids, visits = self.graph.personalized(seeds.astype(np.uint32), weights.astype(np.float32), k, self.first_user, restart=self.options.restart)
        return ids.astype(np.int64) - self.first_user, visits

    def by_votes(self, similar: NDArray[np.integer], scores: NDArray[np.floating]) -> NDArray[np.floating]:
        """Baseline: every similar question votes for the people who answered it."""
        total = np.zeros(len(self.users))
        for q, s in zip(similar.tolist(), scores.tolist(), strict=True):
            low, high = np.searchsorted(self._answered, (q, q + 1))
            np.add.at(total, self._answerer[low:high], s * self._weight[low:high])
        return total

    def by_tags(self, tags: Sequence[str]) -> NDArray[np.floating]:
        """Baseline: the most active people on the question's tags."""
        start = np.zeros(self.graph.nodes)
        for t in tags:
            if t in self.tags:
                start[self.first_tag + self.tags[t]] = 1
        if not start.any():
            return self.activity * 1.0
        # Two steps from the tags: to their questions, and on to the people who answered those.
        return self.graph.pagerank(start / start.sum(), restart=0.0, iterations=2)[self.first_user :]

    def evidence(self, user: int, similar: NDArray[np.integer]) -> list[int]:
        """Which of the similar questions this account has answered."""
        position = int(np.searchsorted(self.users, user))
        out = []
        for q in similar.tolist():
            low, high = np.searchsorted(self._answered, (q, q + 1))
            if position in self._answerer[low:high]:
                out.append(q)
        return out
