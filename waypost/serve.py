"""HTTP API and web page."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.staticfiles import StaticFiles

from .collection import Collection, open_collection
from .encoders import QUERY_TOKENS, Models
from .engine import analyze

TONES = ("negative", "neutral", "positive")
# Pages of these sites live at their own address. All others are at <name>.stackexchange.com.
OWN_ADDRESS = {"superuser": "superuser.com", "serverfault": "serverfault.com", "askubuntu": "askubuntu.com"}

Question = Annotated[str, Query(min_length=2, max_length=300, description="A question in plain words")]
Mode = Literal["best", "words", "meaning"]


@dataclass
class Timings:
    """Latency counters in the format of Prometheus."""

    limits: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
    counts: Counter[tuple[str, float]] = field(default_factory=Counter)
    totals: Counter[str] = field(default_factory=Counter)
    seconds: Counter[str] = field(default_factory=Counter)
    lock: Lock = field(default_factory=Lock)

    def add(self, stage: str, seconds: float) -> None:
        with self.lock:
            self.totals[stage] += 1
            self.seconds[stage] += seconds  # type: ignore[assignment]
            for limit in self.limits:
                self.counts[stage, limit] += seconds <= limit

    def text(self) -> str:
        lines = ["# HELP waypost_seconds Time spent per request, by stage.", "# TYPE waypost_seconds histogram"]
        with self.lock:
            for stage in sorted(self.totals):
                lines += [f'waypost_seconds_bucket{{stage="{stage}",le="{limit}"}} {self.counts[stage, limit]}' for limit in self.limits]
                lines += [f'waypost_seconds_bucket{{stage="{stage}",le="+Inf"}} {self.totals[stage]}']
                lines += [
                    f'waypost_seconds_sum{{stage="{stage}"}} {self.seconds[stage]:.6f}',
                    f'waypost_seconds_count{{stage="{stage}"}} {self.totals[stage]}',
                ]
        return "\n".join(lines) + "\n"


def excerpt(text: str, question: str, width: int = 240) -> str:
    """The part of a post that shares the most words with the question."""
    if len(text) <= width:
        return text
    wanted, words = set(analyze(question)), text.split(" ")
    starts = np.cumsum([0, *(len(w) + 1 for w in words)])
    found = [i for i, w in enumerate(words) if wanted.intersection(analyze(w))]
    best = max(found, default=0, key=lambda i: sum(starts[i] <= starts[j] < starts[i] + width for j in found))
    begin = int(starts[best])
    begin = 0 if begin < 60 else begin
    part = text[begin : begin + width]
    return ("… " if begin else "") + part[: part.rfind(" ")] + " …" if begin + width < len(text) else "… " + text[begin:]


def spelled_out(question: str) -> dict[str, str]:
    """The word in the question behind each index term: "googl" -> "Google"."""
    return {term: word.strip(".,;:!?()\"'") for word in reversed(question.split()) for term in analyze(word)}


def create_app(folders: list[Path], models: Models, page: Path | None = None) -> FastAPI:
    app = FastAPI(title="Waypost", description="Finds the post that already answers a question, or the people who can.")
    collections = {f.name: open_collection(f, models) for f in folders}
    timings = Timings()

    def timed(stage: str, took: dict[str, float], call: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        result = call()
        took[stage] = time.perf_counter() - start
        timings.add(stage, took[stage])
        return result

    def get(community: str) -> Collection:
        if community not in collections:
            raise HTTPException(404, f"There is no community called {community!r}.")
        return collections[community]

    def address(community: str) -> str:
        return "https://" + OWN_ADDRESS.get(community, f"{community}.stackexchange.com")

    @app.get("/api/communities")
    def communities() -> list[dict[str, Any]]:
        return [{"name": n, "questions": len(c.posts.titles), "people": len(c.people.users)} for n, c in collections.items()]

    @app.get("/api/search")
    def search(community: str, q: Question, k: Annotated[int, Query(ge=1, le=50)] = 10, mode: Mode = "best") -> dict[str, Any]:
        c, took = get(community), dict[str, float]()
        s = c.searcher
        tokens = models.tokens([q], QUERY_TOKENS)
        vector = timed("read question", took, lambda: models.vectors(tokens)[0])
        found = timed("find candidates", took, lambda: s.candidates(q, vector))
        if mode == "best":
            found = timed("rerank", took, lambda: s.rerank(tokens[0], found))
        else:
            order = np.argsort(-(found.words if mode == "words" else found.meaning), kind="stable")
            found = type(found)(found.ids[order], found.scores[order], found.words[order], found.meaning[order])
        results, spelled = [], spelled_out(q)
        for rank, i in enumerate(found.ids[:k].tolist()):
            results.append({
                "title": c.posts.titles[i], "excerpt": excerpt(c.posts.bodies[i], q), "url": f"{address(community)}/q/{c.posts.question_ids[i]}",
                "answers": int(c.answers[i]), "votes": int(c.posts.question_scores[i]), "tags": c.posts.tags[i].split(),
                "tone": TONES[int(c.tone[i].argmax())] if c.tone is not None else None,
                "why": {
                    "matching_words": {spelled.get(t, t): round(v, 2) for t, v in sorted(s.text.explain(q, i).items(), key=lambda x: -x[1]) if v > 0},
                    "words": round(float(found.words[rank]), 2), "meaning": round(float(found.meaning[rank]), 3),
                    # The reranker learned to compare posts, so its score alone means little. Its order of the posts does.
                    "reranker": {"place": 1 + int((found.relevance > found.relevance[rank]).sum()), "of": len(found.relevance)}
                    if rank < len(found.relevance) else None,
                },
            })  # fmt: skip
        # The mood of the discussion is a summary over many posts. It never changes the order of the results.
        mood = None
        if c.tone is not None:
            related = found.ids[:50]
            shares = np.bincount(c.tone[related].argmax(1), minlength=3) / max(1, len(related))
            mood = {"posts": len(related), **{t: round(float(x), 2) for t, x in zip(TONES, shares, strict=True)}}
        return {"results": results, "mood": mood, "took_ms": {k: round(v * 1e3, 1) for k, v in took.items()}}

    @app.get("/api/people")
    def people(
        community: str, q: Question, tags: Annotated[str, Query(max_length=200, description="Separated by spaces")] = "",
        k: Annotated[int, Query(ge=1, le=20)] = 6, newcomers: Annotated[int, Query(ge=0, le=5)] = 1,
    ) -> dict[str, Any]:  # fmt: skip
        c, took = get(community), dict[str, float]()
        vector = models.vectors(models.tokens([q], QUERY_TOKENS))[0]
        similar = c.searcher.candidates(q, vector)
        seeds, weights = similar.ids[: c.people.options.seeds], similar.scores[: c.people.options.seeds]
        ranked = timed("find people", took, lambda: c.people.rank(c.ranker, seeds, weights, tags.split(), k, min(newcomers, k)))
        out = []
        for user, chance in ranked:
            evidence = c.people.evidence(user, seeds)
            out.append({
                "name": c.names.get(user) or f"user{user}", "url": f"{address(community)}/users/{user}", "chance": round(chance, 3),
                "answered_similar": len(evidence),
                "examples": [{"title": c.posts.titles[i], "url": f"{address(community)}/q/{c.posts.question_ids[i]}"} for i in evidence[:2]],
            })  # fmt: skip
        return {"people": out, "took_ms": {k: round(v * 1e3, 1) for k, v in took.items()}}

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(timings.text(), media_type="text/plain; version=0.0.4")

    if page and page.is_dir():
        app.mount("/", StaticFiles(directory=page, html=True))
    return app
