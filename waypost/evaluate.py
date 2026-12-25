"""Evaluation of search on the 12 benchmark forums, and the choice of settings on two other communities."""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import benchmark, metrics
from .collection import open_searcher
from .community import Community
from .encoders import QUERY_TOKENS, Models, Tokens
from .engine import THREADS, TextIndex, VectorIndex
from .pairs import groups
from .search import Ranking, Searcher, blend, mix

STAGES = ("words", "meaning", "blend", "reranked")
Relevant = list[dict[int, int]]


def measure(rankings: Iterable[NDArray[np.integer]], relevant: Relevant) -> dict[str, Any]:
    lists = [r.tolist() for r in rankings]
    ndcg = [metrics.ndcg(r, g) for r, g in zip(lists, relevant, strict=True)]
    return {
        "ndcg@10": float(np.mean(ndcg)),
        "mrr@10": float(np.mean([metrics.reciprocal_rank(r, g) for r, g in zip(lists, relevant, strict=True)])),
        "recall@100": float(np.mean([metrics.recall(r, g) for r, g in zip(lists, relevant, strict=True)])),
        "per_query_ndcg": [round(x, 5) for x in ndcg],
    }


def build(documents: list[str], models: Models, progress: Callable[[str], None] = print) -> tuple[Searcher, NDArray[np.float32]]:
    """Indexes a collection. Returns the searcher and the vectors of the documents."""
    start = time.time()
    tokens = models.tokens(documents)
    vectors = models.vectors(tokens)
    progress(f"{len(documents):,} documents embedded in {time.time() - start:.0f} s ({(tokens != 0).sum() / (time.time() - start):,.0f} tokens/s)")
    return Searcher(TextIndex.build(documents), VectorIndex.build(vectors), tokens, models), vectors


def run(
    s: Searcher, questions: list[str], excluded: list[set[int]] | None = None
) -> tuple[Tokens, list[dict[str, NDArray[np.int64]]], list[Ranking]]:
    """Rankings of every stage for each question."""
    tokens = s.models.tokens(questions, QUERY_TOKENS)
    vectors = s.models.vectors(tokens)
    words, meaning = s.text.search(questions, 101), s.vectors.scan(vectors, 101)
    results, firsts = [], []
    for i, question in enumerate(questions):
        drop = excluded[i] if excluded else set()
        keep = lambda ids, drop=drop: np.array([d for d in ids.tolist() if d not in drop], np.int64)[:100]
        first = s.candidates(question, vectors[i])
        if drop:
            mask = ~np.isin(first.ids, list(drop))
            first = Ranking(first.ids[mask], first.scores[mask], first.words[mask], first.meaning[mask])
        firsts.append(first)
        results.append({
            "words": keep(words.ids[i, : words.counts[i]]), "meaning": keep(meaning.ids[i, : meaning.counts[i]]), "blend": first.ids[:100],
        })  # fmt: skip
    return tokens, results, firsts


def evaluate_forum(name: str, data: Path, models: Models, vectors_to: Path | None = None) -> dict[str, Any]:
    """All stages on one benchmark forum."""
    forum = benchmark.load(data / "benchmark", name)
    s, vectors = build(forum.documents, models)
    if vectors_to:
        vectors_to.mkdir(parents=True, exist_ok=True)
        np.save(vectors_to / f"{name}.npy", vectors.astype(np.float16))
    start = time.time()
    tokens, results, firsts = run(s, forum.queries)
    opinions = models.relevances(tokens, [s.tokens[f.ids[: s.blend.reread]] for f in firsts])
    for result, first, opinion in zip(results, firsts, opinions, strict=True):
        result["reranked"] = mix(first, opinion, s.blend.reranker).ids[:100]
    print(f"{len(forum.queries):,} questions answered in {time.time() - start:.0f} s")
    queries = models.vectors(tokens)
    exact, graph = s.vectors.scan(queries, 10), s.vectors.search(queries, 10, 100)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact.ids.tolist(), graph.ids.tolist(), strict=True)])
    return {
        "forum": name, "documents": len(forum.documents), "questions": len(forum.queries), "lucene_ndcg@10": benchmark.LUCENE_BM25[name],
        "graph_recall@10": float(recall), "blend": asdict(s.blend),
        "stages": {stage: measure((r[stage] for r in results), forum.relevant) for stage in STAGES},
    }  # fmt: skip


def summarize(files: list[Path]) -> dict[str, Any]:
    """Averages over forums, as BEIR reports them, and tests of each stage against the one before and of all against BM25."""
    forums = sorted((json.loads(f.read_text(encoding="utf-8")) for f in files), key=lambda r: r["forum"])
    summary: dict[str, Any] = {
        "forums": len(forums),
        "documents": sum(f["documents"] for f in forums),
        "questions": sum(f["questions"] for f in forums),
    }
    summary["lucene_ndcg@10"] = float(np.mean([f["lucene_ndcg@10"] for f in forums]))
    summary["graph_recall@10"] = float(np.mean([f["graph_recall@10"] for f in forums]))
    summary["stages"] = {s: {m: float(np.mean([f["stages"][s][m] for f in forums])) for m in ("ndcg@10", "mrr@10", "recall@100")} for s in STAGES}
    pooled = {s: np.concatenate([f["stages"][s]["per_query_ndcg"] for f in forums]) for s in STAGES}
    for before, after in [*itertools.pairwise(STAGES), (STAGES[0], STAGES[-1])]:
        low, high, p = metrics.paired_bootstrap(pooled[before], pooled[after])
        summary[f"{after}_over_{before}"] = {"gain": float((pooled[after] - pooled[before]).mean()), "ci95": [low, high], "p": p}
    summary["by_forum"] = {
        f["forum"]: {"documents": f["documents"], "questions": f["questions"], "lucene": f["lucene_ndcg@10"]}
        | {s: round(f["stages"][s]["ndcg@10"], 4) for s in STAGES}
        for f in forums
    }  # fmt: skip
    return summary


def table(summary: dict[str, Any]) -> str:
    rows = [
        f"| {n} | {r['documents']:,} | {r['lucene']:.3f} | " + " | ".join(f"{r[s]:.3f}" for s in STAGES) + " |"
        for n, r in summary["by_forum"].items()
    ]
    means = " | ".join(f"**{summary['stages'][s]['ndcg@10']:.3f}**" for s in STAGES)
    average = f"| **Average** | {summary['documents']:,} | {summary['lucene_ndcg@10']:.3f} | {means}"
    header = "| Forum | Posts | Lucene BM25 | Waypost BM25 | Vectors | Blend | Reranked |\n|---|---:|---:|---:|---:|---:|---:|"
    return "\n".join([header, *rows, average + " |"])


def tune(folders: list[Path], models: Models, questions: int = 600) -> dict[str, Any]:
    """Tries settings of the blend on indexed communities outside the benchmark. A question may not find itself."""
    prepared: list[tuple[Searcher, Tokens, list[Ranking], Relevant]] = []
    for folder in folders:
        c = Community.open(folder)
        s = open_searcher(folder, models)
        group = groups(c)
        chosen = np.sort(np.random.default_rng(0).permutation(np.unique(c.duplicates()[:, 0]))[:questions]).tolist()
        members: dict[int, list[int]] = {}
        for i, g in enumerate(group.tolist()):
            members.setdefault(g, []).append(i)
        tokens, _, firsts = run(s, [c.titles[q] for q in chosen], [{q} for q in chosen])
        prepared.append((s, tokens, firsts, [{d: 1 for d in members[group[q]] if d != q} for q in chosen]))

    def average(rankings: list[list[Ranking]]) -> float:
        return float(np.mean([measure((r.ids for r in rs), p[3])["ndcg@10"] for rs, p in zip(rankings, prepared, strict=True)]))

    def reblend(share: float) -> list[list[Ranking]]:
        return [[blend(f.ids, f.words, f.meaning, share) for f in firsts] for _, _, firsts, _ in prepared]

    first = {share: average(reblend(share)) for share in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
    meaning = max(first, key=lambda share: first[share])
    best = reblend(meaning)
    # The reranker reads the 100 best candidates once. Smaller depths reuse its scores.
    opinions = [s.models.relevances(tokens, [s.tokens[r.ids[:100]] for r in rs]) for (s, tokens, _, _), rs in zip(prepared, best, strict=True)]
    second = {
        (depth, share): average([[mix(r, o[:depth], share) for r, o in zip(rs, os, strict=True)] for rs, os in zip(best, opinions, strict=True)])
        for depth in (10, 20, 30, 50, 100)
        for share in (0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0)
    }
    return {
        "communities": [f.name for f in folders], "questions": questions,
        "ndcg@10_by_share_of_meaning": {f"{k:g}": round(v, 4) for k, v in first.items()},
        "ndcg@10_by_depth_and_share_of_reranker": {f"{d}, {k:g}": round(v, 4) for (d, k), v in second.items()},
    }  # fmt: skip


def speed(documents: list[str], vectors: NDArray[np.floating], questions: list[str], models: Models) -> dict[str, Any]:
    """Latency of each stage for one request at a time, over all forums in one index."""
    start = time.time()
    text = TextIndex.build(documents)
    text_seconds, start = time.time() - start, time.time()
    graph = VectorIndex.build(vectors.astype(np.float32))
    graph_seconds = time.time() - start
    s = Searcher(text, graph, models.tokens(documents), models)
    tokens = models.tokens(questions, QUERY_TOKENS)
    encoded = models.vectors(tokens)

    def timed(call: Callable[[int], Any]) -> dict[str, float]:
        for i in range(min(50, len(questions))):
            call(i)
        times = np.empty(len(questions))
        for i in range(len(questions)):
            begin = time.perf_counter()
            call(i)
            times[i] = time.perf_counter() - begin
        return {"p50_ms": round(float(np.quantile(times, 0.5)) * 1e3, 3), "p99_ms": round(float(np.quantile(times, 0.99)) * 1e3, 3)}

    exact, found = graph.scan(encoded, 10), graph.search(encoded, 10, 100)
    return {
        "documents": len(documents), "questions": len(questions), "threads": THREADS,
        "text_index": {**text.stats(), "build_seconds": round(text_seconds, 1)},
        "vector_index": {**graph.stats(), "build_seconds": round(graph_seconds, 1)},
        "graph_recall@10": float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact.ids.tolist(), found.ids.tolist(), strict=True)])),
        "bm25": timed(lambda i: text.search([questions[i]], 10, threads=1)),
        "bm25_exhaustive": timed(lambda i: text.search([questions[i]], 10, exhaustive=True, threads=1)),
        "graph": timed(lambda i: graph.search(encoded[i : i + 1], 10, 100, 1)),
        "scan": timed(lambda i: graph.scan(encoded[i : i + 1], 10, threads=1)),
        "embed_question": timed(lambda i: models.vectors(tokens[i : i + 1])),
        "search_without_reranker": timed(lambda i: s.search(questions[i], rerank=False)),
        "search": timed(lambda i: s.search(questions[i])),
    }  # fmt: skip
