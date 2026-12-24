"""CQADupStack: the 12-forum duplicate-question benchmark, part of BEIR (Hoogeveen et al. 2015, Thakur et al. 2021)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

FORUMS = ("android", "english", "gaming", "gis", "mathematica", "physics", "programmers", "stats", "tex", "unix", "webmasters", "wordpress")
_URL = "https://huggingface.co/datasets/mteb/cqadupstack-{forum}/resolve/main/{file}"
_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")

# nDCG@10 of BM25 in Lucene, from Anserini's published BEIR results (one field, k1 = 0.9, b = 0.4).
LUCENE_BM25 = dict(android=0.3801, english=0.3453, gaming=0.4822, gis=0.2901, mathematica=0.2015, physics=0.3214, programmers=0.2802,
                   stats=0.2711, tex=0.2244, unix=0.2749, webmasters=0.3059, wordpress=0.2483)  # fmt: skip


@dataclass
class Forum:
    name: str
    documents: list[str]  # Title and body.
    queries: list[str]
    relevant: list[dict[int, int]]  # For each query: document position -> grade.


def download(folder: Path, forum: str) -> None:
    for file in _FILES:
        path = folder / forum / file
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            response = httpx.get(_URL.format(forum=forum, file=file), follow_redirects=True, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)


def _lines(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def titles(folder: Path, forum: str) -> tuple[list[str], list[str]]:
    """Titles of all documents, and all queries."""
    download(folder, forum)
    return [r["title"] for r in _lines(folder / forum / "corpus.jsonl")], [r["text"] for r in _lines(folder / forum / "queries.jsonl")]


def load(folder: Path, forum: str) -> Forum:
    download(folder, forum)
    root = folder / forum
    rows = _lines(root / "corpus.jsonl")
    position = {row["_id"]: i for i, row in enumerate(rows)}
    grades: dict[str, dict[int, int]] = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            query, document, grade = line.split("\t")
            grades.setdefault(query, {})[position[document]] = int(grade)
    queries = [q for q in _lines(root / "queries.jsonl") if q["_id"] in grades]
    return Forum(forum, [f"{r['title']} {r['text']}".strip() for r in rows], [q["text"] for q in queries], [grades[q["_id"]] for q in queries])
