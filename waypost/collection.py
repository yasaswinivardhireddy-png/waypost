"""Builds everything that the server needs for one community, and loads it again."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .community import Community, prepare, user_names
from .encoders import Models
from .engine import TextIndex, VectorIndex
from .people import People
from .people_ranker import Ranker, replay, similar_questions
from .search import Searcher


@dataclass
class Collection:
    """A searchable community."""

    posts: Community
    searcher: Searcher
    tone: NDArray[np.float32] | None  # P(negative), P(neutral), P(positive) of each question, if the index has them.
    answers: NDArray[np.int64]  # Answers per question.
    people: People
    ranker: Ranker
    names: dict[int, str]


def build(dump: Path, folder: Path, models: Models, tone: bool = True, progress: Callable[[str], None] = print) -> None:
    """Reads the XML dump of a community and writes its index. Search and people search work without the tone."""
    start = time.time()
    if not (folder / "arrays.npz").exists():
        prepare(dump, folder)
    posts = Community.open(folder)
    documents = [posts.document(i) for i in range(len(posts.titles))]
    progress(f"{folder.name}: {len(documents):,} questions, {len(posts.answer_questions):,} answers read in {time.time() - start:.0f} s")
    TextIndex.build(documents).save(folder / "text.idx")
    tokens = models.tokens(documents)
    np.save(folder / "tokens.npy", tokens)
    start = time.time()
    VectorIndex.build(models.vectors(tokens)).save(folder / "vectors.idx")
    progress(f"{folder.name}: embedded in {time.time() - start:.0f} s")
    if tone:
        start = time.time()
        np.save(folder / "tone.npy", models.tone(tokens))
        progress(f"{folder.name}: tone read in {time.time() - start:.0f} s")
    start = time.time()
    months = list(replay(posts, similar_questions(posts, open_searcher(folder, models)), 12, 0, 150, seed=0))
    Ranker.learn(months).save(folder / "people.json")
    progress(f"{folder.name}: learned who answers in {time.time() - start:.0f} s")
    names = user_names(dump, {int(u) for u in posts.answer_users if u >= 0})
    (folder / "names.json").write_text(json.dumps({u: name for u, (name, _) in names.items()}, ensure_ascii=False), encoding="utf-8")


def open_searcher(folder: Path, models: Models) -> Searcher:
    tokens = np.load(folder / "tokens.npy", mmap_mode="r")
    return Searcher(TextIndex.load(folder / "text.idx"), VectorIndex.load(folder / "vectors.idx"), tokens, models)


def open_collection(folder: Path, models: Models) -> Collection:
    posts = Community.open(folder)
    searcher = open_searcher(folder, models)
    names = json.loads((folder / "names.json").read_text(encoding="utf-8"))
    return Collection(
        posts=posts,
        searcher=searcher,
        tone=np.load(folder / "tone.npy") if (folder / "tone.npy").exists() else None,
        answers=np.bincount(posts.answer_questions, minlength=len(posts.titles)),
        people=People(posts),
        ranker=Ranker.load(folder / "people.json"),
        names={int(k): v for k, v in names.items()},
    )
