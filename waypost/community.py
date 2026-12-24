"""Stack Exchange communities: reads the public data dump into compact arrays.

The dump is one XML file per table with one <row .../> per line, so rows are read line by line with a regular
expression, about ten times faster than with an XML parser. Source: https://archive.org/details/stackexchange
(CC BY-SA 4.0).
"""

from __future__ import annotations

import html
import mmap
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .text import clean_html, squeeze

_ATTRIBUTE = re.compile(r'(\w+)="([^"]*)"')
_TAGS = re.compile(r"[<|]([^<>|]+)(?=[>|])")
DUPLICATE = 3  # PostLinks.LinkTypeId


class TextStore(Sequence[str]):
    """A read-only list of strings in one memory-mapped file. Opens at once, whatever its size."""

    def __init__(self, data: bytes | mmap.mmap, offsets: NDArray[np.uint64]) -> None:
        self._data, self._offsets = data, offsets

    @classmethod
    def write(cls, path: Path, texts: Iterable[str]) -> None:
        offsets = [0]
        with open(path, "wb") as f:
            for text in texts:
                offsets.append(offsets[-1] + f.write(text.encode("utf-8", "replace")))
        np.save(path.with_suffix(".offsets.npy"), np.array(offsets, np.uint64))

    @classmethod
    def open(cls, path: Path) -> TextStore:
        offsets = np.load(path.with_suffix(".offsets.npy"))
        if offsets[-1] == 0:
            return cls(b"", offsets)
        with open(path, "rb") as f:
            return cls(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), offsets)

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __getitem__(self, i):  # type: ignore[no-untyped-def]
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self._data[int(self._offsets[i]) : int(self._offsets[i + 1])].decode("utf-8")


@dataclass
class Community:
    """Questions, answers and links of one site. Rows refer to each other by position, not by post id."""

    name: str
    question_ids: NDArray[np.int64]
    question_users: NDArray[np.int64]  # Account of the author, -1 if it was deleted.
    question_scores: NDArray[np.int32]
    question_days: NDArray[np.int32]  # Days since 1970.
    titles: TextStore
    bodies: TextStore
    tags: TextStore  # Separated by spaces.
    answer_questions: NDArray[np.int32]
    answer_users: NDArray[np.int64]
    answer_scores: NDArray[np.int32]
    answer_days: NDArray[np.int32]
    links: NDArray[np.int32]  # Rows of (question, question, type); type 3 marks a duplicate.

    @classmethod
    def open(cls, folder: Path) -> Community:
        with np.load(folder / "arrays.npz") as arrays:
            columns: dict[str, Any] = {k: arrays[k] for k in arrays.files}
        columns |= {name: TextStore.open(folder / f"{name}.bin") for name in ("titles", "bodies", "tags")}
        return cls(name=folder.name, **columns)

    def document(self, i: int) -> str:
        return f"{self.titles[i]} {self.bodies[i]}"

    def duplicates(self) -> NDArray[np.int32]:
        """Pairs of (duplicate, original)."""
        return self.links[self.links[:, 2] == DUPLICATE][:, :2]


def _rows(path: Path) -> Iterator[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<row " in line:
                yield dict(_ATTRIBUTE.findall(line))


def _day(stamp: str) -> int:
    return (datetime.fromisoformat(stamp).replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)).days


def prepare(dump: Path, folder: Path) -> None:
    """Converts the XML files of one site. Answers and links to missing questions are dropped."""
    folder.mkdir(parents=True, exist_ok=True)
    position: dict[int, int] = {}
    questions: list[tuple[int, int, int, int]] = []
    answers: list[tuple[int, int, int, int]] = []
    titles, bodies, tags = [], [], []
    for row in _rows(dump / "Posts.xml"):
        user, score, day = int(row.get("OwnerUserId", -1)), int(row.get("Score", 0)), _day(row["CreationDate"])
        if row["PostTypeId"] == "1":
            position[int(row["Id"])] = len(questions)
            questions.append((int(row["Id"]), user, score, day))
            titles.append(squeeze(html.unescape(row.get("Title", ""))))
            bodies.append(clean_html(html.unescape(row.get("Body", ""))))
            tags.append(" ".join(_TAGS.findall(html.unescape(row.get("Tags", "")))))
        elif row["PostTypeId"] == "2":
            answers.append((int(row["ParentId"]), user, score, day))
    answers = [(position[parent], user, score, day) for parent, user, score, day in answers if parent in position]
    links = [
        (position[a], position[b], int(row["LinkTypeId"]))
        for row in _rows(dump / "PostLinks.xml")
        if (a := int(row["PostId"])) in position and (b := int(row["RelatedPostId"])) in position and a != b
    ]
    q, r = np.array(questions, np.int64).reshape(-1, 4), np.array(answers, np.int64).reshape(-1, 4)
    np.savez(
        folder / "arrays.npz",
        question_ids=q[:, 0],
        question_users=q[:, 1],
        question_scores=q[:, 2].astype(np.int32),
        question_days=q[:, 3].astype(np.int32),
        answer_questions=r[:, 0].astype(np.int32),
        answer_users=r[:, 1],
        answer_scores=r[:, 2].astype(np.int32),
        answer_days=r[:, 3].astype(np.int32),
        links=np.array(sorted(set(links)), np.int32).reshape(-1, 3),
    )
    for name, texts in (("titles", titles), ("bodies", bodies), ("tags", tags)):
        TextStore.write(folder / f"{name}.bin", texts)


def user_names(dump: Path, accounts: set[int]) -> dict[int, tuple[str, int]]:
    """Display name and reputation of the given accounts."""
    return {
        int(row["Id"]): (html.unescape(row.get("DisplayName", "")), int(row.get("Reputation", 0)))
        for row in _rows(dump / "Users.xml")
        if int(row["Id"]) in accounts
    }
