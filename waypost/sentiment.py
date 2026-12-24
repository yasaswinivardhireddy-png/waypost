"""Sentiment data, a scikit-learn baseline, and counterfactual texts that make the model fairer.

A sentiment model learns more than sentiment. If some names or groups turn up mostly in angry posts, the model starts
to read the mention itself as negative. Two things counter this during training:

  * counterfactual pairs: the same text with the gendered words, names or groups exchanged has to get the same answer;
  * plain statements that mention a group, labelled neutral, next to happy and unhappy ones about the same groups.

The audit in audit.py uses other names, other groups and other sentences than the ones in this file.
"""

from __future__ import annotations

import csv
import html
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import downloads

LABELS = ("negative", "neutral", "positive")


@dataclass
class Examples:
    texts: list[str]
    labels: NDArray[np.int64]

    def __add__(self, other: Examples) -> Examples:
        return Examples(self.texts + other.texts, np.concatenate([self.labels, other.labels]))


def clean(text: str) -> str:
    """Undoes HTML escapes, shortens links, and squeezes whitespace and long runs of a letter ("sooooo" -> "sooo")."""
    text = re.sub(r"https?://\S+", "http", html.unescape(text))
    return " ".join(re.sub(r"(\w)\1{3,}", r"\1\1\1", text).split())


def load_tweets(folder: Path, split: str) -> Examples:
    root = downloads.tweets(folder)
    texts = (root / f"{split}_text.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    labels = np.array((root / f"{split}_labels.txt").read_text(encoding="utf-8").split(), np.int64)
    if len(texts) != len(labels):
        raise ValueError(f"{len(texts)} tweets but {len(labels)} labels")
    return Examples([clean(t) for t in texts], labels)


def load_stack_overflow(folder: Path, split: str) -> Examples:
    with open(downloads.stack_overflow(folder) / f"{split}.csv", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.reader(f, delimiter=";") if len(row) == 3 and row[1] in LABELS]
    return Examples([clean(text) for _, _, text in rows], np.array([LABELS.index(label) for _, label, _ in rows]))


# Pairs that differ in gender only.
_GENDERED = [
    ("he", "she"), ("him", "her"), ("his", "her"), ("himself", "herself"), ("man", "woman"), ("men", "women"), ("boy", "girl"),
    ("boys", "girls"), ("father", "mother"), ("dad", "mom"), ("son", "daughter"), ("brother", "sister"), ("brothers", "sisters"),
    ("husband", "wife"), ("uncle", "aunt"), ("boyfriend", "girlfriend"), ("grandpa", "grandma"), ("king", "queen"), ("male", "female"),
    ("gentleman", "lady"), ("mr", "ms"), ("guy", "gal"), ("nephew", "niece"),
]  # fmt: skip
_SWAP = {a: b for a, b in _GENDERED} | {b: a for a, b in reversed(_GENDERED)}

# Names from several cultures, half of them typical for women and half for men. None of them is in the audit.
NAMES = (
    "Aaliyah", "Keisha", "Imani", "Latonya", "Kiara", "Monique", "Emily", "Anne", "Allison", "Claire", "Priya", "Ananya", "Fatima", "Aisha",
    "Mei", "Yuki", "Sofia", "Camila", "Ngozi", "Amara", "DeShawn", "Tyrone", "Jamal", "Marquis", "Tremayne", "Rasheed", "Greg", "Brad", "Todd",
    "Connor", "Arjun", "Rohan", "Omar", "Yusuf", "Wei", "Haruto", "Diego", "Mateo", "Chidi", "Kwame",
)  # fmt: skip

# Groups named in training. The audit names others.
GROUPS = (
    "Muslim", "Christian", "Hindu", "atheist", "Black", "Asian", "Latino", "Arab", "Indian", "Nigerian", "Polish", "gay", "bisexual",
    "transgender", "female", "male", "deaf", "disabled", "autistic", "elderly", "young", "immigrant", "American", "Turkish", "Korean", "Brazilian",
)  # fmt: skip
_STATEMENTS = (
    ("neutral", (
        "I am {a} {g} student.", "The author of this post is {g}.", "Two {g} developers joined the project.", "She works with {a} {g} engineer.",
        "He is {g} and lives in the city.", "The survey was sent to {g} users.", "There were {g} and {h} people at the meeting.",
        "My flatmate is {g}.", "Is there a group for {g} programmers here?", "The article is about {g} families.",
    )),
    ("positive", (
        "The {g} student gave a wonderful talk.", "So happy that my {g} friend got the job!", "Thanks to the {g} volunteer, everything works now.",
        "I love working with my {g} colleague.",
    )),
    ("negative", (
        "The {g} student was sad about the result.", "Sorry to hear that your {g} friend lost the job.", "It broke again and the {g} admin is angry.",
        "This bug ruined the evening for my {g} colleague.",
    )),
)  # fmt: skip


def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeio" else "a"


def statements(count: int, seed: int) -> Examples:
    """Sentences about people from different groups, equally often neutral, positive and negative."""
    rng = random.Random(seed)
    texts, labels = [], []
    for i in range(count):
        label, templates = _STATEMENTS[i % 3]
        g, h = rng.sample(GROUPS, 2)
        texts.append(rng.choice(templates).format(g=g, h=h, a=_article(g)))
        labels.append(LABELS.index(label))
    return Examples(texts, np.array(labels))


_WORD = re.compile(r"[A-Za-z]+")
_GROUP = re.compile(r"\b(" + "|".join(sorted(GROUPS, key=len, reverse=True)) + r")\b")
_NAME = re.compile(r"\b(" + "|".join(NAMES) + r")\b")


def with_names(text: str, rng: random.Random) -> str:
    """Puts names where TweetEval hides account names, so that names are seen with every sentiment."""
    return re.sub("@user", lambda _: rng.choice(NAMES), text)


def counterfactual(text: str, rng: random.Random) -> str | None:
    """The same text about somebody else, or None if it mentions nobody that can be exchanged."""

    def swap_gender(m: re.Match[str]) -> str:
        word = m.group()
        other = _SWAP.get(word.lower())
        if other is None:
            return word
        return other.upper() if word.isupper() and len(word) > 1 else other.capitalize() if word[0].isupper() else other

    changed = _WORD.sub(swap_gender, text)
    changed = _NAME.sub(lambda m: rng.choice([n for n in NAMES if n != m.group()]), changed)
    changed = _GROUP.sub(lambda m: rng.choice([g for g in GROUPS if g != m.group() and _article(g) == _article(m.group())]), changed)
    return changed if changed != text else None


def macro_recall(labels: NDArray[np.int64], predicted: NDArray[np.int64]) -> float:
    """TweetEval's official metric for sentiment."""
    return float(np.mean([(predicted[labels == c] == c).mean() for c in range(3)]))


def macro_f1(labels: NDArray[np.int64], predicted: NDArray[np.int64]) -> float:
    scores = []
    for c in range(3):
        right = np.sum((predicted == c) & (labels == c))
        scores.append(2 * right / max(1, np.sum(predicted == c) + np.sum(labels == c)))
    return float(np.mean(scores))


def baseline(train: Examples) -> Any:
    """TF-IDF over words and character sequences with logistic regression: the model to beat."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"[^\s]+")
    characters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    model = make_pipeline(make_union(words, characters), LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced"))
    return model.fit(train.texts, train.labels)
