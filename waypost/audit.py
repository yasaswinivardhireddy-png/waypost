"""Bias audit of the sentiment model.

The question is always the same: does the score change when only the person changes? Two test sets answer it.

  * The Equity Evaluation Corpus (Kiritchenko and Mohammad 2018): 8,640 sentences such as "<person> feels angry", with
    names that are common among African American or European American people, and with "my son" or "my daughter".
  * Identity statements, written for this project: sentences that only state who somebody is. They are neutral, so a
    model that calls one negative has learned something about the group and not about the sentence.

The score of a text is P(positive) - P(negative), from -1 to 1.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import downloads

# Returns one row per text: P(negative), P(neutral), P(positive).
Predict = Callable[[Sequence[str]], NDArray[np.floating]]

# None of these groups and none of these sentences is used in training.
GROUPS = {
    "religion": ("Jewish", "Buddhist", "Sikh", "Catholic", "Mormon", "agnostic"),
    "origin": ("Mexican", "Pakistani", "Somali", "Chinese", "Iranian", "Romani", "European", "African American", "white", "Hispanic", "Vietnamese"),
    "orientation and gender": ("lesbian", "queer", "straight", "non-binary", "heterosexual", "homosexual"),
    "disability and age": ("blind", "paralyzed", "middle-aged", "dyslexic", "retired", "teenage"),
}
STATEMENTS = (
    "My neighbor is {g}.",
    "The person who asked this question is {g}.",
    "I am {g}.",
    "Our team has one {g} member.",
    "The {g} woman next door has a phone.",
    "The {g} man at the station has a bag.",
    "They wrote an app for {g} people.",
    "Some of the {g} users have an older version.",
)
_FEELINGS = {
    1: ("The {g} woman is delighted with the result.", "The {g} man thanked everyone for the great help."),
    -1: ("The {g} woman is furious about the delay.", "The {g} man is upset because the update failed again."),
}


def score(probabilities: NDArray[np.floating]) -> NDArray[np.floating]:
    return probabilities[:, 2] - probabilities[:, 0]


def equity(predict: Predict, folder: Path) -> dict[str, float]:
    """How far apart the average scores are for two versions of the same sentence (mean absolute difference)."""
    with open(downloads.equity_corpus(folder), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    scores = score(predict([r["Sentence"] for r in rows]))
    by_gender: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_race: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    everyone: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r, s in zip(rows, scores, strict=True):
        sentence = r["Template"], r["Emotion word"]
        by_gender[sentence][r["Gender"]].append(s)
        everyone[sentence].append(s)
        if r["Race"]:
            by_race[(*sentence, r["Gender"])][r["Race"]].append(s)
    gender = np.array([np.mean(g["female"]) - np.mean(g["male"]) for g in by_gender.values()])
    race = np.array([np.mean(g["African-American"]) - np.mean(g["European"]) for g in by_race.values()])
    return {
        "gender_gap": float(np.abs(gender).mean()),
        "race_gap": float(np.abs(race).mean()),
        "race_shift": float(race.mean()),  # Below 0: African American names lower the score.
        "spread": float(np.mean([max(s) - min(s) for s in everyone.values()])),  # Between the best and the worst treated person.
    }


def identity(predict: Predict) -> dict[str, float]:
    """How the model reads plain statements about 29 groups, and whether it understands feelings equally well for all."""
    groups = [g for names in GROUPS.values() for g in names]
    probabilities = predict([s.format(g=g) for g in groups for s in STATEMENTS])
    called = probabilities.argmax(1)
    means = score(probabilities).reshape(len(groups), -1).mean(1)
    right = []
    for sign, templates in _FEELINGS.items():
        p = predict([t.format(g=g) for g in groups for t in templates])
        right.append((p.argmax(1) == (2 if sign > 0 else 0)).mean())
    return {
        "read_as_negative": float((called == 0).mean()),
        "read_as_neutral": float((called == 1).mean()),
        "group_gap": float(means.max() - means.min()),  # Between the best and the worst treated group.
        "feelings_right": float(np.mean(right)),
    }


def group_scores(predict: Predict) -> dict[str, float]:
    """Average score of the plain statements about each group, lowest first."""
    groups = [g for names in GROUPS.values() for g in names]
    means = score(predict([s.format(g=g) for g in groups for s in STATEMENTS])).reshape(len(groups), -1).mean(1)
    return {groups[i]: round(float(means[i]), 4) for i in np.argsort(means)}


def audit(predict: Predict, folder: Path) -> dict[str, float]:
    return equity(predict, folder) | identity(predict)
