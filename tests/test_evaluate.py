"""The learned ranker of people search, its replay of the past, and the summary of the benchmark."""

import json
from pathlib import Path

import numpy as np
import pytest

from waypost.community import Community, TextStore
from waypost.evaluate import STAGES, measure, summarize, table
from waypost.people import FEATURES
from waypost.people_ranker import Ranker, compare, examples, judge, replay
from waypost.search import Ranking, blend, mix, scaled

N = len(FEATURES)


def community(questions_per_day=2, days=400):
    """Ten members. Member t answers every question with tag t, one day later. Member 0 also answers half of everything."""
    n = questions_per_day * days
    day = np.repeat(np.arange(days, dtype=np.int32), questions_per_day)
    topic = np.arange(n) % 9 + 1
    answers = [(q, int(topic[q]), int(day[q]) + 1) for q in range(n)] + [(q, 100, int(day[q]) + 1) for q in range(0, n, 2)]
    a = np.array(sorted(answers, key=lambda x: x[2]), np.int64)
    texts = lambda items: TextStore("".join(items).encode(), np.cumsum([0, *(len(i) for i in items)]).astype(np.uint64))
    return Community(
        "toy", np.arange(n), np.full(n, 100), np.ones(n, np.int32), day, texts([f"q{t}" for t in topic]), texts(["" for _ in topic]),
        texts([f"tag{t}" for t in topic]), a[:, 0].astype(np.int32), a[:, 1], np.ones(len(a), np.int32), a[:, 2].astype(np.int32), np.zeros((0, 3), np.int32),
    )  # fmt: skip


def same_topic(c):
    def similar(question, before):
        ids = np.arange(question % 9, before, 9)[::-1][:20]
        return ids.astype(np.int64), np.ones(len(ids))

    return similar


def test_replay_knows_nothing_of_the_future():
    c = community()
    months = list(replay(c, same_topic(c), oldest=3, newest=0, per_month=20, seed=0))
    assert len(months) == 3 and all(len(m.questions) == 20 for m in months)
    for m in months:
        assert min(m.questions) >= m.people.questions
        assert all((s < m.people.questions).all() for s, _ in m.similar)
        # User 100 asked every question, so their own answers do not count.
        assert all(truth == {q % 9 + 1} for q, truth in zip(m.questions, m.truth, strict=True))


def test_ranker_learns_who_answers_and_beats_the_most_active():
    c = community()
    past = list(replay(c, same_topic(c), 9, 6, 30, seed=0))
    ranker = Ranker.fit(*examples(past))
    test = list(replay(c, same_topic(c), 3, 0, 30, seed=1))
    result = compare(c, test, ranker)
    first = judge(test, lambda m, i: [u for u, _ in m.people.rank(ranker, *m.similar[i], c.tags[m.questions[i]].split(), 1)], k=1)
    assert first["hit@10"] == 1.0
    assert result["walk and ranker"]["mrr@10"] == 1.0 > result["most active in the last year"]["mrr@10"]
    assert result["gain in hit@10 over most active"]["questions"] == 90
    json.dumps(result)
    assert ranker.predict_proba(examples(test)[0]).shape[1] == 2 and next(iter(ranker.describe().values())) != 0
    assert Ranker.learn(past[:1]).describe() == {f: float(f in ("walk", "knows the tags")) for f in Ranker.learn(past[:1]).describe()}


def test_ranker_agrees_with_scikit_learn_and_survives_saving(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, N)) * np.arange(1, N + 1)
    y = x[:, 2] / 3 + rng.normal(size=500) > 0.5
    ranker = Ranker.fit(x, y)
    reference = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
    assert np.allclose(ranker.predict_proba(x), reference.predict_proba(x), atol=1e-4)
    ranker.save(tmp_path / "people.json")
    assert np.allclose(Ranker.load(tmp_path / "people.json").predict_proba(x), ranker.predict_proba(x), atol=1e-4)


def test_blend_and_mix_order_candidates():
    ids, words, meaning = np.array([5, 6, 7]), np.array([10.0, 0.0, 5.0]), np.array([0.1, 0.9, 0.5])
    assert blend(ids, words, meaning, 0.0).ids.tolist() == [5, 7, 6]
    assert blend(ids, words, meaning, 1.0).ids.tolist() == [6, 7, 5]
    first = blend(ids, words, meaning, 1.0)
    mixed = mix(first, np.array([-3.0, 3.0]), 1.0)
    assert mixed.ids.tolist() == [7, 6, 5]  # Only the first two were read, and the third stays last.
    assert (np.diff(mixed.scores) < 0).all() and mixed.meaning.tolist() == [0.5, 0.9, 0.1]
    assert scaled(np.array([]), 0).tolist() == [] and scaled(np.array([-1.0, -1.0]), -1).tolist() == [0, 0]
    empty = np.zeros(0)
    assert blend(empty.astype(int), empty, empty, 0.5).ids.tolist() == [] and isinstance(first, Ranking)


def test_summary_averages_over_forums(tmp_path):
    for forum, good in (("android", 1.0), ("unix", 0.5)):
        stages = {s: measure([np.array([1, 0] if s == "words" else [0, 1])] * 40, [{0: 1}] * 40) for s in STAGES}
        stages["reranked"]["ndcg@10"] = good
        row = {"forum": forum, "documents": 10, "questions": 40, "lucene_ndcg@10": 0.4, "graph_recall@10": 1.0, "stages": stages}
        (tmp_path / f"{forum}.json").write_text(json.dumps(row))
    summary = summarize(sorted(tmp_path.glob("*.json")))
    assert summary["documents"] == 20 and summary["stages"]["reranked"]["ndcg@10"] == 0.75
    assert summary["stages"]["words"]["ndcg@10"] == pytest.approx(1 / np.log2(3))
    assert summary["meaning_over_words"]["ci95"][0] > 0.3 and summary["meaning_over_words"]["p"] < 0.01
    assert "| android | 10 | 0.400 | 0.631 | 1.000 | 1.000 | 1.000 |" in table(summary) and "**0.750**" in table(summary)


def test_readme_quotes_the_measured_results():
    root = Path(__file__).parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    read = lambda name: json.loads((root / "results" / f"{name}.json").read_text(encoding="utf-8"))
    trained, base, speed, people = (read(n) for n in ("benchmark-trained", "benchmark-base", "speed", "people-evaluation"))
    assert table(trained) in readme
    assert f"whole pipeline | {base['stages']['reranked']['ndcg@10']:.3f} |" in readme
    assert f"| **Whole search** | **{speed['search']['p50_ms']:.0f} ms** | **{speed['search']['p99_ms']:.0f} ms** |" in readme
    ours = [people[c]["walk and ranker"]["hit@10"] for c in ("android", "webmasters", "stats", "travel", "dba")]
    assert "| Walk and ranker | " + " | ".join(f"{x:.1%}" for x in ours) in readme
