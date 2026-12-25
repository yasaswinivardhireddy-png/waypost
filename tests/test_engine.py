"""The engine against independent references: Hugging Face's tokenizer, BM25 written out by hand, and brute force."""

import math
import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from waypost.engine import EngineError, Graph, TextIndex, Tokenizer, VectorIndex, analyze

WORDS = ["android", "battery", "drain", "root", "wifi", "keeps", "dropping", "screen", "the", "how", "update", "phone", "naïve", "中文", "node.js"]
texts = st.lists(st.lists(st.sampled_from(WORDS), max_size=30).map(" ".join), min_size=1, max_size=60)


@pytest.fixture(scope="module")
def vocabulary(tmp_path_factory):
    pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", *"abcdefghijklmnopqrstuvwxyz0123456789.,!?#'-", "中"]
    pieces += [f"##{c}" for c in "abcdefghijklmnopqrstuvwxyz0123456789"] + [
        "phone",
        "bat",
        "##tery",
        "##ter",
        "##ry",
        "un",
        "##able",
        "café",
        "cafe",
        "##ing",
    ]
    path = tmp_path_factory.mktemp("vocabulary") / "vocab.txt"
    path.write_text("\n".join(pieces) + "\n", encoding="utf-8")
    return path


@settings(max_examples=300, deadline=None)
@given(text=st.text(alphabet=st.one_of(st.characters(codec="utf-8"), st.sampled_from("abcterypnu .,#'中é\t")), max_size=60))
def test_tokenizer_agrees_with_hugging_face(vocabulary, text):
    from tokenizers import Tokenizer as Reference
    from tokenizers import models, normalizers, pre_tokenizers

    pieces = vocabulary.read_text(encoding="utf-8").split("\n")[:-1]
    reference = Reference(models.WordPiece({p: i for i, p in enumerate(pieces)}, unk_token="[UNK]", max_input_chars_per_word=100))
    reference.normalizer, reference.pre_tokenizer = normalizers.BertNormalizer(lowercase=True), pre_tokenizers.BertPreTokenizer()
    ids, lengths = Tokenizer(vocabulary).encode([text], 300)
    assert ids[0, : lengths[0]].tolist() == reference.encode(text, add_special_tokens=False).ids


def test_tokenizer_stops_at_the_limit_and_pads(vocabulary):
    ids, lengths = Tokenizer(vocabulary).encode(["phone " * 9, "", "phone"], 4)
    assert lengths.tolist() == [4, 0, 1]
    assert (ids[1] == 0).all() and (ids[2, 1:] == 0).all()


def test_analyzer_normalizes_text():
    assert analyze("The Android's batteries are DRAINING!") == ["android", "batteri", "drain"]
    assert analyze("") == []
    assert len(analyze("word " * 5000)) == 5000  # Longer than the first output buffer.


@settings(max_examples=80, deadline=None)
@given(documents=texts, query=st.lists(st.sampled_from(WORDS), max_size=6).map(" ".join), k=st.integers(1, 20))
def test_bm25_matches_its_formula(documents, query, k):
    k1, b = 0.9, 0.4
    terms = [analyze(d) for d in documents]
    average = sum(map(len, terms)) / len(terms) or 1
    expected = []
    for i, words in enumerate(terms):
        score = 0.0
        for t in analyze(query):
            df, tf = sum(t in w for w in terms), words.count(t)
            score += math.log(1 + (len(terms) - df + 0.5) / (df + 0.5)) * tf / (tf + k1 * (1 - b + b * len(words) / average))
        if score > 0:
            expected.append((i, score))
    index = TextIndex.build(documents, k1, b, threads=2)
    for found in (index.search([query], k), index.search([query], k, exhaustive=True)):
        n = found.counts[0]
        assert n == min(k, len(expected))
        assert np.allclose(found.scores[0, :n], sorted((s for _, s in expected), reverse=True)[:n], atol=1e-3)
        assert np.allclose(found.scores[0, :n], [dict(expected)[int(i)] for i in found.ids[0, :n]], atol=1e-3)


def test_search_can_be_limited_to_a_range():
    index = TextIndex.build([f"phone number{i}" for i in range(5000)])
    found = index.search(["phone"], 10, low=4000, high=4005)
    assert sorted(found.ids[0, : found.counts[0]]) == list(range(4000, 4005))


def test_index_survives_saving(tmp_path):
    rng = random.Random(0)
    index = TextIndex.build([" ".join(rng.choices(WORDS, k=20)) for _ in range(3000)])
    index.save(tmp_path / "ünïcode.idx")
    loaded = TextIndex.load(tmp_path / "ünïcode.idx")
    a, b = index.search(["wifi keeps dropping"], 10), loaded.search(["wifi keeps dropping"], 10)
    assert (a.ids == b.ids).all() and (a.scores == b.scores).all() and index.stats() == loaded.stats()
    (tmp_path / "bad.idx").write_bytes(b"not an index at all")
    with pytest.raises(EngineError, match="not a Waypost file"):
        TextIndex.load(tmp_path / "bad.idx")
    with pytest.raises(EngineError, match="cannot read"):
        TextIndex.load(tmp_path / "missing.idx")


def test_explanations_add_up_to_the_score():
    index = TextIndex.build(["battery drain after update", "battery", "screen update"])
    found = index.search(["battery update drain"], 1)
    parts = index.explain("battery update drain", int(found.ids[0, 0]))
    assert set(parts) == {"batteri", "updat", "drain"}
    assert sum(parts.values()) == pytest.approx(found.scores[0, 0], abs=1e-3)


def unit_vectors(n, dimensions, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dimensions)) + rng.standard_normal((20, dimensions))[rng.integers(20, size=n)]
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_vector_search_finds_almost_all_true_neighbors(tmp_path):
    x, q = np.split(unit_vectors(4100, 64, 0), [4000])
    index = VectorIndex.build(x)
    index.save(tmp_path / "v.idx")
    overlap = lambda a, b: np.mean([len(set(i) & set(j)) / 10 for i, j in zip(a.tolist(), b.tolist(), strict=True)])
    exact, scanned = np.argsort(-(q @ x.T), axis=1)[:, :10], index.scan(q, 10).ids
    assert overlap(scanned, exact) > 0.9  # Rounding to int8 reorders near ties.
    for loaded in (index, VectorIndex.load(tmp_path / "v.idx")):
        assert overlap(loaded.search(q, 10, 100).ids, scanned) > 0.97
    assert np.allclose(index.score(q[0], np.arange(50, dtype=np.uint32)), x[:50] @ q[0], atol=0.03)
    with pytest.raises(ValueError, match="dimensions"):
        index.search(q[:, :32], 10)


def test_walk_agrees_with_power_iteration():
    rng = np.random.default_rng(0)
    source, target = rng.integers(0, 300, (2, 2000))
    graph = Graph(300, source, target, rng.uniform(0.5, 2, 2000))
    start = np.zeros(300)
    start[[5, 9]] = 0.5
    exact = graph.pagerank(start, 0.2, 200)
    ids, scores = graph.personalized(np.array([5, 9]), np.array([1.0, 1.0]), 300, restart=0.2, tolerance=1e-10)
    assert np.allclose(scores, exact[ids], atol=1e-6)
    with pytest.raises(EngineError, match="does not exist"):
        Graph(3, np.array([0]), np.array([3]), np.array([1.0]))
