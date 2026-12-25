"""The HTTP API on a tiny community, with stand-ins for the models."""

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("onnxruntime")

from fastapi.testclient import TestClient  # noqa: E402

from waypost import collection  # noqa: E402
from waypost.engine import analyze  # noqa: E402
from waypost.people import FEATURES  # noqa: E402
from waypost.people_ranker import Ranker  # noqa: E402
from waypost.serve import create_app, excerpt, spelled_out  # noqa: E402

SUBJECTS = ["battery drains overnight", "wifi keeps dropping", "screen stays black", "camera is blurry", "phone gets hot"]


class Models:
    """Vectors point in the direction of the words; the reranker counts shared words; angry words sound negative."""

    def __init__(self):
        self.texts = {}

    def tokens(self, texts, limit=94):
        ids = np.zeros((len(texts), 4), np.uint16)
        for i, t in enumerate(texts):
            ids[i, 0] = self.texts.setdefault(t, len(self.texts) + 1)
        return ids

    def words(self, tokens):
        back = {i: t for t, i in self.texts.items()}
        return [analyze(back[int(row[0])]) for row in np.atleast_2d(tokens)]

    def vectors(self, tokens):
        out = np.full((len(tokens), 64), 1e-3, np.float32)
        for i, words in enumerate(self.words(tokens)):
            for w in words:
                out[i, sum(w.encode()) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def tone(self, tokens):
        return np.array([[0.9, 0.1, 0] if "hate" in w else [0.1, 0.8, 0.1] for w in self.words(tokens)], np.float32)

    def relevance(self, question, documents):
        wanted = set(self.words(question)[0])
        return np.array([2.0 * len(wanted & set(w)) - 3 for w in self.words(documents)], np.float32)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    dump = tmp_path_factory.mktemp("dump") / "phones"
    dump.mkdir()
    rows = []
    for i in range(60):
        subject = SUBJECTS[i % 5]
        body = f"My {subject}. I hate it. Case {i}." if i % 2 else f"My {subject}. Case {i}."
        rows.append(f'<row Id="{2 * i + 1}" PostTypeId="1" CreationDate="2020-01-{i % 28 + 1:02}T00:00:00.000" Score="{i}" Body="{body}" '
                    f'OwnerUserId="{500 + i}" Title="{subject.capitalize()} number{i}" Tags="|{subject.split()[0]}|" />')  # fmt: skip
        rows.append(
            f'<row Id="{2 * i + 2}" PostTypeId="2" ParentId="{2 * i + 1}" CreationDate="2020-02-01T00:00:00.000" Score="1" Body="x" OwnerUserId="{i % 5 + 1}" />'
        )
    rows.sort(key=lambda r: r.split('CreationDate="')[1])
    (dump / "Posts.xml").write_text("<posts>\n" + "\n".join(rows) + "\n</posts>\n", encoding="utf-8")
    (dump / "PostLinks.xml").write_text("<postlinks>\n</postlinks>\n", encoding="utf-8")
    names = "\n".join(f'<row Id="{i}" DisplayName="Expert {i}" Reputation="1" />' for i in range(1, 5))
    (dump / "Users.xml").write_text(f"<users>\n{names}\n</users>\n", encoding="utf-8")
    folder, models = tmp_path_factory.mktemp("index") / "phones", Models()
    collection.build(dump, folder, models, progress=lambda _: None)
    n = len(FEATURES)
    return TestClient(create_app([folder], models, Ranker(np.zeros(n), np.ones(n), np.ones(n), 0.0)))


def test_search_explains_its_results(client):
    found = client.get("/api/search", params={"community": "phones", "q": "Battery drains every night", "k": 5}).json()
    assert len(found["results"]) == 5
    first = found["results"][0]
    assert first["title"].startswith("Battery drains") and first["url"].startswith("https://phones.stackexchange.com/q/")
    assert first["answers"] == 1 and first["tags"] == ["battery"]
    assert list(first["why"]["matching_words"])[:2] == ["Battery", "drains"] or set(first["why"]["matching_words"]) >= {"Battery", "drains"}
    assert 0 < first["why"]["reranker"] < 1 and set(found["took_ms"]) == {"read question", "find candidates", "rerank"}
    mood = found["mood"]
    assert mood["posts"] == 50 and mood["negative"] > 0 and mood["negative"] + mood["neutral"] + mood["positive"] == pytest.approx(1)


def test_other_rankings_skip_the_reranker(client):
    for mode in ("words", "meaning"):
        found = client.get("/api/search", params={"community": "phones", "q": "wifi keeps dropping", "mode": mode}).json()
        assert found["results"][0]["title"].startswith("Wifi keeps dropping") and found["results"][0]["why"]["reranker"] is None
        assert "rerank" not in found["took_ms"]


def test_people_come_with_evidence_and_without_scores_of_their_tone(client):
    people = client.get("/api/people", params={"community": "phones", "q": "screen stays black", "k": 3, "newcomers": 0}).json()["people"]
    assert people[0]["name"] == "Expert 3" and people[0]["answered_similar"] > 0
    assert people[0]["examples"][0]["title"].startswith("Screen stays black")
    assert not any("tone" in json.dumps(p) for p in people)
    assert not any("tone" in f or "sentiment" in f for f in FEATURES)


def test_bad_requests_are_explained(client):
    assert client.get("/api/search", params={"community": "nowhere", "q": "battery"}).status_code == 404
    assert client.get("/api/search", params={"community": "phones", "q": "b"}).status_code == 422
    assert client.get("/api/search", params={"community": "phones", "q": "battery", "k": 1000}).status_code == 422
    assert client.get("/api/search", params={"community": "phones", "q": "?!"}).status_code == 200  # No words, but still a question.


def test_health_and_metrics(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    text = client.get("/metrics").text
    assert 'waypost_seconds_count{stage="find candidates"}' in text and 'le="+Inf"' in text
    assert client.get("/api/communities").json() == [{"name": "phones", "questions": 60, "people": 5}]


def test_excerpt_shows_the_part_that_matches():
    text = "Nothing here. " * 40 + "The battery drains fast. " + "More of nothing. " * 40
    assert "battery drains" in excerpt(text, "battery drain") and len(excerpt(text, "battery drain")) < 260
    assert excerpt("short", "x") == "short"
    assert spelled_out("Is Google indexing my site?") == {"googl": "Google", "index": "indexing", "my": "my", "site": "site"}
