"""Metrics, text cleaning, the dump reader and people search."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from waypost import metrics
from waypost.community import Community, prepare, user_names
from waypost.people import FEATURES, People
from waypost.text import clean_html, title_key


@settings(max_examples=200, deadline=None)
@given(
    ranking=st.lists(st.integers(0, 40), unique=True, min_size=1, max_size=30),
    relevant=st.dictionaries(st.integers(0, 40), st.integers(0, 3), min_size=1, max_size=15).filter(lambda r: any(r.values())),
)
def test_metrics_agree_with_trec_eval(ranking, relevant):
    import pytrec_eval

    run = {"q": {str(d): float(len(ranking) - i) for i, d in enumerate(ranking)}}
    judged = {"q": {str(d): g for d, g in relevant.items()}}
    reference = pytrec_eval.RelevanceEvaluator(judged, {"ndcg_cut.10", "recall.100", "recip_rank"}).evaluate(run)["q"]
    assert metrics.ndcg(ranking, relevant, 10) == pytest.approx(reference["ndcg_cut_10"])
    assert metrics.recall(ranking, relevant, 100) == pytest.approx(reference["recall_100"])
    assert metrics.reciprocal_rank(ranking, relevant, 100) == pytest.approx(reference["recip_rank"])


def test_bootstrap_separates_real_gains_from_noise():
    rng = np.random.default_rng(0)
    a = rng.uniform(size=400)
    low, high, p = metrics.paired_bootstrap(a, a + rng.normal(0.05, 0.1, 400), 2000)
    assert low > 0 and p < 0.01
    low, high, p = metrics.paired_bootstrap(a, a + rng.normal(0, 0.1, 400), 2000)
    assert low < 0 < high and p > 0.05


def test_html_becomes_plain_text():
    body = "<blockquote><p><strong>Possible Duplicate:</strong><br><a href='x'>Same thing</a></p></blockquote><p>Run <code>a &lt; b</code>.</p><!-- no -->"
    assert clean_html(body + "<ul>\n<li>One</li><li>Two</li></ul>") == "Run `a < b`. * One * Two"
    assert clean_html("5 < 6 and 7 > 3") == "5 < 6 and 7 > 3"
    assert title_key("How do I fix   Wi-Fi?!") == title_key("how do i fix wi fi")


POSTS = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" CreationDate="2020-01-01T10:00:00.000" Score="3" Body="&lt;p&gt;It drains &amp;amp; heats.&lt;/p&gt;" OwnerUserId="10" Title="Battery &amp; heat" Tags="|battery|heat|" />
  <row Id="2" PostTypeId="2" ParentId="1" CreationDate="2020-01-02T10:00:00.000" Score="5" Body="x" OwnerUserId="20" />
  <row Id="3" PostTypeId="1" CreationDate="2020-02-01T10:00:00.000" Score="0" Body="&lt;p&gt;Hot.&lt;/p&gt;" OwnerUserId="11" Title="Phone is hot" Tags="&lt;heat&gt;" />
  <row Id="4" PostTypeId="2" ParentId="3" CreationDate="2020-02-02T10:00:00.000" Score="1" Body="x" OwnerUserId="21" />
  <row Id="5" PostTypeId="2" ParentId="99" CreationDate="2020-02-02T10:00:00.000" Score="1" Body="orphan" OwnerUserId="21" />
  <row Id="6" PostTypeId="1" CreationDate="2020-03-01T10:00:00.000" Score="0" Body="&lt;p&gt;Wifi&lt;/p&gt;" Title="Wifi drops" Tags="|wifi|" />
  <row Id="7" PostTypeId="2" ParentId="6" CreationDate="2020-03-02T10:00:00.000" Score="1" Body="x" OwnerUserId="22" />
</posts>
"""
LINKS = """<postlinks>
  <row Id="1" CreationDate="2020-02-01T10:00:00.000" PostId="3" RelatedPostId="1" LinkTypeId="3" />
  <row Id="2" CreationDate="2020-02-01T10:00:00.000" PostId="3" RelatedPostId="77" LinkTypeId="1" />
</postlinks>
"""
USERS = '<users>\n  <row Id="20" DisplayName="Ana &amp; Co" Reputation="7" />\n  <row Id="30" DisplayName="Bo" Reputation="1" />\n</users>\n'


@pytest.fixture
def community(tmp_path):
    for name, content in (("Posts", POSTS), ("PostLinks", LINKS), ("Users", USERS)):
        (tmp_path / f"{name}.xml").write_text(content, encoding="utf-8")
    prepare(tmp_path, tmp_path / "phones")
    return Community.open(tmp_path / "phones")


def test_dump_is_read(community, tmp_path):
    assert list(community.titles) == ["Battery & heat", "Phone is hot", "Wifi drops"]
    assert community.bodies[0] == "It drains & heats."
    assert list(community.tags) == ["battery heat", "heat", "wifi"]
    assert community.question_users.tolist() == [10, 11, -1]
    assert community.answer_questions.tolist() == [0, 1, 2]  # The answer to a missing question is gone.
    assert community.duplicates().tolist() == [[1, 0]]
    assert community.titles[-1] == "Wifi drops" and community.titles[0:2] == ["Battery & heat", "Phone is hot"]
    assert user_names(tmp_path, {20}) == {20: ("Ana & Co", 7)}


def test_people_are_found_directly_and_through_tags(community):
    people = People(community)
    found, visits = people.walk(np.array([0]), np.array([1.0]), k=5)
    # 20 answered the similar question. 21 answered another question about heat. 22 has nothing to do with it.
    assert people.users[found].tolist() == [20, 21]
    assert visits[0] > visits[1] > 0
    assert people.evidence(20, np.array([0, 1])) == [0] and people.evidence(22, np.array([0, 1])) == []
    assert people.users[people.by_votes(np.array([0]), np.array([2.0])).argmax()] == 20
    assert people.users[people.by_tags(["wifi"]).argmax()] == 22


def test_people_graph_does_not_look_into_the_future(community):
    people = People(community, until=int(community.question_days[1]))
    assert people.users.tolist() == [20] and people.questions == 1
    found, _ = people.walk(np.array([0, 1, 2]), np.array([1.0, 1.0, 1.0]), k=5)
    assert people.users[found].tolist() == [20]
    assert People(community, until=0).candidates(np.array([0]), np.array([1.0]))[0].tolist() == []


class ByColumn:
    """Stands in for the trained model: the chance follows one feature."""

    def __init__(self, name):
        self.column = FEATURES.index(name)

    def predict_proba(self, features):
        x = features[:, self.column]
        return np.stack([-x, x], axis=1)


def test_features_describe_the_candidates(community):
    people = People(community)
    found, features = people.candidates(np.array([0]), np.array([1.0]), ["heat"])
    row = {int(people.users[p]): dict(zip(FEATURES, f, strict=True)) for p, f in zip(found, features, strict=True)}
    assert set(row) == {20, 21, 22} and features.shape == (3, len(FEATURES))
    assert row[20]["similar questions answered"] == 1 and row[21]["similar questions answered"] == 0
    assert row[21]["knows the tags"] > 0 == row[22]["knows the tags"]
    assert row[22]["days since last answer"] < row[21]["days since last answer"] < row[20]["days since last answer"]


def test_ranking_keeps_places_for_newcomers(community):
    people = People(community)
    seeds, weights = np.array([0]), np.array([1.0])
    assert [u for u, _ in people.rank(ByColumn("walk"), seeds, weights)] == [20, 21, 22]
    people.recent[2] = np.array([90, 90, 1])  # 20 and 21 answer all the time, 22 hardly ever.
    assert [u for u, _ in people.rank(ByColumn("walk"), seeds, weights, k=2)] == [20, 21]
    assert [u for u, _ in people.rank(ByColumn("walk"), seeds, weights, k=2, newcomers=1)] == [20, 22]
