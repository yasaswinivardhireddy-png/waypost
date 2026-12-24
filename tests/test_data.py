"""Metrics, text cleaning, the dump reader and people search."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from waypost import metrics
from waypost.community import Community, prepare, user_names
from waypost.people import Options, People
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
    accounts, scores = people.rank(np.array([0]), np.array([1.0]), k=5)
    # 20 answered the similar question. 21 answered another question about heat. 22 has nothing to do with it.
    assert accounts.tolist() == [20, 21]
    assert scores[0] > scores[1] > 0
    assert people.evidence(20, np.array([0, 1])) == [0]
    assert people.by_votes(np.array([0]), np.array([2.0])).argmax() == 0
    assert people.users[people.by_tags(["wifi"]).argmax()] == 22


def test_people_graph_does_not_look_into_the_future(community):
    people = People(community, until=int(community.question_days[1]))
    assert people.users.tolist() == [20] and people.questions == 1
    assert people.rank(np.array([1, 2]), np.array([1.0, 1.0]))[0].tolist() == []


def test_balance_moves_busy_people_down(community):
    def lead(balance):  # Of 20, whose answer has more votes, over 21.
        accounts, scores = People(community, options=Options(balance=balance)).rank(np.array([0, 1]), np.array([1.0, 1.0]), 2)
        found = dict(zip(accounts.tolist(), scores.tolist(), strict=True))
        return found[20] / found[21]

    assert lead(1.0) < lead(0.5) < lead(0.0)
