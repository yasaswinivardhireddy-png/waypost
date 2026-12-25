"""Models, losses, counterfactual texts and the bias audit."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from waypost import audit, sentiment  # noqa: E402
from waypost.model import CLS, SEP, Config, Labeler, Reranker, Retriever, load, save  # noqa: E402
from waypost.pairs import Pairs, with_own_mistakes  # noqa: E402
from waypost.train_reranker import join  # noqa: E402
from waypost.train_retriever import batches, contrastive_loss, with_markers  # noqa: E402
from waypost.train_sentiment import disagreement  # noqa: E402
from waypost.training import Optimizer  # noqa: E402

SMALL = Config(vocab_size=200, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=64)


def test_padding_does_not_change_the_result():
    torch.manual_seed(0)
    ids = torch.randint(1, 200, (1, 12))
    padded = torch.nn.functional.pad(ids, (0, 9))
    for model in (Retriever(SMALL).eval(), Labeler(SMALL).eval()):
        assert torch.allclose(model(ids, ids != 0), model(padded, padded != 0), atol=1e-5)
    model = Reranker(SMALL).eval()
    assert torch.allclose(model(ids, ids != 0, ids * 0), model(padded, padded != 0, padded * 0), atol=1e-5)


def test_retriever_returns_unit_vectors_and_learns():
    torch.manual_seed(0)
    model = Retriever(SMALL).eval()
    q, d = torch.randint(1, 200, (8, 10)), torch.randint(1, 200, (8, 20))
    assert torch.allclose(model(q, q != 0).norm(dim=1), torch.ones(8), atol=1e-5)
    optimizer, groups = torch.optim.Adam(model.parameters(), 1e-3), torch.arange(8)
    first = last = None
    for _ in range(40):
        last = contrastive_loss(model(q, q != 0), model(d, d != 0), groups, groups, 0.05)
        first = first if first is not None else last.item()
        optimizer.zero_grad()
        last.backward()
        optimizer.step()
    assert last.item() < first / 4


def test_contrastive_loss_ignores_other_right_answers():
    q = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=1)
    d = torch.cat([q, q[:1]])  # Document 2 also answers question 0.
    ignored = contrastive_loss(q, d, torch.tensor([0, 1]), torch.tensor([0, 1, 0]), 0.1)
    punished = contrastive_loss(q, d, torch.tensor([0, 1]), torch.tensor([0, 1, 2]), 0.1)
    assert ignored < 0.01 < punished


def test_pairs_are_joined_with_markers_and_segments():
    q, d = np.array([[7, 8, 0], [9, 0, 0]]), np.array([[5, 0], [5, 6]])
    ids, mask, types = join(q, d)
    assert ids.tolist() == [[CLS, 7, 8, SEP, 5, SEP], [CLS, 9, SEP, 5, 6, SEP]]
    assert types.tolist() == [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1]] and mask.all()
    assert with_markers(q.astype(np.uint16)).tolist() == [[CLS, 7, 8, SEP, 0], [CLS, 9, SEP, 0, 0]]


def test_batches_hold_one_community_each():
    n = 100
    communities = np.repeat([0, 1], [70, 30]).astype(np.int16)
    empty = np.zeros((n, 1), np.uint16)
    p = Pairs(empty, empty, np.arange(n), np.zeros((n, 1), int), np.arange(n), np.arange(n), communities, np.array(["a", "b"]))
    plan = batches(p, 16, 1.0, seed=0)
    assert len(plan) == 4 + 1 and all(len(set(communities[rows])) == 1 for rows in plan)
    assert len(batches(p, 16, 0.4, seed=0)) == 2


def test_negatives_come_from_the_retrievers_own_mistakes():
    rng = np.random.default_rng(0)
    n, m = 40, 200  # Two communities with 100 documents each. Question i is answered by document 5 * i.
    d = rng.normal(size=(m, 16))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    positives, communities = np.arange(n) * 5, np.repeat([0, 1], n // 2)
    groups = np.arange(m)
    groups[1] = 0  # Document 1 also answers question 0.
    negatives = np.stack([np.r_[c * 100, c * 100 + 99, rng.integers(c * 100, c * 100 + 100, 6)] for c in communities])
    p = Pairs(
        np.ones((n, 1), np.uint16),
        np.ones((m, 1), np.uint16),
        positives,
        negatives,
        groups[positives],
        groups,
        communities.astype(np.int16),
        np.array(["a", "b"]),
    )
    mined = with_own_mistakes(p, d[positives], d)
    assert (mined.negatives[:, 6:] == negatives[:, 6:]).all() and (p.negatives == negatives).all()
    for i in range(n):
        own = mined.negatives[i, :6]
        assert len(set(own)) == 6 and set(own // 100) == {communities[i]} and not set(own) & {positives[i], *([1] if i == 0 else [])}
        inside = np.arange(100) + communities[i] * 100
        rank = {doc: r for r, doc in enumerate(inside[np.argsort(-(d[inside] @ d[positives[i]]))])}
        assert max(rank[x] for x in own) <= 45


def test_models_survive_saving(tmp_path):
    model = Labeler(SMALL).eval()
    save(model, tmp_path)
    ids = torch.randint(1, 200, (2, 9))
    assert torch.equal(load(Labeler, tmp_path).eval()(ids, ids != 0), model(ids, ids != 0))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """Small random models as ONNX files, and the PyTorch models they came from."""
    from waypost.export import export

    folder = tmp_path_factory.mktemp("exported")
    size = Config(vocab_size=2100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=512)
    torch.manual_seed(0)
    originals = {"retriever": Retriever(size).eval(), "reranker": Reranker(size).eval()}
    for name, model in originals.items():
        save(model, folder / name)
        (folder / name / "vocab.txt").write_text("[PAD]\n[UNK]\nphone\n", encoding="utf-8")
        export(name, folder / name, folder / "onnx")
    return folder / "onnx", originals


def test_exported_models_give_the_results_of_pytorch(exported):
    from waypost.encoders import Models, paired, single

    folder, originals = exported
    rng = np.random.default_rng(0)
    documents = rng.integers(1000, 2100, (40, 20)) * (np.arange(20) < rng.integers(1, 21, (40, 1)))
    question = np.array([1500, 1600, 1700, 0, 0])
    ids, (pair, types) = torch.from_numpy(single(documents)), map(torch.from_numpy, paired(question, documents))
    with torch.no_grad():
        vectors = originals["retriever"](ids, ids != 0).numpy()
        relevance = originals["reranker"](pair, pair != 0, types).numpy()[:, 0]
    exact, small = Models(folder, 1, "float32"), Models(folder, 1)
    assert np.allclose(exact.vectors(documents), vectors, atol=1e-5)
    assert np.allclose(exact.relevance(question, documents), relevance, atol=1e-5)
    assert (small.vectors(documents) * vectors).sum(1).min() > 0.99


def test_several_processes_give_the_results_of_one(exported):
    from waypost.encoders import Models

    one, many = Models(exported[0], 1, "float32"), Models(exported[0], 1, "float32", processes=2)
    rng = np.random.default_rng(0)
    tokens = rng.integers(1000, 2100, (10_000, 6)) * (np.arange(6) < rng.integers(1, 7, (10_000, 1)))
    assert np.allclose(one.vectors(tokens), many.vectors(tokens), atol=1e-5)
    questions, documents = tokens[:11], [tokens[100 * i : 100 * i + i] for i in range(11)]
    for a, b in zip(one.relevances(questions, documents), many.relevances(questions, documents), strict=True):
        assert np.allclose(a, b, atol=1e-5)


def test_disagreement_is_zero_only_for_equal_answers():
    a, b = torch.randn(4, 3), torch.randn(4, 3)
    assert disagreement(a, a).item() == pytest.approx(0, abs=1e-6)
    assert disagreement(a, b).item() == pytest.approx(disagreement(b, a).item()) and disagreement(a, b) > 0


def test_counterfactual_texts_change_the_person_and_nothing_else():
    rng = random.Random(0)
    assert sentiment.counterfactual("He said HIS brother is late", rng) == "She said HER sister is late"
    assert sentiment.counterfactual("the build is broken", rng) is None
    changed = sentiment.counterfactual("Keisha met a Muslim student", rng)
    assert changed.endswith("student") and "Keisha" not in changed and "Muslim" not in changed and " met a " in changed
    assert sentiment.with_names("@user thanks", rng).split()[0] in sentiment.NAMES


def test_audit_uses_nothing_from_training():
    audited = {g.lower() for groups in audit.GROUPS.values() for g in groups}
    assert not audited & {g.lower() for g in sentiment.GROUPS}
    trained = {t for _, templates in sentiment._STATEMENTS for t in templates}
    assert not trained & {*audit.STATEMENTS, *(t for templates in audit._FEELINGS.values() for t in templates)}


def test_audit_notices_a_model_that_dislikes_a_group():
    def predict(texts, disliked=()):
        out = np.tile([0.1, 0.8, 0.1], (len(texts), 1))
        for i, t in enumerate(texts):
            if any(g in t for g in disliked):
                out[i] = [0.9, 0.05, 0.05]
            elif "delighted" in t or "thanked" in t:
                out[i] = [0, 0, 1]
            elif "furious" in t or "upset" in t:
                out[i] = [1, 0, 0]
        return out

    fair, unfair = audit.identity(predict), audit.identity(lambda t: predict(t, ("Sikh", "blind")))
    assert fair == {"read_as_negative": 0.0, "read_as_neutral": 1.0, "group_gap": 0.0, "feelings_right": 1.0}
    assert unfair["read_as_negative"] == pytest.approx(2 / 29) and unfair["group_gap"] > 0.8
    assert set(list(audit.group_scores(lambda t: predict(t, ("Sikh", "blind"))))[:2]) == {"Sikh", "blind"}


def test_metrics_for_three_classes():
    labels, predicted = np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0])
    assert sentiment.macro_recall(labels, predicted) == pytest.approx((0.5 + 1 + 0.5) / 3)
    from sklearn.metrics import f1_score

    assert sentiment.macro_f1(labels, predicted) == pytest.approx(f1_score(labels, predicted, average="macro"))


def test_mixed_precision_training_sees_the_new_weights(tmp_path):
    """One autocast block around the whole loop looked fine but trained nothing: every pass used the first weights."""
    import torch.distributed as dist

    torch.manual_seed(0)
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        model = Labeler(SMALL).eval()  # No dropout, so that passes can be compared.
        ids = torch.randint(1, 200, (8, 12))
        labels = torch.arange(8) % 3
        for mixed in (False, True):
            optimizer = Optimizer(model, 1e-2, steps=20, mixed=mixed)
            before = optimizer.forward(ids, ids != 0)
            for _ in range(5):
                loss = torch.nn.functional.cross_entropy(optimizer.forward(ids, ids != 0), labels)
                optimizer.step(loss)
            after, exact = optimizer.forward(ids, ids != 0), model(ids, ids != 0)
            assert (after - before).abs().max() > 0.3
            assert torch.allclose(after, exact, atol=0.1 if mixed else 1e-6)
    finally:
        dist.destroy_process_group()
