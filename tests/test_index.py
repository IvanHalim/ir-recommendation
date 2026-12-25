from dataclasses import replace

import numpy as np
import pytest
import torch

from ir_recommendation.data import Item, queries
from ir_recommendation.metrics import diversity, measure, paired_delta, top
from ir_recommendation.ranking import candidates, fit_reranker, fit_towers
from ir_recommendation.retrieval import Index, fuse, tokenize, unit


def test_tokenization_contract():
    assert tokenize("ＡＩ, the C++ / C# déjà-vu? TF_IDF") == [
        "ai",
        "c++",
        "c#",
        "déjà",
        "vu",
        "tf",
        "idf",
    ]
    assert tokenize("in THE on") == []


def test_postings_agree_with_full_scan(index):
    for word, j in index.vocab.items():
        hits = np.flatnonzero(index.counts[:, j])
        np.testing.assert_array_equal(index.postings[word], hits)
        assert len(hits) == index.df[j]


def test_boolean_search_and_unknown_words(index):
    a = set(index.postings["graph"])
    b = set(index.postings["edges"])
    assert set(index.matching("graph edges")) == a | b
    assert set(index.matching("graph edges", require_all=True)) == a & b
    assert not index.matching("graph zaqqqqa", require_all=True).size
    assert not index.matching("", require_all=True).size


def test_bm25_by_hand():
    idx = Index([Item("x", "red", "blue"), Item("y", "green", "blue red")])
    assert idx.lengths.tolist() == [3, 4]
    expected = np.log(1 + 0.5 / 2.5) * 2 * 2.4 / (2 + 1.4 * (1 - 0.75 + 0.75 * 3 / 3.5))
    assert idx.bm25("red")[0] == pytest.approx(expected)
    np.testing.assert_allclose(idx.bm25("red"), idx.bm25("red red"))
    assert idx.bm25("red blue")[0] == pytest.approx(sum(idx.explain("red blue", 0).values()))


@pytest.mark.parametrize("method", ["tfidf", "bm25", "rrf", "lsa"])
def test_no_matches_return_empty(index, method):
    for query in ("plzxyzqq", "", "and a the"):
        assert len(index.rank(query, method)) == 0


@pytest.mark.parametrize("k1,b", [(0, 0.5), (-1, 0), (1, 2), (1, -0.1)])
def test_invalid_bm25(index, k1, b):
    with pytest.raises(ValueError):
        index.bm25("word", k1, b)


def test_tfidf_cosine_and_basis(index):
    q = unit(index.bag([tokenize("sparse graph embeddings")])[0] * index.idf)
    np.testing.assert_allclose(
        index.scores("sparse graph embeddings", "tfidf"), index.tfidf @ q
    )
    np.testing.assert_allclose(index.basis.T @ index.basis, np.eye(20), atol=1e-8)
    assert np.isfinite(unit(np.zeros(7))).all()


def test_fusion_ranks_only_present_items():
    scores = fuse([[0, 1], [2, 1]], 4, constant=2)
    np.testing.assert_allclose(scores, [1 / 3, 1 / 2, 1 / 3, 0])
    assert top(scores, 1)[0] == 1
    with pytest.raises(ValueError):
        fuse([[1, 1]], 2)


def test_reranker_is_blind_to_test_labels(index):
    q = queries(index.items)
    altered = [replace(row, grades={0: 3}) if row.split == "test" else row for row in q]
    a, b = [fit_reranker(index, qs, epochs=9) for qs in (q, altered)]
    np.testing.assert_array_equal(a.weights, b.weights)
    np.testing.assert_allclose(a.history, b.history)
    for row in q:
        assert set(a.rank(index, row.text)) <= set(candidates(index, row.text))
    assert not a.rank(index, "zzgzq").size


def test_dual_encoder_loss_determinism_and_oov(index):
    old = torch.random.get_rng_state()
    fit = fit_towers(index, epochs=6)
    assert torch.equal(old, torch.random.get_rng_state())
    np.testing.assert_allclose(fit.documents, fit_towers(index, epochs=6).documents)
    assert fit.history[-1] < fit.history[0]
    assert not fit.rank(index, "zzzadeff").size
    np.testing.assert_allclose(
        fit.scores(index, "model search"), fit.scores(index, "search model")
    )


def test_graded_metrics_exact():
    s = measure([7, 1, 2], {1: 3, 2: 1, 3: 1}, 3)
    assert s["precision"] == pytest.approx(2 / 3) and s["recall"] == pytest.approx(2 / 3)
    assert s["rr"] == 0.5 and s["ap"] == pytest.approx((0.5 + 2 / 3) / 3)
    assert s["ndcg"] == pytest.approx((7 / np.log2(3) + 0.5) / (7 + 1 / np.log2(3) + 0.5))
    assert measure([1], {1: 3}, 5)["precision"] == 0.2
    assert measure([1], {1: 3}, 5)["ndcg"] == 1
    assert not any(measure([], {1: 3}).values())


@pytest.mark.parametrize(
    "ranking,truth,k", [([1, 1], {1: 1}, 3), ([1], {}, 5), ([1], {1: 0}, 5), ([1], {1: 1}, 0)]
)
def test_invalid_metric_inputs(ranking, truth, k):
    with pytest.raises(ValueError):
        measure(ranking, truth, k)


def test_top_ties_and_eligibility():
    np.testing.assert_array_equal(top([1, 2, 2, 2, 1], 5, [1, 0, 1, 1, 1]), [2, 3, 0, 4])
    assert top([1, 2], 2, [False, False]).size == 0
    with pytest.raises(ValueError):
        top([np.nan], 1)


def test_paired_bootstrap_is_paired():
    a = np.arange(30, dtype=float)
    assert paired_delta(a + 2, a) == (2.0, 2.0, 2.0)
    assert paired_delta([1, 0], [0, 1]) == paired_delta([1, 0], [0, 1])
    with pytest.raises(ValueError):
        paired_delta([1, 2], [3])


def test_pairwise_distance():
    assert diversity([0, 1, 2], np.eye(3)) == 1
    assert diversity([1], np.eye(2)) == 0
    assert diversity([0, 1], np.ones((3, 3))) == 0
