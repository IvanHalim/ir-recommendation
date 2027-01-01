from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ir_recommendation.archive import restore
from ir_recommendation.data import Item, Query, queries
from ir_recommendation.metrics import paired_delta
from ir_recommendation.ranking import FEATURES, Reranker, fit_reranker
from ir_recommendation.retrieval import Index
from ir_recommendation.search_audit import (
    CANDIDATE_FIELDS,
    FEATURE_KEYS,
    audit_search,
    trace_query,
)


def test_short_and_empty_lists_use_the_full_ideal():
    idx = Index([Item("x", "red", "red"), Item("y", "blue", "blue")])
    ranker = Reranker(np.zeros(len(FEATURES)), np.zeros((1, 2)), 20)
    q = Query("one", "test", "red", {0: 1, 1: 3})
    row, details = trace_query(idx, q, ranker, 40)
    ideal = 7 + 1 / np.log2(3)
    assert row["oracle_ndcg"] == pytest.approx(1 / ideal)
    assert row["candidate_recall"] == 0.5
    assert row["actual_size"] == len(details) == 1
    assert row["missing"] == "y" and row["ranked"] == "x"
    assert list(details[0]) == list(CANDIDATE_FIELDS)
    row, details = trace_query(idx, replace(q, text="orange"), ranker, 40)
    assert row["actual_size"] == 0 and not details
    assert row["candidate_recall"] == row["oracle_ndcg"] == row["ordering_loss"] == 0
    assert row["retrieval_loss"] == 1


def test_frozen_trace_reproduces_saved_ranker_and_fusion_limits(index):
    ref = Path(__file__).resolve().parents[1] / "docs/reference/weights"
    original = restore(ref / "models-7.npz", index).reranker
    qs = queries(index.items)
    qmap = {q.query_id: q for q in qs if q.split == "test"}
    sweep = audit_search(index, qs)
    assert len(sweep.queries) == 2 * 4 * len(qmap)
    assert all(r["units"] == len(qmap) for r in sweep.summary + sweep.deltas)
    for summary in sweep.summary:
        fitted = fit_reranker(index, qs, pool=summary["train_pool"])
        weights = [summary[f"weight_{name}"] for name in FEATURE_KEYS]
        np.testing.assert_allclose(weights, fitted.weights)
        assert summary["epoch"] == 1 + fitted.history[:, 1].argmin()
        if summary["experiment"] == "frozen":
            np.testing.assert_allclose(weights, original.weights)
        else:
            assert summary["train_pool"] == summary["pool"]

    for row in sweep.queries:
        assert max(row["rrf_ndcg"], row["ranknet_ndcg"]) <= row["oracle_ndcg"] + 1e-12
        assert 1 - row["ranknet_ndcg"] == pytest.approx(
            row["retrieval_loss"] + row["ordering_loss"]
        )
        if row["experiment"] != "frozen":
            continue
        q = qmap[row["query_id"]]
        pool = row["pool"]
        expected = replace(original, pool=pool).rank(index, q.text)
        assert row["ranked"].split() == [index.items[i].item_id for i in expected]
        if pool == 40:
            union = set(index.rank(q.text, "bm25", 20)) | set(index.rank(q.text, "lsa", 20))
            assert row["actual_size"] == len(union)
            assert row["candidate_recall"] == len(union & q.grades.keys()) / len(q.grades)
    for r in sweep.candidates:
        assert 1 <= r["final_rank"] <= r["actual_size"] <= r["pool"]
        assert sum(r[k] for k in FEATURE_KEYS) == pytest.approx(r["ranknet_score"])


def test_test_grades_never_affect_sweep_or_epoch_selection(index):
    qs = queries(index.items)
    altered = [replace(q, grades={0: 1}) if q.split == "test" else q for q in qs]
    a, b = (audit_search(index, rows, (6,)) for rows in (qs, altered))
    for x, y in zip(a.candidates, b.candidates, strict=True):
        assert x == {**y, "grade": x["grade"]}
    for x, y in zip(a.summary, b.summary, strict=True):
        assert x["epoch"] == y["epoch"] and x["validation_loss"] == y["validation_loss"]
        assert x["candidate_recall"] != y["candidate_recall"]
    expected = paired_delta(
        [r["ranknet_ndcg"] for r in a.queries if r["experiment"] == "retrained"],
        [r["ranknet_ndcg"] for r in a.queries if r["experiment"] == "frozen"],
    )
    contrast = next(d for d in a.deltas if d["baseline"] == "frozen")
    assert (contrast["delta"], contrast["low"], contrast["high"]) == expected


def test_second_collection_fits_its_own_model_and_keeps_oov_queries():
    idx = Index(
        [Item("a", "red", "green"), Item("b", "blue", "red"), Item("c", "green", "green")]
    )
    qs = (
        Query("q1", "train", "red", {1: 3}),
        Query("q2", "valid", "blue red", {1: 2}),
        Query("q3", "test", "yellow", {2: 3}),
    )
    sweep = audit_search(idx, qs, (2,))
    assert not sweep.candidates
    assert len(sweep.queries) == 2
    for row in sweep.summary:
        assert row["units"] == 1 and row["retrieval_loss"] == 1
        model = fit_reranker(idx, qs, pool=row["train_pool"])
        np.testing.assert_allclose([row[f"weight_{k}"] for k in FEATURE_KEYS], model.weights)
    assert all(r["units"] == 1 for r in sweep.deltas)


@pytest.mark.parametrize("pools", [(), (1,), (-1,), (5, 5), (2.5,)])
def test_invalid_pools(index, pools):
    with pytest.raises(ValueError, match="pools"):
        audit_search(index, queries(index.items), pools)


def test_missing_split_or_training_pairs(index):
    qs = queries(index.items)
    with pytest.raises(ValueError, match="train, valid and test"):
        audit_search(index, (q for q in qs if q.split != "test"))
    with pytest.raises(ValueError, match="preference pairs"):
        audit_search(index, [replace(q, text="oovword") for q in qs])
