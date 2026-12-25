import numpy as np
import pytest

from ir_recommendation.benchmark import tune_weight
from ir_recommendation.data import Event, catalog, events, queries, window
from ir_recommendation.metrics import top
from ir_recommendation.recommend import Shelf, als, bpr, co_read, rerank, solve_rows


def test_dataset_alignment(index, split):
    q = queries(index.items)
    assert [sum(i.split == s for i in q) for s in ["train", "valid", "test"]] == [36, 12, 24]
    assert len({r.text for r in q}) == 72 and sum(len(r.grades) for r in q) == 190
    assert all(max(row.grades.values()) == 3 for row in q)
    assert len(index.items) == 96 and len(events(index.items)) == 3042
    assert split.warm.sum() == 198 and (~split.warm).sum() == 18
    assert split.history.sum() == 2394 and (split.targets.sum(1) == 3).all()
    assert not (split.history * split.targets).any()


def test_cutoff_is_half_open_and_masks_repeats():
    log = [
        Event("z", 2, 20),
        Event("a", 0, 10),
        Event("b", 0, 9),
        Event("b", 0, 18),
        Event("b", 2, 19),
        Event("a", 0, 11),
        Event("b", 2, 19),
    ]
    d = window(log, 3, 10, 20)
    assert d.users == ("a", "b")
    np.testing.assert_array_equal(d.history, [[0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(d.targets, [[1, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError):
        window(log, 3, 10, 10)


def test_test_events_do_not_change_validation(index):
    log = events(index.items)
    train = tuple(e for e in log if e.time < 200)
    a, b = [window(source, index.n, 100, 200) for source in (log, train)]
    np.testing.assert_array_equal(a.history, b.history)
    assert a.users == b.users
    assert tune_weight(index, a) == tune_weight(index, b)


@pytest.mark.parametrize(
    "content",
    [
        "title,summary\na,b",
        "item_id,title,summary\n1,a,b\n1,c,d",
        "item_id,title,summary\n1,,abc",
        "item_id,title,summary\n",
    ],
)
def test_catalog_rejects_bad_schema(content, tmp_path):
    path = tmp_path / "items.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        catalog(path)


def test_unknown_event_and_invalid_judgment(index, tmp_path):
    f = tmp_path / "log.csv"
    f.write_text("user_id,item_id,time\nuser,unknown,7\n")
    with pytest.raises(ValueError):
        events(index.items, f)
    f.write_text("query_id,item_id,grade\nQ001,D001,6\n")
    with pytest.raises(ValueError):
        queries(index.items, qrels_path=f)


def test_shrunk_similarity_includes_unseen_items():
    x = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]])
    shared = co_read(x, shrink=1)
    np.testing.assert_allclose(shared, shared.T)
    np.testing.assert_array_equal(np.diag(shared), 0)
    assert shared[0, 1] == pytest.approx(0.5 / np.sqrt(2))
    assert not shared[2].any()


def test_explicit_als_system_and_empty_profile():
    x = np.array([[1.0, 0, 1], [0, 0, 0]])
    items = np.array([[0.5, 0.1], [0.9, 0.4], [0.4, 0.8]])
    fit = solve_rows(x, items, 4, 0.1)
    c = np.diag(1 + 4 * x[0])
    expected = np.linalg.solve(items.T @ c @ items + 0.1 * np.eye(2), items.T @ c @ x[0])
    np.testing.assert_allclose(fit[0], expected)
    np.testing.assert_array_equal(fit[1], 0)
    with pytest.raises(ValueError):
        solve_rows(x, items, 1, 0)


def test_als_alternating_steps_reduce_objective(split):
    fit = als(split.history, epochs=5)
    assert np.all(np.diff(fit.history) <= 1e-9)
    np.testing.assert_allclose(fit.scores, als(split.history, epochs=5).scores)
    assert not fit.scores[~split.warm].any()
    assert not fit.items[split.history.sum(0) == 0].any()


def test_bpr_ignores_unseen_id_vectors():
    x = np.array([[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
    model = bpr(x, epochs=6)
    assert np.isfinite(model.scores).all()
    assert not model.scores[-1].any() and not model.scores[:, -1].any()
    np.testing.assert_allclose(model.scores, bpr(x, epochs=6).scores)
    with pytest.raises(ValueError):
        bpr(np.ones((2, 2)))


@pytest.mark.parametrize("weight", [0, 0.5, 1])
def test_recommend_excludes_seen_and_cold_fallback(index, split, weight):
    shelf = Shelf(index, split.history)
    warm, _ = shelf.recommend([1, 1, 4, 5], k=96, weight=weight)
    assert set(warm) == set(range(96)) - {1, 4, 5}
    cold, _ = shelf.recommend([], weight=weight)
    np.testing.assert_array_equal(cold, top(split.history.sum(0), 5))
    assert not len(shelf.recommend(range(96))[0])


def test_mmr_penalizes_duplicates_and_keeps_anchor():
    similarity = np.array([[1.0, 1.0, 0], [1.0, 1.0, 0], [0, 0, 1.0]])
    values = [1.0, 0.96, 0.8]
    np.testing.assert_array_equal(rerank(values, [0, 0, 0], similarity, 2), [0, 1])
    np.testing.assert_array_equal(rerank(values, [0, 0, 0], similarity, 2, 0.6), [0, 2])
    np.testing.assert_array_equal(rerank(values, [1, 0, 1], similarity, 3, 0.6), [1])


@pytest.mark.parametrize(
    "weight,penalty,seen", [(2, 0, []), (-1, 0, []), (0.5, 1.1, []), (0.5, 0.5, [100])]
)
def test_invalid_controls(index, split, weight, penalty, seen):
    with pytest.raises(ValueError):
        Shelf(index, split.history).recommend(seen, weight=weight, penalty=penalty)
