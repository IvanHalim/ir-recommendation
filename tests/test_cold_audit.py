"""Hand-check the cold-start intervention without relying on exploratory scores."""

import csv
import io
from itertools import product

import numpy as np
import pytest

from ir_recommendation.cold_audit import audit_batch, evaluate_window, fifth_choices
from ir_recommendation.data import DATA, Event, Item, events, window
from ir_recommendation.metrics import measure, paired_delta
from ir_recommendation.retrieval import Index
from ir_recommendation.simulation import simulate, simulated_log


def test_generator_reproduces_supplied_csv(index):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["user_id", "item_id", "time"])
    writer.writerows(simulate())
    assert stream.getvalue() == (DATA / "events.csv").read_text(encoding="utf-8")
    assert simulated_log(index.items) == events(index.items)


def test_slot_gate_and_catalog_order():
    # The uniform baseline also includes cold cards with zero text similarity.
    seen = np.arange(9) == 0
    cold = np.arange(9) >= 6
    score = np.array([0, 0, 0, 0, 0, 0, 0.5, 0, 0.5])
    ranked = np.arange(1, 6)
    assert fifth_choices(ranked, seen, cold, score).tolist() == [6, 8, 7]
    assert not fifth_choices(ranked[:-1], seen, cold, score).size
    assert not fifth_choices(ranked + 1, seen, cold, score).size
    assert not fifth_choices(ranked, seen, cold, score * 0).size
    assert not fifth_choices(ranked, seen, cold & False, score).size
    assert not fifth_choices(ranked, seen & False, cold, score).size


@pytest.fixture
def small_shelf():
    # A third reader links the history card (0) to five equally good neighbors.
    # Cold card 6 has a text match, 7 does not.
    words = ["graph", "red", "blue", "gold", "pink", "green", "graph", "honey"]
    index = Index([Item(str(i), word, word) for i, word in enumerate(words)])
    past = [Event("z", i, 199) for i in range(6)] + [Event(u, 0, 199) for u in "ab"]
    return index, past


def test_exact_uniform_metrics_and_independent_coverage(small_shelf):
    index, past = small_shelf
    log = past + [
        Event("a", 5, 200),
        Event("a", 6, 299),
        Event("b", 6, 200),
        Event("b", 7, 201),
        Event("new", 7, 250),
    ]
    decisions, logs = evaluate_window(index, window(log, index.n, 200, 300), 0)
    rows = {(r["user"], r["policy"]): r for r in decisions}
    metrics = {r["policy"]: r for r in logs if r["cohort"] == "returning"}
    assert {r["policy"] for r in logs if r["cohort"] == "first_time"} == {
        "item_knn",
        "content",
        "fixed",
        "selected",
    }
    for row in decisions:
        shown = set(row["ranked"].split() + row["inserted"].split())
        assert not shown.intersection(row["seen"].split())
        assert row["ndcg"] == pytest.approx(row["cold_ndcg"] + row["warm_ndcg"])

    assert rows["a", "selected"]["ranked"] == "1 2 3 4 5"
    assert rows["a", "text"]["ranked"] == "1 2 3 4 6"
    assert rows["a", "text"]["displaced_hit"] == 1
    assert rows["a", "uniform"]["inserted"] == "6 7"
    assert rows["a", "uniform"]["inserted_hit"] == 0.5
    assert rows["b", "uniform"]["hits"] == 1
    assert metrics["text"]["cold_recall"] == pytest.approx(2 / 3)
    assert metrics["uniform"]["cold_recall"] == pytest.approx(1.5 / 3)
    assert metrics["uniform"]["cold_exposure"] == 1
    assert metrics["uniform"]["cold_slots"] == pytest.approx(1 / 5)

    values, coverage = [], []
    for a, b in product([6, 7], repeat=2):
        one, two = [1, 2, 3, 4, a], [1, 2, 3, 4, b]
        values.append(measure(one, {5: 1, 6: 1})["ndcg"])
        values.append(measure(two, {6: 1, 7: 1})["ndcg"])
        coverage.append(len(set(one + two)) / index.n)
    assert metrics["uniform"]["ndcg"] == pytest.approx(np.mean(values))
    assert metrics["uniform"]["coverage"] == pytest.approx(np.mean(coverage))


@pytest.mark.parametrize(
    "weight, extra",
    [
        (1, []),  # Content already recommends cold card 6.
        (0, [Event("z", 6, 199)]),  # The only remaining cold card has no text match.
        (0, [Event("a", i, 199) for i in (1, 2, 3)]),  # Only four unseen cards.
    ],
)
def test_ineligible_lists_pass_through_both_policies(small_shelf, weight, extra):
    index, past = small_shelf
    split = window(past + extra + [Event("a", 7, 200)], index.n, 200, 300)
    decisions, _ = evaluate_window(index, split, weight)
    rows = [r for r in decisions if r["policy"] in {"selected", "text", "uniform"}]
    assert len(rows) == 3
    assert len({r["ranked"] for r in rows}) == 1
    assert all(not (r["eligible"] or r["inserted"] or r["displaced"]) for r in rows)


def test_future_targets_change_only_outcomes(small_shelf):
    index, past = small_shelf

    # A target on the cutoff cannot make the cold card warm. Tick 300 is excluded.
    def replay(item):
        log = past + [Event("a", 0, 210), Event("a", item, 200), Event("a", 7, 300)]
        return evaluate_window(index, window(log, index.n, 200, 300), 0)

    first, logs = replay(5)
    second, _ = replay(6)
    for a, b in zip(first, second, strict=True):
        for key in ("policy", "ranked", "eligible", "displaced", "inserted", "cold_items"):
            assert a[key] == b[key]
        assert a["targets"] == "5" and b["targets"] == "6"
        if a["policy"] == "text":
            assert a["hits"] == 0 and b["hits"] == 1
    assert all(r["cold_targets"] == 0 and r["cold_recall"] is None for r in logs)


def test_batch_pairs_whole_logs(index):
    result = audit_batch(index, [11, 13], "sample")
    assert sum(r["selected"] for r in result.validation) == 2
    rows = [r for r in result.logs if r["cohort"] == "returning"]
    contrast = next(
        r
        for r in result.intervals
        if r["policy"] == "text" and r["baseline"] == "uniform" and r["metric"] == "ndcg"
    )
    left, right = [[r["ndcg"] for r in rows if r["policy"] == p] for p in ["text", "uniform"]]
    assert contrast["logs"] == len(left) == len(right) == 2
    assert (contrast["delta"], contrast["low"], contrast["high"]) == paired_delta(left, right)
    with pytest.raises(ValueError):
        audit_batch(index, [11, 11], "sample")
