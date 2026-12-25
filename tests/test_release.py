import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ir_recommendation.archive import restore
from ir_recommendation.benchmark import run
from ir_recommendation.cli import main
from ir_recommendation.data import catalog, queries
from ir_recommendation.metrics import measure, top
from ir_recommendation.retrieval import Index

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "docs" / "reference"


def table(file):
    with (REF / file).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("seed", [7, 19, 41])
def test_reference_arrays_and_top_five(index, split, seed):
    rows = {(r["model"], r["unit"]): r for r in table("rankings.csv") if int(r["seed"]) == seed}
    bundle = restore(REF / "weights" / f"models-{seed}.npz", index)

    def check(key, unit, ranked):
        assert [index.items[i].item_id for i in ranked] == rows[key, unit]["ranked"].split()

    for q in queries(index.items):
        if q.split == "test":
            check("two_tower", q.query_id, bundle.towers.rank(index, q.text))
            check("ranknet", q.query_id, bundle.reranker.rank(index, q.text))
    assert list(bundle.users) == list(np.array(split.users)[split.warm])
    for name, model in [("bpr", bundle.bpr), ("als", bundle.als)]:
        for user, row, seen in zip(
            bundle.users, model.scores, split.history[split.warm], strict=True
        ):
            check(name, user, top(row, 5, seen == 0))


def test_all_recorded_metrics_and_no_repeats(index, split):
    rows = table("rankings.csv")
    ids = {d.item_id: i for i, d in enumerate(index.items)}
    truth = {q.query_id: q.grades for q in queries(index.items) if q.split == "test"}
    users = {u: j for j, u in enumerate(split.users)}
    grouped = {}
    assert len(rows) == 3 * (6 * 24 + 7 * 216)
    for row in rows:
        ranked = [ids[x] for x in row["ranked"].split()]
        unit = row["unit"]
        if row["task"] == "search":
            grades = truth[unit]
        else:
            j = users[unit]
            assert not split.history[j, ranked].any()
            grades = dict.fromkeys(np.flatnonzero(split.targets[j]), 1)
        metrics = measure(ranked, grades)
        for key, value in metrics.items():
            assert value == pytest.approx(float(row[key]))
        grouped.setdefault((row["cohort"], row["model"], row["seed"]), []).append(
            metrics["ndcg"]
        )
    for row in table("metrics.csv"):
        ndcg = grouped[row["cohort"], row["model"], row["seed"]]
        assert len(ndcg) == int(row["units"])
        assert np.mean(ndcg) == pytest.approx(float(row["ndcg"]))


def test_checkpoint_rejects_misaligned_catalog():
    reverse = Index(catalog()[::-1])
    with pytest.raises(ValueError):
        restore(REF / "weights" / "models-7.npz", reverse)


@pytest.mark.parametrize("method", ["tfidf", "bm25", "lsa", "rrf", "two_tower", "ranknet"])
def test_query_cli(capsys, method):
    main(
        [
            "search",
            "ranking documents",
            "--method",
            method,
            "--explain",
            "--json",
            "--weights",
            str(REF / "weights" / "models-7.npz"),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert len(result) == 5 and "bm25_terms" in result[0]


def test_custom_csv_recommendation(capsys):
    path = ROOT / "examples"
    main(
        [
            "recommend",
            "--catalog",
            str(path / "catalog.csv"),
            "--events",
            str(path / "events.csv"),
            "--seen",
            "a1",
            "--json",
        ]
    )
    results = json.loads(capsys.readouterr().out)
    assert results[0]["item_id"] == "a2"
    assert all(i["item_id"] != "a1" for i in results)


def test_custom_csv_content_only(capsys):
    main(
        [
            "recommend",
            "--catalog",
            str(ROOT / "examples" / "catalog.csv"),
            "--method",
            "content",
            "--seen",
            "a1",
            "--json",
        ]
    )
    assert len(json.loads(capsys.readouterr().out)) == 5


@pytest.mark.parametrize(
    "args",
    [
        ["search", "abc", "--method", "ranknet"],
        ["recommend", "--user", "nobody"],
        ["search", "test", "-k", "0"],
        ["recommend", "--seen", "unknown"],
    ],
)
def test_invalid_cli(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_fresh_run_only(tmp_path):
    out = tmp_path / "quick"
    main(["benchmark", "--out", str(out), "--quick"])
    assert (out / "benchmark.png").read_bytes().startswith(b"\x89PNG")
    assert (out / "weights" / "models-7.npz").exists()
    with pytest.raises(FileExistsError):
        run(out)
    with pytest.raises(ValueError):
        run(tmp_path / "bad", seeds=[1, 1])
