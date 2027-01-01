"""Run the opt-in audit as a user, including a collection with no test matches."""

import csv
import json

import pytest

from ir_recommendation.audit import log_batches
from ir_recommendation.cli import main


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_explored_batches_stay_separate():
    assert log_batches() == {
        "original": [2718],
        "exploration_1": list(range(101, 121)),
        "exploration_2": list(range(121, 141)),
    }
    quick = log_batches(quick=True)
    assert quick["original"] == [2718]
    assert 0 < len(quick["exploration_1"]) < 20
    assert 0 < len(quick["exploration_2"]) < 20


def test_audit_traces_and_fresh_output(tmp_path):
    out = tmp_path / "logs"
    args = [
        "audit",
        "--quick",
        "--pools",
        "10",
        "20",
        "--log-seeds",
        "120",
        "121",
        "141",
        "--out",
        str(out),
    ]
    main(args)
    settings = json.loads((out / "settings.json").read_text())
    assert settings["log_batches"] == {
        "exploration_1": [120],
        "exploration_2": [121],
        "additional": [141],
    }
    assert settings["pools"] == [10, 20]
    report = (out / "report.md").read_text(encoding="utf-8")
    for key in ("search", "readers"):
        assert f"({key}.png)" in report
        assert (out / f"{key}.png").read_bytes().startswith(b"\x89PNG")
    for path in out.glob("*.csv"):
        assert f"({path.name})" in report and read_table(path)
    assert {r["cohort"] for r in read_table(out / "reader_logs.csv")} == {
        "returning",
        "first_time",
    }
    with pytest.raises(SystemExit):
        main(args)
    assert (out / "report.md").read_text(encoding="utf-8") == report


def test_custom_csvs_fit_their_own_model_and_keep_empty_queries(tmp_path):
    args = ["audit", "--search-only", "--pools", "2"]
    for name, csv_data in {
        "catalog": "item_id,title,summary\na,red,green\nb,blue,red\nc,green,green\n",
        "queries": "query_id,split,query\n1,train,red\n2,valid,blue red\n3,test,yellow\n",
        "qrels": "query_id,item_id,grade\n1,b,3\n2,b,2\n3,c,3\n",
    }.items():
        path = tmp_path / f"{name}.csv"
        path.write_text(csv_data, encoding="utf-8")
        args.extend([f"--{name}", str(path)])
    out = tmp_path / "custom"
    main([*args, "--out", str(out)])
    assert not list(out.glob("reader*"))
    assert not read_table(out / "search_candidates.csv")
    assert "ranknet_score" in (out / "search_candidates.csv").read_text()
    rows = read_table(out / "search_queries.csv")
    assert {r["experiment"] for r in rows} == {"frozen", "retrained"}
    assert all(r["query_id"] == "3" and r["actual_size"] == "0" for r in rows)
    assert "Q055" not in (out / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args",
    [
        ["--search-only", "--catalog", "items.csv"],
        ["--log-seeds", "5", "5"],
        ["--log-seeds", "-1"],
        ["--pools", "1"],
        ["--search-only", "--log-seeds", "7"],
    ],
)
def test_conflicting_or_invalid_settings(tmp_path, args):
    with pytest.raises(SystemExit) as error:
        main(["audit", "--out", str(tmp_path / "out"), *args])
    assert error.value.code == 2
    assert not (tmp_path / "out").exists()
