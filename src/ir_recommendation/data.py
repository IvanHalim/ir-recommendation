"""Catalog, judged queries and chronological implicit-feedback splits."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("resources")


@dataclass(frozen=True)
class Item:
    item_id: str
    title: str
    summary: str
    tags: str = ""
    topic: str = "General"


@dataclass(frozen=True)
class Query:
    query_id: str
    split: str
    text: str
    grades: dict[int, int]


@dataclass(frozen=True)
class Event:
    user_id: str
    item: int
    time: int


@dataclass(frozen=True)
class Window:
    users: tuple[str, ...]
    history: np.ndarray
    targets: np.ndarray
    start: int
    end: int

    @property
    def warm(self):
        return self.history.any(1)

    @property
    def active(self):
        return self.targets.any(1)


def rows(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(columns) <= set(reader.fieldnames):
            raise ValueError(f"{path} requires columns {', '.join(columns)}")
        for r in reader:
            if None in r or any(not (r.get(c) or "").strip() for c in columns):
                raise ValueError(f"Malformed row at {path} line {reader.line_num}")
            yield {k: (v or "").strip() for k, v in r.items()}


def catalog(path=None):
    items = []
    ids = set()
    for r in rows(path or DATA / "catalog.csv", ["item_id", "title", "summary"]):
        if r["item_id"] in ids:
            raise ValueError(f"Duplicate item {r['item_id']}")
        ids.add(r["item_id"])
        items.append(
            Item(
                r["item_id"],
                r["title"],
                r["summary"],
                r.get("tags", ""),
                r.get("topic") or "General",
            )
        )
    if not items:
        raise ValueError("Catalog is empty")
    return tuple(items)


def queries(items, query_path=None, qrels_path=None):
    qset = {}
    index = {item.item_id: i for i, item in enumerate(items)}
    for r in rows(query_path or DATA / "queries.csv", ["query_id", "split", "query"]):
        key = r["query_id"]
        if key in qset or r["split"] not in ("train", "valid", "test"):
            raise ValueError("Duplicate query or invalid split")
        qset[key] = Query(key, r["split"], r["query"], {})
    for r in rows(qrels_path or DATA / "qrels.csv", ["query_id", "item_id", "grade"]):
        if r["item_id"] not in index or r["query_id"] not in qset:
            raise ValueError("Unrecognized query or item in relevance judgments")
        i = index[r["item_id"]]
        q = qset[r["query_id"]]
        grade = int(r["grade"])
        if i in q.grades or grade not in (1, 2, 3):
            raise ValueError("Duplicate judgment or grade outside 1, 2, 3")
        q.grades[i] = grade
    if not qset or not all(q.grades for q in qset.values()):
        raise ValueError("Each query needs at least one positive judgment")
    return tuple(qset.values())


def events(items, path=None):
    ids = {d.item_id: j for j, d in enumerate(items)}
    log = []
    for r in rows(path or DATA / "events.csv", ["user_id", "item_id", "time"]):
        if r["item_id"] not in ids:
            raise ValueError(f"Unknown item {r['item_id']}")
        log.append(Event(r["user_id"], ids[r["item_id"]], int(r["time"])))
    if not log:
        raise ValueError("Event log is empty")
    return tuple(sorted(log, key=lambda e: (e.time, e.user_id, e.item)))


def window(log, n_items, start, end):
    """Build a past matrix before start and unseen targets in [start, end)."""
    if end <= start or n_items < 1:
        raise ValueError("Use start < end and a positive item count")
    users = tuple(sorted({e.user_id for e in log if e.time < end}))
    positions = {key: i for i, key in enumerate(users)}
    past = np.zeros((len(users), n_items))
    future = np.zeros_like(past, dtype=bool)
    for e in log:
        if e.time >= end:
            continue
        if not 0 <= e.item < n_items:
            raise ValueError("Event outside the catalog")
        if e.time < start:
            past[positions[e.user_id], e.item] = 1
        else:
            future[positions[e.user_id], e.item] = True
    future[past > 0] = False
    return Window(users, past, future, start, end)
