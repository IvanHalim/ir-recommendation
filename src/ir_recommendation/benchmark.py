"""End-to-end fixed-data benchmark with per-query and per-reader audit trails."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import catalog, events, queries, window
from .metrics import diversity, measure, top
from .ranking import fit_reranker, fit_towers
from .recommend import Shelf, rerank, score_sets
from .retrieval import Index

METRICS = ("precision", "recall", "rr", "ap", "ndcg")


def tune_weight(index, validation, k=5):
    """Choose content weight by warm validation NDCG. Break ties toward co-reads."""
    x = validation.history
    shelf = Shelf(index, x)
    parts = shelf.components(x)
    ids = np.flatnonzero(validation.warm & validation.active)
    if not len(ids):
        raise ValueError("No returning readers with validation targets")
    curve = {}
    for weight in (0.0, 0.25, 0.50, 0.75, 1.0):
        scores = weight * parts["content"] + (1 - weight) * parts["item_knn"]
        values = []
        for i in ids:
            target = dict.fromkeys(np.flatnonzero(validation.targets[i]), 1)
            values.append(measure(top(scores[i], k, x[i] == 0), target, k)["ndcg"])
        curve[weight] = float(np.mean(values))
    return max(curve, key=curve.get), curve


def evaluate_search(index, query_set, ranker, towers, k=5):
    for q in query_set:
        if q.split != "test":
            continue
        ranks = {m: index.rank(q.text, m, k) for m in ("tfidf", "bm25", "lsa", "rrf")}
        ranks["two_tower"] = towers.rank(index, q.text, k)
        ranks["ranknet"] = ranker.rank(index, q.text, k)
        for method, ids in ranks.items():
            yield ("search", "test", q.query_id, method, ids, q.grades)


def evaluate_readers(shelf, split, scores, k=5):
    for i in np.flatnonzero(split.active):
        cohort = "warm" if split.warm[i] else "cold"
        truth = dict.fromkeys(np.flatnonzero(split.targets[i]), 1)
        seen = split.history[i].astype(bool)
        rankings = {name: top(table[i], k, ~seen) for name, table in scores.items()}
        rankings["mmr"] = rerank(scores["hybrid"][i], seen, shelf.similarity, k, 0.45)
        for name, ids in rankings.items():
            yield ("recommend", cohort, split.users[i], name, ids, truth)


def summarize(rows, n):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[col] for col in ["task", "cohort", "seed", "model"])].append(row)
    result = []
    for (task, cohort, seed, method), group in buckets.items():
        record = dict(task=task, cohort=cohort, seed=seed, model=method, units=len(group))
        for key in (*METRICS, "diversity"):
            record[key] = float(np.mean([row[key] for row in group]))
        record["coverage"] = len({i for row in group for i in row["ranked"].split()}) / n
        result.append(record)
    return result


def write_rows(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(folder, *, seeds=(7, 19, 41), quick=False):
    """The split stays fixed across seeds. Only learned parameters vary."""
    import torch

    from .plots import benchmark_figure

    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Use distinct nonnegative integer seeds")
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    weights = root / "weights"
    weights.mkdir()
    torch.set_num_threads(1)
    items = catalog()
    index = Index(items)
    qs = queries(items)
    log = events(items)
    valid = window(log, index.n, 100, 200)
    split = window(log, index.n, 200, 300)
    weight, curve = tune_weight(index, valid)
    shelf = Shelf(index, split.history)
    ranker = fit_reranker(index, qs, epochs=12 if quick else 100)
    rows = []
    settings = {
        "seeds": list(seeds),
        "quick": quick,
        "cutoff": 5,
        "test_interval": [200, 300],
        "weight": weight,
        "validation_ndcg": curve,
        "ranknet_epoch": int(ranker.history[:, 1].argmin() + 1),
    }
    (root / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    for seed in seeds:
        print(f"Seed {seed} | training retrieval and recommendation models", flush=True)
        towers = fit_towers(index, seed, epochs=10 if quick else 70)
        scores, factors = score_sets(shelf, split.history, weight, seed, quick)
        np.savez_compressed(
            weights / f"models-{seed}.npz",
            vocab=np.array(index.words),
            item_ids=np.array([i.item_id for i in items]),
            user_ids=np.array(split.users)[split.warm],
            embedding=towers.embedding,
            documents=towers.documents,
            ranknet=ranker.weights,
            als_users=factors["als"].users,
            als_items=factors["als"].items,
            bpr_users=factors["bpr"].users,
            bpr_items=factors["bpr"].items,
            tower_loss=towers.history,
            ranknet_loss=ranker.history,
            als_loss=factors["als"].history,
            bpr_loss=factors["bpr"].history,
        )
        for stream in [
            evaluate_search(index, qs, ranker, towers),
            evaluate_readers(shelf, split, scores),
        ]:
            for task, cohort, unit, method, ids, truth in stream:
                metrics = measure(ids, truth)
                rows.append(
                    dict(
                        task=task,
                        cohort=cohort,
                        seed=seed,
                        unit=unit,
                        model=method,
                        **metrics,
                        diversity=diversity(ids, shelf.similarity),
                        ranked=" ".join(items[i].item_id for i in ids),
                    )
                )
    summary = summarize(rows, index.n)
    write_rows(root / "rankings.csv", rows)
    write_rows(root / "metrics.csv", summary)
    benchmark_figure(summary, root / "benchmark.png")
    return summary
