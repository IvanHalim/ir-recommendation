"""Search a catalog, recommend from history or train the full benchmark."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .archive import restore
from .data import catalog, events, window
from .metrics import top
from .recommend import Shelf, rerank
from .retrieval import Index


def search(args, idx):
    if args.method in ("two_tower", "ranknet"):
        if not args.weights:
            raise ValueError(
                "Provide --weights pointing at the matching models-<seed>.npz file"
            )
        bundle = restore(args.weights, idx)
        if args.method == "two_tower":
            scores = bundle.towers.scores(idx, args.query)
            ids = top(scores, args.k, scores > 1e-10)
        else:
            scores = idx.features(args.query) @ bundle.reranker.weights
            ids = bundle.reranker.rank(idx, args.query, args.k)
    else:
        scores = idx.scores(args.query, args.method)
        ids = top(scores, args.k, scores > 1e-10)
    return [
        {
            "item_id": idx.items[i].item_id,
            "title": idx.items[i].title,
            "score": float(scores[i]),
            **({"bm25_terms": idx.explain(args.query, i)} if args.explain else {}),
        }
        for i in ids
    ]


def recommend(args, idx):
    if args.catalog and not args.events and args.method != "content":
        raise ValueError("Supply --events for your catalog or use --method content")
    ids = {d.item_id: i for i, d in enumerate(idx.items)}
    if args.catalog and not args.events:
        if args.user or not args.seen:
            raise ValueError("Without events use --seen with at least one item")
        x = np.zeros((1, idx.n))
        users = ()
    else:
        log = events(idx.items, args.events)
        before = (
            args.before
            if args.before is not None
            else (max(e.time for e in log) + 1 if args.events else 200)
        )
        split = window(log, idx.n, before, before + 1)
        x = split.history[split.warm]
        users = tuple(np.array(split.users)[split.warm].tolist())
        if not len(x):
            raise ValueError("No events before the cutoff")
    seen = set()
    if args.user is not None:
        if args.user not in users:
            raise ValueError(
                "Reader has no visible history. Omit --user to use the new reader fallback"
            )
        seen.update(np.flatnonzero(x[users.index(args.user)]))
    for key in args.seen or ():
        if key not in ids:
            raise ValueError(f"Unknown item {key}")
        seen.add(ids[key])
    h = np.zeros((1, idx.n))
    h[0, list(seen)] = 1
    shelf = Shelf(idx, x)
    if args.method == "hybrid":
        order, scores = shelf.recommend(seen, args.k, args.weight, args.diversity)
    else:
        scores = shelf.components(h)[args.method][0]
        order = rerank(scores, h[0], shelf.similarity, args.k, args.diversity)
    return [
        {
            "item_id": idx.items[i].item_id,
            "title": idx.items[i].title,
            "score": float(scores[i]),
        }
        for i in order
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--catalog", type=Path)
    base.add_argument("-k", "--top", type=int, default=5, dest="k")
    base.add_argument("--json", action="store_true")
    find = sub.add_parser("search", parents=[base], help="Rank documents for a query")
    find.add_argument("query")
    find.add_argument(
        "--method",
        choices=["bm25", "tfidf", "lsa", "rrf", "two_tower", "ranknet"],
        default="bm25",
    )
    find.add_argument(
        "--explain", action="store_true", help="Show lexical evidence as BM25 contributions"
    )
    find.add_argument("--weights", type=Path)
    rec = sub.add_parser("recommend", parents=[base], help="Recommend unread items")
    rec.add_argument("--events", type=Path)
    rec.add_argument("--user", help="Read a history from the event log")
    rec.add_argument("--before", type=int, help="Only include earlier events")
    rec.add_argument("--seen", nargs="+", help="Add one or more item IDs to history")
    rec.add_argument(
        "--method", choices=["popular", "content", "item_knn", "hybrid"], default="hybrid"
    )
    rec.add_argument(
        "--weight", type=float, default=0.5, help="Content contribution to hybrid score"
    )
    rec.add_argument(
        "--diversity", type=float, default=0.0, help="MMR penalty from 0 through 1"
    )
    study = sub.add_parser("benchmark", help="Run bundled experiments in a new folder")
    study.add_argument("--out", type=Path)
    study.add_argument("--quick", action="store_true")
    study.add_argument("--pool", type=int, default=20, help="RankNet candidate count")
    study.add_argument("--seeds", nargs="+", type=int)
    audit = sub.add_parser("audit", help="Trace search pools and fifth-slot decisions")
    audit.add_argument("--out", type=Path, help="Fresh output directory")
    audit.add_argument("--quick", action="store_true", help="Use two logs per explored batch")
    audit.add_argument(
        "--pools", type=int, nargs="+", help="Fusion pool sizes (default 5 10 20 40)"
    )
    audit.add_argument(
        "--log-seeds", type=int, nargs="+", help="Replace the default reader log seeds"
    )
    audit.add_argument("--search-only", action="store_true", help="Skip simulated logs")
    for name in ("catalog", "queries", "qrels"):
        audit.add_argument(f"--{name}", type=Path, help=f"Custom {name} CSV for --search-only")
    args = p.parse_args(argv)
    try:
        if args.command == "audit":
            from .audit import run_audit

            path = args.out or Path("runs") / datetime.now().strftime("audit-%Y%m%d-%H%M%S-%f")
            run_audit(
                path,
                quick=args.quick,
                pools=args.pools,
                log_seeds=args.log_seeds,
                search_only=args.search_only,
                catalog_path=args.catalog,
                query_path=args.queries,
                qrels_path=args.qrels,
            )
            print(f"Wrote audit tables, figures and report to {path}")
            return
        if args.command == "benchmark":
            from .benchmark import run

            path = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            seeds = args.seeds or ([7] if args.quick else [7, 19, 41])
            summary = run(path, seeds=seeds, quick=args.quick, pool=args.pool)
            print(f"Wrote {len(summary)} metric rows to {path}")
            return
        if args.k < 1:
            raise ValueError("Use a positive cutoff")
        idx = Index(catalog(args.catalog))
        results = search(args, idx) if args.command == "search" else recommend(args, idx)
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return
        if not results:
            print("No eligible results.")
        for i, result in enumerate(results, 1):
            print(f"{i:2d}  {result['item_id']}  {result['score']:.5f}  {result['title']}")
            if "bm25_terms" in result:
                print("    BM25 terms", json.dumps(result["bm25_terms"], ensure_ascii=False))
    except (ValueError, OSError, KeyError) as e:
        p.error(str(e))
