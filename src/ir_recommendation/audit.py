"""Opt-in experiments. All output belongs to a fresh run directory."""

import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

from .archive import index_digest
from .audit_report import reader_report, search_report
from .benchmark import WEIGHTS, write_rows
from .cold_audit import audit_batch
from .data import catalog, queries
from .plots import reader_figure, search_figure
from .retrieval import RRF_CONSTANT, SOURCE_DEPTH, Index
from .search_audit import CANDIDATE_FIELDS, DEFAULT_POOLS, audit_search


def log_batches(seeds=None, quick=False):
    """Keep the shipped log and both explored batches separate even for subsets."""
    if seeds is None:
        count = 2 if quick else 20
        seeds = [2718, *range(101, 101 + count), *range(121, 121 + count)]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Use distinct nonnegative log seeds")
    batches = defaultdict(list)
    for seed in seeds:
        if seed == 2718:
            label = "original"
        elif 101 <= seed <= 120:
            label = "exploration_1"
        elif 121 <= seed <= 140:
            label = "exploration_2"
        else:
            label = "additional"
        batches[label].append(seed)
    return dict(batches)


def run_audit(
    folder,
    *,
    quick=False,
    pools=None,
    log_seeds=None,
    search_only=False,
    catalog_path=None,
    query_path=None,
    qrels_path=None,
):
    paths = dict(catalog=catalog_path, queries=query_path, qrels=qrels_path)
    custom = any(paths.values())
    if custom and not (search_only and all(paths.values())):
        raise ValueError("Use --search-only with all of --catalog, --queries and --qrels")
    if search_only and log_seeds is not None:
        raise ValueError("Omit --log-seeds when using --search-only")
    batches = {} if search_only else log_batches(log_seeds, quick)
    pools = DEFAULT_POOLS if pools is None else tuple(pools)
    index = Index(catalog(catalog_path))
    query_set = queries(index.items, query_path, qrels_path)
    root = Path(folder)
    if root.exists():
        raise FileExistsError(f"Choose a fresh --out directory. {root} already exists")
    search = audit_search(index, query_set, pools)
    root.mkdir(parents=True, exist_ok=False)
    settings = dict(
        quick=quick,
        search_only=search_only,
        cutoff=5,
        collection={k: str(v) for k, v in paths.items()} if custom else "bundled",
        cards=index.n,
        index_digest=index_digest(index),
        pools=pools,
        rrf_source_depth=SOURCE_DEPTH,
        rrf_constant=RRF_CONSTANT,
        frozen_train_pool=20,
        ranknet_epochs=100,
        selection="minimum validation pair loss",
        bootstrap=dict(
            seed=7,
            draws=3000,
            confidence=0.95,
            units=["query"] if search_only else ["query", "log"],
        ),
        log_batches=batches,
    )
    if batches:
        settings.update(
            validation_interval=[100, 200],
            test_interval=[200, 300],
            content_weights=WEIGHTS,
            tie_break="lowest content weight",
        )
    (root / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    write_rows(root / "search_candidates.csv", search.candidates, fields=CANDIDATE_FIELDS)
    write_rows(root / "search_queries.csv", search.queries)
    write_rows(root / "search_summary.csv", search.summary)
    write_rows(root / "search_deltas.csv", search.deltas)
    search_figure(search.summary, root / "search.png")
    report = search_report(search, custom=custom)
    if batches:
        results = []
        for name, seeds in batches.items():
            print(f"{name} | evaluating {len(seeds)} simulated log(s)", flush=True)
            results.append(audit_batch(index, seeds, name))
        for table in ("validation", "decisions", "logs", "summary", "intervals"):
            rows = list(chain.from_iterable(getattr(r, table) for r in results))
            write_rows(root / f"reader_{table}.csv", rows)
        reader_figure(results, root / "readers.png")
        report.extend(reader_report(results, quick=quick))
    (root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
