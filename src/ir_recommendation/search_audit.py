"""Separate the cost of missing candidates from the cost of ordering them."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .metrics import measure, paired_delta, top
from .ranking import FEATURES, candidates, fit_reranker

DEFAULT_POOLS = (5, 10, 20, 40)
FEATURE_KEYS = tuple(name.lower().replace("-", "").replace(" ", "_") for name in FEATURES)
CANDIDATE_FIELDS = (
    "experiment",
    "pool",
    "actual_size",
    "query_id",
    "item_id",
    "grade",
    "rrf_rank",
    "ranknet_score",
    "final_rank",
    *FEATURE_KEYS,
)
METRICS = (
    "candidate_recall",
    "rrf_ndcg",
    "ranknet_ndcg",
    "oracle_ndcg",
    "retrieval_loss",
    "ordering_loss",
)


@dataclass
class SearchAudit:
    queries: list[dict]
    candidates: list[dict]
    summary: list[dict]
    deltas: list[dict]


def trace_query(index, query, ranker, pool, experiment="frozen"):
    """Rank in RRF order on ties, then use judgments to score the decisions."""
    ids = candidates(index, query.text, pool)
    features = index.features(query.text)[ids]
    scores = features @ ranker.weights
    order = top(scores, pool)
    ranked = ids[order]
    final_ranks = np.argsort(order) + 1

    grades = query.grades
    oracle = sorted(ids, key=lambda i: -grades.get(i, 0))
    ceiling = measure(oracle, grades)["ndcg"]
    actual = measure(ranked, grades)["ndcg"]
    fusion = measure(ids, grades)["ndcg"]
    retrieval_loss = 1 - ceiling
    ordering_loss = ceiling - actual
    if max(actual, fusion) > ceiling + 1e-12 or not np.isclose(
        1 - actual, retrieval_loss + ordering_loss, atol=1e-12, rtol=0
    ):
        raise AssertionError(f"Invalid oracle or loss decomposition for {query.query_id}")

    common = dict(
        experiment=experiment, pool=pool, actual_size=len(ids), query_id=query.query_id
    )
    missing = [index.items[i].item_id for i in grades if i not in ids]
    row = dict(
        **common,
        query=query.text,
        ranked=" ".join(index.items[i].item_id for i in ranked[:5]),
        missing=" ".join(missing),
        candidate_recall=(len(grades) - len(missing)) / len(grades),
        rrf_ndcg=fusion,
        ranknet_ndcg=actual,
        oracle_ndcg=ceiling,
        retrieval_loss=retrieval_loss,
        ordering_loss=ordering_loss,
    )
    details = []
    for j, i in enumerate(ids):
        contributions = (features[j] * ranker.weights).tolist()
        details.append(
            dict(
                **common,
                item_id=index.items[i].item_id,
                grade=grades.get(i, 0),
                rrf_rank=j + 1,
                ranknet_score=float(scores[j]),
                final_rank=int(final_ranks[j]),
                **dict(zip(FEATURE_KEYS, contributions, strict=True)),
            )
        )
    return row, details


def _summarize(rows, ranker):
    sizes = [r["actual_size"] for r in rows]
    best = int(ranker.history[:, 1].argmin())
    return dict(
        experiment=rows[0]["experiment"],
        pool=rows[0]["pool"],
        units=len(rows),
        actual_size=float(np.mean(sizes)),
        min_size=min(sizes),
        max_size=max(sizes),
        train_pool=ranker.pool,
        epoch=best + 1,
        validation_loss=float(ranker.history[best, 1]),
        **{m: float(np.mean([r[m] for r in rows])) for m in METRICS},
        **{f"weight_{k}": float(w) for k, w in zip(FEATURE_KEYS, ranker.weights, strict=True)},
    )


def _paired(groups, pools):
    """Pair by query ID, even when a query produced zero candidates."""

    def compare(experiment, pool, metric, baseline, baseline_pool):
        left = groups[experiment, pool]
        right = groups[baseline, baseline_pool] if baseline != "rrf" else left
        reference = "rrf_ndcg" if baseline == "rrf" else metric
        delta, low, high = paired_delta(
            [r[metric] for r in left.values()], [right[q][reference] for q in left]
        )
        return dict(
            experiment=experiment,
            pool=pool,
            metric=metric,
            baseline=baseline,
            baseline_pool=baseline_pool,
            units=len(left),
            delta=delta,
            low=low,
            high=high,
        )

    for pool in pools:
        for experiment in ("frozen", "retrained"):
            yield compare(experiment, pool, "ranknet_ndcg", "rrf", pool)
        yield compare("retrained", pool, "ranknet_ndcg", "frozen", pool)
    for small, large in combinations(sorted(pools), 2):
        # Candidate and oracle scores are independent of the reranker weights.
        for metric in ("candidate_recall", "oracle_ndcg", "ranknet_ndcg"):
            yield compare("frozen", large, metric, "frozen", small)
        yield compare("retrained", large, "ranknet_ndcg", "retrained", small)


def audit_search(index, query_set, pools=DEFAULT_POOLS):
    """Fit the deterministic original ranker once, then vary inference and training pools."""
    pools = tuple(pools)
    if (
        not pools
        or any(type(p) is not int or p < 2 for p in pools)
        or len(set(pools)) != len(pools)
    ):
        raise ValueError("Use distinct integer pools of at least 2 for pairwise training")
    query_set = tuple(query_set)
    if not {"train", "valid", "test"} <= {q.split for q in query_set}:
        raise ValueError("Supply train, valid and test queries")
    if len({q.query_id for q in query_set}) != len(query_set):
        raise ValueError("Use unique query IDs across splits")
    development = [q for q in query_set if q.split in ("train", "valid")]
    test = [q for q in query_set if q.split == "test"]
    # RankNet starts from zeros for every benchmark seed. The depth-20 fit
    # serves both as the frozen model and as the depth-20 retraining control.
    original = fit_reranker(index, development, pool=20)
    result = SearchAudit([], [], [], [])
    groups = {}
    for pool in pools:
        refit = (
            original if pool == original.pool else fit_reranker(index, development, pool=pool)
        )
        for experiment, ranker in (("frozen", original), ("retrained", refit)):
            rows = []
            for q in test:
                row, details = trace_query(index, q, ranker, pool, experiment)
                rows.append(row)
                result.candidates.extend(details)
            groups[experiment, pool] = {r["query_id"]: r for r in rows}
            result.queries.extend(rows)
            result.summary.append(_summarize(rows, ranker))
    result.deltas = list(_paired(groups, pools))
    return result
