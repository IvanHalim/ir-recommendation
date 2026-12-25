"""Top-k metrics with graded gains, deterministic ordering and paired resampling."""

import numpy as np


def top(scores, k, eligible=None):
    """Higher is better. Break exact ties by the original item index."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or k < 1:
        raise ValueError("Expected finite scores and a positive cutoff")
    mask = (
        np.ones(len(scores), dtype=bool)
        if eligible is None
        else np.asarray(eligible, dtype=bool)
    )
    if mask.shape != scores.shape:
        raise ValueError("Eligibility and score shapes differ")
    ids = np.flatnonzero(mask)
    return ids[np.argsort(-scores[ids], kind="stable")[:k]]


def measure(ranked, grades, k=5):
    """Precision divides by k even for a short list. AP divides by min(k, positives)."""
    if k < 1 or not grades or any(g not in (1, 2, 3) for g in grades.values()):
        raise ValueError("Pass a positive cutoff and one or more grades in 1..3")
    ids = list(ranked)[:k]
    if len(ids) != len(set(ids)):
        raise ValueError("A ranking cannot repeat items")
    rel = np.array([grades.get(i, 0) for i in ids], dtype=float)
    hit = rel > 0
    ranks = np.arange(1, len(rel) + 1)
    ideal = np.sort(list(grades.values()))[::-1][:k]

    def dcg(values):
        return np.sum((np.exp2(values) - 1) / np.log2(np.arange(len(values)) + 2))

    return {
        "precision": float(hit.sum() / k),
        "recall": float(hit.sum() / len(grades)),
        "rr": float(1 / ranks[hit][0]) if hit.any() else 0.0,
        "ap": float(np.sum(hit * np.cumsum(hit) / ranks) / min(k, len(grades))),
        "ndcg": float(dcg(rel) / dcg(ideal)),
    }


def paired_delta(a, b, *, seed=7, repeats=3000):
    """Percentile interval for the mean paired difference a minus b."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not len(a)
        or repeats < 1
        or not np.isfinite(a - b).all()
    ):
        raise ValueError("Expected two aligned finite vectors and positive repeats")
    d = a - b
    boot = np.random.default_rng(seed).choice(d, size=(repeats, len(d))).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def diversity(ranked, similarity):
    if len(ranked) < 2:
        return 0.0
    a = similarity[np.ix_(ranked, ranked)]
    return float((1 - a[np.triu_indices(len(a), 1)]).mean())
