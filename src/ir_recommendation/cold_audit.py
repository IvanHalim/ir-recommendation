"""Audit the last recommendation using only text and the history at each cutoff."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .benchmark import tune_weight
from .data import events, window
from .metrics import paired_delta, top
from .recommend import Shelf
from .simulation import simulated_log

DISCOUNTS = 1 / np.log2(np.arange(2, 7))
READER_MEANS = ("ndcg", "cold_ndcg", "warm_ndcg", "cold_exposure", "cold_slots")
METRICS = (*READER_MEANS, "cold_recall", "coverage")


@dataclass
class Batch:
    """Flat tables, with one bootstrap unit per simulated log."""

    validation: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    logs: list[dict] = field(default_factory=list)
    summary: list[dict] = field(default_factory=list)
    intervals: list[dict] = field(default_factory=list)


def fifth_choices(ranked, seen, cold, similarities):
    """Eligible cold cards in text order. Only the best one must have positive support."""
    if len(ranked) != 5 or cold[ranked].any() or not seen.any():
        return np.array([], dtype=int)
    options = top(similarities, len(cold), cold & ~seen)
    if not len(options) or similarities[options[0]] <= 0:
        return np.array([], dtype=int)
    return options


def _alternatives(scores, seen, cold, similarities):
    """One row per equally likely list. No held-out choices enter this step."""
    lists = {name: top(row, 5, ~seen)[None, :] for name, row in scores.items()}
    base = lists["selected"]
    options = fifth_choices(base[0], seen, cold, similarities)
    if seen.any():
        if len(options):
            uniform = np.repeat(base, len(options), axis=0)
            uniform[:, -1] = options
            lists["text"], lists["uniform"] = uniform[:1], uniform
        else:
            lists["text"] = lists["uniform"] = base
    return lists, options


def _outcomes(lists, target, cold):
    """Average over possible lists using one ideal score for both kinds of hit."""
    hit = target[lists]
    exposed = cold[lists]
    discount = DISCOUNTS[: lists.shape[1]] / DISCOUNTS[: target.sum()].sum()
    cold_hit = hit & exposed
    warm_hit = hit & ~exposed
    cold_ndcg = float((cold_hit @ discount).mean())
    warm_ndcg = float((warm_hit @ discount).mean())
    return dict(
        hits=float(hit.sum(axis=1).mean()),
        cold_hits=float(cold_hit.sum(axis=1).mean()),
        warm_hits=float(warm_hit.sum(axis=1).mean()),
        ndcg=cold_ndcg + warm_ndcg,
        cold_ndcg=cold_ndcg,
        warm_ndcg=warm_ndcg,
        cold_exposure=float(exposed.any(axis=1).mean()),
        cold_slots=float(exposed.mean()),
    )


def evaluate_window(index, split, weight):
    """Return reader decisions and cohort metrics. The content weight is already fixed."""
    if not 0 <= weight <= 1:
        raise ValueError("Content weight must be in [0, 1]")
    x = split.history
    cold = ~x.any(axis=0)
    shelf = Shelf(index, x)
    parts = shelf.components(x)
    scores = {name: parts[name] for name in ("item_knn", "content")}
    for name, w in [("fixed", 0.5), ("selected", weight)]:
        scores[name] = w * parts["content"] + (1 - w) * parts["item_knn"]
    # Use the unscaled sum. A popularity fallback is not a text match.
    similarities = x @ shelf.similarity
    decisions, logs = [], []
    groups = defaultdict(list)
    absent = defaultdict(lambda: np.ones(index.n))

    def names(ids):
        return " ".join(index.items[i].item_id for i in ids)

    cold_items = names(np.flatnonzero(cold))
    for i in np.flatnonzero(split.active):
        seen = x[i].astype(bool)
        lists, options = _alternatives(
            {name: table[i] for name, table in scores.items()}, seen, cold, similarities[i]
        )
        cohort = "returning" if seen.any() else "first_time"
        target = split.targets[i]
        reader = dict(
            user=split.users[i],
            cohort=cohort,
            seen=names(np.flatnonzero(seen)),
            targets=names(np.flatnonzero(target)),
            cold_items=cold_items,
            cold_targets=int((target & cold).sum()),
        )
        for policy, shown in lists.items():
            eligible = bool(len(options)) and policy in {"selected", "text", "uniform"}
            changed = eligible and policy != "selected"
            displaced = lists["selected"][0, -1] if changed else None
            # When the fifth slot is random, record only the guaranteed prefix in ranked.
            ranked = shown[0, :-1] if changed and policy == "uniform" else shown[0]
            row = dict(
                **reader,
                policy=policy,
                ranked=names(ranked),
                eligible=eligible,
                best_similarity=float(similarities[i, options[0]]) if eligible else None,
                displaced=index.items[displaced].item_id if changed else "",
                inserted=names(shown[:, -1]) if changed else "",
                displaced_hit=int(target[displaced]) if changed else None,
                inserted_hit=float(target[shown[:, -1]].mean()) if changed else None,
                **_outcomes(shown, target, cold),
            )
            decisions.append(row)
            groups[cohort, policy].append(row)
            # Each list contains unique cards. Independent draws multiply miss probabilities.
            p = np.bincount(shown.ravel(), minlength=index.n) / len(shown)
            absent[cohort, policy] *= 1 - p

    for (cohort, policy), rows in groups.items():
        targets = sum(r["cold_targets"] for r in rows)
        hits = sum(r["cold_hits"] for r in rows)
        logs.append(
            dict(
                cohort=cohort,
                policy=policy,
                selected_weight=weight,
                readers=len(rows),
                eligible=sum(r["eligible"] for r in rows),
                cold_targets=targets,
                cold_hits=hits,
                cold_recall=hits / targets if targets else None,
                coverage=float((1 - absent[cohort, policy]).mean()),
                **{k: float(np.mean([r[k] for r in rows])) for k in READER_MEANS},
            )
        )
    return decisions, logs


def _summarize(result, batch):
    groups = defaultdict(dict)
    for row in result.logs:
        groups[row["cohort"], row["policy"]][row["seed"]] = row
    for (cohort, policy), logs in groups.items():
        summary = dict(batch=batch, cohort=cohort, policy=policy, logs=len(logs))
        for metric in METRICS:
            values = [r[metric] for r in logs.values() if r[metric] is not None]
            if metric == "cold_recall":
                summary["recall_logs"] = len(values)
            summary[metric] = float(np.mean(values)) if values else None
        result.summary.append(summary)

    for policy, baseline in [
        ("selected", "item_knn"),
        ("text", "selected"),
        ("uniform", "selected"),
        ("text", "uniform"),
    ]:
        left, right = groups["returning", policy], groups["returning", baseline]
        for metric in METRICS:
            pairs = [
                (row[metric], right[seed][metric])
                for seed, row in left.items()
                if row[metric] is not None and right[seed][metric] is not None
            ]
            delta, low, high = paired_delta(*zip(*pairs, strict=True)) if pairs else (None,) * 3
            result.intervals.append(
                dict(
                    batch=batch,
                    cohort="returning",
                    policy=policy,
                    baseline=baseline,
                    metric=metric,
                    logs=len(pairs),
                    delta=delta,
                    low=low,
                    high=high,
                )
            )


def audit_batch(index, seeds, batch):
    """Tune independently in every log and compare matched log means within one batch."""
    seeds = tuple(seeds)
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct nonnegative log seeds")
    result = Batch()
    for seed in seeds:
        log = simulated_log(index.items, seed)
        if seed == 2718 and log != events(index.items):
            raise ValueError("Seed 2718 did not reproduce the supplied event log")
        weight, curve = tune_weight(index, window(log, index.n, 100, 200))
        for w, value in curve.items():
            result.validation.append(
                dict(
                    batch=batch,
                    seed=seed,
                    weight=w,
                    validation_ndcg=value,
                    selected=w == weight,
                )
            )
        decisions, logs = evaluate_window(index, window(log, index.n, 200, 300), weight)
        for rows, table in [(decisions, result.decisions), (logs, result.logs)]:
            table.extend(dict(batch=batch, seed=seed, **row) for row in rows)
    _summarize(result, batch)
    return result
