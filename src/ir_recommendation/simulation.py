"""Regenerate the fictional reader log. Uses topics only, never search judgments."""

import numpy as np

from .data import Event, catalog


def simulate(seed=2718):
    items = catalog()
    rng = np.random.default_rng(seed)
    topics = list(dict.fromkeys(d.topic for d in items))
    group = np.array([topics.index(d.topic) for d in items])
    # Reader populations share some preferences, with individual deviations.
    neighbor = np.array([1, 2, 0, 4, 3, 8, 7, 6, 3, 10, 9, 3])
    primary = rng.integers(len(topics), size=216)
    secondary = np.where(
        rng.random(216) < 0.65, neighbor[primary], rng.integers(len(topics), size=216)
    )
    appeal = rng.lognormal(0, 0.6, len(items))
    cohort = np.zeros(len(items), dtype=int)
    for topic in range(len(topics)):
        cohort[rng.choice(np.flatnonzero(group == topic))] = 1 + topic % 2
    seen = np.zeros((216, len(items)), dtype=bool)
    result = []
    for phase, (readers, amount) in enumerate([(180, 10), (198, 3), (216, 3)]):
        trend = rng.lognormal(0, 0.24, len(items))
        for u in range(readers):
            taste = 1 + 24 * (group == primary[u]) + 9 * (group == secondary[u])
            weights = appeal * trend * taste * (cohort <= phase) * (~seen[u])
            reads = rng.choice(len(items), amount, replace=False, p=weights / weights.sum())
            seen[u, reads] = True
            times = np.sort(rng.choice(100, amount, replace=False))
            for i, t in zip(reads, times, strict=True):
                result.append((f"U{u + 1:03d}", items[i].item_id, int(phase * 100 + t)))
    return sorted(result, key=lambda row: (row[2], row[0], row[1]))


def simulated_log(items, seed=2718):
    """Use the same generated rows as the CSV writer, aligned to the reading room."""
    positions = {item.item_id: i for i, item in enumerate(items)}
    return tuple(Event(user, positions[key], time) for user, key, time in simulate(seed))
