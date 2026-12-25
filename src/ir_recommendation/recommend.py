"""Implicit recommendations from co-reads, text and two factorization objectives."""

from dataclasses import dataclass

import numpy as np

from .metrics import top
from .retrieval import scale, unit


def binary(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected a nonempty binary user by item matrix")
    return x


def co_read(x, shrink=5.0):
    """Item cosine, shrunk by overlap/(overlap + shrink), without self-matches."""
    if not np.isfinite(shrink) or shrink < 0:
        raise ValueError("Shrinkage must be nonnegative")
    x = binary(x)
    counts = x.T @ x
    sim = unit(x.T) @ unit(x.T).T
    sim *= counts / np.maximum(counts + shrink, 1e-12)
    np.fill_diagonal(sim, 0.0)
    return sim


@dataclass
class Factors:
    users: np.ndarray
    items: np.ndarray
    history: np.ndarray

    @property
    def scores(self):
        return self.users @ self.items.T


def solve_rows(x, fixed, alpha=15.0, regularization=0.5):
    """Minimize weighted implicit-feedback squared error, holding one side fixed."""
    x = binary(x)
    if regularization <= 0 or alpha < 0 or x.shape[1] != len(fixed):
        raise ValueError("Check confidence, penalty and matrix shapes")
    base = fixed.T @ fixed + regularization * np.eye(fixed.shape[1])
    result = np.zeros((len(x), fixed.shape[1]))
    for u, row in enumerate(x):
        active = fixed[row > 0]
        if len(active):
            result[u] = np.linalg.solve(
                base + alpha * (active.T @ active), (1 + alpha) * active.sum(0)
            )
    return result


def als(x, seed=7, *, width=16, epochs=12, alpha=15.0, regularization=0.5):
    x = binary(x)
    if min(epochs, width) < 1:
        raise ValueError("Use positive epochs and width")
    items = np.random.default_rng(seed).normal(scale=0.1, size=(x.shape[1], width))
    history = []
    for _ in range(epochs):
        users = solve_rows(x, items, alpha, regularization)
        items = solve_rows(x.T, users, alpha, regularization)
        error = (x - users @ items.T) ** 2
        penalty = regularization * ((users**2).sum() + (items**2).sum())
        history.append(((error * (1 + alpha * x)).sum() + penalty) / x.size)
    return Factors(users, items, np.array(history))


def bpr(x, seed=7, *, width=16, epochs=55, negative=4):
    """BPR with sampled unseen items. Only observed data inform sampling."""
    import torch
    from torch.nn import functional as f

    x = binary(x)
    if min(width, epochs, negative) < 1:
        raise ValueError("Use positive dimensions, epochs and negative count")
    rows, cols = np.where((x > 0) & (x.sum(1, keepdims=True) < x.shape[1]))
    if not len(rows):
        raise ValueError("BPR needs a user with observed and unobserved items")
    rng = torch.Generator().manual_seed(seed)
    users = torch.nn.Parameter(0.1 * torch.randn(len(x), width, generator=rng))
    items = torch.nn.Parameter(0.1 * torch.randn(x.shape[1], width, generator=rng))
    opt = torch.optim.Adam([users, items], lr=0.045)
    missing = torch.tensor(1 - x[rows], dtype=torch.float32)
    loss_log = []
    for _ in range(epochs):
        neg = torch.multinomial(missing, negative, replacement=True, generator=rng)
        pos = (users[rows] * items[cols]).sum(-1)
        alternative = (users[rows, None, :] * items[neg]).sum(-1)
        loss = f.softplus(alternative - pos[:, None]).mean()
        loss += 0.01 * (users.square().mean() + items.square().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_log.append(loss.item())
    u = users.detach().numpy().copy()
    v = items.detach().numpy().copy()
    u[x.sum(1) == 0] = 0
    v[x.sum(0) == 0] = 0
    return Factors(u, v, np.array(loss_log))


def rerank(scores, seen, similarity, k=5, penalty=0.0):
    """Greedy maximal marginal relevance. Scale nonnegative utility before calling."""
    scores = np.asarray(scores, dtype=float)
    seen = np.asarray(seen, dtype=bool)
    if not 0 <= penalty <= 1 or k < 1 or scores.ndim != 1 or seen.shape != scores.shape:
        raise ValueError("Check shapes, cutoff and diversity penalty")
    if similarity.shape != (len(scores), len(scores)) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores or similarity dimensions")
    if penalty == 0:
        return top(scores, k, ~seen)
    eligible = ~seen
    result = []
    redundancy = np.zeros(len(scores))
    for _ in range(min(k, int(eligible.sum()))):
        utility = (1 - penalty) * scores - penalty * redundancy if result else scores
        i = int(np.argmax(np.where(eligible, utility, -np.inf)))
        result.append(i)
        eligible[i] = False
        redundancy = np.maximum(redundancy, similarity[i])
    return np.array(result, dtype=int)


class Shelf:
    """Serve an arbitrary history using a fixed snapshot of past behavior."""

    def __init__(self, index, x):
        x = binary(x)
        if x.shape[1] != index.n:
            raise ValueError("History and catalog do not align")
        self.documents = index.tfidf
        self.similarity = self.documents @ self.documents.T
        self.co = co_read(x)
        self.popularity = scale(x.sum(0))

    def components(self, histories):
        h = binary(histories)
        if h.shape[1] != len(self.popularity):
            raise ValueError("Catalog size mismatch")
        # Normalized history dot products have the same order as cosine with the centroid.
        content = scale((h @ self.similarity) * (1 - h))
        collaborative = scale((h @ self.co) * (1 - h))
        popular = np.broadcast_to(self.popularity, h.shape).copy()
        for value in (content, collaborative):
            no_signal = value.max(1) <= 1e-12
            value[no_signal] = popular[no_signal]
        return {"popular": popular, "content": content, "item_knn": collaborative}

    def recommend(self, seen, k=5, weight=0.5, penalty=0.0):
        if not 0 <= weight <= 1:
            raise ValueError("Content weight must be in [0,1]")
        history = np.zeros((1, len(self.popularity)))
        ids = np.array(list(seen), dtype=int)
        if np.any(ids < 0) or np.any(ids >= history.shape[1]):
            raise ValueError("History contains unknown item")
        history[0, ids] = 1
        parts = self.components(history)
        score = weight * parts["content"][0] + (1 - weight) * parts["item_knn"][0]
        ranked = rerank(score, history[0], self.similarity, k, penalty)
        return ranked, score


def score_sets(shelf, x, weight, seed=7, quick=False):
    """Full evaluation. Factor models never see rows belonging to future-only users."""
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be between zero and one")
    x = binary(x)
    warm = x.any(1)
    scores = shelf.components(x)
    scores["hybrid"] = weight * scores["content"] + (1 - weight) * scores["item_knn"]
    factors = {
        "als": als(x[warm], seed, epochs=3 if quick else 12),
        "bpr": bpr(x[warm], seed, epochs=6 if quick else 55),
    }
    for name, fit in factors.items():
        s = scores["popular"].copy()
        s[warm] = fit.scores
        scores[name] = s
    return scores, factors
